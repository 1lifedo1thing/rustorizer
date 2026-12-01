use std::collections::HashMap;

use rayon::prelude::*;

use crate::centerline::trace_centerline_mask;
use crate::color::{ciede2000, rgb_to_lab, Rgb8};
use crate::config::{Algorithm, VectorizeConfig};
use crate::curve_fit::{fit_polygon_curves, signed_area, FittedChain, PathSegment};
use crate::preprocess::PreprocessedImage;
use crate::quantize::QuantizedImage;
use crate::smooth::{smooth_boundary_chain, Point2};
use crate::svg::{
    chains_to_path_data, deduplicate_layer_paths, render_svg_document_with_options,
    LinearGradientDef, MeshBlobGroup, MeshGradientLayer, PaintByNumbersLabel, SvgRenderOptions,
    VectorDocument, VectorLayer, VectorPath,
};
use crate::topology::{extract_mask_loops, extract_planar_arcs, RegionMap};

/// Build vector layers from the pruned `RegionMap` and `QuantizedImage` according to `cfg.algorithm`.
pub fn assemble_vector_document(
    q: &QuantizedImage,
    regions: &RegionMap,
    cfg: &VectorizeConfig,
) -> VectorDocument {
    assemble_vector_document_full(None, q, regions, cfg).0
}

pub fn assemble_vector_document_full(
    pre: Option<&PreprocessedImage>,
    q: &QuantizedImage,
    regions: &RegionMap,
    cfg: &VectorizeConfig,
) -> (VectorDocument, Vec<PaintByNumbersLabel>) {
    let w = regions.width;
    let h = regions.height;
    let wi = w as usize;
    let hi = h as usize;

    let mut clean_grid: Vec<Option<usize>> = vec![None; wi * hi];
    for (i, &reg_id) in regions.region_grid.iter().enumerate() {
        if reg_id > 0 {
            let gid = regions.region_group[reg_id as usize];
            if let Some(g) = gid {
                if q.groups[g].enabled {
                    clean_grid[i] = Some(g);
                }
            }
        }
    }

    let can_fit_grad = cfg.fit_gradients
        && matches!(
            cfg.algorithm,
            Algorithm::Overlap | Algorithm::Merge | Algorithm::Single | Algorithm::NoOverlap
        );

    let sub_grid = if can_fit_grad && pre.is_some() {
        Some(clean_grid.clone())
    } else {
        None
    };
    let mut grad_q = q.clone();
    if let (Some(_), Some(p)) = (&sub_grid, pre) {
        merge_smooth_gradient_grid(p, &mut grad_q, &mut clean_grid);
    }

    let mut layers = match cfg.algorithm {
        Algorithm::Overlap => build_overlap_layers(&grad_q, &clean_grid, w, h, cfg, cfg.overlap_px),
        Algorithm::Merge => build_overlap_layers(&grad_q, &clean_grid, w, h, cfg, u8::MAX),
        Algorithm::Single => build_single_layers(&grad_q, &clean_grid, w, h, cfg, false),
        Algorithm::StrokedSingle => build_single_layers(&grad_q, &clean_grid, w, h, cfg, true),
        Algorithm::NoOverlap => build_no_overlap_layers(&grad_q, &clean_grid, w, h, cfg),
        Algorithm::Border => build_border_layer(&clean_grid, w, h, cfg),
        Algorithm::Contour => build_contour_layer(&clean_grid, w, h, cfg),
        Algorithm::Centerline => build_centerline_layers(&grad_q, &clean_grid, w, h, cfg),
    };

    deduplicate_layer_paths(&mut layers);

    let (gradients, path_fills, mesh_layers) = if can_fit_grad {
        if let Some(p) = pre {
            let (grads, pfills) = fit_layer_gradients(p, &clean_grid, regions, &layers, &grad_q);
            let meshes = if let Some(ref orig_sub) = sub_grid {
                build_mesh_gradient_layers(p, &clean_grid, orig_sub, &layers, &grads, cfg)
            } else {
                HashMap::new()
            };
            (grads, pfills, meshes)
        } else {
            (HashMap::new(), HashMap::new(), HashMap::new())
        }
    } else {
        (HashMap::new(), HashMap::new(), HashMap::new())
    };

    let pbn_labels = if let Some(pbn_cfg) = cfg.paint_by_numbers {
        compute_paint_by_numbers_labels(&clean_grid, regions, q, pbn_cfg.min_radius)
    } else {
        Vec::new()
    };

    let circle_paths = if cfg.emit_circle_primitives {
        extract_circle_primitives(&layers)
    } else {
        HashMap::new()
    };

    let opts = SvgRenderOptions {
        standalone_xml: cfg.standalone_xml,
        output_size: cfg.output_size.clone(),
        debug_xray: cfg.debug_xray,
        emit_circle_primitives: cfg.emit_circle_primitives,
        gradients,
        path_fills,
        layer_opacities: HashMap::new(),
        mesh_layers,
        circle_paths,
        paint_by_numbers: pbn_labels.clone(),
    };

    let doc = render_svg_document_with_options(w, h, &layers, &opts);
    (doc, pbn_labels)
}

fn build_overlap_layers(
    q: &QuantizedImage,
    clean_grid: &[Option<usize>],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
    overlap_px: u8,
) -> Vec<VectorLayer> {
    let wi = w as usize;
    let hi = h as usize;

    (0..q.groups.len())
        .into_par_iter()
        .filter_map(|gi| {
            let group = &q.groups[gi];
            if !group.enabled {
                return None;
            }
            let mut mask = vec![false; wi * hi];
            let mut has_any = false;

            if overlap_px == u8::MAX || overlap_px == 0 {
                for (i, &gopt) in clean_grid.iter().enumerate() {
                    if gopt.is_some_and(|g| g >= gi) {
                        mask[i] = true;
                        if gopt == Some(gi) {
                            has_any = true;
                        }
                    }
                }
            } else {
                let target = Some(gi);
                for (i, &gopt) in clean_grid.iter().enumerate() {
                    if gopt == target {
                        mask[i] = true;
                        has_any = true;
                    }
                }
                if has_any {
                    let r = overlap_px as isize;
                    let r2 = r * r;
                    for y in 0..hi {
                        let row = y * wi;
                        for x in 0..wi {
                            let idx = row + x;
                            if clean_grid[idx] != target {
                                continue;
                            }
                            let is_edge = x == 0
                                || x + 1 == wi
                                || y == 0
                                || y + 1 == hi
                                || clean_grid[idx - 1] != target
                                || clean_grid[idx + 1] != target
                                || clean_grid[idx - wi] != target
                                || clean_grid[idx + wi] != target;
                            if !is_edge {
                                continue;
                            }
                            let y0 = (y as isize - r).max(0) as usize;
                            let y1 = (y as isize + r).min(hi as isize - 1) as usize;
                            let x0 = (x as isize - r).max(0) as usize;
                            let x1 = (x as isize + r).min(wi as isize - 1) as usize;
                            for ny in y0..=y1 {
                                let dy = ny as isize - y as isize;
                                let nrow = ny * wi;
                                for nx in x0..=x1 {
                                    let dx = nx as isize - x as isize;
                                    if dx * dx + dy * dy <= r2 {
                                        let nidx = nrow + nx;
                                        if let Some(g) = clean_grid[nidx] {
                                            if g > gi {
                                                mask[nidx] = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if !has_any {
                return None;
            }

            let paths = trace_mask_to_paths(&mask, w, h, cfg, gi);
            if paths.is_empty() {
                None
            } else {
                Some(VectorLayer {
                    id: format!("l{gi}"),
                    fill: Some(group.fill),
                    stroke: None,
                    stroke_width_10x: None,
                    fill_rule: "evenodd".to_string(),
                    paths,
                })
            }
        })
        .collect()
}

fn build_single_layers(
    q: &QuantizedImage,
    clean_grid: &[Option<usize>],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
    stroked: bool,
) -> Vec<VectorLayer> {
    (0..q.groups.len())
        .into_par_iter()
        .filter_map(|gi| {
            let group = &q.groups[gi];
            if !group.enabled {
                return None;
            }
            let mask: Vec<bool> = clean_grid.iter().map(|&g| g == Some(gi)).collect();
            if !mask.iter().any(|&b| b) {
                return None;
            }
            let paths = trace_mask_to_paths(&mask, w, h, cfg, gi);
            if paths.is_empty() {
                None
            } else {
                Some(VectorLayer {
                    id: format!("l{gi}"),
                    fill: if stroked { None } else { Some(group.fill) },
                    stroke: if stroked { Some(group.fill) } else { None },
                    stroke_width_10x: if stroked { Some(10) } else { None },
                    fill_rule: "evenodd".to_string(),
                    paths,
                })
            }
        })
        .collect()
}

fn build_no_overlap_layers(
    q: &QuantizedImage,
    clean_grid: &[Option<usize>],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
) -> Vec<VectorLayer> {
    let (arcs, group_arcs) = extract_planar_arcs(clean_grid, w, h);

    let fitted_arcs: Vec<FittedChain> = arcs
        .par_iter()
        .map(|arc| {
            let smoothed = smooth_boundary_chain(&arc.chain);
            fit_polygon_curves(
                &smoothed,
                cfg.roundness,
                cfg.circle_detection && arc.chain.closed,
                cfg.curve_error_tol,
            )
        })
        .collect();

    let mut layers = Vec::new();
    for (gi, group) in q.groups.iter().enumerate() {
        if !group.enabled {
            continue;
        }
        let Some(refs) = group_arcs.get(&gi) else {
            continue;
        };

        let mut open_pieces: Vec<FittedChain> = Vec::new();
        let mut closed_loops: Vec<FittedChain> = Vec::new();

        for &(arc_idx, forward) in refs {
            let chain = if forward {
                fitted_arcs[arc_idx].clone()
            } else {
                fitted_arcs[arc_idx].reversed()
            };
            if chain.closed {
                closed_loops.push(chain);
            } else {
                open_pieces.push(chain);
            }
        }

        closed_loops.extend(stitch_open_chains(open_pieces));
        let paths = pack_loops_into_paths(closed_loops, gi);
        if !paths.is_empty() {
            layers.push(VectorLayer {
                id: format!("l{gi}"),
                fill: Some(group.fill),
                stroke: Some(group.fill),
                stroke_width_10x: Some(1),
                fill_rule: "evenodd".to_string(),
                paths,
            });
        }
    }
    layers
}

fn build_border_layer(
    clean_grid: &[Option<usize>],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
) -> Vec<VectorLayer> {
    let (arcs, _) = extract_planar_arcs(clean_grid, w, h);
    let fitted: Vec<FittedChain> = arcs
        .par_iter()
        .map(|arc| {
            let smoothed = smooth_boundary_chain(&arc.chain);
            fit_polygon_curves(
                &smoothed,
                cfg.roundness,
                cfg.circle_detection && arc.chain.closed,
                cfg.curve_error_tol,
            )
        })
        .collect();

    if fitted.is_empty() {
        return Vec::new();
    }
    let (d, segs) = chains_to_path_data(&fitted);
    if segs == 0 {
        return Vec::new();
    }
    vec![VectorLayer {
        id: "border".to_string(),
        fill: None,
        stroke: Some(Rgb8::BLACK),
        stroke_width_10x: Some(10),
        fill_rule: "evenodd".to_string(),
        paths: vec![VectorPath {
            id: "p0".to_string(),
            d,
            segment_count: segs,
        }],
    }]
}

fn build_contour_layer(
    clean_grid: &[Option<usize>],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
) -> Vec<VectorLayer> {
    let mask: Vec<bool> = clean_grid.iter().map(|g| g.is_some()).collect();
    if !mask.iter().any(|&b| b) {
        return Vec::new();
    }
    let paths = trace_mask_to_paths(&mask, w, h, cfg, 0);
    if paths.is_empty() {
        return Vec::new();
    }
    vec![VectorLayer {
        id: "contour".to_string(),
        fill: None,
        stroke: Some(Rgb8::BLACK),
        stroke_width_10x: Some(10),
        fill_rule: "evenodd".to_string(),
        paths,
    }]
}

fn build_centerline_layers(
    q: &QuantizedImage,
    clean_grid: &[Option<usize>],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
) -> Vec<VectorLayer> {
    (0..q.groups.len())
        .into_par_iter()
        .filter_map(|gi| {
            let group = &q.groups[gi];
            if !group.enabled {
                return None;
            }
            let mask: Vec<bool> = clean_grid.iter().map(|&g| g == Some(gi)).collect();
            if !mask.iter().any(|&b| b) {
                return None;
            }
            let (chains, width_10x) = trace_centerline_mask(&mask, w, h, cfg);
            if chains.is_empty() {
                return None;
            }
            let (d, segs) = chains_to_path_data(&chains);
            if segs == 0 {
                return None;
            }
            Some(VectorLayer {
                id: format!("l{gi}"),
                fill: None,
                stroke: Some(group.fill),
                stroke_width_10x: Some(width_10x),
                fill_rule: "nonzero".to_string(),
                paths: vec![VectorPath {
                    id: format!("p{gi}_0"),
                    d,
                    segment_count: segs,
                }],
            })
        })
        .collect()
}

fn trace_mask_region_to_paths(
    mask: &[bool],
    w: u32,
    h: u32,
    dx_px: f64,
    dy_px: f64,
    cfg: &VectorizeConfig,
    layer_idx: usize,
) -> Vec<VectorPath> {
    let raw_loops = extract_mask_loops(mask, w, h);
    let fitted_loops: Vec<FittedChain> = raw_loops
        .par_iter()
        .map(|loop_chain| {
            let smoothed = smooth_boundary_chain(loop_chain);
            let mut chain = fit_polygon_curves(
                &smoothed,
                cfg.roundness,
                cfg.circle_detection,
                cfg.curve_error_tol,
            );
            if dx_px != 0.0 || dy_px != 0.0 {
                chain.start.x += dx_px;
                chain.start.y += dy_px;
                for seg in &mut chain.segments {
                    match seg {
                        PathSegment::Line { to } => {
                            to.x += dx_px;
                            to.y += dy_px;
                        }
                        PathSegment::Cubic { c1, c2, to } => {
                            c1.x += dx_px;
                            c1.y += dy_px;
                            c2.x += dx_px;
                            c2.y += dy_px;
                            to.x += dx_px;
                            to.y += dy_px;
                        }
                    }
                }
            }
            chain
        })
        .collect();

    pack_loops_into_paths(fitted_loops, layer_idx)
}

fn trace_mask_to_paths(
    mask: &[bool],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
    layer_idx: usize,
) -> Vec<VectorPath> {
    trace_mask_region_to_paths(mask, w, h, 0.0, 0.0, cfg, layer_idx)
}

/// Group outer boundaries with their enclosed holes using signed area + point-in-polygon nesting.
fn pack_loops_into_paths(loops: Vec<FittedChain>, layer_idx: usize) -> Vec<VectorPath> {
    if loops.is_empty() {
        return Vec::new();
    }

    let poly_samples: Vec<Vec<Point2>> = loops.iter().map(sample_chain_vertices).collect();
    let areas: Vec<f64> = poly_samples.iter().map(|pts| signed_area(pts)).collect();

    let mut outers: Vec<usize> = Vec::new();
    let mut holes: Vec<usize> = Vec::new();
    for (i, &a) in areas.iter().enumerate() {
        if a <= 0.0 {
            outers.push(i);
        } else {
            holes.push(i);
        }
    }

    if outers.is_empty() {
        let (d, segs) = chains_to_path_data(&loops);
        return if segs > 0 {
            vec![VectorPath {
                id: format!("p{layer_idx}_0"),
                d,
                segment_count: segs,
            }]
        } else {
            Vec::new()
        };
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for &o in &outers {
        groups.insert(o, vec![o]);
    }

    for h_idx in holes {
        let test_pt = poly_samples[h_idx][0];
        let mut best_outer: Option<(usize, f64)> = None;
        for &o_idx in &outers {
            if areas[o_idx].abs() <= areas[h_idx].abs() {
                continue;
            }
            if point_in_polygon(test_pt, &poly_samples[o_idx]) {
                let abs_a = areas[o_idx].abs();
                if best_outer.map_or(true, |(_, ba)| abs_a < ba) {
                    best_outer = Some((o_idx, abs_a));
                }
            }
        }
        let target = best_outer.map_or(outers[0], |(o, _)| o);
        groups.get_mut(&target).unwrap().push(h_idx);
    }

    let mut paths = Vec::new();
    for (pi, &o_idx) in outers.iter().enumerate() {
        let member_indices = &groups[&o_idx];
        let subchains: Vec<FittedChain> = member_indices.iter().map(|&idx| loops[idx].clone()).collect();
        let (d, segs) = chains_to_path_data(&subchains);
        if segs > 0 {
            paths.push(VectorPath {
                id: format!("p{layer_idx}_{pi}"),
                d,
                segment_count: segs,
            });
        }
    }
    paths
}

fn chain_end(c: &FittedChain) -> Point2 {
    c.segments
        .last()
        .map_or(c.start, |s| match *s {
            crate::curve_fit::PathSegment::Line { to } => to,
            crate::curve_fit::PathSegment::Cubic { to, .. } => to,
        })
}

fn stitch_open_chains(mut pieces: Vec<FittedChain>) -> Vec<FittedChain> {
    let mut closed = Vec::new();
    let quant_key = |p: Point2| ((p.x * 100.0).round() as i64, (p.y * 100.0).round() as i64);

    while let Some(mut cur) = pieces.pop() {
        loop {
            let start_k = quant_key(cur.start);
            let end_k = quant_key(chain_end(&cur));
            if start_k == end_k {
                cur.closed = true;
                closed.push(cur);
                break;
            }
            if let Some(pos) = pieces.iter().position(|p| quant_key(p.start) == end_k) {
                let nxt = pieces.swap_remove(pos);
                cur.segments.extend(nxt.segments);
            } else if let Some(pos) = pieces.iter().position(|p| quant_key(chain_end(p)) == end_k) {
                let nxt = pieces.swap_remove(pos).reversed();
                cur.segments.extend(nxt.segments);
            } else {
                cur.closed = true;
                closed.push(cur);
                break;
            }
        }
    }
    closed
}

fn sample_chain_vertices(c: &FittedChain) -> Vec<Point2> {
    let mut pts = Vec::with_capacity(c.segments.len() * 2 + 1);
    pts.push(c.start);
    for seg in &c.segments {
        match *seg {
            crate::curve_fit::PathSegment::Line { to } => pts.push(to),
            crate::curve_fit::PathSegment::Cubic { c1, c2, to } => {
                let prev = *pts.last().unwrap();
                let mid = Point2::new(
                    0.125 * prev.x + 0.375 * c1.x + 0.375 * c2.x + 0.125 * to.x,
                    0.125 * prev.y + 0.375 * c1.y + 0.375 * c2.y + 0.125 * to.y,
                );
                pts.push(mid);
                pts.push(to);
            }
        }
    }
    pts
}

fn point_in_polygon(pt: Point2, poly: &[Point2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi.y > pt.y) != (pj.y > pt.y))
            && (pt.x < (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y + 1e-18) + pi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn fit_layer_gradients(
    pre: &PreprocessedImage,
    clean_grid: &[Option<usize>],
    _regions: &RegionMap,
    layers: &[VectorLayer],
    _q: &QuantizedImage,
) -> (HashMap<String, LinearGradientDef>, HashMap<String, Rgb8>) {
    let wi = pre.width as usize;
    let mut group_pixels: Vec<Vec<(f64, f64, f64, f64, f64)>> = Vec::new();

    for (idx, &gopt) in clean_grid.iter().enumerate() {
        let Some(gi) = gopt else {
            continue;
        };
        if !pre.opaque[idx] {
            continue;
        }
        if gi >= group_pixels.len() {
            group_pixels.resize_with(gi + 1, Vec::new);
        }
        let off = idx * 4;
        let x = (idx % wi) as f64 + 0.5;
        let y = (idx / wi) as f64 + 0.5;
        group_pixels[gi].push((
            x,
            y,
            pre.rgba[off] as f64,
            pre.rgba[off + 1] as f64,
            pre.rgba[off + 2] as f64,
        ));
    }

    let mut out = HashMap::new();
    let mut path_fills = HashMap::new();
    for layer in layers {
        let Some(gi) = layer.id.strip_prefix('l').and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        if gi >= group_pixels.len() {
            continue;
        }
        let pts = &group_pixels[gi];
        if layer.paths.len() <= 1 {
            if let Some(g) = fit_pts_gradient(&format!("grad_{}", layer.id), pts) {
                out.insert(layer.id.clone(), g);
            }
            continue;
        }

        let polys: Vec<(&str, f64, f64, f64, f64, Vec<Vec<Point2>>)> = layer
            .paths
            .iter()
            .filter_map(|p| {
                let loops = parse_path_subpolygons_img(&p.d);
                let bbox = path_bbox_img(&p.d)?;
                Some((p.id.as_str(), bbox.0, bbox.1, bbox.2, bbox.3, loops))
            })
            .collect();

        let mut by_path: HashMap<&str, Vec<(f64, f64, f64, f64, f64)>> = HashMap::new();
        for &pt in pts {
            let p2 = Point2::new(pt.0, pt.1);
            let mut matched: Option<&str> = None;
            let mut best_area = f64::MAX;
            for (pid, x0, y0, x1, y1, loops) in &polys {
                if pt.0 < *x0 - 1.0 || pt.0 > *x1 + 1.0 || pt.1 < *y0 - 1.0 || pt.1 > *y1 + 1.0 {
                    continue;
                }
                let inside_count = loops.iter().filter(|poly| point_in_polygon(p2, poly)).count();
                if inside_count % 2 == 1 {
                    let area = (x1 - x0) * (y1 - y0);
                    if area < best_area {
                        best_area = area;
                        matched = Some(*pid);
                    }
                }
            }
            if matched.is_none() {
                for (pid, x0, y0, x1, y1, _) in &polys {
                    if pt.0 >= *x0 - 2.0 && pt.0 <= *x1 + 2.0 && pt.1 >= *y0 - 2.0 && pt.1 <= *y1 + 2.0 {
                        let area = (x1 - x0) * (y1 - y0);
                        if area < best_area {
                            best_area = area;
                            matched = Some(*pid);
                        }
                    }
                }
            }
            if let Some(pid) = matched {
                by_path.entry(pid).or_default().push(pt);
            }
        }
        for (pid, ppts) in by_path {
            if let Some(g) = fit_pts_gradient(&format!("grad_{pid}"), &ppts) {
                out.insert(pid.to_string(), g);
            } else if !ppts.is_empty() {
                let n = ppts.len() as f64;
                let col = Rgb8::new(
                    (ppts.iter().map(|p| p.2).sum::<f64>() / n).round().clamp(0.0, 255.0) as u8,
                    (ppts.iter().map(|p| p.3).sum::<f64>() / n).round().clamp(0.0, 255.0) as u8,
                    (ppts.iter().map(|p| p.4).sum::<f64>() / n).round().clamp(0.0, 255.0) as u8,
                );
                if layer.fill.map_or(true, |lf| ciede2000(col.to_lab(), lf.to_lab()) >= 2.0) {
                    path_fills.insert(pid.to_string(), col);
                }
            }
        }
    }
    (out, path_fills)
}

fn parse_path_subpolygons_img(d: &str) -> Vec<Vec<Point2>> {
    let mut polys: Vec<Vec<Point2>> = Vec::new();
    let mut cur_poly: Vec<Point2> = Vec::new();
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let bytes = d.as_bytes();
    let mut i = 0usize;
    let mut cmd = b'M';
    let read_num = |idx: &mut usize| -> Option<f64> {
        while *idx < bytes.len() && (bytes[*idx] == b' ' || bytes[*idx] == b',') {
            *idx += 1;
        }
        if *idx >= bytes.len() {
            return None;
        }
        let start = *idx;
        if bytes[*idx] == b'-' || bytes[*idx] == b'+' {
            *idx += 1;
        }
        let mut d_any = false;
        while *idx < bytes.len() && (bytes[*idx].is_ascii_digit() || bytes[*idx] == b'.') {
            d_any = true;
            *idx += 1;
        }
        if !d_any {
            *idx = start;
            return None;
        }
        std::str::from_utf8(&bytes[start..*idx]).ok()?.parse().ok()
    };
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
            if cmd == b'z' || cmd == b'Z' {
                cx = sx;
                cy = sy;
                if cur_poly.len() >= 3 {
                    polys.push(std::mem::take(&mut cur_poly));
                } else {
                    cur_poly.clear();
                }
                continue;
            }
        }
        match cmd {
            b'M' => if let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) {
                if cur_poly.len() >= 3 {
                    polys.push(std::mem::take(&mut cur_poly));
                } else {
                    cur_poly.clear();
                }
                cx = x; cy = y; sx = x; sy = y;
                cur_poly.push(Point2::new(cx / 10.0, cy / 10.0));
                cmd = b'L';
            } else { break; },
            b'm' => if let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) {
                if cur_poly.len() >= 3 {
                    polys.push(std::mem::take(&mut cur_poly));
                } else {
                    cur_poly.clear();
                }
                cx += dx; cy += dy; sx = cx; sy = cy;
                cur_poly.push(Point2::new(cx / 10.0, cy / 10.0));
                cmd = b'l';
            } else { break; },
            b'L' => if let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) {
                cx = x; cy = y;
                cur_poly.push(Point2::new(cx / 10.0, cy / 10.0));
            } else { break; },
            b'l' => if let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) {
                cx += dx; cy += dy;
                cur_poly.push(Point2::new(cx / 10.0, cy / 10.0));
            } else { break; },
            b'C' => if let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i)
            ) {
                let mx = 0.125 * cx + 0.375 * x1 + 0.375 * x2 + 0.125 * x;
                let my = 0.125 * cy + 0.375 * y1 + 0.375 * y2 + 0.125 * y;
                cur_poly.push(Point2::new(mx / 10.0, my / 10.0));
                cx = x; cy = y;
                cur_poly.push(Point2::new(cx / 10.0, cy / 10.0));
            } else { break; },
            b'c' => if let (Some(dx1), Some(dy1), Some(dx2), Some(dy2), Some(dx), Some(dy)) = (
                read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i)
            ) {
                let mx = cx + 0.375 * dx1 + 0.375 * dx2 + 0.125 * dx;
                let my = cy + 0.375 * dy1 + 0.375 * dy2 + 0.125 * dy;
                cur_poly.push(Point2::new(mx / 10.0, my / 10.0));
                cx += dx; cy += dy;
                cur_poly.push(Point2::new(cx / 10.0, cy / 10.0));
            } else { break; },
            _ => i += 1,
        }
    }
    if cur_poly.len() >= 3 {
        polys.push(cur_poly);
    }
    polys
}

fn path_bbox_img(d: &str) -> Option<(f64, f64, f64, f64)> {
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let (mut minx, mut miny, mut maxx, mut maxy) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let mut any = false;
    let mut push = |x: f64, y: f64| {
        let ix = x / 10.0;
        let iy = y / 10.0;
        minx = minx.min(ix);
        miny = miny.min(iy);
        maxx = maxx.max(ix);
        maxy = maxy.max(iy);
        any = true;
    };
    let bytes = d.as_bytes();
    let mut i = 0usize;
    let mut cmd = b'M';
    let read_num = |idx: &mut usize| -> Option<f64> {
        while *idx < bytes.len() && (bytes[*idx] == b' ' || bytes[*idx] == b',') {
            *idx += 1;
        }
        if *idx >= bytes.len() {
            return None;
        }
        let start = *idx;
        if bytes[*idx] == b'-' || bytes[*idx] == b'+' {
            *idx += 1;
        }
        let mut d_any = false;
        while *idx < bytes.len() && (bytes[*idx].is_ascii_digit() || bytes[*idx] == b'.') {
            d_any = true;
            *idx += 1;
        }
        if !d_any {
            *idx = start;
            return None;
        }
        std::str::from_utf8(&bytes[start..*idx]).ok()?.parse().ok()
    };
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i].is_ascii_alphabetic() {
            cmd = bytes[i];
            i += 1;
            if cmd == b'z' || cmd == b'Z' {
                cx = sx;
                cy = sy;
                continue;
            }
        }
        match cmd {
            b'M' => if let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) { cx = x; cy = y; sx = x; sy = y; push(cx, cy); cmd = b'L'; } else { break; },
            b'm' => if let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) { cx += dx; cy += dy; sx = cx; sy = cy; push(cx, cy); cmd = b'l'; } else { break; },
            b'L' => if let (Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i)) { cx = x; cy = y; push(cx, cy); } else { break; },
            b'l' => if let (Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i)) { cx += dx; cy += dy; push(cx, cy); } else { break; },
            b'C' => if let (Some(_), Some(_), Some(_), Some(_), Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i)) { cx = x; cy = y; push(cx, cy); } else { break; },
            b'c' => if let (Some(_), Some(_), Some(_), Some(_), Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i)) { cx += dx; cy += dy; push(cx, cy); } else { break; },
            _ => i += 1,
        }
    }
    any.then_some((minx, miny, maxx, maxy))
}

fn fit_pts_gradient(grad_id: &str, pts: &[(f64, f64, f64, f64, f64)]) -> Option<LinearGradientDef> {
    if pts.len() < 24 {
        return None;
    }
    let n = pts.len() as f64;
    let (mut mx, mut my, mut mr, mut mg, mut mb) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, y, r, g, b) in pts {
        mx += x;
        my += y;
        mr += r;
        mg += g;
        mb += b;
    }
    mx /= n;
    my /= n;
    mr /= n;
    mg /= n;
    mb /= n;

    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    let (mut sxr, mut syr, mut sxg, mut syg, mut sxb, mut syb) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut sse_flat = 0.0;
    for &(x, y, r, g, b) in pts {
        let dx = x - mx;
        let dy = y - my;
        let dr = r - mr;
        let dg = g - mg;
        let db = b - mb;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
        sxr += dx * dr;
        syr += dy * dr;
        sxg += dx * dg;
        syg += dy * dg;
        sxb += dx * db;
        syb += dy * db;
        sse_flat += dr * dr + dg * dg + db * db;
    }
    if sse_flat / n < 35.0 {
        return None;
    }
    let det = sxx * syy - sxy * sxy;
    if det.abs() < 1e-6 {
        return None;
    }
    let solve = |sxv: f64, syv: f64| -> (f64, f64) {
        ((sxv * syy - syv * sxy) / det, (sxx * syv - sxy * sxv) / det)
    };
    let (ar, br) = solve(sxr, syr);
    let (ag, bg) = solve(sxg, syg);
    let (ab, bb) = solve(sxb, syb);

    let mut sse_grad = 0.0;
    for &(x, y, r, g, b) in pts {
        let dx = x - mx;
        let dy = y - my;
        let er = (mr + ar * dx + br * dy) - r;
        let eg = (mg + ag * dx + bg * dy) - g;
        let eb = (mb + ab * dx + bb * dy) - b;
        sse_grad += er * er + eg * eg + eb * eb;
    }
    if sse_grad >= 0.88 * sse_flat {
        return None;
    }

    let j00 = ar * ar + ag * ag + ab * ab;
    let j01 = ar * br + ag * bg + ab * bb;
    let j11 = br * br + bg * bg + bb * bb;
    let trace = j00 + j11;
    let diff = j00 - j11;
    let disc = (diff * diff + 4.0 * j01 * j01).sqrt();
    let lambda = 0.5 * (trace + disc);
    let (mut vx, mut vy) = if j01.abs() > 1e-8 {
        (lambda - j11, j01)
    } else if j00 >= j11 {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let lx = 0.299 * ar + 0.587 * ag + 0.114 * ab;
    let ly = 0.299 * br + 0.587 * bg + 0.114 * bb;
    if vx * lx + vy * ly < 0.0 {
        vx = -vx;
        vy = -vy;
    }
    let vlen = (vx * vx + vy * vy).sqrt();
    if vlen < 1e-6 {
        return None;
    }
    let ux = vx / vlen;
    let uy = vy / vlen;

    let mut t_min = f64::MAX;
    let mut t_max = f64::MIN;
    for &(x, y, _, _, _) in pts {
        let t = (x - mx) * ux + (y - my) * uy;
        if t < t_min {
            t_min = t;
        }
        if t > t_max {
            t_max = t;
        }
    }
    let span = t_max - t_min;
    if span < 2.0 {
        return None;
    }

    const BINS: usize = 5;
    let mut sr = [0.0f64; BINS];
    let mut sg = [0.0f64; BINS];
    let mut sb = [0.0f64; BINS];
    let mut sc = [0u32; BINS];
    let centers = [0.0f64, 0.25, 0.50, 0.75, 1.00];
    let half_win = 0.085f64;
    for &(x, y, r, g, b) in pts {
        let u = ((x - mx) * ux + (y - my) * uy - t_min) / span;
        for (bi, &c_u) in centers.iter().enumerate() {
            if (u - c_u).abs() <= half_win {
                sr[bi] += r;
                sg[bi] += g;
                sb[bi] += b;
                sc[bi] += 1;
            }
        }
    }

    let mut stops = Vec::with_capacity(BINS);
    let pcts = [0u8, 25, 50, 75, 100];
    for bi in 0..BINS {
        let t_stop = t_min + (bi as f64 / (BINS - 1) as f64) * span;
        let col = if sc[bi] > 0 {
            let c = sc[bi] as f64;
            Rgb8::new(
                (sr[bi] / c).round().clamp(0.0, 255.0) as u8,
                (sg[bi] / c).round().clamp(0.0, 255.0) as u8,
                (sb[bi] / c).round().clamp(0.0, 255.0) as u8,
            )
        } else {
            let dx = t_stop * ux;
            let dy = t_stop * uy;
            Rgb8::new(
                (mr + ar * dx + br * dy).round().clamp(0.0, 255.0) as u8,
                (mg + ag * dx + bg * dy).round().clamp(0.0, 255.0) as u8,
                (mb + ab * dx + bb * dy).round().clamp(0.0, 255.0) as u8,
            )
        };
        stops.push((pcts[bi], col));
    }

    let c_start = stops.first().unwrap().1;
    let c_end = stops.last().unwrap().1;
    if ciede2000(c_start.to_lab(), c_end.to_lab()) < 6.0 {
        return None;
    }

    Some(LinearGradientDef {
        id: grad_id.to_string(),
        x1_10x: (mx + t_min * ux) * 10.0,
        y1_10x: (my + t_min * uy) * 10.0,
        x2_10x: (mx + t_max * ux) * 10.0,
        y2_10x: (my + t_max * uy) * 10.0,
        stops,
    })
}

fn compute_paint_by_numbers_labels(
    clean_grid: &[Option<usize>],
    regions: &RegionMap,
    q: &QuantizedImage,
    min_radius: f32,
) -> Vec<PaintByNumbersLabel> {
    let wi = regions.width as usize;
    let hi = regions.height as usize;
    if wi == 0 || hi == 0 || regions.region_group.len() <= 1 {
        return Vec::new();
    }

    let n = wi * hi;
    let inf = (wi + hi) as f32;
    let mut dist = vec![0.0f32; n];

    for y in 0..hi {
        for x in 0..wi {
            let idx = y * wi + x;
            let reg = regions.region_grid[idx];
            if reg == 0 || clean_grid[idx].is_none() {
                continue;
            }
            let same_left = x > 0 && regions.region_grid[idx - 1] == reg;
            let same_up = y > 0 && regions.region_grid[idx - wi] == reg;
            if !same_left || !same_up || x + 1 == wi || y + 1 == hi {
                dist[idx] = 0.5;
            } else {
                let d_l = dist[idx - 1] + 1.0;
                let d_u = dist[idx - wi] + 1.0;
                let d_lu = dist[idx - wi - 1] + std::f32::consts::SQRT_2;
                dist[idx] = d_l.min(d_u).min(d_lu).min(inf);
            }
        }
    }

    for y in (0..hi).rev() {
        for x in (0..wi).rev() {
            let idx = y * wi + x;
            let reg = regions.region_grid[idx];
            if reg == 0 || clean_grid[idx].is_none() {
                continue;
            }
            let same_right = x + 1 < wi && regions.region_grid[idx + 1] == reg;
            let same_down = y + 1 < hi && regions.region_grid[idx + wi] == reg;
            if !same_right || !same_down {
                dist[idx] = dist[idx].min(0.5);
            } else {
                let d_r = dist[idx + 1] + 1.0;
                let d_d = dist[idx + wi] + 1.0;
                let d_rd = dist[idx + wi + 1] + std::f32::consts::SQRT_2;
                dist[idx] = dist[idx].min(d_r).min(d_d).min(d_rd);
            }
        }
    }

    let mut best_per_region: Vec<Option<(usize, usize, f32)>> = vec![None; regions.region_group.len()];
    for y in 0..hi {
        for x in 0..wi {
            let idx = y * wi + x;
            let reg = regions.region_grid[idx] as usize;
            if reg == 0 || clean_grid[idx].is_none() {
                continue;
            }
            let r = dist[idx];
            if best_per_region[reg].map_or(true, |(_, _, br)| r > br) {
                best_per_region[reg] = Some((x, y, r));
            }
        }
    }

    let mut labels = Vec::new();
    for (reg_id, slot) in best_per_region.into_iter().enumerate().skip(1) {
        let Some((x, y, radius)) = slot else {
            continue;
        };
        if radius < min_radius {
            continue;
        }
        let Some(gi) = regions.region_group[reg_id] else {
            continue;
        };
        let luma = q.groups[gi].fill.luminance().round().clamp(0.0, 255.0) as u8;
        labels.push(PaintByNumbersLabel {
            x: x as f64 + 0.5,
            y: y as f64 + 0.5,
            radius: radius as f64,
            luma,
            color_index: gi,
        });
    }
    labels
}

/// Detect clean 4-cubic single-ring circles emitted by `circle_to_bezier_chain` for `<circle>` export.
fn extract_circle_primitives(layers: &[VectorLayer]) -> HashMap<String, (f64, f64, f64)> {
    let mut map = HashMap::new();
    for layer in layers {
        for p in &layer.paths {
            if p.segment_count != 4 || p.d.matches('m').count() > 0 || p.d.matches('M').count() != 1 {
                continue;
            }
            if let Some(circle) = parse_four_cubic_circle(&p.d) {
                map.insert(p.id.clone(), circle);
            }
        }
    }
    map
}

fn parse_four_cubic_circle(d: &str) -> Option<(f64, f64, f64)> {
    let trimmed = d.trim();
    if !trimmed.starts_with('M') || !trimmed.ends_with('z') {
        return None;
    }
    let body = trimmed.strip_prefix('M')?.strip_suffix('z')?;
    let (start_part, cubics_part) = body.split_once('c')?;
    if cubics_part.contains('l') || cubics_part.contains('L') || cubics_part.contains('M') {
        return None;
    }
    let start_nums: Vec<f64> = start_part
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    let cubic_nums: Vec<f64> = cubics_part
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect();
    if start_nums.len() != 2 || cubic_nums.len() != 24 {
        return None;
    }
    let mut px = start_nums[0] / 10.0;
    let mut py = start_nums[1] / 10.0;
    let mut verts = [(px, py); 4];
    for qi in 0..4 {
        let base = qi * 6;
        px += cubic_nums[base + 4] / 10.0;
        py += cubic_nums[base + 5] / 10.0;
        verts[(qi + 1) % 4] = (px, py);
    }
    let r_x = (verts[0].0 - verts[2].0).abs() * 0.5;
    let r_y = (verts[1].1 - verts[3].1).abs() * 0.5;
    if r_x < 2.5 || (r_x - r_y).abs() > 0.35 {
        return None;
    }
    let cx = 0.5 * (verts[0].0 + verts[2].0);
    let cy = 0.5 * (verts[1].1 + verts[3].1);
    Some((cx, cy, 0.5 * (r_x + r_y)))
}

fn merge_smooth_gradient_grid(
    pre: &PreprocessedImage,
    q: &mut QuantizedImage,
    clean_grid: &mut [Option<usize>],
) {
    let wi = pre.width as usize;
    let hi = pre.height as usize;
    let g_count = q.groups.len();
    if g_count < 2 {
        return;
    }

    let mut labs = Vec::with_capacity(g_count);
    let mut chromas = Vec::with_capacity(g_count);
    for g in &q.groups {
        let l = g.fill.to_lab();
        chromas.push((l.a * l.a + l.b * l.b).sqrt());
        labs.push(l);
    }

    let pix_lab = |idx: usize| -> crate::color::Lab {
        let o = idx * 4;
        rgb_to_lab(Rgb8::new(pre.rgba[o], pre.rgba[o + 1], pre.rgba[o + 2]))
    };

    let mut edge_stats: HashMap<(usize, usize), (u32, f64, u32, f64)> = HashMap::new();
    for y in 0..hi {
        for x in 0..wi {
            let idx = y * wi + x;
            let Some(g1) = clean_grid[idx] else {
                continue;
            };
            let l1 = pix_lab(idx);
            if x + 1 < wi {
                let nidx = idx + 1;
                if let Some(g2) = clean_grid[nidx] {
                    if g1 != g2 {
                        let key = (g1.min(g2), g1.max(g2));
                        let de = ciede2000(l1, pix_lab(nidx)) as f64;
                        let wide = if x >= 1 && x + 2 < wi
                            && clean_grid[idx - 1] == Some(g1)
                            && clean_grid[nidx + 1] == Some(g2)
                        {
                            Some(ciede2000(pix_lab(idx - 1), pix_lab(nidx + 1)) as f64)
                        } else {
                            None
                        };
                        edge_stats
                            .entry(key)
                            .and_modify(|e| {
                                e.0 += 1;
                                e.1 += de;
                                if let Some(w) = wide {
                                    e.2 += 1;
                                    e.3 += w;
                                }
                            })
                            .or_insert((1, de, if wide.is_some() { 1 } else { 0 }, wide.unwrap_or(0.0)));
                    }
                }
            }
            if y + 1 < hi {
                let nidx = idx + wi;
                if let Some(g2) = clean_grid[nidx] {
                    if g1 != g2 {
                        let key = (g1.min(g2), g1.max(g2));
                        let de = ciede2000(l1, pix_lab(nidx)) as f64;
                        let wide = if y >= 1 && y + 2 < hi
                            && clean_grid[idx - wi] == Some(g1)
                            && clean_grid[nidx + wi] == Some(g2)
                        {
                            Some(ciede2000(pix_lab(idx - wi), pix_lab(nidx + wi)) as f64)
                        } else {
                            None
                        };
                        edge_stats
                            .entry(key)
                            .and_modify(|e| {
                                e.0 += 1;
                                e.1 += de;
                                if let Some(w) = wide {
                                    e.2 += 1;
                                    e.3 += w;
                                }
                            })
                            .or_insert((1, de, if wide.is_some() { 1 } else { 0 }, wide.unwrap_or(0.0)));
                    }
                }
            }
        }
    }

    let mut cands: Vec<(f64, f32, usize, usize)> = Vec::new();
    for ((a, b), (cnt, sum_de, wcnt, wsum)) in edge_stats {
        if cnt < 4 {
            continue;
        }
        let ca = chromas[a];
        let cb = chromas[b];
        let mean_step = sum_de / cnt as f64;
        let mean_wide = if wcnt >= 3 { wsum / wcnt as f64 } else { mean_step * 1.5 };
        if mean_wide > 16.5 {
            continue;
        }
        let group_de = ciede2000(labs[a], labs[b]);
        let soft_pastel_pair = ca.max(cb) < 28.0 && labs[a].l.min(labs[b].l) > 75.0;
        if !soft_pastel_pair && ((ca < 9.0 && cb > 18.0) || (cb < 9.0 && ca > 18.0)) {
            continue;
        }
        let a_white = labs[a].l > 91.0 && ca < 7.0;
        let b_white = labs[b].l > 91.0 && cb < 7.0;
        if a_white != b_white && !(soft_pastel_pair && mean_step <= 9.0 && group_de <= 28.0) {
            if mean_step > 4.5 || group_de > 22.0 {
                continue;
            }
        }
        if mean_step <= 11.5 && group_de <= 36.0 {
            cands.push((mean_step, group_de, a, b));
        }
    }
    cands.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.total_cmp(&y.1)));

    let mut parent: Vec<usize> = (0..g_count).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }

    for (_, _, a, b) in cands {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra == rb {
            continue;
        }
        let rca = chromas[ra];
        let rcb = chromas[rb];
        let soft_roots = rca.max(rcb) < 28.0 && labs[ra].l.min(labs[rb].l) > 75.0;
        if !soft_roots && ((rca < 9.0 && rcb > 18.0) || (rcb < 9.0 && rca > 18.0)) {
            continue;
        }
        let root = ra.min(rb);
        let other = ra.max(rb);
        parent[other] = root;
    }

    for slot in clean_grid.iter_mut() {
        if let Some(g) = *slot {
            *slot = Some(find(&mut parent, g));
        }
    }
    for i in 0..g_count {
        let r = find(&mut parent, i);
        if r != i {
            q.groups[r].pixel_count += q.groups[i].pixel_count;
            q.groups[r].area_pct += q.groups[i].area_pct;
            q.groups[i].enabled = false;
        }
    }
}

fn eval_linear_grad_rgb(g: &LinearGradientDef, x: f64, y: f64) -> (f64, f64, f64) {
    let x1 = g.x1_10x / 10.0;
    let y1 = g.y1_10x / 10.0;
    let x2 = g.x2_10x / 10.0;
    let y2 = g.y2_10x / 10.0;
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len2 = dx * dx + dy * dy;
    let t = if len2 < 1e-9 {
        0.5
    } else {
        (((x - x1) * dx + (y - y1) * dy) / len2).clamp(0.0, 1.0)
    };
    let u = t * 100.0;
    if g.stops.is_empty() {
        return (128.0, 128.0, 128.0);
    }
    for w in g.stops.windows(2) {
        let a = w[0];
        let b = w[1];
        if u <= b.0 as f64 {
            let span = (b.0 - a.0).max(1) as f64;
            let f = ((u - a.0 as f64) / span).clamp(0.0, 1.0);
            return (
                a.1.r as f64 + (b.1.r as f64 - a.1.r as f64) * f,
                a.1.g as f64 + (b.1.g as f64 - a.1.g as f64) * f,
                a.1.b as f64 + (b.1.b as f64 - a.1.b as f64) * f,
            );
        }
    }
    let last = g.stops.last().unwrap().1;
    (last.r as f64, last.g as f64, last.b as f64)
}

fn build_mesh_gradient_layers(
    pre: &PreprocessedImage,
    clean_grid: &[Option<usize>],
    sub_grid: &[Option<usize>],
    layers: &[VectorLayer],
    grads: &HashMap<String, LinearGradientDef>,
    cfg: &VectorizeConfig,
) -> HashMap<String, MeshGradientLayer> {
    let wi = pre.width as usize;
    let hi = pre.height as usize;
    let mut out = HashMap::new();

    for layer in layers {
        let Some(gi) = layer.id.strip_prefix('l').and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        if layer.paths.is_empty() {
            continue;
        }
        let mut all_pix = Vec::new();
        for (idx, &gopt) in clean_grid.iter().enumerate() {
            if gopt == Some(gi) && pre.opaque[idx] {
                all_pix.push(idx);
            }
        }
        if all_pix.len() < 48 {
            continue;
        }

        let units: Vec<(String, Vec<String>, Vec<usize>)> = if layer.paths.len() <= 1 {
            vec![(
                layer.id.clone(),
                layer.paths.iter().map(|p| p.d.clone()).collect(),
                all_pix,
            )]
        } else {
            let polys: Vec<(&str, &str, f64, f64, f64, f64, Vec<Vec<Point2>>)> = layer
                .paths
                .iter()
                .filter_map(|p| {
                    let loops = parse_path_subpolygons_img(&p.d);
                    let bbox = path_bbox_img(&p.d)?;
                    Some((p.id.as_str(), p.d.as_str(), bbox.0, bbox.1, bbox.2, bbox.3, loops))
                })
                .collect();
            let mut by_path: HashMap<&str, Vec<usize>> = HashMap::new();
            for &idx in &all_pix {
                let px = (idx % wi) as f64 + 0.5;
                let py = (idx / wi) as f64 + 0.5;
                let p2 = Point2::new(px, py);
                let mut matched: Option<&str> = None;
                let mut best_area = f64::MAX;
                for (pid, _, x0, y0, x1, y1, loops) in &polys {
                    if px < *x0 - 1.0 || px > *x1 + 1.0 || py < *y0 - 1.0 || py > *y1 + 1.0 {
                        continue;
                    }
                    if loops.iter().filter(|poly| point_in_polygon(p2, poly)).count() % 2 == 1 {
                        let area = (x1 - x0) * (y1 - y0);
                        if area < best_area {
                            best_area = area;
                            matched = Some(*pid);
                        }
                    }
                }
                if matched.is_none() {
                    for (pid, _, x0, y0, x1, y1, _) in &polys {
                        if px >= *x0 - 2.0 && px <= *x1 + 2.0 && py >= *y0 - 2.0 && py <= *y1 + 2.0 {
                            let area = (x1 - x0) * (y1 - y0);
                            if area < best_area {
                                best_area = area;
                                matched = Some(*pid);
                            }
                        }
                    }
                }
                if let Some(pid) = matched {
                    by_path.entry(pid).or_default().push(idx);
                }
            }
            polys
                .into_iter()
                .filter_map(|(pid, d, _, _, _, _, _)| {
                    let p_idx = by_path.remove(pid)?;
                    Some((pid.to_string(), vec![d.to_string()], p_idx))
                })
                .collect()
        };

        for (unit_id, mask_paths, pix_indices) in units {
        let mut pts = Vec::with_capacity(pix_indices.len());
        let (mut minx, mut miny, mut maxx, mut maxy) = (wi, hi, 0usize, 0usize);
        for &idx in &pix_indices {
            let x = idx % wi;
            let y = idx / wi;
            minx = minx.min(x);
            miny = miny.min(y);
            maxx = maxx.max(x);
            maxy = maxy.max(y);
            let off = idx * 4;
            pts.push((
                x as f64 + 0.5,
                y as f64 + 0.5,
                pre.rgba[off] as f64,
                pre.rgba[off + 1] as f64,
                pre.rgba[off + 2] as f64,
            ));
        }
        if pts.len() < 48 {
            continue;
        }

        let mut interior_pts = Vec::new();
        for (pi, &idx) in pix_indices.iter().enumerate() {
            let x = idx % wi;
            let y = idx / wi;
            let touches_other = (x > 0 && clean_grid[idx - 1] != Some(gi))
                || (x + 1 < wi && clean_grid[idx + 1] != Some(gi))
                || (y > 0 && clean_grid[idx - wi] != Some(gi))
                || (y + 1 < hi && clean_grid[idx + wi] != Some(gi));
            if !touches_other {
                interior_pts.push(pts[pi]);
            }
        }
        let var_pts = if interior_pts.len() >= 32 {
            &interior_pts
        } else {
            &pts
        };
        let vn = var_pts.len() as f64;
        let (vmr, vmg, vmb) = (
            var_pts.iter().map(|p| p.2).sum::<f64>() / vn,
            var_pts.iter().map(|p| p.3).sum::<f64>() / vn,
            var_pts.iter().map(|p| p.4).sum::<f64>() / vn,
        );
        let sse_interior: f64 = var_pts
            .iter()
            .map(|p| (p.2 - vmr).powi(2) + (p.3 - vmg).powi(2) + (p.4 - vmb).powi(2))
            .sum();
        let mean_lab = rgb_to_lab(Rgb8::new(
            vmr.round().clamp(0.0, 255.0) as u8,
            vmg.round().clamp(0.0, 255.0) as u8,
            vmb.round().clamp(0.0, 255.0) as u8,
        ));
        let mean_chroma = (mean_lab.a * mean_lab.a + mean_lab.b * mean_lab.b).sqrt();
        let min_sse = if mean_chroma < 10.0 && mean_lab.l > 85.0 {
            110.0
        } else if mean_lab.l < 28.0 && mean_chroma < 28.0 {
            180.0
        } else {
            45.0
        };
        if sse_interior / vn < min_sse {
            continue;
        }

        let n = pts.len() as f64;
        let (mr, mg, mb) = (
            pts.iter().map(|p| p.2).sum::<f64>() / n,
            pts.iter().map(|p| p.3).sum::<f64>() / n,
            pts.iter().map(|p| p.4).sum::<f64>() / n,
        );

        let base_grad = grads
            .get(&unit_id)
            .cloned()
            .or_else(|| fit_pts_gradient(&format!("base_grad_{unit_id}"), &pts));
        let mut lin_rmse_val = f64::MAX;
        if let Some(ref bg) = base_grad {
            let step = (var_pts.len() / 4096).max(1);
            let (mut sse_grad, mut scnt) = (0.0f64, 0usize);
            for &(x, y, r, g, b) in var_pts.iter().step_by(step) {
                let (gr, gg, gb) = eval_linear_grad_rgb(bg, x, y);
                sse_grad += (r - gr).powi(2) + (g - gg).powi(2) + (b - gb).powi(2);
                scnt += 1;
            }
            lin_rmse_val = (sse_grad / (3.0 * scnt.max(1) as f64)).sqrt();
            if lin_rmse_val <= 7.8 {
                continue;
            }
        }

        let surf_w = (maxx - minx + 1) as f64;
        let surf_h = (maxy - miny + 1) as f64;
        let res_scale = (surf_w.max(surf_h) / 140.0).clamp(1.0, 3.5);
        let smooth_surface = lin_rmse_val <= 14.0;

        let _ = sub_grid;
        let spatial_scale = 340.0 / surf_w.max(surf_h).max(16.0);
        let k = if smooth_surface {
            ((pts.len() / (240.0 * res_scale * res_scale) as usize).clamp(10, 18))
                .min(pts.len())
                .max(2)
        } else {
            ((pts.len() / (160.0 * res_scale * res_scale) as usize).clamp(18, 42))
                .min(pts.len())
                .max(2)
        };
        let cell_diam = (pts.len() as f64 / k as f64).sqrt();
        let broad_std = if smooth_surface {
            (cell_diam * 0.42).clamp(2.8 * res_scale, 26.0)
        } else {
            (cell_diam * 0.25).clamp(2.4, 8.5)
        };
        let pad = (broad_std * 1.6).ceil().clamp(6.0, 24.0) as usize;
        let x0 = minx.saturating_sub(pad);
        let y0 = miny.saturating_sub(pad);
        let x1 = (maxx + 1 + pad).min(wi);
        let y1 = (maxy + 1 + pad).min(hi);
        let sw = x1 - x0;
        let sh = y1 - y0;

        let sample_step = (pts.len() / 3500).max(1);
        let sample_pts: Vec<(f64, f64, f64, f64, f64)> =
            pts.iter().step_by(sample_step).copied().collect();
        let mut centers: Vec<[f64; 5]> = Vec::with_capacity(k);
        centers.push([
            sample_pts[0].0 * spatial_scale,
            sample_pts[0].1 * spatial_scale,
            sample_pts[0].2,
            sample_pts[0].3,
            sample_pts[0].4,
        ]);
        let feat_dist_sq = |p: &(f64, f64, f64, f64, f64), c: &[f64; 5]| -> f64 {
            let dx = p.0 * spatial_scale - c[0];
            let dy = p.1 * spatial_scale - c[1];
            let dr = p.2 - c[2];
            let dg = p.3 - c[3];
            let db = p.4 - c[4];
            dx * dx + dy * dy + dr * dr + dg * dg + db * db
        };
        while centers.len() < k {
            let mut best_i = 0usize;
            let mut best_d = -1.0f64;
            for (pi, p) in sample_pts.iter().enumerate() {
                let md = centers
                    .iter()
                    .map(|c| feat_dist_sq(p, c))
                    .fold(f64::MAX, f64::min);
                if md > best_d {
                    best_d = md;
                    best_i = pi;
                }
            }
            let p = sample_pts[best_i];
            centers.push([p.0 * spatial_scale, p.1 * spatial_scale, p.2, p.3, p.4]);
        }
        for _ in 0..8 {
            let mut sums = vec![([0.0f64; 5], 0usize); k];
            for p in &sample_pts {
                let mut best = 0;
                let mut bd = f64::MAX;
                for (ci, c) in centers.iter().enumerate() {
                    let d = feat_dist_sq(p, c);
                    if d < bd {
                        bd = d;
                        best = ci;
                    }
                }
                sums[best].0[0] += p.0 * spatial_scale;
                sums[best].0[1] += p.1 * spatial_scale;
                sums[best].0[2] += p.2;
                sums[best].0[3] += p.3;
                sums[best].0[4] += p.4;
                sums[best].1 += 1;
            }
            for (ci, (s, cnt)) in sums.into_iter().enumerate() {
                if cnt > 0 {
                    let c = cnt as f64;
                    centers[ci] = [s[0] / c, s[1] / c, s[2] / c, s[3] / c, s[4] / c];
                }
            }
        }
        let mut local_labels = vec![None::<usize>; sw * sh];
        for (pi, &idx) in pix_indices.iter().enumerate() {
            let p = &pts[pi];
            let mut best = 0;
            let mut bd = f64::MAX;
            for (ci, c) in centers.iter().enumerate() {
                let d = feat_dist_sq(p, c);
                if d < bd {
                    bd = d;
                    best = ci;
                }
            }
            let x = idx % wi - x0;
            let y = idx / wi - y0;
            local_labels[y * sw + x] = Some(best);
        }
        let mut cluster_colors: Vec<Rgb8> = Vec::with_capacity(k);
        for c in &centers {
            cluster_colors.push(Rgb8::new(
                c[2].round().clamp(0.0, 255.0) as u8,
                c[3].round().clamp(0.0, 255.0) as u8,
                c[4].round().clamp(0.0, 255.0) as u8,
            ));
        }

        let mut ext_labels = local_labels.clone();
        let mut ext_rgb = vec![[mr, mg, mb]; sw * sh];
        let mut queue = std::collections::VecDeque::new();
        let mut dist_grid = vec![u16::MAX; sw * sh];
        for (pi, &idx) in pix_indices.iter().enumerate() {
            let x = idx % wi - x0;
            let y = idx / wi - y0;
            let li = y * sw + x;
            dist_grid[li] = 0;
            ext_rgb[li] = [pts[pi].2, pts[pi].3, pts[pi].4];
            queue.push_back((x, y));
        }
        while let Some((x, y)) = queue.pop_front() {
            let li = y * sw + x;
            let d = dist_grid[li];
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < sw && ny < sh {
                    let ni = ny * sw + nx;
                    if dist_grid[ni] > d + 1 {
                        dist_grid[ni] = d + 1;
                        ext_labels[ni] = ext_labels[li];
                        ext_rgb[ni] = ext_rgb[li];
                        queue.push_back((nx, ny));
                    }
                }
            }
        }

        let mut blob_cfg = cfg.clone();
        blob_cfg.min_area = (4.0 * res_scale * res_scale) as f32;
        blob_cfg.roundness = 3;
        blob_cfg.curve_error_tol = Some((2.2 * res_scale) as f32);
        blob_cfg.circle_detection = false;

        let mut broad_blobs = Vec::new();
        let dil_r = if smooth_surface {
            (2.0 * res_scale).round() as isize
        } else {
            1isize
        }
        .min(3);
        let edge_pad = (broad_std * 2.2).ceil().clamp(4.0, 24.0) as isize;
        let mut cluster_pts: Vec<Vec<(isize, isize)>> = vec![Vec::new(); cluster_colors.len()];
        for ly in 0..sh {
            let lyi = ly as isize;
            for lx in 0..sw {
                let lxi = lx as isize;
                if let Some(ci) = ext_labels[ly * sw + lx] {
                    cluster_pts[ci].push((lxi, lyi));
                }
            }
        }
        for (ci, &col) in cluster_colors.iter().enumerate() {
            let pts_ci = &cluster_pts[ci];
            if pts_ci.is_empty() {
                continue;
            }
            let (mut c_x0, mut c_y0, mut c_x1, mut c_y1) = (isize::MAX, isize::MAX, isize::MIN, isize::MIN);
            let mut touches_left = false;
            let mut touches_right = false;
            let mut touches_top = false;
            let mut touches_bottom = false;
            for &(lxi, lyi) in pts_ci {
                if lxi == 0 { touches_left = true; }
                if lxi + 1 == sw as isize { touches_right = true; }
                if lyi == 0 { touches_top = true; }
                if lyi + 1 == sh as isize { touches_bottom = true; }
                c_x0 = c_x0.min(lxi - dil_r);
                c_y0 = c_y0.min(lyi - dil_r);
                c_x1 = c_x1.max(lxi + dil_r);
                c_y1 = c_y1.max(lyi + dil_r);
            }
            c_x0 = c_x0.max(0);
            c_y0 = c_y0.max(0);
            c_x1 = c_x1.min(sw as isize - 1);
            c_y1 = c_y1.min(sh as isize - 1);
            if touches_left { c_x0 -= edge_pad; }
            if touches_right { c_x1 += edge_pad; }
            if touches_top { c_y0 -= edge_pad; }
            if touches_bottom { c_y1 += edge_pad; }

            let lw = (c_x1 - c_x0 + 1) as usize;
            let lh = (c_y1 - c_y0 + 1) as usize;
            let mut local_mask = vec![false; lw * lh];
            for &(lxi, lyi) in pts_ci {
                let x_lo = if lxi == 0 { c_x0 } else { (lxi - dil_r).max(0) };
                let x_hi = if lxi + 1 == sw as isize { c_x1 } else { (lxi + dil_r).min(sw as isize - 1) };
                let y_lo = if lyi == 0 { c_y0 } else { (lyi - dil_r).max(0) };
                let y_hi = if lyi + 1 == sh as isize { c_y1 } else { (lyi + dil_r).min(sh as isize - 1) };
                for ny in y_lo..=y_hi {
                    let row = (ny - c_y0) as usize * lw;
                    for nx in x_lo..=x_hi {
                        local_mask[row + (nx - c_x0) as usize] = true;
                    }
                }
            }
            let dx_px = x0 as f64 + c_x0 as f64;
            let dy_px = y0 as f64 + c_y0 as f64;
            let vpaths = trace_mask_region_to_paths(
                &local_mask,
                lw as u32,
                lh as u32,
                dx_px,
                dy_px,
                &blob_cfg,
                ci,
            );
            if !vpaths.is_empty() {
                broad_blobs.push(MeshBlobGroup {
                    color: col,
                    opacity: 1.0,
                    paths: vpaths.into_iter().map(|p| p.d).collect(),
                });
            }
        }

        let (blur_grid, bw, bh, ds_shift) = if sw.max(sh) > 220 {
            let ds = if sw.max(sh) > 400 { 4usize } else { 2usize };
            let dw = (sw + ds - 1) / ds;
            let dh = (sh + ds - 1) / ds;
            let mut small = vec![[0.0f64; 3]; dw * dh];
            let mut cnts = vec![0usize; dw * dh];
            for ly in 0..sh {
                for lx in 0..sw {
                    let di = (ly / ds) * dw + (lx / ds);
                    let px = ext_rgb[ly * sw + lx];
                    small[di][0] += px[0];
                    small[di][1] += px[1];
                    small[di][2] += px[2];
                    cnts[di] += 1;
                }
            }
            for i in 0..small.len() {
                let c = cnts[i].max(1) as f64;
                small[i] = [small[i][0] / c, small[i][1] / c, small[i][2] / c];
            }
            let b = gaussian_blur_rgb_2d(&small, dw, dh, (broad_std / ds as f64).max(1.0));
            (b, dw, dh, ds)
        } else {
            (gaussian_blur_rgb_2d(&ext_rgb, sw, sh, broad_std), sw, sh, 1)
        };
        let mut hi_soft_mask = vec![false; wi * hi];
        let mut hi_peak_mask = vec![false; wi * hi];
        let mut lo_mask = vec![false; wi * hi];
        let (mut hi_soft_cnt, mut hi_peak_cnt, mut lo_cnt) = (0usize, 0usize, 0usize);
        let (mut hi_s_diff, mut hi_s_head) = (0.0f64, 0.0f64);
        let (mut hi_p_diff, mut hi_p_head) = (0.0f64, 0.0f64);
        let (mut lo_diff_sum, mut lo_base_sum) = (0.0f64, 0.0f64);
        let mut lo_rgb_sum = [0.0f64; 3];

        for (pi, &idx) in pix_indices.iter().enumerate() {
            let x = (idx % wi - x0) / ds_shift;
            let y = (idx / wi - y0) / ds_shift;
            let br = blur_grid[y.min(bh - 1) * bw + x.min(bw - 1)];
            let orig = pts[pi];
            let l_o = 0.299 * orig.2 + 0.587 * orig.3 + 0.114 * orig.4;
            let l_b = 0.299 * br[0] + 0.587 * br[1] + 0.114 * br[2];
            let diff = l_o - l_b;
            if diff > 12.0 {
                hi_soft_mask[idx] = true;
                hi_s_diff += diff;
                hi_s_head += (255.0 - l_b).max(20.0);
                hi_soft_cnt += 1;
                if diff > 36.0 {
                    hi_peak_mask[idx] = true;
                    hi_p_diff += diff;
                    hi_p_head += (255.0 - l_b).max(20.0);
                    hi_peak_cnt += 1;
                }
            } else if diff < -12.0 {
                lo_mask[idx] = true;
                lo_diff_sum += -diff;
                lo_base_sum += l_b;
                lo_rgb_sum[0] += orig.2;
                lo_rgb_sum[1] += orig.3;
                lo_rgb_sum[2] += orig.4;
                lo_cnt += 1;
            }
        }

        let mut detail_blobs = Vec::new();
        let mut detail_cfg = cfg.clone();
        detail_cfg.min_area = (2.0 * res_scale * res_scale) as f32;
        detail_cfg.roundness = 4;
        detail_cfg.circle_detection = false;
        let min_detail_px = (12.0 * res_scale * res_scale) as usize;

        let filter_nonempty_paths = |vpaths: Vec<VectorPath>| -> Vec<String> {
            vpaths
                .into_iter()
                .filter(|p| {
                    if let Some((bx0, by0, bx1, by1)) = path_bbox_img(&p.d) {
                        (bx1 - bx0) > 0.2 && (by1 - by0) > 0.2
                    } else {
                        false
                    }
                })
                .map(|p| p.d)
                .collect()
        };

        let thicken_thin_mask = |src: &[bool]| -> Vec<bool> {
            let mut out = src.to_vec();
            for y in 0..hi {
                for x in 0..wi {
                    let idx = y * wi + x;
                    if !src[idx] {
                        continue;
                    }
                    let has_x = (x > 0 && src[idx - 1]) || (x + 1 < wi && src[idx + 1]);
                    let has_y = (y > 0 && src[idx - wi]) || (y + 1 < hi && src[idx + wi]);
                    if !has_x {
                        if x + 1 < wi && clean_grid[idx + 1] == Some(gi) {
                            out[idx + 1] = true;
                        } else if x > 0 && clean_grid[idx - 1] == Some(gi) {
                            out[idx - 1] = true;
                        }
                    }
                    if !has_y {
                        if y + 1 < hi && clean_grid[idx + wi] == Some(gi) {
                            out[idx + wi] = true;
                        } else if y > 0 && clean_grid[idx - wi] == Some(gi) {
                            out[idx - wi] = true;
                        }
                    }
                }
            }
            out
        };

        if !smooth_surface && lo_cnt >= min_detail_px {
            let lc = lo_cnt as f64;
            let tint = Rgb8::new(
                (lo_rgb_sum[0] / lc * 0.45).round().clamp(0.0, 255.0) as u8,
                (lo_rgb_sum[1] / lc * 0.45).round().clamp(0.0, 255.0) as u8,
                (lo_rgb_sum[2] / lc * 0.45).round().clamp(0.0, 255.0) as u8,
            );
            let tint_l = 0.299 * tint.r as f64 + 0.587 * tint.g as f64 + 0.114 * tint.b as f64;
            let denom = (lo_base_sum / lc - tint_l).max(20.0);
            let opacity = ((lo_diff_sum / lc) / denom).clamp(0.32, 0.82) as f32;
            let paths = filter_nonempty_paths(trace_mask_to_paths(
                &lo_mask,
                pre.width,
                pre.height,
                &detail_cfg,
                900,
            ));
            if !paths.is_empty() {
                detail_blobs.push(MeshBlobGroup {
                    color: tint,
                    opacity,
                    paths,
                });
            }
        }
        if !smooth_surface && hi_soft_cnt >= min_detail_px {
            let opacity = (hi_s_diff / hi_s_head.max(1.0)).clamp(0.24, 0.58) as f32;
            let paths = filter_nonempty_paths(trace_mask_to_paths(
                &hi_soft_mask,
                pre.width,
                pre.height,
                &detail_cfg,
                901,
            ));
            if !paths.is_empty() {
                detail_blobs.push(MeshBlobGroup {
                    color: Rgb8::WHITE,
                    opacity,
                    paths,
                });
            }
        }
        if !smooth_surface && hi_peak_cnt >= 4 {
            let opacity = (hi_p_diff / hi_p_head.max(1.0)).clamp(0.50, 0.85) as f32;
            let mut peak_cfg = detail_cfg.clone();
            peak_cfg.min_area = 1.5;
            let peak_thick = thicken_thin_mask(&hi_peak_mask);
            let paths = filter_nonempty_paths(trace_mask_to_paths(
                &peak_thick,
                pre.width,
                pre.height,
                &peak_cfg,
                902,
            ));
            if !paths.is_empty() {
                detail_blobs.push(MeshBlobGroup {
                    color: Rgb8::WHITE,
                    opacity,
                    paths,
                });
            }
        }

        out.insert(
            unit_id.clone(),
            MeshGradientLayer {
                id: unit_id,
                mask_paths,
                bbox_10x: (x0 as f64 * 10.0, y0 as f64 * 10.0, x1 as f64 * 10.0, y1 as f64 * 10.0),
                base_fill: layer.fill.unwrap_or(Rgb8::new(
                    mr.round().clamp(0.0, 255.0) as u8,
                    mg.round().clamp(0.0, 255.0) as u8,
                    mb.round().clamp(0.0, 255.0) as u8,
                )),
                base_grad,
                broad_std_10x: broad_std * 10.0,
                detail_std_10x: 5.0 * res_scale,
                broad_blobs,
                detail_blobs,
                turbulence_grain: true,
            },
        );
        }
    }

    out
}

fn gaussian_blur_rgb_2d(src: &[[f64; 3]], w: usize, h: usize, sigma: f64) -> Vec<[f64; 3]> {
    let r = (sigma * 2.5).ceil() as isize;
    if r <= 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut kernel = Vec::with_capacity((2 * r + 1) as usize);
    let mut ksum = 0.0;
    let denom = 2.0 * sigma * sigma;
    for d in -r..=r {
        let w = (-((d * d) as f64) / denom).exp();
        kernel.push(w);
        ksum += w;
    }
    for w in &mut kernel {
        *w /= ksum;
    }

    let mut tmp = vec![[0.0f64; 3]; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let (mut sr, mut sg, mut sb) = (0.0, 0.0, 0.0);
            for (ki, &kw) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - r).clamp(0, w as isize - 1) as usize;
                let px = src[row + sx];
                sr += px[0] * kw;
                sg += px[1] * kw;
                sb += px[2] * kw;
            }
            tmp[row + x] = [sr, sg, sb];
        }
    }

    let mut dst = vec![[0.0f64; 3]; w * h];
    for y in 0..h {
        for x in 0..w {
            let (mut sr, mut sg, mut sb) = (0.0, 0.0, 0.0);
            for (ki, &kw) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - r).clamp(0, h as isize - 1) as usize;
                let px = tmp[sy * w + x];
                sr += px[0] * kw;
                sg += px[1] * kw;
                sb += px[2] * kw;
            }
            dst[y * w + x] = [sr, sg, sb];
        }
    }
    dst
}
