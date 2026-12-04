use std::collections::HashMap;

use rayon::prelude::*;

use crate::centerline::trace_centerline_mask;
use crate::circle::{detect_primitive_from_pts, detect_primitive_from_raw};
use crate::color::Rgb8;
use crate::config::{Algorithm, VectorizeConfig};
use crate::curve_fit::{fit_polygon_curves, signed_area, FittedChain, PathSegment};
use crate::preprocess::PreprocessedImage;
use crate::quantize::QuantizedImage;
use crate::smooth::{smooth_boundary_chain_subpixel, Point2, SubpixelEdgeMap};
use crate::svg::{
    chains_to_path_data, deduplicate_layer_paths, render_svg_document_with_options,
    PaintByNumbersLabel, SvgRenderOptions, VectorDocument, VectorLayer, VectorPath,
};
use crate::topology::{extract_mask_loops, extract_planar_arcs, RegionMap};

use super::extras::{compute_paint_by_numbers_labels, extract_circle_primitives, point_in_polygon};
use super::gradient::{fit_layer_gradients, merge_smooth_gradient_grid, score_assembled_fit};
use super::mesh::build_mesh_gradient_layers;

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
    let (doc, labels, _mse) = assemble_vector_document_scored(pre, q, regions, cfg);
    (doc, labels)
}

pub(crate) fn assemble_vector_document_scored(
    pre: Option<&PreprocessedImage>,
    q: &QuantizedImage,
    regions: &RegionMap,
    cfg: &VectorizeConfig,
) -> (VectorDocument, Vec<PaintByNumbersLabel>, f64) {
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

    let can_fit_grad = cfg.resolved_gradient_fit() == crate::config::GradientFit::On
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

    let edge_map = pre.map(|p| SubpixelEdgeMap::build(p, &clean_grid, &grad_q.groups));
    let em_ref = edge_map.as_ref();

    let mut layers = match cfg.algorithm {
        Algorithm::Overlap => build_overlap_layers(&grad_q, &clean_grid, w, h, cfg, cfg.overlap_px, em_ref),
        Algorithm::Merge => build_overlap_layers(&grad_q, &clean_grid, w, h, cfg, u8::MAX, em_ref),
        Algorithm::Single => build_single_layers(&grad_q, &clean_grid, w, h, cfg, false, em_ref),
        Algorithm::StrokedSingle => build_single_layers(&grad_q, &clean_grid, w, h, cfg, true, em_ref),
        Algorithm::NoOverlap => build_no_overlap_layers(&grad_q, &clean_grid, w, h, cfg, em_ref),
        Algorithm::Border => build_border_layer(&clean_grid, w, h, cfg, em_ref),
        Algorithm::Contour => build_contour_layer(&clean_grid, w, h, cfg, em_ref),
        Algorithm::Centerline => build_centerline_layers(&grad_q, &clean_grid, w, h, cfg, em_ref),
    };

    deduplicate_layer_paths(&mut layers);

    let (gradients, radial_gradients, path_fills, mesh_layers) = if can_fit_grad {
        if let Some(p) = pre {
            let (grads, rgrads, pfills) = fit_layer_gradients(p, &clean_grid, regions, &layers, &grad_q);
            let meshes = if let Some(ref orig_sub) = sub_grid {
                build_mesh_gradient_layers(p, &clean_grid, orig_sub, &layers, &grads, &rgrads, cfg)
            } else {
                HashMap::new()
            };
            (grads, rgrads, pfills, meshes)
        } else {
            (HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new())
        }
    } else {
        (HashMap::new(), HashMap::new(), HashMap::new(), HashMap::new())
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
        radial_gradients,
        path_fills,
        layer_opacities: HashMap::new(),
        mesh_layers,
        circle_paths,
        paint_by_numbers: pbn_labels.clone(),
    };

    let recon_mse = if let Some(p) = pre {
        score_assembled_fit(
            p,
            &clean_grid,
            &grad_q,
            &layers,
            &opts.gradients,
            &opts.radial_gradients,
            &opts.path_fills,
            |id| opts.mesh_layers.contains_key(id),
        )
    } else {
        0.0
    };

    let doc = render_svg_document_with_options(w, h, &layers, &opts);
    (doc, pbn_labels, recon_mse)
}

fn build_overlap_layers(
    q: &QuantizedImage,
    clean_grid: &[Option<usize>],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
    overlap_px: u8,
    edge_map: Option<&SubpixelEdgeMap>,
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

            let paths = trace_mask_to_paths_subpixel(&mask, w, h, cfg, gi, edge_map);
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
    edge_map: Option<&SubpixelEdgeMap>,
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
            let paths = trace_mask_to_paths_subpixel(&mask, w, h, cfg, gi, edge_map);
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
    edge_map: Option<&SubpixelEdgeMap>,
) -> Vec<VectorLayer> {
    let (arcs, group_arcs) = extract_planar_arcs(clean_grid, w, h);

    let fitted_arcs: Vec<FittedChain> = arcs
        .par_iter()
        .map(|arc| fit_boundary_chain(&arc.chain, cfg, edge_map))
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
    edge_map: Option<&SubpixelEdgeMap>,
) -> Vec<VectorLayer> {
    let (arcs, _) = extract_planar_arcs(clean_grid, w, h);
    let fitted: Vec<FittedChain> = arcs
        .par_iter()
        .map(|arc| fit_boundary_chain(&arc.chain, cfg, edge_map))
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
    edge_map: Option<&SubpixelEdgeMap>,
) -> Vec<VectorLayer> {
    let mask: Vec<bool> = clean_grid.iter().map(|g| g.is_some()).collect();
    if !mask.iter().any(|&b| b) {
        return Vec::new();
    }
    let paths = trace_mask_to_paths_subpixel(&mask, w, h, cfg, 0, edge_map);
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
    edge_map: Option<&SubpixelEdgeMap>,
) -> Vec<VectorLayer> {
    let wi = w as usize;
    let hi = h as usize;
    let total_px = (wi * hi).max(1);
    let enabled_groups = q.groups.iter().filter(|g| g.enabled).count();

    let is_canvas_background = |mask: &[bool]| -> bool {
        if enabled_groups < 2 || wi < 3 || hi < 3 {
            return false;
        }
        let count = mask.iter().filter(|&&b| b).count();
        if (count as f64 / total_px as f64) < 0.45 {
            return false;
        }
        let mut sides = 0u8;
        if (0..wi).any(|x| mask[x]) {
            sides += 1;
        }
        if (0..wi).any(|x| mask[(hi - 1) * wi + x]) {
            sides += 1;
        }
        if (0..hi).any(|y| mask[y * wi]) {
            sides += 1;
        }
        if (0..hi).any(|y| mask[y * wi + (wi - 1)]) {
            sides += 1;
        }
        sides >= 3
    };

    let mut bg_layers = Vec::new();
    let mut fg_layers: Vec<VectorLayer> = (0..q.groups.len())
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
            if is_canvas_background(&mask) {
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
        .collect();

    for (gi, group) in q.groups.iter().enumerate() {
        if !group.enabled {
            continue;
        }
        let mask: Vec<bool> = clean_grid.iter().map(|&g| g == Some(gi)).collect();
        if is_canvas_background(&mask) {
            let paths = trace_mask_to_paths_subpixel(&mask, w, h, cfg, gi, edge_map);
            if !paths.is_empty() {
                bg_layers.push(VectorLayer {
                    id: format!("l{gi}"),
                    fill: Some(group.fill),
                    stroke: None,
                    stroke_width_10x: None,
                    fill_rule: "evenodd".to_string(),
                    paths,
                });
            }
        }
    }

    bg_layers.extend(fg_layers.drain(..));
    bg_layers
}


/// Fit curves directly from a closed raw boundary chain when circular/elliptical,
/// falling back to corridor smoothing and cubic curve fitting otherwise.
fn fit_boundary_chain(
    chain: &crate::topology::BoundaryChain,
    cfg: &VectorizeConfig,
    edge_map: Option<&SubpixelEdgeMap>,
) -> FittedChain {
    let allow_circle = cfg.circle_detection && chain.closed;
    if allow_circle && cfg.roundness > 0 {
        if let Some(em) = edge_map {
            let sub_pts = em.edge_pts_for_chain(&chain.points, true);
            if let Some(prim) = detect_primitive_from_pts(&sub_pts, cfg.roundness) {
                return prim;
            }
        }
        if let Some(prim) = detect_primitive_from_raw(&chain.points, cfg.roundness) {
            return prim;
        }
    }
    let smoothed = smooth_boundary_chain_subpixel(chain, edge_map);
    fit_polygon_curves(&smoothed, cfg.roundness, allow_circle, cfg.curve_error_tol)
}

fn trace_mask_region_to_paths_subpixel(
    mask: &[bool],
    w: u32,
    h: u32,
    dx_px: f64,
    dy_px: f64,
    cfg: &VectorizeConfig,
    layer_idx: usize,
    edge_map: Option<&SubpixelEdgeMap>,
) -> Vec<VectorPath> {
    let raw_loops = extract_mask_loops(mask, w, h);
    let fitted_loops: Vec<FittedChain> = raw_loops
        .par_iter()
        .map(|loop_chain| {
            let mut chain = fit_boundary_chain(loop_chain, cfg, edge_map);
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

pub(crate) fn trace_mask_region_to_paths(
    mask: &[bool],
    w: u32,
    h: u32,
    dx_px: f64,
    dy_px: f64,
    cfg: &VectorizeConfig,
    layer_idx: usize,
) -> Vec<VectorPath> {
    trace_mask_region_to_paths_subpixel(mask, w, h, dx_px, dy_px, cfg, layer_idx, None)
}

pub(crate) fn trace_mask_to_paths(
    mask: &[bool],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
    layer_idx: usize,
) -> Vec<VectorPath> {
    trace_mask_region_to_paths_subpixel(mask, w, h, 0.0, 0.0, cfg, layer_idx, None)
}

fn trace_mask_to_paths_subpixel(
    mask: &[bool],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
    layer_idx: usize,
    edge_map: Option<&SubpixelEdgeMap>,
) -> Vec<VectorPath> {
    trace_mask_region_to_paths_subpixel(mask, w, h, 0.0, 0.0, cfg, layer_idx, edge_map)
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
