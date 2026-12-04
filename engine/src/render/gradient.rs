use std::collections::HashMap;

use crate::color::{ciede2000, rgb_to_lab, Rgb8};
use crate::preprocess::PreprocessedImage;
use crate::quantize::QuantizedImage;
use crate::smooth::Point2;
use crate::svg::{LinearGradientDef, RadialGradientDef, VectorLayer};
use crate::topology::RegionMap;

use super::extras::{parse_path_subpolygons_img, path_bbox_img, point_in_polygon};

pub(crate) fn fit_layer_gradients(
    pre: &PreprocessedImage,
    clean_grid: &[Option<usize>],
    _regions: &RegionMap,
    layers: &[VectorLayer],
    _q: &QuantizedImage,
) -> (
    HashMap<String, LinearGradientDef>,
    HashMap<String, RadialGradientDef>,
    HashMap<String, Rgb8>,
) {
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
    let mut radial_out = HashMap::new();
    let mut path_fills = HashMap::new();

    let mut fit_best_into = |unit_id: &str, u_pts: &[(f64, f64, f64, f64, f64)]| -> bool {
        let grad_id = format!("grad_{unit_id}");
        let lin = fit_pts_gradient(&grad_id, u_pts);
        let rad = fit_pts_radial_gradient(&grad_id, u_pts);
        match (lin, rad) {
            (Some(lg), Some(rg)) => {
                let l_sse = sampled_linear_sse(&lg, u_pts);
                let r_sse = sampled_radial_sse(&rg, u_pts);
                if r_sse < l_sse * 0.88 {
                    radial_out.insert(unit_id.to_string(), rg);
                } else {
                    out.insert(unit_id.to_string(), lg);
                }
                true
            }
            (Some(lg), None) => {
                out.insert(unit_id.to_string(), lg);
                true
            }
            (None, Some(rg)) => {
                radial_out.insert(unit_id.to_string(), rg);
                true
            }
            (None, None) => false,
        }
    };

    for layer in layers {
        let Some(gi) = layer.id.strip_prefix('l').and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        if gi >= group_pixels.len() {
            continue;
        }
        let pts = &group_pixels[gi];
        if layer.paths.len() <= 1 {
            fit_best_into(&layer.id, pts);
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
            if !fit_best_into(pid, &ppts) && !ppts.is_empty() {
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
    (out, radial_out, path_fills)
}

pub(crate) fn fit_pts_gradient(grad_id: &str, pts: &[(f64, f64, f64, f64, f64)]) -> Option<LinearGradientDef> {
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
    if sse_grad >= 0.72 * sse_flat {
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

    let samples: Vec<(f64, f64, f64, f64)> = pts
        .iter()
        .map(|&(x, y, r, g, b)| (((x - mx) * ux + (y - my) * uy - t_min) / span, r, g, b))
        .collect();
    let stops = fit_stops_from_samples(&samples, |c_u| {
        let t_stop = t_min + c_u * span;
        let dx = t_stop * ux;
        let dy = t_stop * uy;
        Rgb8::new(
            (mr + ar * dx + br * dy).round().clamp(0.0, 255.0) as u8,
            (mg + ag * dx + bg * dy).round().clamp(0.0, 255.0) as u8,
            (mb + ab * dx + bb * dy).round().clamp(0.0, 255.0) as u8,
        )
    });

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

/// Fit 5 gradient stops from normalized `[0.0, 1.0]` coordinate samples.
/// Endpoints (`0%` and `100%`) use local 1D OLS extrapolation evaluated at `0.0` / `1.0`
/// so one-sided boundary windows never compress end-stop colors.
fn fit_stops_from_samples(
    samples: &[(f64, f64, f64, f64)],
    mut fallback_fn: impl FnMut(f64) -> Rgb8,
) -> Vec<(u8, Rgb8)> {
    let centers = [0.0f64, 0.25, 0.50, 0.75, 1.00];
    let pcts = [0u8, 25, 50, 75, 100];
    let mut stops = Vec::with_capacity(5);

    for (bi, &c_u) in centers.iter().enumerate() {
        if bi == 0 || bi == 4 {
            let end_win = 0.14f64;
            let (mut su, mut sr, mut sg, mut sb, mut cnt) = (0.0, 0.0, 0.0, 0.0, 0usize);
            for &(u, r, g, b) in samples {
                let in_win = if bi == 0 { u <= end_win } else { u >= 1.0 - end_win };
                if in_win {
                    su += u;
                    sr += r;
                    sg += g;
                    sb += b;
                    cnt += 1;
                }
            }
            let col = if cnt >= 3 {
                let cf = cnt as f64;
                let (mu, mr, mg, mb) = (su / cf, sr / cf, sg / cf, sb / cf);
                let (mut suu, mut sur, mut sug, mut sub) = (0.0, 0.0, 0.0, 0.0);
                for &(u, r, g, b) in samples {
                    let in_win = if bi == 0 { u <= end_win } else { u >= 1.0 - end_win };
                    if in_win {
                        let du = u - mu;
                        suu += du * du;
                        sur += du * (r - mr);
                        sug += du * (g - mg);
                        sub += du * (b - mb);
                    }
                }
                if suu > 1e-6 {
                    let du_target = c_u - mu;
                    Rgb8::new(
                        (mr + (sur / suu) * du_target).round().clamp(0.0, 255.0) as u8,
                        (mg + (sug / suu) * du_target).round().clamp(0.0, 255.0) as u8,
                        (mb + (sub / suu) * du_target).round().clamp(0.0, 255.0) as u8,
                    )
                } else {
                    Rgb8::new(
                        mr.round().clamp(0.0, 255.0) as u8,
                        mg.round().clamp(0.0, 255.0) as u8,
                        mb.round().clamp(0.0, 255.0) as u8,
                    )
                }
            } else {
                fallback_fn(c_u)
            };
            stops.push((pcts[bi], col));
            continue;
        }

        let half_win = 0.085f64;
        let (mut sr, mut sg, mut sb, mut cnt) = (0.0, 0.0, 0.0, 0u32);
        for &(u, r, g, b) in samples {
            if (u - c_u).abs() <= half_win {
                sr += r;
                sg += g;
                sb += b;
                cnt += 1;
            }
        }
        let col = if cnt > 0 {
            let c = cnt as f64;
            Rgb8::new(
                (sr / c).round().clamp(0.0, 255.0) as u8,
                (sg / c).round().clamp(0.0, 255.0) as u8,
                (sb / c).round().clamp(0.0, 255.0) as u8,
            )
        } else {
            fallback_fn(c_u)
        };
        stops.push((pcts[bi], col));
    }
    stops
}

/// Fit an off-center circular `<radialGradient>` by optimizing center `(cx, cy)` and 5 radial stops.
pub(crate) fn fit_pts_radial_gradient(
    grad_id: &str,
    pts: &[(f64, f64, f64, f64, f64)],
) -> Option<RadialGradientDef> {
    if pts.len() < 48 {
        return None;
    }
    let step = (pts.len() / 2000).max(1);
    let sample: Vec<(f64, f64, f64, f64, f64)> = pts.iter().step_by(step).copied().collect();
    let sn = sample.len() as f64;
    let (mut mx, mut my, mut mr, mut mg, mut mb) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for &(x, y, r, g, b) in &sample {
        mx += x;
        my += y;
        mr += r;
        mg += g;
        mb += b;
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    mx /= sn;
    my /= sn;
    mr /= sn;
    mg /= sn;
    mb /= sn;

    let mut sse_flat = 0.0f64;
    let mut ranked_hi: Vec<(f64, f64, f64)> = Vec::with_capacity(sample.len());
    let mut ranked_dist: Vec<(f64, f64, f64)> = Vec::with_capacity(sample.len());
    for &(x, y, r, g, b) in &sample {
        let dr = r - mr;
        let dg = g - mg;
        let db = b - mb;
        let d2 = dr * dr + dg * dg + db * db;
        sse_flat += d2;
        let luma = 0.299 * r + 0.587 * g + 0.114 * b;
        ranked_hi.push((luma, x, y));
        ranked_dist.push((d2, x, y));
    }
    if sse_flat / sn < 45.0 {
        return None;
    }

    ranked_hi.sort_by(|a, b| a.0.total_cmp(&b.0));
    ranked_dist.sort_by(|a, b| b.0.total_cmp(&a.0));
    let k10 = (sample.len() / 10).max(1);
    let mean_xy = |slice: &[(f64, f64, f64)]| -> (f64, f64) {
        let c = slice.len() as f64;
        (
            slice.iter().map(|v| v.1).sum::<f64>() / c,
            slice.iter().map(|v| v.2).sum::<f64>() / c,
        )
    };
    let cands = [
        (0.5 * (x0 + x1), 0.5 * (y0 + y1)),
        (mx, my),
        mean_xy(&ranked_hi[ranked_hi.len() - k10..]),
        mean_xy(&ranked_hi[..k10]),
        mean_xy(&ranked_dist[..k10]),
    ];

    let eval_center_sse = |cx: f64, cy: f64| -> (f64, f64) {
        let mut r_max = 0.0f64;
        for &(x, y, _, _, _) in &sample {
            r_max = r_max.max((x - cx).hypot(y - cy));
        }
        if r_max < 2.0 {
            return (f64::MAX, 2.0);
        }
        // Fit linear + quadratic radial profile rgb(u) = c0 + c1*u + c2*u^2 cleanly via 3x3 normal eqns.
        let mut s_u = [0.0f64; 5];
        let mut s_ur = [0.0f64; 3];
        let mut s_ug = [0.0f64; 3];
        let mut s_ub = [0.0f64; 3];
        for &(x, y, r, g, b) in &sample {
            let u = (x - cx).hypot(y - cy) / r_max;
            let u2 = u * u;
            s_u[0] += 1.0;
            s_u[1] += u;
            s_u[2] += u2;
            s_u[3] += u2 * u;
            s_u[4] += u2 * u2;
            s_ur[0] += r;
            s_ur[1] += u * r;
            s_ur[2] += u2 * r;
            s_ug[0] += g;
            s_ug[1] += u * g;
            s_ug[2] += u2 * g;
            s_ub[0] += b;
            s_ub[1] += u * b;
            s_ub[2] += u2 * b;
        }
        let solve3 = |rhs: [f64; 3]| -> Option<[f64; 3]> {
            let mut m = [
                [s_u[0], s_u[1], s_u[2], rhs[0]],
                [s_u[1], s_u[2], s_u[3], rhs[1]],
                [s_u[2], s_u[3], s_u[4], rhs[2]],
            ];
            for p in 0..3 {
                let mut piv = p;
                for row in (p + 1)..3 {
                    if m[row][p].abs() > m[piv][p].abs() {
                        piv = row;
                    }
                }
                m.swap(p, piv);
                if m[p][p].abs() < 1e-9 {
                    return None;
                }
                let inv = 1.0 / m[p][p];
                for col in p..4 {
                    m[p][col] *= inv;
                }
                for row in 0..3 {
                    if row != p {
                        let f = m[row][p];
                        for col in p..4 {
                            m[row][col] -= f * m[p][col];
                        }
                    }
                }
            }
            Some([m[0][3], m[1][3], m[2][3]])
        };
        let (Some(cr), Some(cg), Some(cb)) = (solve3(s_ur), solve3(s_ug), solve3(s_ub)) else {
            return (f64::MAX, r_max);
        };
        let mut sse = 0.0;
        for &(x, y, r, g, b) in &sample {
            let u = (x - cx).hypot(y - cy) / r_max;
            let u2 = u * u;
            let er = (cr[0] + cr[1] * u + cr[2] * u2) - r;
            let eg = (cg[0] + cg[1] * u + cg[2] * u2) - g;
            let eb = (cb[0] + cb[1] * u + cb[2] * u2) - b;
            sse += er * er + eg * eg + eb * eb;
        }
        (sse, r_max)
    };

    let mut best_cx = mx;
    let mut best_cy = my;
    let mut best_sse = f64::MAX;
    for &(cx, cy) in &cands {
        let (sse, _) = eval_center_sse(cx, cy);
        if sse < best_sse {
            best_sse = sse;
            best_cx = cx;
            best_cy = cy;
        }
    }

    let box_span = (x1 - x0).max(y1 - y0).max(8.0);
    for frac in [0.08, 0.025] {
        let step_xy = box_span * frac;
        for dy in [-1.0, 0.0, 1.0] {
            for dx in [-1.0, 0.0, 1.0] {
                if dx == 0.0 && dy == 0.0 {
                    continue;
                }
                let cx = best_cx + dx * step_xy;
                let cy = best_cy + dy * step_xy;
                let (sse, _) = eval_center_sse(cx, cy);
                if sse < best_sse {
                    best_sse = sse;
                    best_cx = cx;
                    best_cy = cy;
                }
            }
        }
    }

    if best_sse >= 0.62 * sse_flat {
        return None;
    }

    let mut r_max = 0.0f64;
    for &(x, y, _, _, _) in pts {
        r_max = r_max.max((x - best_cx).hypot(y - best_cy));
    }
    if r_max < 2.0 {
        return None;
    }

    let samples: Vec<(f64, f64, f64, f64)> = pts
        .iter()
        .map(|&(x, y, r, g, b)| (((x - best_cx).hypot(y - best_cy) / r_max).clamp(0.0, 1.0), r, g, b))
        .collect();
    let stops = fit_stops_from_samples(&samples, |_| {
        Rgb8::new(
            mr.round().clamp(0.0, 255.0) as u8,
            mg.round().clamp(0.0, 255.0) as u8,
            mb.round().clamp(0.0, 255.0) as u8,
        )
    });
    let mut max_de = 0.0f32;
    for i in 0..stops.len() {
        for j in (i + 1)..stops.len() {
            max_de = max_de.max(ciede2000(stops[i].1.to_lab(), stops[j].1.to_lab()));
        }
    }
    if max_de < 6.0 {
        return None;
    }

    Some(RadialGradientDef {
        id: grad_id.to_string(),
        cx_10x: best_cx * 10.0,
        cy_10x: best_cy * 10.0,
        r_10x: r_max * 10.0,
        stops,
    })
}

fn sampled_linear_sse(g: &LinearGradientDef, pts: &[(f64, f64, f64, f64, f64)]) -> f64 {
    let step = (pts.len() / 2048).max(1);
    let (mut sse, mut cnt) = (0.0f64, 0usize);
    for &(x, y, r, g_v, b) in pts.iter().step_by(step) {
        let (pr, pg, pb) = eval_linear_grad_rgb(g, x, y);
        sse += (r - pr).powi(2) + (g_v - pg).powi(2) + (b - pb).powi(2);
        cnt += 1;
    }
    sse / cnt.max(1) as f64
}

fn sampled_radial_sse(g: &RadialGradientDef, pts: &[(f64, f64, f64, f64, f64)]) -> f64 {
    let step = (pts.len() / 2048).max(1);
    let (mut sse, mut cnt) = (0.0f64, 0usize);
    for &(x, y, r, g_v, b) in pts.iter().step_by(step) {
        let (pr, pg, pb) = eval_radial_grad_rgb(g, x, y);
        sse += (r - pr).powi(2) + (g_v - pg).powi(2) + (b - pb).powi(2);
        cnt += 1;
    }
    sse / cnt.max(1) as f64
}

pub(crate) fn merge_smooth_gradient_grid(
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
        // Never merge sharp flat-to-flat boundaries (where 3-px wide ΔE equals 1-px border ΔE).
        if wcnt >= 3 && mean_wide <= mean_step * 1.15 && mean_step >= 1.8 && group_de >= 2.2 {
            continue;
        }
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
    cands.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.total_cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
            .then_with(|| x.3.cmp(&y.3))
    });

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

fn eval_stops_rgb(stops: &[(u8, Rgb8)], u: f64) -> (f64, f64, f64) {
    if stops.is_empty() {
        return (128.0, 128.0, 128.0);
    }
    for w in stops.windows(2) {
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
    let last = stops.last().unwrap().1;
    (last.r as f64, last.g as f64, last.b as f64)
}

pub(crate) fn eval_linear_grad_rgb(g: &LinearGradientDef, x: f64, y: f64) -> (f64, f64, f64) {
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
    eval_stops_rgb(&g.stops, t * 100.0)
}

pub(crate) fn eval_radial_grad_rgb(g: &RadialGradientDef, x: f64, y: f64) -> (f64, f64, f64) {
    let cx = g.cx_10x / 10.0;
    let cy = g.cy_10x / 10.0;
    let r = (g.r_10x / 10.0).max(1e-6);
    let t = ((x - cx).hypot(y - cy) / r).clamp(0.0, 1.0);
    eval_stops_rgb(&g.stops, t * 100.0)
}

/// Fast sampled RGB mean-squared reconstruction error against `pre` pixels for tie-breaking
/// uncertain detections between flat surface reduction and automatic gradient fitting.
pub(crate) fn score_assembled_fit(
    pre: &PreprocessedImage,
    clean_grid: &[Option<usize>],
    grad_q: &QuantizedImage,
    layers: &[VectorLayer],
    gradients: &HashMap<String, LinearGradientDef>,
    radial_gradients: &HashMap<String, RadialGradientDef>,
    path_fills: &HashMap<String, Rgb8>,
    has_mesh_for: impl Fn(&str) -> bool,
) -> f64 {
    let wi = pre.width as usize;
    let hi = pre.height as usize;
    if wi == 0 || hi == 0 {
        return 0.0;
    }
    let n = wi * hi;
    let step = if n > 160_000 { 3usize } else if n > 40_000 { 2usize } else { 1usize };
    let mut layer_grads: Vec<Option<&LinearGradientDef>> = vec![None; grad_q.groups.len()];
    let mut layer_radials: Vec<Option<&RadialGradientDef>> = vec![None; grad_q.groups.len()];
    let mut layer_has_mesh: Vec<bool> = vec![false; grad_q.groups.len()];

    struct PathScorer<'a> {
        bbox: (f64, f64, f64, f64),
        grad: Option<&'a LinearGradientDef>,
        radial: Option<&'a RadialGradientDef>,
        fill: Option<Rgb8>,
        has_mesh: bool,
    }
    let mut multi_paths: Vec<Vec<PathScorer<'_>>> =
        (0..grad_q.groups.len()).map(|_| Vec::new()).collect();

    for gi in 0..grad_q.groups.len() {
        let lid = format!("l{gi}");
        layer_grads[gi] = gradients.get(&lid);
        layer_radials[gi] = radial_gradients.get(&lid);
        layer_has_mesh[gi] = has_mesh_for(&lid);
    }
    for layer in layers {
        let Some(gi) = layer.id.strip_prefix('l').and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        if gi >= grad_q.groups.len() || layer.paths.len() <= 1 {
            continue;
        }
        for p in &layer.paths {
            let Some(bbox) = path_bbox_img(&p.d) else {
                continue;
            };
            multi_paths[gi].push(PathScorer {
                bbox,
                grad: gradients.get(&p.id),
                radial: radial_gradients.get(&p.id),
                fill: path_fills.get(&p.id).copied(),
                has_mesh: has_mesh_for(&p.id),
            });
        }
    }

    let mut sse = 0.0f64;
    let mut cnt = 0usize;
    for y in (0..hi).step_by(step) {
        let row = y * wi;
        for x in (0..wi).step_by(step) {
            let idx = row + x;
            if !pre.opaque[idx] {
                continue;
            }
            let Some(gi) = clean_grid[idx] else {
                continue;
            };
            let px = x as f64 + 0.5;
            let py = y as f64 + 0.5;
            let mut is_mesh = layer_has_mesh[gi];
            let (pr, pg, pb) = if let Some(grad) = layer_grads[gi] {
                eval_linear_grad_rgb(grad, px, py)
            } else if let Some(rgrad) = layer_radials[gi] {
                eval_radial_grad_rgb(rgrad, px, py)
            } else if !multi_paths[gi].is_empty() {
                let mut best: Option<&PathScorer<'_>> = None;
                let mut best_area = f64::MAX;
                for ps in &multi_paths[gi] {
                    if px >= ps.bbox.0 - 1.5
                        && px <= ps.bbox.2 + 1.5
                        && py >= ps.bbox.1 - 1.5
                        && py <= ps.bbox.3 + 1.5
                    {
                        let area = (ps.bbox.2 - ps.bbox.0) * (ps.bbox.3 - ps.bbox.1);
                        if area < best_area {
                            best_area = area;
                            best = Some(ps);
                        }
                    }
                }
                if let Some(ps) = best {
                    is_mesh = ps.has_mesh;
                    if let Some(grad) = ps.grad {
                        eval_linear_grad_rgb(grad, px, py)
                    } else if let Some(rgrad) = ps.radial {
                        eval_radial_grad_rgb(rgrad, px, py)
                    } else {
                        let c = ps.fill.unwrap_or(grad_q.groups[gi].fill);
                        (c.r as f64, c.g as f64, c.b as f64)
                    }
                } else {
                    let c = grad_q.groups[gi].fill;
                    (c.r as f64, c.g as f64, c.b as f64)
                }
            } else {
                let c = grad_q.groups[gi].fill;
                (c.r as f64, c.g as f64, c.b as f64)
            };
            let off = idx * 4;
            let dr = pre.rgba[off] as f64 - pr;
            let dg = pre.rgba[off + 1] as f64 - pg;
            let db = pre.rgba[off + 2] as f64 - pb;
            let err2 = dr * dr + dg * dg + db * db;
            // Mesh layers reduce broad shading residual substantially without zeroing error completely.
            sse += if is_mesh { err2 * 0.25 } else { err2 };
            cnt += 1;
        }
    }
    sse / (3.0 * cnt.max(1) as f64)
}
