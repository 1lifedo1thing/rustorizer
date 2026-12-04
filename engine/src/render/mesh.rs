use std::collections::HashMap;

use crate::color::{rgb_to_lab, Rgb8};
use crate::config::VectorizeConfig;
use crate::preprocess::PreprocessedImage;
use crate::smooth::Point2;
use crate::svg::{
    LinearGradientDef, MeshBlobGroup, MeshGradientLayer, RadialGradientDef, VectorLayer, VectorPath,
};

use super::extras::{parse_path_subpolygons_img, path_bbox_img, point_in_polygon};
use super::gradient::{eval_linear_grad_rgb, eval_radial_grad_rgb, fit_pts_gradient};
use super::stack::{trace_mask_region_to_paths, trace_mask_to_paths};

pub(crate) fn build_mesh_gradient_layers(
    pre: &PreprocessedImage,
    clean_grid: &[Option<usize>],
    sub_grid: &[Option<usize>],
    layers: &[VectorLayer],
    grads: &HashMap<String, LinearGradientDef>,
    radial_grads: &HashMap<String, RadialGradientDef>,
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

        let mut base_grad = grads.get(&unit_id).cloned();
        let base_radial = radial_grads.get(&unit_id).cloned();
        if base_grad.is_none() {
            base_grad = fit_pts_gradient(&format!("base_grad_{unit_id}"), &pts);
        }

        let eval_unit_rmse = |eval_fn: &dyn Fn(f64, f64) -> (f64, f64, f64)| -> f64 {
            let step = (var_pts.len() / 4096).max(1);
            let (mut sse_grad, mut scnt) = (0.0f64, 0usize);
            for &(x, y, r, g, b) in var_pts.iter().step_by(step) {
                let (gr, gg, gb) = eval_fn(x, y);
                sse_grad += (r - gr).powi(2) + (g - gg).powi(2) + (b - gb).powi(2);
                scnt += 1;
            }
            (sse_grad / (3.0 * scnt.max(1) as f64)).sqrt()
        };

        let lin_rmse_val = base_grad
            .as_ref()
            .map_or(f64::MAX, |bg| eval_unit_rmse(&|x, y| eval_linear_grad_rgb(bg, x, y)));
        let rad_rmse_val = base_radial
            .as_ref()
            .map_or(f64::MAX, |rg| eval_unit_rmse(&|x, y| eval_radial_grad_rgb(rg, x, y)));
        let best_grad_rmse = lin_rmse_val.min(rad_rmse_val);
        if best_grad_rmse <= 5.8 {
            continue;
        }
        let (base_grad, base_radial) = if rad_rmse_val < lin_rmse_val {
            (None, base_radial)
        } else {
            (base_grad, None)
        };

        let surf_w = (maxx - minx + 1) as f64;
        let surf_h = (maxy - miny + 1) as f64;
        let res_scale = (surf_w.max(surf_h) / 140.0).clamp(1.0, 3.5);
        let smooth_surface = best_grad_rmse <= 14.0;

        // Balance color fidelity with spatial localization so 2D glows stay accurate (<5.5 RMSE)
        // while aligning boundaries to tonal contours and keeping blob counts bounded.
        let spatial_scale = if smooth_surface {
            180.0 / surf_w.max(surf_h).max(16.0)
        } else {
            300.0 / surf_w.max(surf_h).max(16.0)
        };
        let k = if smooth_surface {
            ((pts.len() / (280.0 * res_scale * res_scale) as usize).clamp(8, 16))
                .min(pts.len())
                .max(2)
        } else {
            ((pts.len() / (165.0 * res_scale * res_scale) as usize).clamp(16, 36))
                .min(pts.len())
                .max(2)
        };
        let cell_diam = (pts.len() as f64 / k as f64).sqrt();
        let broad_std = if smooth_surface {
            (cell_diam * 0.20).clamp(1.8 * res_scale, 7.5)
        } else {
            (cell_diam * 0.26).clamp(2.4, 9.0)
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
        let feat_dist_sq = |p: &(f64, f64, f64, f64, f64), c: &[f64; 5]| -> f64 {
            let dx = p.0 * spatial_scale - c[0];
            let dy = p.1 * spatial_scale - c[1];
            let dr = p.2 - c[2];
            let dg = p.3 - c[3];
            let db = p.4 - c[4];
            dx * dx + dy * dy + dr * dr + dg * dg + db * db
        };

        // Seed from unmerged tonal sub-bands when present so clusters respect real contours.
        let mut sub_accum: HashMap<usize, ([f64; 5], usize)> = HashMap::new();
        for (pi, &idx) in pix_indices.iter().enumerate() {
            if let Some(sg) = sub_grid[idx] {
                let p = pts[pi];
                let e = sub_accum.entry(sg).or_insert(([0.0; 5], 0));
                e.0[0] += p.0 * spatial_scale;
                e.0[1] += p.1 * spatial_scale;
                e.0[2] += p.2;
                e.0[3] += p.3;
                e.0[4] += p.4;
                e.1 += 1;
            }
        }
        let mut sub_seeds: Vec<(usize, [f64; 5], usize)> = sub_accum
            .into_iter()
            .filter(|(_, (_, cnt))| *cnt >= 12)
            .map(|(sg, (s, cnt))| {
                let c = cnt as f64;
                (sg, [s[0] / c, s[1] / c, s[2] / c, s[3] / c, s[4] / c], cnt)
            })
            .collect();
        sub_seeds.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut centers: Vec<[f64; 5]> = Vec::with_capacity(k);
        for (_, seed, _) in sub_seeds {
            if centers.len() >= k {
                break;
            }
            let too_close = centers.iter().any(|c| {
                let dr = seed[2] - c[2];
                let dg = seed[3] - c[3];
                let db = seed[4] - c[4];
                dr * dr + dg * dg + db * db < 160.0
            });
            if !too_close {
                centers.push(seed);
            }
        }
        if centers.is_empty() {
            centers.push([
                sample_pts[0].0 * spatial_scale,
                sample_pts[0].1 * spatial_scale,
                sample_pts[0].2,
                sample_pts[0].3,
                sample_pts[0].4,
            ]);
        }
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
            let mut sums = vec![([0.0f64; 5], 0usize); centers.len()];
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

        // Prune empty/tiny clusters and merge nearly indistinguishable adjacent colors.
        let mut counts = vec![0usize; centers.len()];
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
            counts[best] += 1;
        }
        let min_keep_cnt = (sample_pts.len() / 120).max(2);
        let mut merged_centers: Vec<[f64; 5]> = Vec::new();
        let mut order_idx: Vec<usize> = (0..centers.len()).collect();
        order_idx.sort_by(|&a, &b| counts[b].cmp(&counts[a]));
        for ci in order_idx {
            if counts[ci] < min_keep_cnt && !merged_centers.is_empty() {
                continue;
            }
            let c = centers[ci];
            let near_same = merged_centers.iter().any(|mc| {
                let dr = c[2] - mc[2];
                let dg = c[3] - mc[3];
                let db = c[4] - mc[4];
                let dx = c[0] - mc[0];
                let dy = c[1] - mc[1];
                (dr * dr + dg * dg + db * db) < 90.0 && (dx * dx + dy * dy) < 160.0
            });
            if !near_same || merged_centers.len() < 4 {
                merged_centers.push(c);
            }
        }
        let centers = merged_centers;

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
        let mut cluster_colors: Vec<Rgb8> = Vec::with_capacity(centers.len());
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
        let mut dist_grid = vec![u32::MAX; sw * sh];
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
                    let nd = d.saturating_add(1);
                    if dist_grid[ni] > nd {
                        dist_grid[ni] = nd;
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
        let dil_r = 1isize;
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
                base_radial,
                broad_std_10x: broad_std * 10.0,
                detail_std_10x: 5.0 * res_scale,
                broad_blobs,
                detail_blobs,
                turbulence_grain: matches!(cfg.model, crate::config::Model::Photo),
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
