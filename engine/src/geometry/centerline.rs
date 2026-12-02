use std::collections::HashSet;

use crate::config::VectorizeConfig;
use crate::curve_fit::{fit_polygon_curves, FittedChain};
use crate::smooth::{Point2, SmoothedPolygon};

/// Exact O(w*h) squared Euclidean distance transform (Felzenszwalb & Huttenlocher)
/// measuring distance from each foreground (`true`) pixel to the nearest background (`false`) pixel.
pub fn euclidean_distance_transform(mask: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f32 = 1e12;
    let mut f = vec![0.0f32; w * h];
    for (i, &fg) in mask.iter().enumerate() {
        f[i] = if fg { INF } else { 0.0 };
    }

    let max_dim = w.max(h).max(1);
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f32; max_dim + 1];
    let mut tmp = vec![0.0f32; w * h];

    let dt_1d = |src: &[f32], stride: usize, offset: usize, len: usize, dst: &mut [f32], d_stride: usize, d_offset: usize, v: &mut [usize], z: &mut [f32]| {
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -INF;
        z[1] = INF;
        for q in 1..len {
            let fq = src[offset + q * stride];
            let mut s;
            loop {
                let r = v[k];
                let fr = src[offset + r * stride];
                s = ((fq + (q * q) as f32) - (fr + (r * r) as f32)) / (2 * (q - r)) as f32;
                if s > z[k] || k == 0 {
                    if s <= z[k] && k == 0 {
                        break;
                    }
                    if s > z[k] {
                        break;
                    }
                }
                k -= 1;
            }
            if s <= z[k] && k == 0 {
                v[0] = q;
                z[0] = -INF;
                z[1] = INF;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = INF;
            }
        }
        let mut k = 0usize;
        for q in 0..len {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let r = v[k];
            let d = q as f32 - r as f32;
            dst[d_offset + q * d_stride] = d * d + src[offset + r * stride];
        }
    };

    for x in 0..w {
        dt_1d(&f, w, x, h, &mut tmp, w, x, &mut v, &mut z);
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        dt_1d(&tmp, 1, y * w, w, &mut out, 1, y * w, &mut v, &mut z);
    }
    for d in &mut out {
        *d = d.sqrt();
    }
    out
}

/// Guo-Hall topology-preserving parallel thinning to a 1-pixel 8-connected skeleton.
pub fn guo_hall_thinning(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut img = mask.to_vec();
    if w < 3 || h < 3 {
        return img;
    }

    let mut iter = 0usize;
    let mut to_clear = Vec::new();
    loop {
        to_clear.clear();
        let sub = iter % 2;

        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let idx = y * w + x;
                if !img[idx] {
                    continue;
                }
                let p2 = img[(y - 1) * w + x] as u8;
                let p3 = img[(y - 1) * w + (x + 1)] as u8;
                let p4 = img[y * w + (x + 1)] as u8;
                let p5 = img[(y + 1) * w + (x + 1)] as u8;
                let p6 = img[(y + 1) * w + x] as u8;
                let p7 = img[(y + 1) * w + (x - 1)] as u8;
                let p8 = img[y * w + (x - 1)] as u8;
                let p9 = img[(y - 1) * w + (x - 1)] as u8;

                let c = ((1 - p2) & (p3 | p4))
                    + ((1 - p4) & (p5 | p6))
                    + ((1 - p6) & (p7 | p8))
                    + ((1 - p8) & (p9 | p2));
                if c != 1 {
                    continue;
                }

                let n1 = (p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8);
                let n2 = (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9);
                let m = n1.min(n2);
                if m != 2 && m != 3 {
                    continue;
                }

                let cond = if sub == 0 {
                    (p2 | p3 | (1 - p5)) & p4
                } else {
                    (p6 | p7 | (1 - p9)) & p8
                };
                if cond == 0 {
                    to_clear.push(idx);
                }
            }
        }

        if to_clear.is_empty() && sub == 1 {
            break;
        }
        let changed = !to_clear.is_empty();
        for &idx in &to_clear {
            img[idx] = false;
        }
        iter += 1;
        if !changed && iter >= 2 {
            if sub == 1 {
                break;
            }
        }
    }

    img
}

#[inline]
fn neighbors8(idx: usize, w: usize, h: usize, skel: &[bool]) -> Vec<usize> {
    let x = (idx % w) as isize;
    let y = (idx / w) as isize;
    let mut out = Vec::with_capacity(8);
    for dy in -1..=1 {
        for dx in -1..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x + dx;
            let ny = y + dy;
            if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                let nidx = ny as usize * w + nx as usize;
                if skel[nidx] {
                    out.push(nidx);
                }
            }
        }
    }
    out
}

/// Trace centerline strokes from a binary foreground mask, returning `(fitted_chains, median_stroke_width_10x)`.
pub fn trace_centerline_mask(
    mask: &[bool],
    w: u32,
    h: u32,
    cfg: &VectorizeConfig,
) -> (Vec<FittedChain>, u32) {
    let wi = w as usize;
    let hi = h as usize;
    if wi < 3 || hi < 3 {
        return (Vec::new(), 10);
    }

    let dist = euclidean_distance_transform(mask, wi, hi);
    let mut skel = guo_hall_thinning(mask, wi, hi);

    prune_spurs(&mut skel, &dist, wi, hi, cfg.centerline_min_spur);

    let mut deg = vec![0usize; wi * hi];
    let mut nodes: Vec<usize> = Vec::new();
    for idx in 0..(wi * hi) {
        if skel[idx] {
            let d = neighbors8(idx, wi, hi, &skel).len();
            deg[idx] = d;
            if d != 2 {
                nodes.push(idx);
            }
        }
    }

    let mut visited_edges: HashSet<(usize, usize)> = HashSet::new();
    let edge_key = |a: usize, b: usize| if a < b { (a, b) } else { (b, a) };

    let mut chains_pts: Vec<(Vec<usize>, bool)> = Vec::new();

    for &start in &nodes {
        for nxt in neighbors8(start, wi, hi, &skel) {
            let ek = edge_key(start, nxt);
            if visited_edges.contains(&ek) {
                continue;
            }
            visited_edges.insert(ek);
            let mut path = vec![start, nxt];
            let mut prev = start;
            let mut cur = nxt;
            while deg[cur] == 2 {
                let next_opt = neighbors8(cur, wi, hi, &skel)
                    .into_iter()
                    .find(|&n| n != prev && !visited_edges.contains(&edge_key(cur, n)));
                let Some(nn) = next_opt else {
                    break;
                };
                visited_edges.insert(edge_key(cur, nn));
                path.push(nn);
                prev = cur;
                cur = nn;
            }
            chains_pts.push((path, false));
        }
    }

    for start in 0..(wi * hi) {
        if !skel[start] || deg[start] != 2 {
            continue;
        }
        let nbrs = neighbors8(start, wi, hi, &skel);
        if nbrs.is_empty() {
            continue;
        }
        let nxt = nbrs[0];
        let ek = edge_key(start, nxt);
        if visited_edges.contains(&ek) {
            continue;
        }
        visited_edges.insert(ek);
        let mut path = vec![start, nxt];
        let mut prev = start;
        let mut cur = nxt;
        while cur != start {
            let next_opt = neighbors8(cur, wi, hi, &skel)
                .into_iter()
                .find(|&n| n != prev && !visited_edges.contains(&edge_key(cur, n)));
            let Some(nn) = next_opt else {
                break;
            };
            visited_edges.insert(edge_key(cur, nn));
            if nn == start {
                break;
            }
            path.push(nn);
            prev = cur;
            cur = nn;
        }
        chains_pts.push((path, true));
    }

    let mut radii: Vec<f32> = Vec::new();
    let mut skel_len = 0usize;
    let mut fitted = Vec::new();
    for (pix_chain, closed) in chains_pts {
        if pix_chain.len() < 2 {
            continue;
        }
        skel_len += pix_chain.len();
        for &p in &pix_chain {
            radii.push(dist[p]);
        }
        let pts: Vec<Point2> = pix_chain
            .iter()
            .map(|&idx| {
                let x = idx % wi;
                let y = idx / wi;
                let has_l = x > 0 && mask[y * wi + (x - 1)] && !skel[y * wi + (x - 1)];
                let has_r = x + 1 < wi && mask[y * wi + (x + 1)] && !skel[y * wi + (x + 1)];
                let has_u = y > 0 && mask[(y - 1) * wi + x] && !skel[(y - 1) * wi + x];
                let has_d = y + 1 < hi && mask[(y + 1) * wi + x] && !skel[(y + 1) * wi + x];
                let cx = x as f64 + match (has_l, has_r) {
                    (true, false) => 0.0,
                    (false, true) => 1.0,
                    _ => 0.5,
                };
                let cy = y as f64 + match (has_u, has_d) {
                    (true, false) => 0.0,
                    (false, true) => 1.0,
                    _ => 0.5,
                };
                Point2::new(cx, cy)
            })
            .collect();
        let poly = SmoothedPolygon {
            points: decimate_collinear(&pts),
            closed,
        };
        fitted.push(fit_polygon_curves(
            &poly,
            cfg.roundness,
            cfg.circle_detection,
            cfg.curve_error_tol,
        ));
    }

    radii.sort_by(|a, b| a.total_cmp(b));
    let median_r = if radii.is_empty() {
        1.0
    } else {
        radii[radii.len() / 2]
    };
    let fg_count = mask.iter().filter(|&&b| b).count();
    let width_px = if median_r <= 1.25 && skel_len > 0 {
        (fg_count as f64 / skel_len as f64).clamp(1.0, 2.5)
    } else {
        (2.0 * (median_r as f64 - 0.5)).max(1.0)
    };
    let width_10x = (width_px * 10.0).round().max(10.0) as u32;
    (fitted, width_10x)
}

fn prune_spurs(skel: &mut [bool], dist: &[f32], w: usize, h: usize, min_spur: f32) {
    loop {
        let mut removed_any = false;
        let mut to_remove: Vec<usize> = Vec::new();

        for tip in 0..(w * h) {
            if !skel[tip] {
                continue;
            }
            let nbrs = neighbors8(tip, w, h, skel);
            if nbrs.len() != 1 {
                continue;
            }
            let mut branch = vec![tip];
            let mut prev = tip;
            let mut cur = nbrs[0];
            let mut len = Point2::new((tip % w) as f64, (tip / w) as f64)
                .dist(Point2::new((cur % w) as f64, (cur / w) as f64));

            while branch.len() < 64 {
                let cnbrs = neighbors8(cur, w, h, skel);
                if cnbrs.len() != 2 {
                    break;
                }
                let nxt = if cnbrs[0] == prev { cnbrs[1] } else { cnbrs[0] };
                len += Point2::new((cur % w) as f64, (cur / w) as f64)
                    .dist(Point2::new((nxt % w) as f64, (nxt / w) as f64));
                branch.push(cur);
                prev = cur;
                cur = nxt;
            }

            let junction_deg = neighbors8(cur, w, h, skel).len();
            if junction_deg >= 3 {
                let thresh = (min_spur as f64).max(1.35 * dist[cur] as f64);
                if len < thresh {
                    to_remove.extend(branch);
                }
            }
        }

        for idx in to_remove {
            if skel[idx] {
                skel[idx] = false;
                removed_any = true;
            }
        }
        if !removed_any {
            break;
        }
    }
}

fn decimate_collinear(pts: &[Point2]) -> Vec<Point2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len());
    out.push(pts[0]);
    for i in 1..(pts.len() - 1) {
        let a = *out.last().unwrap();
        let b = pts[i];
        let c = pts[i + 1];
        let cross = ((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)).abs();
        if cross > 1e-6 {
            out.push(b);
        }
    }
    out.push(*pts.last().unwrap());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thick_cross_thins_to_clean_skeleton() {
        let w = 25;
        let h = 25;
        let mut mask = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                if (x >= 10 && x <= 14 && y >= 2 && y <= 22)
                    || (y >= 10 && y <= 14 && x >= 2 && x <= 22)
                {
                    mask[y * w + x] = true;
                }
            }
        }
        let (chains, width_10x) = trace_centerline_mask(&mask, w as u32, h as u32, &VectorizeConfig::default());
        assert!(!chains.is_empty());
        assert!(width_10x >= 30 && width_10x <= 70, "unexpected width_10x={width_10x}");
    }
}
