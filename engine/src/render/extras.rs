use std::collections::HashMap;

use crate::quantize::QuantizedImage;
use crate::smooth::Point2;
use crate::svg::{PaintByNumbersLabel, VectorLayer};
use crate::topology::RegionMap;

pub(crate) fn point_in_polygon(pt: Point2, poly: &[Point2]) -> bool {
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

pub(crate) fn parse_path_subpolygons_img(d: &str) -> Vec<Vec<Point2>> {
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

pub(crate) fn path_bbox_img(d: &str) -> Option<(f64, f64, f64, f64)> {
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
            b'C' => if let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i)) { push(x1, y1); push(x2, y2); cx = x; cy = y; push(cx, cy); } else { break; },
            b'c' => if let (Some(dx1), Some(dy1), Some(dx2), Some(dy2), Some(dx), Some(dy)) = (read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i), read_num(&mut i)) { push(cx + dx1, cy + dy1); push(cx + dx2, cy + dy2); cx += dx; cy += dy; push(cx, cy); } else { break; },
            _ => i += 1,
        }
    }
    any.then_some((minx, miny, maxx, maxy))
}

/// Place Paint-by-Numbers label anchors inside each pruned region using pole-of-inaccessibility.
pub(crate) fn compute_paint_by_numbers_labels(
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
pub(crate) fn extract_circle_primitives(layers: &[VectorLayer]) -> HashMap<String, (f64, f64, f64)> {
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
    let mut c1s = [(0.0, 0.0); 4];
    let mut c2s = [(0.0, 0.0); 4];
    for qi in 0..4 {
        let base = qi * 6;
        c1s[qi] = (px + cubic_nums[base] / 10.0, py + cubic_nums[base + 1] / 10.0);
        c2s[qi] = (px + cubic_nums[base + 2] / 10.0, py + cubic_nums[base + 3] / 10.0);
        px += cubic_nums[base + 4] / 10.0;
        py += cubic_nums[base + 5] / 10.0;
        verts[(qi + 1) % 4] = (px, py);
    }
    let r_x = (verts[0].0 - verts[2].0).abs() * 0.5;
    let r_y = (verts[1].1 - verts[3].1).abs() * 0.5;
    if r_x < 2.5 || (r_x - r_y).abs() > 0.35 {
        return None;
    }
    // Reject diamonds / squircles whose vertices or cubic handles are not circular (kappa ~= 0.5523).
    if (verts[0].1 - verts[2].1).abs() > 0.35 || (verts[1].0 - verts[3].0).abs() > 0.35 {
        return None;
    }
    let r = 0.5 * (r_x + r_y);
    let kappa_target = 0.55228475 * r;
    let tol = (0.12 * r).max(0.45);
    for qi in 0..4 {
        let a = verts[qi];
        let b = verts[(qi + 1) % 4];
        let h1 = ((c1s[qi].0 - a.0).powi(2) + (c1s[qi].1 - a.1).powi(2)).sqrt();
        let h2 = ((c2s[qi].0 - b.0).powi(2) + (c2s[qi].1 - b.1).powi(2)).sqrt();
        if (h1 - kappa_target).abs() > tol || (h2 - kappa_target).abs() > tol {
            return None;
        }
    }
    let cx = 0.5 * (verts[0].0 + verts[2].0);
    let cy = 0.5 * (verts[1].1 + verts[3].1);
    Some((cx, cy, r))
}
