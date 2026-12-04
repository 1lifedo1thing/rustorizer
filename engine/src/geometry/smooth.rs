use crate::preprocess::PreprocessedImage;
use crate::quantize::ColorGroup;
use crate::topology::{BoundaryChain, GridPt};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

impl Point2 {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn dist(self, other: Self) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }

    #[inline]
    pub fn dist_sq(self, other: Self) -> f64 {
        (self.x - other.x).powi(2) + (self.y - other.y).powi(2)
    }
}

#[derive(Clone, Debug)]
pub struct SmoothedPolygon {
    pub points: Vec<Point2>,
    pub closed: bool,
}

/// Per-crack sub-pixel edge shifts inferred from original anti-aliased linear RGB / alpha.
/// Both adjacent regions read the exact same canonical crack shift (`+y` for horizontal,
/// `+x` for vertical), guaranteeing watertight zero-gap seams in `NoOverlap` mode.
#[derive(Clone, Debug)]
pub struct SubpixelEdgeMap {
    pub width: usize,
    pub height: usize,
    h_shift: Vec<f32>,
    v_shift: Vec<f32>,
}

impl SubpixelEdgeMap {
    pub fn build(
        pre: &PreprocessedImage,
        clean_grid: &[Option<usize>],
        groups: &[ColorGroup],
    ) -> Self {
        let wi = pre.width as usize;
        let hi = pre.height as usize;
        let mut h_shift = vec![0.0f32; wi * (hi + 1)];
        let mut v_shift = vec![0.0f32; (wi + 1) * hi];
        if wi == 0 || hi == 0 || pre.orig_rgba.len() != wi * hi * 4 {
            return Self {
                width: wi,
                height: hi,
                h_shift,
                v_shift,
            };
        }

        let group_rgb: Vec<[f32; 3]> = groups
            .iter()
            .map(|g| [g.fill.r as f32, g.fill.g as f32, g.fill.b as f32])
            .collect();

        for y in 1..hi {
            let up_row = (y - 1) * wi;
            let dn_row = y * wi;
            for x in 0..wi {
                let idx_a = up_row + x;
                let idx_b = dn_row + x;
                let ga = clean_grid[idx_a];
                let gb = clean_grid[idx_b];
                if ga != gb {
                    h_shift[y * wi + x] =
                        edge_shift_pair(&pre.orig_rgba, idx_a, idx_b, ga, gb, &group_rgb);
                }
            }
        }

        for y in 0..hi {
            let row = y * wi;
            for x in 1..wi {
                let idx_a = row + (x - 1);
                let idx_b = row + x;
                let ga = clean_grid[idx_a];
                let gb = clean_grid[idx_b];
                if ga != gb {
                    v_shift[y * (wi + 1) + x] =
                        edge_shift_pair(&pre.orig_rgba, idx_a, idx_b, ga, gb, &group_rgb);
                }
            }
        }

        Self {
            width: wi,
            height: hi,
            h_shift,
            v_shift,
        }
    }

    #[inline]
    fn h_at(&self, x: usize, y: usize) -> f32 {
        self.h_shift[y * self.width + x]
    }

    #[inline]
    fn v_at(&self, x: usize, y: usize) -> f32 {
        self.v_shift[y * (self.width + 1) + x]
    }

    #[inline]
    pub fn edge_midpoint(&self, a: GridPt, b: GridPt) -> Point2 {
        if a.y == b.y && (a.x - b.x).abs() == 1 {
            let x = a.x.min(b.x);
            let y = a.y;
            if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) <= self.height {
                return Point2::new(
                    x as f64 + 0.5,
                    y as f64 + self.h_at(x as usize, y as usize) as f64,
                );
            }
        } else if a.x == b.x && (a.y - b.y).abs() == 1 {
            let x = a.x;
            let y = a.y.min(b.y);
            if x >= 0 && y >= 0 && (x as usize) <= self.width && (y as usize) < self.height {
                return Point2::new(
                    x as f64 + self.v_at(x as usize, y as usize) as f64,
                    y as f64 + 0.5,
                );
            }
        }
        Point2::new(0.5 * (a.x + b.x) as f64, 0.5 * (a.y + b.y) as f64)
    }

    pub fn edge_pts_for_chain(&self, pts: &[GridPt], closed: bool) -> Vec<Point2> {
        let m = pts.len();
        if m < 2 {
            return Vec::new();
        }
        let edges_len = if closed { m } else { m - 1 };
        let mut out = Vec::with_capacity(edges_len);
        for i in 0..edges_len {
            let a = pts[i];
            let b = pts[(i + 1) % m];
            out.push(self.edge_midpoint(a, b));
        }
        out
    }

    pub fn anchor_point(&self, p: GridPt) -> Point2 {
        let mut dx = 0.0f64;
        let mut dx_cnt = 0u32;
        let mut dy = 0.0f64;
        let mut dy_cnt = 0u32;
        if p.x > 0 && (p.x as usize) < self.width {
            let xu = p.x as usize;
            if p.y > 0 && ((p.y - 1) as usize) < self.height {
                let s = self.v_at(xu, (p.y - 1) as usize) as f64;
                if s != 0.0 {
                    dx += s;
                    dx_cnt += 1;
                }
            }
            if p.y >= 0 && (p.y as usize) < self.height {
                let s = self.v_at(xu, p.y as usize) as f64;
                if s != 0.0 {
                    dx += s;
                    dx_cnt += 1;
                }
            }
        }
        if p.y > 0 && (p.y as usize) < self.height {
            let yu = p.y as usize;
            if p.x > 0 && ((p.x - 1) as usize) < self.width {
                let s = self.h_at((p.x - 1) as usize, yu) as f64;
                if s != 0.0 {
                    dy += s;
                    dy_cnt += 1;
                }
            }
            if p.x >= 0 && (p.x as usize) < self.width {
                let s = self.h_at(p.x as usize, yu) as f64;
                if s != 0.0 {
                    dy += s;
                    dy_cnt += 1;
                }
            }
        }
        Point2::new(
            p.x as f64 + if dx_cnt > 0 { (dx / dx_cnt as f64).clamp(-0.45, 0.45) } else { 0.0 },
            p.y as f64 + if dy_cnt > 0 { (dy / dy_cnt as f64).clamp(-0.45, 0.45) } else { 0.0 },
        )
    }
}

#[inline]
fn edge_shift_pair(
    orig_rgba: &[u8],
    idx_a: usize,
    idx_b: usize,
    ga: Option<usize>,
    gb: Option<usize>,
    group_rgb: &[[f32; 3]],
) -> f32 {
    let off_a = idx_a * 4;
    let off_b = idx_b * 4;
    match (ga, gb) {
        (Some(_), None) => {
            let fa = orig_rgba[off_a + 3] as f32 / 255.0;
            let fb = orig_rgba[off_b + 3] as f32 / 255.0;
            if fa + 0.02 >= fb {
                (fa + fb - 1.0).clamp(-0.48, 0.48)
            } else {
                0.0
            }
        }
        (None, Some(_)) => {
            let fa = orig_rgba[off_a + 3] as f32 / 255.0;
            let fb = orig_rgba[off_b + 3] as f32 / 255.0;
            if fb + 0.02 >= fa {
                (1.0 - (fa + fb)).clamp(-0.48, 0.48)
            } else {
                0.0
            }
        }
        (Some(ia), Some(ib)) => {
            if orig_rgba[off_a + 3] < 235 || orig_rgba[off_b + 3] < 235 {
                return 0.0;
            }
            let ca = group_rgb[ia];
            let cb = group_rgb[ib];
            let dr = ca[0] - cb[0];
            let dg = ca[1] - cb[1];
            let db = ca[2] - cb[2];
            let len2 = dr * dr + dg * dg + db * db;
            if len2 < 900.0 {
                return 0.0;
            }
            let max_perp2 = (0.14 * len2.sqrt() + 8.0).powi(2);

            let proj = |off: usize| -> Option<f32> {
                let pr = orig_rgba[off] as f32 - cb[0];
                let pg = orig_rgba[off + 1] as f32 - cb[1];
                let pb = orig_rgba[off + 2] as f32 - cb[2];
                let t = (pr * dr + pg * dg + pb * db) / len2;
                let er = pr - t * dr;
                let eg = pg - t * dg;
                let eb = pb - t * db;
                if er * er + eg * eg + eb * eb <= max_perp2 {
                    Some(t.clamp(0.0, 1.0))
                } else {
                    None
                }
            };

            let (Some(fa), Some(fb)) = (proj(off_a), proj(off_b)) else {
                return 0.0;
            };
            if fa + 0.02 < fb {
                return 0.0;
            }
            (fa + fb - 1.0).clamp(-0.48, 0.48)
        }
        (None, None) => 0.0,
    }
}

#[derive(Clone, Copy, Debug)]
struct PrefixSums {
    sx: f64,
    sy: f64,
    sxx: f64,
    syy: f64,
    sxy: f64,
}

fn build_prefix(pts: &[GridPt]) -> Vec<PrefixSums> {
    let mut pref = Vec::with_capacity(pts.len() + 1);
    pref.push(PrefixSums {
        sx: 0.0,
        sy: 0.0,
        sxx: 0.0,
        syy: 0.0,
        sxy: 0.0,
    });
    for p in pts {
        let last = *pref.last().unwrap();
        let x = p.x as f64;
        let y = p.y as f64;
        pref.push(PrefixSums {
            sx: last.sx + x,
            sy: last.sy + y,
            sxx: last.sxx + x * x,
            syy: last.syy + y * y,
            sxy: last.sxy + x * y,
        });
    }
    pref
}

fn segment_penalty(pts: &[GridPt], pref: &[PrefixSums], i: usize, j: usize) -> f64 {
    if j <= i + 1 {
        return 0.0;
    }
    let dx = (pts[j].x - pts[i].x) as f64;
    let dy = (pts[j].y - pts[i].y) as f64;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-12 {
        return 0.0;
    }
    let n = (j - i + 1) as f64;
    let x0 = pts[i].x as f64;
    let y0 = pts[i].y as f64;

    let sxx = pref[j + 1].sxx - pref[i].sxx - 2.0 * x0 * (pref[j + 1].sx - pref[i].sx) + n * x0 * x0;
    let syy = pref[j + 1].syy - pref[i].syy - 2.0 * y0 * (pref[j + 1].sy - pref[i].sy) + n * y0 * y0;
    let sxy = pref[j + 1].sxy
        - pref[i].sxy
        - x0 * (pref[j + 1].sy - pref[i].sy)
        - y0 * (pref[j + 1].sx - pref[i].sx)
        + n * x0 * y0;

    let var_sum = (dy * dy * sxx - 2.0 * dx * dy * sxy + dx * dx * syy).max(0.0);
    (var_sum / (n * len_sq)).sqrt() * len_sq.sqrt()
}

fn compute_straight_corridor(pts: &[GridPt], max_step: usize) -> Vec<usize> {
    let n = pts.len();
    let mut reach = vec![0usize; n];

    for i in 0..n {
        let p0 = pts[i];
        let mut c0x = 0i64;
        let mut c0y = 0i64;
        let mut c1x = 0i64;
        let mut c1y = 0i64;
        let mut dir_mask = 0u8;
        let mut best = i;

        let limit = (i + max_step).min(n - 1);
        for k in (i + 1)..=limit {
            let step_dx = pts[k].x - pts[k - 1].x;
            let step_dy = pts[k].y - pts[k - 1].y;
            let bit = match (step_dx.signum(), step_dy.signum()) {
                (1, 0) => 1,
                (-1, 0) => 2,
                (0, 1) => 4,
                (0, -1) => 8,
                _ => 0,
            };
            dir_mask |= bit;
            if dir_mask == 0b1111 {
                break;
            }

            let cur_x = (pts[k].x - p0.x) as i64;
            let cur_y = (pts[k].y - p0.y) as i64;

            if c0x * cur_y - c0y * cur_x < 0 || c1x * cur_y - c1y * cur_x > 0 {
                break;
            }

            best = k;

            if cur_x.abs() > 1 || cur_y.abs() > 1 {
                let corners = [
                    (cur_x - 1, cur_y - 1),
                    (cur_x + 1, cur_y - 1),
                    (cur_x + 1, cur_y + 1),
                    (cur_x - 1, cur_y + 1),
                ];
                let mut c_min = corners[0];
                let mut c_max = corners[0];
                for &corner in &corners[1..] {
                    if c_min.0 * corner.1 - c_min.1 * corner.0 < 0 {
                        c_min = corner;
                    }
                    if c_max.0 * corner.1 - c_max.1 * corner.0 > 0 {
                        c_max = corner;
                    }
                }
                if c0x == 0 && c0y == 0 {
                    c0x = c_min.0;
                    c0y = c_min.1;
                    c1x = c_max.0;
                    c1y = c_max.1;
                } else {
                    if c0x * c_min.1 - c0y * c_min.0 > 0 {
                        c0x = c_min.0;
                        c0y = c_min.1;
                    }
                    if c1x * c_max.1 - c1y * c_max.0 < 0 {
                        c1x = c_max.0;
                        c1y = c_max.1;
                    }
                }
            }
        }
        reach[i] = best.max(i + 1).min(n - 1);
    }

    reach
}

pub fn smooth_boundary_chain(chain: &BoundaryChain) -> SmoothedPolygon {
    smooth_boundary_chain_subpixel(chain, None)
}

pub fn smooth_boundary_chain_subpixel(
    chain: &BoundaryChain,
    edge_map: Option<&SubpixelEdgeMap>,
) -> SmoothedPolygon {
    if chain.points.len() <= 2 {
        return SmoothedPolygon {
            points: chain
                .points
                .iter()
                .map(|p| {
                    edge_map
                        .map(|em| em.anchor_point(*p))
                        .unwrap_or_else(|| Point2::new(p.x as f64, p.y as f64))
                })
                .collect(),
            closed: chain.closed,
        };
    }

    if chain.closed {
        smooth_closed_loop(&chain.points, edge_map)
    } else {
        smooth_open_chain(&chain.points, edge_map)
    }
}

#[inline]
fn is_aa_edge_pt(p: Point2) -> bool {
    let fx = p.x.fract().abs();
    let fy = p.y.fract().abs();
    (fx > 0.02 && (fx - 0.5).abs() > 0.02) || (fy > 0.02 && (fy - 0.5).abs() > 0.02)
}

fn subpixel_span_straight(edges: &[Point2]) -> bool {
    let m = edges.len();
    if m < 12 {
        return true;
    }
    let a = Point2::new(
        0.5 * (edges[0].x + edges[1].x),
        0.5 * (edges[0].y + edges[1].y),
    );
    let b = Point2::new(
        0.5 * (edges[m - 2].x + edges[m - 1].x),
        0.5 * (edges[m - 2].y + edges[m - 1].y),
    );
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-6 {
        return false;
    }
    let mut sum_d = 0.0;
    let mut max_d = 0.0f64;
    let mut interior = 0usize;
    let mut aa_hits = 0usize;
    let step = ((m - 2) / 16).max(1);
    for k in (1..(m - 1)).step_by(step) {
        let p = edges[k];
        if is_aa_edge_pt(p) {
            aa_hits += 1;
        }
        let d = ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / len;
        max_d = max_d.max(d);
        sum_d += d;
        interior += 1;
    }
    if aa_hits < 3 {
        return true;
    }
    max_d <= 0.48 && (interior == 0 || (sum_d / interior as f64) <= 0.30)
}

fn tighten_reach_subpixel(reach: &mut [usize], edge_pts: &[Point2]) {
    for i in 0..reach.len() {
        let mut r = reach[i].min(edge_pts.len());
        if r <= i + 11 {
            continue;
        }
        if subpixel_span_straight(&edge_pts[i..r]) {
            continue;
        }
        let mut lo = i + 11;
        let mut hi = r;
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if subpixel_span_straight(&edge_pts[i..mid]) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        r = lo;
        reach[i] = r;
    }
}

fn smooth_open_chain(pts: &[GridPt], edge_map: Option<&SubpixelEdgeMap>) -> SmoothedPolygon {
    let n = pts.len();
    let pref = build_prefix(pts);
    let mut reach = compute_straight_corridor(pts, n);
    let edges = edge_map.map(|em| em.edge_pts_for_chain(pts, false));
    if let Some(ref e) = edges {
        tighten_reach_subpixel(&mut reach, e);
    }

    let mut dp_cnt = vec![usize::MAX; n];
    let mut dp_pen = vec![f64::INFINITY; n];
    let mut prev_idx = vec![0usize; n];
    dp_cnt[0] = 0;
    dp_pen[0] = 0.0;

    for i in 0..(n - 1) {
        if dp_cnt[i] == usize::MAX {
            continue;
        }
        let max_j = reach[i];
        for j in (i + 1)..=max_j {
            let cand_cnt = dp_cnt[i] + 1;
            let cand_pen = dp_pen[i] + segment_penalty(pts, &pref, i, j);
            if cand_cnt < dp_cnt[j] || (cand_cnt == dp_cnt[j] && cand_pen < dp_pen[j]) {
                dp_cnt[j] = cand_cnt;
                dp_pen[j] = cand_pen;
                prev_idx[j] = i;
            }
        }
    }

    let mut indices = Vec::new();
    let mut cur = n - 1;
    indices.push(cur);
    while cur > 0 {
        cur = prev_idx[cur];
        indices.push(cur);
    }
    indices.reverse();

    let mut out: Vec<Point2> = indices
        .iter()
        .map(|&idx| Point2::new(pts[idx].x as f64, pts[idx].y as f64))
        .collect();

    if let (Some(em), Some(ref edges)) = (edge_map, edges) {
        let mut adjusted = out.clone();
        adjusted[0] = em.anchor_point(pts[0]);
        let last_k = out.len() - 1;
        adjusted[last_k] = em.anchor_point(pts[n - 1]);
        for k in 1..last_k {
            if let Some(pt) = adjust_vertex_subpixel_slices(
                pts[indices[k]],
                &pts[indices[k - 1]..=indices[k]],
                &pts[indices[k]..=indices[k + 1]],
                &edges[indices[k - 1]..indices[k]],
                &edges[indices[k]..indices[k + 1]],
                Some(em),
            ) {
                adjusted[k] = pt;
            }
        }
        out = adjusted;
    } else if out.len() >= 3 {
        let mut adjusted = out.clone();
        for k in 1..(out.len() - 1) {
            if let Some(pt) = adjust_vertex_quadratic(pts, indices[k - 1], indices[k], indices[k + 1]) {
                adjusted[k] = pt;
            }
        }
        out = adjusted;
    }

    SmoothedPolygon {
        points: out,
        closed: false,
    }
}

fn smooth_closed_loop(pts: &[GridPt], edge_map: Option<&SubpixelEdgeMap>) -> SmoothedPolygon {
    let m = pts.len();
    if m < 4 {
        return SmoothedPolygon {
            points: pts.iter().map(|p| Point2::new(p.x as f64, p.y as f64)).collect(),
            closed: true,
        };
    }

    // Prefer starting at a sharp 90-degree corner with long straight legs, or fall back to
    // the strongest non-axis turning corner so triangles/stars/rotated boxes don't split mid-edge.
    let mut best_start = 0usize;
    let mut best_corner_score = 0i64;
    for i in 0..m {
        let prev = pts[(i + m - 1) % m];
        let cur = pts[i];
        let nxt = pts[(i + 1) % m];
        let dx1 = cur.x - prev.x;
        let dy1 = cur.y - prev.y;
        let dx2 = nxt.x - cur.x;
        let dy2 = nxt.y - cur.y;
        if dx1 * dx2 + dy1 * dy2 == 0 {
            let mut b = 1usize;
            while b < m / 2
                && (pts[(i + m - b - 1) % m].x - pts[(i + m - b) % m].x).signum() == -dx1.signum()
                && (pts[(i + m - b - 1) % m].y - pts[(i + m - b) % m].y).signum() == -dy1.signum()
            {
                b += 1;
            }
            let mut f = 1usize;
            while f < m / 2
                && (pts[(i + f + 1) % m].x - pts[(i + f) % m].x).signum() == dx2.signum()
                && (pts[(i + f + 1) % m].y - pts[(i + f) % m].y).signum() == dy2.signum()
            {
                f += 1;
            }
            let score = (b.min(f) as i64) * 1000 + (b + f) as i64;
            if score > best_corner_score {
                best_corner_score = score;
                best_start = i;
            }
        }
    }
    if best_corner_score == 0 && m >= 16 {
        let win = (m / 16).clamp(4, 12);
        let mut best_turn = -1.0f64;
        for i in 0..m {
            let p_back = pts[(i + m - win) % m];
            let p_cur = pts[i];
            let p_fwd = pts[(i + win) % m];
            let v1x = (p_cur.x - p_back.x) as f64;
            let v1y = (p_cur.y - p_back.y) as f64;
            let v2x = (p_fwd.x - p_cur.x) as f64;
            let v2y = (p_fwd.y - p_cur.y) as f64;
            let l1 = (v1x * v1x + v1y * v1y).sqrt();
            let l2 = (v2x * v2x + v2y * v2y).sqrt();
            if l1 > 1.0 && l2 > 1.0 {
                let cos_t = ((v1x * v2x + v1y * v2y) / (l1 * l2)).clamp(-1.0, 1.0);
                let turn = 1.0 - cos_t;
                if turn > best_turn {
                    best_turn = turn;
                    best_start = i;
                }
            }
        }
    }

    let mut linear = Vec::with_capacity(m + 1);
    for k in 0..=m {
        linear.push(pts[(best_start + k) % m]);
    }

    let n = linear.len();
    let pref = build_prefix(&linear);
    let mut reach = compute_straight_corridor(&linear, m);
    let rot_edges = edge_map.map(|em| {
        let raw_edges = em.edge_pts_for_chain(pts, true);
        let mut rot = Vec::with_capacity(m);
        for k in 0..m {
            rot.push(raw_edges[(best_start + k) % m]);
        }
        rot
    });
    if let Some(ref re) = rot_edges {
        tighten_reach_subpixel(&mut reach, re);
    }

    let mut dp_cnt = vec![usize::MAX; n];
    let mut dp_pen = vec![f64::INFINITY; n];
    let mut prev_idx = vec![0usize; n];
    dp_cnt[0] = 0;
    dp_pen[0] = 0.0;

    for i in 0..(n - 1) {
        if dp_cnt[i] == usize::MAX {
            continue;
        }
        let max_j = reach[i];
        for j in (i + 1)..=max_j {
            let cand_cnt = dp_cnt[i] + 1;
            let cand_pen = dp_pen[i] + segment_penalty(&linear, &pref, i, j);
            if cand_cnt < dp_cnt[j] || (cand_cnt == dp_cnt[j] && cand_pen < dp_pen[j]) {
                dp_cnt[j] = cand_cnt;
                dp_pen[j] = cand_pen;
                prev_idx[j] = i;
            }
        }
    }

    let mut indices = Vec::new();
    let mut cur = n - 1;
    while cur > 0 {
        let p = prev_idx[cur];
        indices.push(p);
        cur = p;
    }
    indices.reverse();

    let raw: Vec<Point2> = indices
        .iter()
        .map(|&idx| Point2::new(linear[idx].x as f64, linear[idx].y as f64))
        .collect();

    let orig_area2 = grid_signed_area_2x(pts).abs() as f64;
    let min_area2 = 0.72 * orig_area2;

    let s = raw.len();
    if s < 3 || (orig_area2 > 0.0 && poly_signed_area_2x(&raw).abs() < min_area2) {
        return SmoothedPolygon {
            points: preserve_thin_closed_loop(pts, orig_area2, edge_map),
            closed: true,
        };
    }

    let mut adjusted = raw.clone();
    for k in 0..s {
        let kp = (k + s - 1) % s;
        let kn = (k + 1) % s;
        let i_prev = indices[kp];
        let i_cur = indices[k];
        let i_next = if kn == 0 { m } else { indices[kn] };
        let res = if let (Some(em), Some(re)) = (edge_map, rot_edges.as_deref()) {
            if k == 0 && s >= 2 {
                adjust_vertex_subpixel_slices(
                    linear[0],
                    &linear[i_prev..=m],
                    &linear[0..=indices[kn]],
                    &re[i_prev..m],
                    &re[0..indices[kn]],
                    Some(em),
                )
            } else if i_prev < i_cur && i_cur < i_next {
                adjust_vertex_subpixel_slices(
                    linear[i_cur],
                    &linear[i_prev..=i_cur],
                    &linear[i_cur..=i_next],
                    &re[i_prev..i_cur],
                    &re[i_cur..i_next],
                    Some(em),
                )
            } else {
                None
            }
        } else if k == 0 && s >= 2 {
            adjust_vertex_quadratic_slices(&linear[i_prev..=m], &linear[0..=indices[kn]])
        } else if i_prev < i_cur && i_cur < i_next {
            adjust_vertex_quadratic(&linear, i_prev, i_cur, i_next)
        } else {
            None
        };
        if let Some(pt) = res {
            adjusted[k] = pt;
        }
    }

    if orig_area2 > 0.0 && poly_signed_area_2x(&adjusted).abs() < min_area2 {
        return SmoothedPolygon {
            points: preserve_thin_closed_loop(pts, orig_area2, edge_map),
            closed: true,
        };
    }

    SmoothedPolygon {
        points: adjusted,
        closed: true,
    }
}

fn grid_signed_area_2x(pts: &[GridPt]) -> i64 {
    let n = pts.len();
    if n < 3 {
        return 0;
    }
    let mut sum = 0i64;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a.x as i64 * b.y as i64 - b.x as i64 * a.y as i64;
    }
    sum
}

fn poly_signed_area_2x(pts: &[Point2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    sum
}

fn decimate_collinear_grid(pts: &[GridPt]) -> Vec<Point2> {
    let n = pts.len();
    if n <= 3 {
        return pts.iter().map(|p| Point2::new(p.x as f64, p.y as f64)).collect();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = pts[(i + n - 1) % n];
        let b = pts[i];
        let c = pts[(i + 1) % n];
        let cross = (b.x - a.x) as i64 * (c.y - b.y) as i64
            - (b.y - a.y) as i64 * (c.x - b.x) as i64;
        if cross != 0 {
            out.push(Point2::new(b.x as f64, b.y as f64));
        }
    }
    if out.len() < 3 {
        return pts.iter().map(|p| Point2::new(p.x as f64, p.y as f64)).collect();
    }
    out
}

fn dp_mark_open(pts: &[Point2], start: usize, end: usize, tol: f64, keep: &mut [bool]) {
    if end <= start + 1 {
        return;
    }
    let a = pts[start];
    let b = pts[end];
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    let mut best_i = start;
    let mut best_d = -1.0f64;
    for k in (start + 1)..end {
        let p = pts[k];
        let d = if len < 1e-12 {
            p.dist(a)
        } else {
            ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / len
        };
        if d > best_d {
            best_d = d;
            best_i = k;
        }
    }
    if best_d > tol {
        keep[best_i] = true;
        dp_mark_open(pts, start, best_i, tol, keep);
        dp_mark_open(pts, best_i, end, tol, keep);
    }
}

/// Preserve thin closed loops (e.g. 1-2 px strokes) that the +-1 corridor collapsed.
fn preserve_thin_closed_loop(
    pts: &[GridPt],
    orig_area2: f64,
    edge_map: Option<&SubpixelEdgeMap>,
) -> Vec<Point2> {
    let mut corners = decimate_collinear_grid(pts);
    if let Some(em) = edge_map {
        for p in &mut corners {
            let shifted = em.anchor_point(GridPt::new(p.x as i32, p.y as i32));
            *p = shifted;
        }
    }
    let m = corners.len();
    if m <= 12 {
        return corners;
    }
    let mut best_dist = -1.0f64;
    let (mut ia, mut ib) = (0usize, m / 2);
    // Find farthest boundary vertex pair using 8 extremal directions in O(m).
    let mut ex = [0usize; 8];
    let mut ex_v = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for (i, p) in corners.iter().enumerate() {
        let s = [p.x, p.x, p.y, p.y, p.x + p.y, p.x + p.y, p.x - p.y, p.x - p.y];
        for k in [0usize, 2, 4, 6] {
            if s[k] < ex_v[k] {
                ex_v[k] = s[k];
                ex[k] = i;
            }
        }
        for k in [1usize, 3, 5, 7] {
            if s[k] > ex_v[k] {
                ex_v[k] = s[k];
                ex[k] = i;
            }
        }
    }
    for &u in &ex {
        for &v in &ex {
            let d = corners[u].dist(corners[v]);
            if d > best_dist {
                best_dist = d;
                ia = u;
                ib = v;
            }
        }
    }
    if ia > ib {
        std::mem::swap(&mut ia, &mut ib);
    }
    if ia == ib {
        return corners;
    }

    let half1: Vec<Point2> = corners[ia..=ib].to_vec();
    let mut keep1 = vec![false; half1.len()];
    keep1[0] = true;
    keep1[half1.len() - 1] = true;
    dp_mark_open(&half1, 0, half1.len() - 1, 0.34, &mut keep1);

    let mut half2 = Vec::with_capacity(m - ib + ia + 1);
    half2.extend_from_slice(&corners[ib..]);
    half2.extend_from_slice(&corners[..=ia]);
    let mut keep2 = vec![false; half2.len()];
    keep2[0] = true;
    keep2[half2.len() - 1] = true;
    dp_mark_open(&half2, 0, half2.len() - 1, 0.34, &mut keep2);

    let mut out = Vec::new();
    for (i, &p) in half1.iter().enumerate() {
        if keep1[i] {
            out.push(p);
        }
    }
    for (i, &p) in half2.iter().enumerate().skip(1) {
        if i + 1 < half2.len() && keep2[i] {
            out.push(p);
        }
    }
    if out.len() >= 3 && (orig_area2 <= 0.0 || poly_signed_area_2x(&out).abs() >= 0.65 * orig_area2) {
        out
    } else {
        corners
    }
}

/// Solve Potrace's quadratic intersection using sub-pixel crack edge midpoints when
/// available, clamping cleanly within the cell box and pinning canvas edges flush.
fn adjust_vertex_subpixel_slices(
    p_cur: GridPt,
    seg1: &[GridPt],
    seg2: &[GridPt],
    edges1: &[Point2],
    edges2: &[Point2],
    edge_map: Option<&SubpixelEdgeMap>,
) -> Option<Point2> {
    let has_aa = edges1.iter().chain(edges2.iter()).any(|&p| is_aa_edge_pt(p));
    if !has_aa {
        return adjust_vertex_quadratic_slices(seg1, seg2);
    }
    let line1 = fit_edge_slice_line(seg1, edges1)?;
    let line2 = fit_edge_slice_line(seg2, edges2)?;
    let mut pt = solve_quadratic_lines(p_cur, line1, line2)?;
    if let Some(em) = edge_map {
        if p_cur.x == 0 || p_cur.x == em.width as i32 {
            pt.x = p_cur.x as f64;
        }
        if p_cur.y == 0 || p_cur.y == em.height as i32 {
            pt.y = p_cur.y as f64;
        }
    }
    Some(pt)
}

fn fit_edge_slice_line(grid_slice: &[GridPt], edge_mids: &[Point2]) -> Option<(f64, f64, f64)> {
    if edge_mids.len() >= 2 {
        return fit_line_pts(edge_mids);
    }
    if edge_mids.len() == 1 && grid_slice.len() >= 2 {
        let a = grid_slice[0];
        let b = grid_slice[1];
        let dx = (b.x - a.x) as f64;
        let dy = (b.y - a.y) as f64;
        let len = (dx * dx + dy * dy).sqrt();
        if len > 1e-6 {
            let nx = -dy / len;
            let ny = dx / len;
            let m = edge_mids[0];
            return Some((nx, ny, -(nx * m.x + ny * m.y)));
        }
    }
    fit_line(grid_slice)
}

fn adjust_vertex_quadratic(pts: &[GridPt], i0: usize, i1: usize, i2: usize) -> Option<Point2> {
    adjust_vertex_quadratic_slices(&pts[i0..=i1], &pts[i1..=i2])
}

/// Potrace-style quadratic-form vertex adjustment: minimizes sum of squared distances to both
/// incident best-fit lines, clamped within the `±0.5` box around `seg2[0]`.
fn adjust_vertex_quadratic_slices(seg1: &[GridPt], seg2: &[GridPt]) -> Option<Point2> {
    let p_cur = *seg2.first()?;
    let l1 = fit_line(seg1)?;
    let l2 = fit_line(seg2)?;
    solve_quadratic_lines(p_cur, l1, l2)
}

fn solve_quadratic_lines(
    p_cur: GridPt,
    (a1, b1, c1): (f64, f64, f64),
    (a2, b2, c2): (f64, f64, f64),
) -> Option<Point2> {
    // Quadratic form Q = n1*n1^T + n2*n2^T + reg*I; solve Q * [x, y]^T = rhs.
    let reg = 1e-3;
    let q00 = a1 * a1 + a2 * a2 + reg;
    let q01 = a1 * b1 + a2 * b2;
    let q11 = b1 * b1 + b2 * b2 + reg;
    let r0 = -(a1 * c1 + a2 * c2) + reg * (p_cur.x as f64);
    let r1 = -(b1 * c1 + b2 * c2) + reg * (p_cur.y as f64);

    let det = q00 * q11 - q01 * q01;
    if det.abs() < 1e-12 {
        return None;
    }
    let ix = (r0 * q11 - r1 * q01) / det;
    let iy = (q00 * r1 - q01 * r0) / det;

    Some(Point2::new(
        ix.clamp(p_cur.x as f64 - 0.5, p_cur.x as f64 + 0.5),
        iy.clamp(p_cur.y as f64 - 0.5, p_cur.y as f64 + 0.5),
    ))
}

fn fit_line(pts: &[GridPt]) -> Option<(f64, f64, f64)> {
    if pts.len() < 2 {
        return None;
    }
    let fpts: Vec<Point2> = pts
        .iter()
        .map(|p| Point2::new(p.x as f64, p.y as f64))
        .collect();
    fit_line_pts(&fpts)
}

fn fit_line_pts(pts: &[Point2]) -> Option<(f64, f64, f64)> {
    if pts.len() < 2 {
        return None;
    }
    let n = pts.len() as f64;
    let (mut sx, mut sy) = (0.0, 0.0);
    for p in pts {
        sx += p.x;
        sy += p.y;
    }
    let mx = sx / n;
    let my = sy / n;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in pts {
        let dx = p.x - mx;
        let dy = p.y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx + syy < 1e-9 {
        return None;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let nx = -theta.sin();
    let ny = theta.cos();
    let c = -(nx * mx + ny * my);
    Some((nx, ny, c))
}
