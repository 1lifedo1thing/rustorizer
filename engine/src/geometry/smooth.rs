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
    if chain.points.len() <= 2 {
        return SmoothedPolygon {
            points: chain
                .points
                .iter()
                .map(|p| Point2::new(p.x as f64, p.y as f64))
                .collect(),
            closed: chain.closed,
        };
    }

    if chain.closed {
        smooth_closed_loop(&chain.points)
    } else {
        smooth_open_chain(&chain.points)
    }
}

fn smooth_open_chain(pts: &[GridPt]) -> SmoothedPolygon {
    let n = pts.len();
    let pref = build_prefix(pts);
    let reach = compute_straight_corridor(pts, n);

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

    if out.len() >= 3 {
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

fn smooth_closed_loop(pts: &[GridPt]) -> SmoothedPolygon {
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
    let reach = compute_straight_corridor(&linear, m);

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

    let s = raw.len();
    if s < 3 {
        return SmoothedPolygon {
            points: raw,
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
        if i_prev < i_cur && i_cur < i_next {
            if let Some(pt) = adjust_vertex_quadratic(&linear, i_prev, i_cur, i_next) {
                adjusted[k] = pt;
            }
        }
    }

    SmoothedPolygon {
        points: adjusted,
        closed: true,
    }
}

/// Potrace-style quadratic-form vertex adjustment: minimizes sum of squared distances to both
/// incident best-fit lines, clamped within the `±0.5` box around `pts[i1]`.
fn adjust_vertex_quadratic(pts: &[GridPt], i0: usize, i1: usize, i2: usize) -> Option<Point2> {
    let p_cur = pts[i1];
    let (a1, b1, c1) = fit_line(&pts[i0..=i1])?;
    let (a2, b2, c2) = fit_line(&pts[i1..=i2])?;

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
    let n = pts.len() as f64;
    let (mut sx, mut sy) = (0.0, 0.0);
    for p in pts {
        sx += p.x as f64;
        sy += p.y as f64;
    }
    let mx = sx / n;
    let my = sy / n;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in pts {
        let dx = p.x as f64 - mx;
        let dy = p.y as f64 - my;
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
