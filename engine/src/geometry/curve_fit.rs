use crate::circle::{circle_to_bezier_chain, detect_circle, detect_ellipse, ellipse_to_bezier_chain};
use crate::smooth::{Point2, SmoothedPolygon};

#[derive(Clone, Copy, Debug)]
pub enum PathSegment {
    Line {
        to: Point2,
    },
    Cubic {
        c1: Point2,
        c2: Point2,
        to: Point2,
    },
}

#[derive(Clone, Debug)]
pub struct FittedChain {
    pub start: Point2,
    pub segments: Vec<PathSegment>,
    pub closed: bool,
}

impl FittedChain {
    pub fn reversed(&self) -> Self {
        let mut rev_segs = Vec::with_capacity(self.segments.len());
        let mut pts = Vec::with_capacity(self.segments.len() + 1);
        pts.push(self.start);
        for s in &self.segments {
            match *s {
                PathSegment::Line { to } => pts.push(to),
                PathSegment::Cubic { to, .. } => pts.push(to),
            }
        }
        for i in (0..self.segments.len()).rev() {
            let prev_pt = pts[i];
            match self.segments[i] {
                PathSegment::Line { .. } => rev_segs.push(PathSegment::Line { to: prev_pt }),
                PathSegment::Cubic { c1, c2, .. } => rev_segs.push(PathSegment::Cubic {
                    c1: c2,
                    c2: c1,
                    to: prev_pt,
                }),
            }
        }
        Self {
            start: *pts.last().unwrap_or(&self.start),
            segments: rev_segs,
            closed: self.closed,
        }
    }
}

#[inline]
fn lerp_pt(a: Point2, b: Point2, t: f64) -> Point2 {
    Point2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

#[inline]
fn dist_point_to_line(p: Point2, a: Point2, b: Point2) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-12 {
        return p.dist(a);
    }
    ((p.x - a.x) * dy - (p.y - a.y) * dx).abs() / len
}

pub fn signed_area(pts: &[Point2]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

/// Fit a smoothed polygon using Potrace midpoint-alpha corner smoothing followed by
/// G1 cubic Bezier merging so smooth curves are compact and true corners stay crisp.
pub fn fit_polygon_curves(
    poly: &SmoothedPolygon,
    roundness: u8,
    circle_detection: bool,
    err_tol_override: Option<f32>,
) -> FittedChain {
    let pts = &poly.points;
    if pts.len() < 2 {
        return FittedChain {
            start: pts.first().copied().unwrap_or(Point2::new(0.0, 0.0)),
            segments: Vec::new(),
            closed: poly.closed,
        };
    }

    if roundness == 0 {
        let mut segments = Vec::with_capacity(pts.len());
        for &p in &pts[1..] {
            segments.push(PathSegment::Line { to: p });
        }
        if poly.closed {
            segments.push(PathSegment::Line { to: pts[0] });
        }
        return FittedChain {
            start: pts[0],
            segments,
            closed: poly.closed,
        };
    }

    if poly.closed && circle_detection {
        if let Some(cfit) = detect_circle(pts, roundness) {
            let ccw_screen = signed_area(pts) < 0.0;
            return circle_to_bezier_chain(cfit, ccw_screen);
        }
        if let Some(efit) = detect_ellipse(pts, roundness) {
            let ccw_screen = signed_area(pts) < 0.0;
            return ellipse_to_bezier_chain(efit, ccw_screen);
        }
    }

    if !poly.closed {
        let err_tol = fit_err_tol_for_roundness(roundness, err_tol_override);
        let simplified = if roundness > 0 {
            let tls = simplify_noisy_straight_runs_tls(pts, err_tol, false);
            collapse_collinear_straight_runs(&tls, err_tol, false)
        } else {
            pts.to_vec()
        };
        let mut chain = fit_open_chain_potrace(&simplified, roundness, err_tol_override);
        chain = straighten_chain(
            chain,
            (err_tol * 0.38).clamp(0.16, 0.28),
            (err_tol * 0.85).clamp(0.28, 0.55),
        );
        return chain;
    }

    fit_closed_loop_potrace(pts, roundness, err_tol_override)
}

fn alpha_max_for_roundness(roundness: u8) -> f64 {
    match roundness {
        0 => 0.0,
        1 => 0.55,
        2 => 0.72,
        3 => 0.88,
        4 => 0.96,
        _ => 1.04,
    }
}

fn fit_err_tol_for_roundness(roundness: u8, override_tol: Option<f32>) -> f64 {
    override_tol.map(|v| v as f64).unwrap_or_else(|| match roundness {
        1 => 0.25,
        2 => 0.35,
        3 => 0.45,
        4 => 0.55,
        _ => 0.65,
    })
}

fn fit_closed_loop_potrace(
    raw_pts: &[Point2],
    roundness: u8,
    err_tol_override: Option<f32>,
) -> FittedChain {
    let err_tol = fit_err_tol_for_roundness(roundness, err_tol_override);
    let pre_tls = if roundness > 0 {
        simplify_noisy_straight_runs_tls(raw_pts, err_tol, true)
    } else {
        raw_pts.to_vec()
    };
    if roundness > 0 {
        if let Some(poly_chain) = try_fit_clean_polygon(&pre_tls, err_tol) {
            return poly_chain;
        }
    }
    let chamfered = collapse_short_corner_chamfers(&pre_tls, err_tol);
    let cleaned = if roundness > 0 {
        let runs = collapse_collinear_straight_runs(&chamfered, err_tol, true);
        collapse_blunted_straight_corners(&runs, err_tol)
    } else {
        chamfered
    };
    let pts = &cleaned;
    let n = pts.len();
    if n < 3 {
        return FittedChain {
            start: pts[0],
            segments: vec![PathSegment::Line { to: pts[1] }, PathSegment::Line { to: pts[0] }],
            closed: true,
        };
    }

    let alpha_max = alpha_max_for_roundness(roundness);
    let mut mids = Vec::with_capacity(n);
    for i in 0..n {
        mids.push(lerp_pt(pts[i], pts[(i + 1) % n], 0.5));
    }

    let mut cum = Vec::with_capacity(n + 1);
    cum.push(0.0);
    for i in 0..n {
        cum.push(cum[i] + pts[i].dist(pts[(i + 1) % n]));
    }
    let perim = cum[n];
    let scale_d = 2.0f64.min(perim / 6.0);

    struct Piece {
        seg: PathSegment,
        is_corner: bool,
    }
    let mut pieces = Vec::with_capacity(n * 2);
    let mut corner_flags = vec![false; n];
    let mut any_corner = false;

    for i in 0..n {
        let p_prev = pts[(i + n - 1) % n];
        let p_cur = pts[i];
        let p_next = pts[(i + 1) % n];
        let m_prev = mids[(i + n - 1) % n];
        let m_next = mids[i];

        let d = dist_point_to_line(p_cur, m_prev, m_next);
        let alpha = if d > 1e-9 {
            (4.0 / 3.0) * (1.0 - 0.5 / d)
        } else {
            0.0
        };

        let l1 = p_cur.dist(p_prev);
        let l2 = p_next.dist(p_cur);
        let cos_turn = {
            let ax = p_cur.x - p_prev.x;
            let ay = p_cur.y - p_prev.y;
            let bx = p_next.x - p_cur.x;
            let by = p_next.y - p_cur.y;
            (ax * bx + ay * by) / (l1 * l2).max(1e-12)
        };
        let long_sharp =
            (l1.min(l2) >= 14.0 && cos_turn < 0.35) || (l1.min(l2) >= 28.0 && cos_turn < 0.94);
        let short_smooth_fillet = l1.min(l2) < 16.0 && cos_turn > 0.45;
        let mut scale_corner = false;
        let mut arc_like = false;
        if scale_d > 0.2 && l1.max(l2) <= 4.0 && !short_smooth_fillet {
            let ang_s = turn_angle_arc(pts, &cum, perim, cum[i], scale_d);
            let ang_l = turn_angle_arc(pts, &cum, perim, cum[i], scale_d * 2.0);
            let ratio = if ang_l > 1e-6 { ang_s / ang_l } else { 1.0 };
            if ang_s >= 0.45 && ratio >= 0.74 {
                scale_corner = true;
            } else if ratio < 0.68 {
                arc_like = true;
            }
        }

        if long_sharp || scale_corner || (alpha >= alpha_max && !short_smooth_fillet && !arc_like) {
            any_corner = true;
            corner_flags[i] = true;
            pieces.push(Piece {
                seg: PathSegment::Line { to: p_cur },
                is_corner: true,
            });
            pieces.push(Piece {
                seg: PathSegment::Line { to: m_next },
                is_corner: false,
            });
        } else {
            let a = alpha.clamp(0.55, 1.0);
            let c1 = lerp_pt(m_prev, p_cur, a);
            let c2 = lerp_pt(m_next, p_cur, a);
            pieces.push(Piece {
                seg: PathSegment::Cubic { c1, c2, to: m_next },
                is_corner: false,
            });
        }
    }

    // Rotate so start sits on a sharp corner if one exists (keeps straight rectangle edges intact).
    let mut start_pt = mids[n - 1];
    let mut ordered: Vec<PathSegment> = Vec::with_capacity(pieces.len());

    if let Some(first_corner_pos) = pieces.iter().position(|p| p.is_corner) {
        // Compute start point of piece `first_corner_pos + 1` (which is the corner `p_cur`).
        start_pt = match pieces[first_corner_pos].seg {
            PathSegment::Line { to } | PathSegment::Cubic { to, .. } => to,
        };
        let mut rotated = Vec::with_capacity(pieces.len());
        for k in 1..=pieces.len() {
            rotated.push(&pieces[(first_corner_pos + k) % pieces.len()]);
        }

        // Coalesce consecutive corner-to-corner collinear `Line` segments (`m_prev -> corner -> m_next` -> straight).
        let mut i = 0;
        let mut cur_pos = start_pt;
        while i < rotated.len() {
            if !rotated[i].is_corner {
                // Merge consecutive collinear lines into the next corner.
                if let PathSegment::Line { to } = rotated[i].seg {
                    if i + 1 < rotated.len() && rotated[i + 1].is_corner {
                        if let PathSegment::Line { to: corner_to } = rotated[i + 1].seg {
                            if dist_point_to_line(to, cur_pos, corner_to) < 0.08 {
                                ordered.push(PathSegment::Line { to: corner_to });
                                cur_pos = corner_to;
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
            }
            let s = rotated[i].seg;
            cur_pos = match s {
                PathSegment::Line { to } | PathSegment::Cubic { to, .. } => to,
            };
            ordered.push(s);
            i += 1;
        }
    } else {
        for p in &pieces {
            ordered.push(p.seg);
        }
    }

    let merged = merge_smooth_cubics(start_pt, &ordered, true, err_tol);
    let straight_tol = (err_tol * 0.38).clamp(0.16, 0.28);
    let line_merge_tol = (err_tol * 0.85).clamp(0.28, 0.55);
    let mut best_chain = straighten_chain(
        FittedChain {
            start: start_pt,
            segments: merged,
            closed: true,
        },
        straight_tol,
        line_merge_tol,
    );

    if let Some(seg_chain) = try_fit_segmented_runs(pts, &corner_flags, &cum, perim, err_tol) {
        let seg_clean = straighten_chain(seg_chain, straight_tol, line_merge_tol);
        if seg_clean.segments.len() < best_chain.segments.len()
            && chain_max_dist_to_poly(&seg_clean, pts) <= err_tol.max(0.5)
        {
            best_chain = seg_clean;
        }
    }

    let has_long_straight = (0..n).any(|i| pts[i].dist(pts[(i + 1) % n]) >= 30.0);
    if !any_corner && !has_long_straight && n >= 6 && best_chain.segments.len() > 6 {
        if let Some(smooth_chain) = try_fit_closed_smooth(pts, err_tol) {
            let smooth_clean = straighten_chain(smooth_chain, straight_tol, line_merge_tol);
            if smooth_clean.segments.len() < best_chain.segments.len()
                && chain_max_dist_to_poly(&smooth_clean, pts) <= err_tol.max(0.5)
            {
                best_chain = smooth_clean;
            }
        }
    }

    best_chain
}

fn fit_open_chain_potrace(
    pts: &[Point2],
    roundness: u8,
    err_tol_override: Option<f32>,
) -> FittedChain {
    let n = pts.len();
    if n == 2 {
        return FittedChain {
            start: pts[0],
            segments: vec![PathSegment::Line { to: pts[1] }],
            closed: false,
        };
    }

    let alpha_max = alpha_max_for_roundness(roundness);
    let mut mids = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        mids.push(lerp_pt(pts[i], pts[i + 1], 0.5));
    }

    let mut segs: Vec<PathSegment> = Vec::with_capacity(n);
    // Start at `pts[0]` and go to `mids[0]`.
    let mut prev_pt = pts[0];
    if prev_pt.dist(mids[0]) > 1e-6 {
        segs.push(PathSegment::Line { to: mids[0] });
        prev_pt = mids[0];
    }

    for i in 1..(n - 1) {
        let p_prev = pts[i - 1];
        let p_cur = pts[i];
        let p_next = pts[i + 1];
        let m_prev = mids[i - 1];
        let m_next = mids[i];
        let d = dist_point_to_line(p_cur, m_prev, m_next);
        let alpha = if d > 1e-9 {
            (4.0 / 3.0) * (1.0 - 0.5 / d)
        } else {
            0.0
        };
        let l1 = p_cur.dist(p_prev);
        let l2 = p_next.dist(p_cur);
        let cos_turn = {
            let ax = p_cur.x - p_prev.x;
            let ay = p_cur.y - p_prev.y;
            let bx = p_next.x - p_cur.x;
            let by = p_next.y - p_cur.y;
            (ax * bx + ay * by) / (l1 * l2).max(1e-12)
        };
        let long_sharp =
            (l1.min(l2) >= 14.0 && cos_turn < 0.35) || (l1.min(l2) >= 28.0 && cos_turn < 0.94);
        let short_smooth_fillet = l1.min(l2) < 16.0 && cos_turn > 0.45;

        if long_sharp || (alpha >= alpha_max && !short_smooth_fillet) {
            if dist_point_to_line(prev_pt, prev_pt, p_cur) >= 0.0 {
                segs.push(PathSegment::Line { to: p_cur });
            }
            segs.push(PathSegment::Line { to: m_next });
        } else {
            let a = alpha.clamp(0.55, 1.0);
            let c1 = lerp_pt(m_prev, p_cur, a);
            let c2 = lerp_pt(m_next, p_cur, a);
            segs.push(PathSegment::Cubic { c1, c2, to: m_next });
        }
        prev_pt = m_next;
    }

    if prev_pt.dist(pts[n - 1]) > 1e-6 {
        segs.push(PathSegment::Line { to: pts[n - 1] });
    }

    let err_tol = fit_err_tol_for_roundness(roundness, err_tol_override);
    let merged = merge_smooth_cubics(pts[0], &segs, false, err_tol);

    FittedChain {
        start: pts[0],
        segments: merged,
        closed: false,
    }
}

/// Merge runs of smooth G1-connected cubic Bezier segments into fewer cubics using Schneider's fitter
/// whenever dense samples stay within `err_tol`, cutting segment count without losing corner sharpness.
fn merge_smooth_cubics(
    start: Point2,
    segs: &[PathSegment],
    _closed: bool,
    err_tol: f64,
) -> Vec<PathSegment> {
    if segs.len() <= 2 {
        return segs.to_vec();
    }

    let mut out = Vec::with_capacity(segs.len());
    let mut cur_start = start;
    let mut i = 0usize;

    while i < segs.len() {
        match segs[i] {
            PathSegment::Line { to } => {
                // Coalesce consecutive collinear lines.
                let mut end = to;
                let mut j = i + 1;
                while j < segs.len() {
                    if let PathSegment::Line { to: next_to } = segs[j] {
                        if dist_point_to_line(end, cur_start, next_to) < 0.08 {
                            end = next_to;
                            j += 1;
                            continue;
                        }
                    }
                    break;
                }
                out.push(PathSegment::Line { to: end });
                cur_start = end;
                i = j;
            }
            PathSegment::Cubic { .. } => {
                // Collect a maximal contiguous run of Cubic segments (guaranteed G1 at midpoints).
                let run_start_pt = cur_start;
                let mut j = i;
                let mut samples = vec![run_start_pt];
                let mut t_start_dir = (0.0, 0.0);
                let mut t_end_dir = (0.0, 0.0);

                while j < segs.len() {
                    if let PathSegment::Cubic { c1, c2, to } = segs[j] {
                        let p0 = *samples.last().unwrap();
                        if j == i {
                            t_start_dir = normalize(c1.x - p0.x, c1.y - p0.y);
                        }
                        t_end_dir = normalize(c2.x - to.x, c2.y - to.y);
                        for step in 1..=6 {
                            let t = step as f64 / 6.0;
                            samples.push(evaluate_bezier(p0, c1, c2, to, t));
                        }
                        j += 1;
                    } else {
                        break;
                    }
                }

                if j - i == 1 {
                    out.push(segs[i]);
                    cur_start = *samples.last().unwrap();
                } else {
                    let mut fitted = Vec::new();
                    fit_cubic_subchain(&samples, t_start_dir, t_end_dir, err_tol, 0, &mut fitted);
                    if fitted.len() < j - i {
                        out.extend(fitted);
                    } else {
                        out.extend_from_slice(&segs[i..j]);
                    }
                    cur_start = *samples.last().unwrap();
                }
                i = j;
            }
        }
    }

    out
}

#[inline]
fn normalize(dx: f64, dy: f64) -> (f64, f64) {
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-12 {
        (0.0, 0.0)
    } else {
        (dx / len, dy / len)
    }
}

#[inline]
fn dot(a: (f64, f64), b: (f64, f64)) -> f64 {
    a.0 * b.0 + a.1 * b.1
}

fn evaluate_bezier(p0: Point2, p1: Point2, p2: Point2, p3: Point2, u: f64) -> Point2 {
    let omt = 1.0 - u;
    let omt2 = omt * omt;
    let u2 = u * u;
    let b0 = omt2 * omt;
    let b1 = 3.0 * omt2 * u;
    let b2 = 3.0 * omt * u2;
    let b3 = u2 * u;
    Point2::new(
        b0 * p0.x + b1 * p1.x + b2 * p2.x + b3 * p3.x,
        b0 * p0.y + b1 * p1.y + b2 * p2.y + b3 * p3.y,
    )
}

fn generate_cubic(
    pts: &[Point2],
    u: &[f64],
    t_left: (f64, f64),
    t_right: (f64, f64),
) -> (Point2, Point2, Point2, Point2) {
    let p0 = pts[0];
    let p3 = *pts.last().unwrap();
    let chord = p0.dist(p3);

    let (mut c00, mut c01, mut c11, mut x0, mut x1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (i, &ui) in u.iter().enumerate() {
        let omt = 1.0 - ui;
        let b0 = omt * omt * omt;
        let b1 = 3.0 * omt * omt * ui;
        let b2 = 3.0 * omt * ui * ui;
        let b3 = ui * ui * ui;

        let a1 = (b1 * t_left.0, b1 * t_left.1);
        let a2 = (b2 * t_right.0, b2 * t_right.1);
        c00 += dot(a1, a1);
        c01 += dot(a1, a2);
        c11 += dot(a2, a2);

        let rx = pts[i].x - ((b0 + b1) * p0.x + (b2 + b3) * p3.x);
        let ry = pts[i].y - ((b0 + b1) * p0.y + (b2 + b3) * p3.y);
        x0 += dot(a1, (rx, ry));
        x1 += dot(a2, (rx, ry));
    }

    let det = c00 * c11 - c01 * c01;
    let (alpha_l, alpha_r) = if det.abs() > 1e-12 {
        ((x0 * c11 - x1 * c01) / det, (c00 * x1 - c01 * x0) / det)
    } else {
        (0.0, 0.0)
    };

    let eps = 1e-6 * chord;
    let max_handle = 0.85 * chord;
    let fallback = chord / 3.0;
    let (al, ar) = if alpha_l < eps || alpha_r < eps || alpha_l > max_handle || alpha_r > max_handle {
        (fallback, fallback)
    } else {
        (alpha_l, alpha_r)
    };

    (
        p0,
        Point2::new(p0.x + al * t_left.0, p0.y + al * t_left.1),
        Point2::new(p3.x + ar * t_right.0, p3.y + ar * t_right.1),
        p3,
    )
}

fn newton_raphson_reparam(p0: Point2, p1: Point2, p2: Point2, p3: Point2, pts: &[Point2], u: &mut [f64]) {
    for (i, ui) in u.iter_mut().enumerate().skip(1).take(pts.len().saturating_sub(2)) {
        let t = *ui;
        let q = evaluate_bezier(p0, p1, p2, p3, t);
        let omt = 1.0 - t;
        let q1x = 3.0 * omt * omt * (p1.x - p0.x)
            + 6.0 * omt * t * (p2.x - p1.x)
            + 3.0 * t * t * (p3.x - p2.x);
        let q1y = 3.0 * omt * omt * (p1.y - p0.y)
            + 6.0 * omt * t * (p2.y - p1.y)
            + 3.0 * t * t * (p3.y - p2.y);
        let q2x = 6.0 * omt * (p2.x - 2.0 * p1.x + p0.x) + 6.0 * t * (p3.x - 2.0 * p2.x + p1.x);
        let q2y = 6.0 * omt * (p2.y - 2.0 * p1.y + p0.y) + 6.0 * t * (p3.y - 2.0 * p2.y + p1.y);

        let dx = q.x - pts[i].x;
        let dy = q.y - pts[i].y;
        let num = dx * q1x + dy * q1y;
        let den = q1x * q1x + q1y * q1y + dx * q2x + dy * q2y;
        if den.abs() > 1e-12 {
            *ui = (t - num / den).clamp(0.0, 1.0);
        }
    }
}

fn max_fit_error(p0: Point2, p1: Point2, p2: Point2, p3: Point2, pts: &[Point2], u: &[f64]) -> (f64, usize) {
    let mut max_d2 = 0.0;
    let mut split_idx = pts.len() / 2;
    for (i, &ui) in u.iter().enumerate() {
        let q = evaluate_bezier(p0, p1, p2, p3, ui);
        let d2 = q.dist_sq(pts[i]);
        if d2 >= max_d2 {
            max_d2 = d2;
            split_idx = i;
        }
    }
    (max_d2.sqrt(), split_idx)
}

fn is_effectively_line(p0: Point2, p1: Point2, p2: Point2, p3: Point2) -> bool {
    let dx = p3.x - p0.x;
    let dy = p3.y - p0.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-6 {
        return true;
    }
    let dist_line = |p: Point2| -> f64 { ((p.x - p0.x) * dy - (p.y - p0.y) * dx).abs() / len };
    dist_line(p1) < 0.12 && dist_line(p2) < 0.12
}

fn fit_cubic_subchain(
    pts: &[Point2],
    t_left: (f64, f64),
    t_right: (f64, f64),
    err_tol: f64,
    depth: u32,
    out: &mut Vec<PathSegment>,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    if n == 2 {
        let p0 = pts[0];
        let p3 = pts[1];
        let d = p0.dist(p3);
        let p1 = Point2::new(p0.x + (d / 3.0) * t_left.0, p0.y + (d / 3.0) * t_left.1);
        let p2 = Point2::new(p3.x + (d / 3.0) * t_right.0, p3.y + (d / 3.0) * t_right.1);
        if is_effectively_line(p0, p1, p2, p3) {
            out.push(PathSegment::Line { to: p3 });
        } else {
            out.push(PathSegment::Cubic { c1: p1, c2: p2, to: p3 });
        }
        return;
    }

    let mut u = vec![0.0; n];
    for i in 1..n {
        u[i] = u[i - 1] + pts[i - 1].dist(pts[i]);
    }
    let total = u[n - 1];
    if total < 1e-9 {
        return;
    }
    for val in &mut u {
        *val /= total;
    }

    let (mut p0, mut p1, mut p2, mut p3) = generate_cubic(pts, &u, t_left, t_right);
    let (mut err, mut split) = max_fit_error(p0, p1, p2, p3, pts, &u);

    if err > err_tol && err < err_tol * 4.0 {
        for _ in 0..3 {
            newton_raphson_reparam(p0, p1, p2, p3, pts, &mut u);
            (p0, p1, p2, p3) = generate_cubic(pts, &u, t_left, t_right);
            (err, split) = max_fit_error(p0, p1, p2, p3, pts, &u);
            if err <= err_tol {
                break;
            }
        }
    }

    if err <= err_tol || depth >= 10 || n <= 3 {
        if is_effectively_line(p0, p1, p2, p3) {
            out.push(PathSegment::Line { to: p3 });
        } else {
            out.push(PathSegment::Cubic { c1: p1, c2: p2, to: p3 });
        }
        return;
    }

    let split_idx = split.clamp(1, n - 2);
    let t_mid_backward = normalize(pts[split_idx - 1].x - pts[split_idx + 1].x, pts[split_idx - 1].y - pts[split_idx + 1].y);
    let t_mid_forward = (-t_mid_backward.0, -t_mid_backward.1);

    fit_cubic_subchain(&pts[..=split_idx], t_left, t_mid_backward, err_tol, depth + 1, out);
    fit_cubic_subchain(&pts[split_idx..], t_mid_forward, t_right, err_tol, depth + 1, out);
}

fn point_at_arc_pos(pts: &[Point2], cum: &[f64], perim: f64, s: f64) -> Point2 {
    if perim <= 1e-12 || pts.is_empty() {
        return pts.first().copied().unwrap_or(Point2::new(0.0, 0.0));
    }
    let mut target = s % perim;
    if target < 0.0 {
        target += perim;
    }
    let idx = cum
        .partition_point(|&v| v <= target)
        .saturating_sub(1)
        .min(pts.len() - 1);
    let seg_len = cum[idx + 1] - cum[idx];
    if seg_len <= 1e-12 {
        return pts[idx];
    }
    let t = ((target - cum[idx]) / seg_len).clamp(0.0, 1.0);
    lerp_pt(pts[idx], pts[(idx + 1) % pts.len()], t)
}

fn turn_angle_arc(pts: &[Point2], cum: &[f64], perim: f64, center_s: f64, d: f64) -> f64 {
    let p_cur = point_at_arc_pos(pts, cum, perim, center_s);
    let p_back = point_at_arc_pos(pts, cum, perim, center_s - d);
    let p_fwd = point_at_arc_pos(pts, cum, perim, center_s + d);
    let in_v = (p_cur.x - p_back.x, p_cur.y - p_back.y);
    let out_v = (p_fwd.x - p_cur.x, p_fwd.y - p_cur.y);
    let li2 = in_v.0 * in_v.0 + in_v.1 * in_v.1;
    let lo2 = out_v.0 * out_v.0 + out_v.1 * out_v.1;
    if li2 < 1e-12 || lo2 < 1e-12 {
        return 0.0;
    }
    let cross = in_v.0 * out_v.1 - in_v.1 * out_v.0;
    let dot_v = in_v.0 * out_v.0 + in_v.1 * out_v.1;
    cross.atan2(dot_v).abs()
}

fn collapse_short_corner_chamfers(pts: &[Point2], err_tol: f64) -> Vec<Point2> {
    let n = pts.len();
    if n < 5 {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    let mut changed = true;
    while changed && cur.len() >= 5 {
        changed = false;
        let m = cur.len();
        for i in 0..m {
            let p_prev = cur[(i + m - 1) % m];
            let p_a = cur[i];
            let p_b = cur[(i + 1) % m];
            let p_next = cur[(i + 2) % m];
            let c_len = p_a.dist(p_b);
            if c_len > 3.2 || c_len < 1e-6 {
                continue;
            }
            let l1 = p_a.dist(p_prev);
            let l2 = p_next.dist(p_b);
            if l1 < 6.5 || l2 < 6.5 {
                continue;
            }
            let d1 = ((p_a.x - p_prev.x) / l1, (p_a.y - p_prev.y) / l1);
            let d2 = ((p_next.x - p_b.x) / l2, (p_next.y - p_b.y) / l2);
            let cos_a = d1.0 * d2.0 + d1.1 * d2.1;
            if cos_a > 0.78 {
                continue;
            }
            let denom = d1.0 * d2.1 - d1.1 * d2.0;
            if denom.abs() < 1e-6 {
                continue;
            }
            let rhs_x = p_b.x - p_a.x;
            let rhs_y = p_b.y - p_a.y;
            let t = (rhs_x * d2.1 - rhs_y * d2.0) / denom;
            let inter = Point2::new(p_a.x + t * d1.0, p_a.y + t * d1.1);
            let mid = lerp_pt(p_a, p_b, 0.5);
            if inter.dist(mid) <= 2.4 + err_tol * 2.0 {
                cur[i] = inter;
                cur.remove((i + 1) % m);
                changed = true;
                break;
            }
        }
    }
    cur
}

fn collapse_collinear_straight_runs(pts: &[Point2], err_tol: f64, closed: bool) -> Vec<Point2> {
    let n = pts.len();
    if n < 4 {
        return pts.to_vec();
    }

    let start_idx = if closed {
        let mut best_i = 0usize;
        let mut best_cos = 2.0f64;
        for i in 0..n {
            let p_prev = pts[(i + n - 1) % n];
            let p_cur = pts[i];
            let p_next = pts[(i + 1) % n];
            let l1 = p_cur.dist(p_prev);
            let l2 = p_next.dist(p_cur);
            if l1 < 1e-6 || l2 < 1e-6 {
                continue;
            }
            let cos_t = ((p_cur.x - p_prev.x) * (p_next.x - p_cur.x)
                + (p_cur.y - p_prev.y) * (p_next.y - p_cur.y))
                / (l1 * l2);
            if cos_t < best_cos {
                best_cos = cos_t;
                best_i = i;
            }
        }
        best_i
    } else {
        0
    };

    let mut ordered = Vec::with_capacity(if closed { n + 1 } else { n });
    for off in 0..n {
        ordered.push(pts[(start_idx + off) % n]);
    }
    if closed {
        ordered.push(ordered[0]);
    }

    let m = ordered.len();
    let perim: f64 = ordered.windows(2).map(|w| w[0].dist(w[1])).sum();
    if perim <= 1e-6 {
        return pts.to_vec();
    }
    let min_chord = if closed {
        20.0f64.max(perim * 0.035).min(45.0)
    } else {
        20.0
    };

    let mut out = Vec::with_capacity(n);
    let last_target = m - 1;
    let mut i = 0usize;
    while i < (if closed { m - 1 } else { m }) {
        out.push(ordered[i]);
        if !closed && i == m - 1 {
            break;
        }
        let max_j = if closed && i == 0 { last_target - 1 } else { last_target };
        let mut best_j = None;
        if i + 2 <= max_j {
            for j in (i + 2)..=max_j {
                if closed && j == last_target && out.len() < 3 {
                    continue;
                }
                let a = ordered[i];
                let b = ordered[j];
                let chord = a.dist(b);
                if chord < 1e-6 {
                    continue;
                }
                let dir = ((b.x - a.x) / chord, (b.y - a.y) / chord);
                let mut prev_proj = 0.0f64;
                let mut monotonic = true;
                let mut max_dev = 0.0f64;
                for k in (i + 1)..j {
                    let p = ordered[k];
                    let proj = (p.x - a.x) * dir.0 + (p.y - a.y) * dir.1;
                    if proj < prev_proj - 0.5 || proj < -0.5 || proj > chord + 0.5 {
                        monotonic = false;
                        break;
                    }
                    prev_proj = proj;
                    let d = dist_point_to_line(p, a, b);
                    if d > max_dev {
                        max_dev = d;
                    }
                }
                if !monotonic {
                    break;
                }
                let tol = if chord >= 65.0 {
                    (err_tol * 1.45).clamp(0.45, 0.95)
                } else {
                    (err_tol * 0.72).clamp(0.28, 0.48)
                };
                if max_dev > tol * 3.0 + 2.5 {
                    break;
                }
                if chord >= min_chord && max_dev <= tol {
                    best_j = Some(j);
                }
            }
        }
        if let Some(j) = best_j {
            if closed && j == last_target {
                break;
            }
            i = j;
        } else {
            i += 1;
        }
    }

    if out.len() < 3 && closed {
        return pts.to_vec();
    }
    out
}

fn collapse_blunted_straight_corners(pts: &[Point2], err_tol: f64) -> Vec<Point2> {
    if pts.len() < 5 {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    let mut changed = true;
    while changed && cur.len() >= 5 {
        changed = false;
        let m = cur.len();
        for gap_edges in 1usize..=4usize {
            if m <= gap_edges + 2 {
                continue;
            }
            for i in 0..m {
                let p_prev = cur[(i + m - 1) % m];
                let p_a = cur[i];
                let idx_b = (i + gap_edges) % m;
                let p_b = cur[idx_b];
                let p_next = cur[(i + gap_edges + 1) % m];

                let l1 = p_a.dist(p_prev);
                let l2 = p_next.dist(p_b);
                let (min_leg, max_gap, max_inter) = if gap_edges <= 2 {
                    (45.0, 4.8, 2.4 + err_tol * 1.5)
                } else {
                    (75.0, 7.5, 4.0)
                };
                if l1 < min_leg || l2 < min_leg {
                    continue;
                }

                let mut gap_len = 0.0f64;
                for k in 0..gap_edges {
                    gap_len += cur[(i + k) % m].dist(cur[(i + k + 1) % m]);
                }
                if gap_len > max_gap || gap_len < 1e-6 {
                    continue;
                }

                let d1 = ((p_a.x - p_prev.x) / l1, (p_a.y - p_prev.y) / l1);
                let d2 = ((p_next.x - p_b.x) / l2, (p_next.y - p_b.y) / l2);
                let cos_a = d1.0 * d2.0 + d1.1 * d2.1;
                if cos_a > 0.78 {
                    continue;
                }
                let denom = d1.0 * d2.1 - d1.1 * d2.0;
                if denom.abs() < 1e-6 {
                    continue;
                }
                let rhs_x = p_b.x - p_a.x;
                let rhs_y = p_b.y - p_a.y;
                let t = (rhs_x * d2.1 - rhs_y * d2.0) / denom;
                let inter = Point2::new(p_a.x + t * d1.0, p_a.y + t * d1.1);
                let mid = lerp_pt(p_a, p_b, 0.5);
                if inter.dist(mid) <= max_inter {
                    cur[i] = inter;
                    let mut rm: Vec<usize> = (1..=gap_edges).map(|k| (i + k) % m).collect();
                    rm.sort_unstable_by(|a, b| b.cmp(a));
                    for idx in rm {
                        cur.remove(idx);
                    }
                    changed = true;
                    break;
                }
            }
            if changed {
                break;
            }
        }
    }
    cur
}

fn try_fit_closed_smooth(pts: &[Point2], err_tol: f64) -> Option<FittedChain> {
    let n = pts.len();
    if n < 6 {
        return None;
    }
    let mut best_k = 0usize;
    let mut best_cos = -2.0f64;
    for i in 0..n {
        let a = pts[(i + n - 1) % n];
        let b = pts[i];
        let c = pts[(i + 1) % n];
        let d1 = normalize(b.x - a.x, b.y - a.y);
        let d2 = normalize(c.x - b.x, c.y - b.y);
        let cs = dot(d1, d2);
        if cs > best_cos {
            best_cos = cs;
            best_k = i;
        }
    }
    if best_cos < 0.5 {
        return None;
    }
    let mut dense = Vec::with_capacity(n * 2);
    for off in 0..n {
        let p0 = pts[(best_k + off) % n];
        let p1 = pts[(best_k + off + 1) % n];
        dense.push(p0);
        if p0.dist(p1) > 4.0 {
            dense.push(lerp_pt(p0, p1, 0.5));
        }
    }
    dense.push(pts[best_k]);
    let t_seam = normalize(
        pts[(best_k + 1) % n].x - pts[(best_k + n - 1) % n].x,
        pts[(best_k + 1) % n].y - pts[(best_k + n - 1) % n].y,
    );
    if t_seam == (0.0, 0.0) {
        return None;
    }
    let mut segs = Vec::new();
    fit_cubic_subchain(&dense, t_seam, (-t_seam.0, -t_seam.1), err_tol, 0, &mut segs);
    if segs.is_empty() {
        None
    } else {
        Some(FittedChain {
            start: pts[best_k],
            segments: segs,
            closed: true,
        })
    }
}

fn try_fit_segmented_runs(
    pts: &[Point2],
    corner_flags: &[bool],
    cum: &[f64],
    perim: f64,
    err_tol: f64,
) -> Option<FittedChain> {
    let n = pts.len();
    if n < 4 || perim <= 1e-6 {
        return None;
    }

    let min_run_len = 6.5f64.max(perim * 0.05);
    let mut is_straight_edge = vec![false; n];
    for i in 0..n {
        let j = (i + 1) % n;
        if pts[i].dist(pts[j]) >= min_run_len || (corner_flags[i] && corner_flags[j]) {
            is_straight_edge[i] = true;
        }
    }

    let merge_radius = 2.5f64.max(err_tol * 3.0);
    let arc_dist = |a: usize, b: usize| -> f64 {
        let raw = (cum[a] - cum[b]).abs();
        raw.min(perim - raw)
    };

    let mut breaks: Vec<(usize, bool)> = Vec::new();
    for (i, &is_c) in corner_flags.iter().enumerate() {
        if is_c {
            breaks.push((i, true));
        }
    }
    for i in 0..n {
        if is_straight_edge[i] {
            for cand in [i, (i + 1) % n] {
                if breaks.iter().all(|&(idx, _)| arc_dist(idx, cand) > merge_radius) {
                    breaks.push((cand, false));
                }
            }
        }
    }
    if breaks.len() < 2 {
        return None;
    }
    breaks.sort_unstable_by_key(|b| b.0);
    breaks.dedup_by_key(|b| b.0);
    if breaks.len() < 2 {
        return None;
    }

    let sc = breaks.len();
    struct Span<'a> {
        start: usize,
        end: usize,
        line_dir: Option<(f64, f64)>,
        _marker: std::marker::PhantomData<&'a ()>,
    }

    let collect_span = |a: usize, b: usize| -> Vec<Point2> {
        let mut out = Vec::new();
        let mut idx = a;
        loop {
            out.push(pts[idx]);
            if idx == b {
                break;
            }
            idx = (idx + 1) % n;
            if out.len() > n + 1 {
                break;
            }
        }
        out
    };

    let mut spans = Vec::with_capacity(sc);
    for bi in 0..sc {
        let s = breaks[bi].0;
        let e = breaks[(bi + 1) % sc].0;
        let sp = collect_span(s, e);
        let dir = if sp.len() == 2 {
            let d = normalize(sp[1].x - sp[0].x, sp[1].y - sp[0].y);
            (d != (0.0, 0.0)).then_some(d)
        } else {
            let p0 = sp[0];
            let p1 = *sp.last().unwrap();
            let max_d = sp.iter().map(|&p| dist_point_to_line(p, p0, p1)).fold(0.0, f64::max);
            let seg_tol = (err_tol * 0.75).clamp(0.25, 0.55);
            if max_d <= seg_tol && !is_monotonic_arc_bow(&sp, p0, p1) {
                let d = normalize(p1.x - p0.x, p1.y - p0.y);
                (d != (0.0, 0.0)).then_some(d)
            } else {
                None
            }
        };
        spans.push(Span {
            start: s,
            end: e,
            line_dir: dir,
            _marker: std::marker::PhantomData,
        });
    }

    let mut segs = Vec::new();
    for bi in 0..sc {
        let sp = &spans[bi];
        if sp.line_dir.is_some() {
            segs.push(PathSegment::Line { to: pts[sp.end] });
            continue;
        }
        let raw_span = collect_span(sp.start, sp.end);
        if raw_span.len() < 2 {
            segs.push(PathSegment::Line { to: pts[sp.end] });
            continue;
        }
        let mut dense = Vec::with_capacity(raw_span.len() * 2);
        for w in raw_span.windows(2) {
            dense.push(w[0]);
            if w[0].dist(w[1]) > 3.5 {
                dense.push(lerp_pt(w[0], w[1], 0.5));
            }
        }
        dense.push(*raw_span.last().unwrap());

        let prev_i = (bi + sc - 1) % sc;
        let next_i = (bi + 1) % sc;
        let t_start = if !breaks[bi].1 {
            if let Some(d) = spans[prev_i].line_dir {
                d
            } else {
                normalize(dense[1].x - dense[0].x, dense[1].y - dense[0].y)
            }
        } else {
            normalize(dense[1].x - dense[0].x, dense[1].y - dense[0].y)
        };
        let t_end = if !breaks[next_i].1 {
            if let Some(d) = spans[next_i].line_dir {
                (-d.0, -d.1)
            } else {
                let m = dense.len();
                normalize(dense[m - 2].x - dense[m - 1].x, dense[m - 2].y - dense[m - 1].y)
            }
        } else {
            let m = dense.len();
            normalize(dense[m - 2].x - dense[m - 1].x, dense[m - 2].y - dense[m - 1].y)
        };

        if t_start == (0.0, 0.0) || t_end == (0.0, 0.0) {
            for &p in &raw_span[1..] {
                segs.push(PathSegment::Line { to: p });
            }
        } else {
            fit_cubic_subchain(&dense, t_start, t_end, err_tol, 0, &mut segs);
        }
    }

    if segs.is_empty() {
        None
    } else {
        Some(FittedChain {
            start: pts[breaks[0].0],
            segments: segs,
            closed: true,
        })
    }
}

fn straighten_chain(chain: FittedChain, cubic_tol: f64, line_merge_tol: f64) -> FittedChain {
    let seg_count = chain.segments.len();
    if seg_count < 2 {
        return chain;
    }

    let mut vertices = Vec::with_capacity(seg_count + 1);
    let mut kinds = Vec::with_capacity(seg_count);
    let mut cur = chain.start;
    for seg in &chain.segments {
        vertices.push(cur);
        let flat = match *seg {
            PathSegment::Cubic { c1, c2, to } => {
                let dx = to.x - cur.x;
                let dy = to.y - cur.y;
                let len2 = dx * dx + dy * dy;
                if len2 < 1e-12 {
                    PathSegment::Line { to }
                } else {
                    let mut max_dev = 0.0f64;
                    for t in [0.2, 0.4, 0.5, 0.6, 0.8] {
                        let pt = evaluate_bezier(cur, c1, c2, to, t);
                        max_dev = max_dev.max(dist_point_to_line(pt, cur, to));
                    }
                    let seg_tol = if len2 >= 16.0 * 16.0 {
                        cubic_tol
                    } else {
                        (cubic_tol * 0.32).min(0.08)
                    };
                    let u1 = ((c1.x - cur.x) * dx + (c1.y - cur.y) * dy) / len2;
                    let u2 = ((to.x - c2.x) * dx + (to.y - c2.y) * dy) / len2;
                    if max_dev <= seg_tol && (-0.15..=1.15).contains(&u1) && (-0.15..=1.15).contains(&u2) {
                        PathSegment::Line { to }
                    } else {
                        *seg
                    }
                }
            }
            line => line,
        };
        kinds.push(flat);
        cur = match *seg {
            PathSegment::Line { to } | PathSegment::Cubic { to, .. } => to,
        };
    }

    if !chain.closed {
        let mut idx = 1;
        while idx < kinds.len() {
            if let (PathSegment::Line { .. }, PathSegment::Line { to: next_to }) =
                (kinds[idx - 1], kinds[idx])
            {
                let a = vertices[idx - 1];
                let b = vertices[idx];
                let forward = (b.x - a.x) * (next_to.x - b.x) + (b.y - a.y) * (next_to.y - b.y) > 0.0;
                if forward && dist_point_to_line(b, a, next_to) <= line_merge_tol {
                    kinds[idx - 1] = PathSegment::Line { to: next_to };
                    vertices.remove(idx);
                    kinds.remove(idx);
                    continue;
                }
            }
            idx += 1;
        }
        return FittedChain {
            start: chain.start,
            segments: kinds,
            closed: false,
        };
    }

    if vertices.len() < 3 {
        return FittedChain {
            start: chain.start,
            segments: kinds,
            closed: true,
        };
    }

    let removable = |verts: &[Point2], segs: &[PathSegment], idx: usize| -> bool {
        let m = verts.len();
        if m < 4 {
            return false;
        }
        let prev = (idx + m - 1) % m;
        if !matches!(segs[prev], PathSegment::Line { .. })
            || !matches!(segs[idx], PathSegment::Line { .. })
        {
            return false;
        }
        let a = verts[prev];
        let b = verts[idx];
        let c = verts[(idx + 1) % m];
        let forward = (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y) > 0.0;
        if !forward {
            return false;
        }
        let d = dist_point_to_line(b, a, c);
        if d <= line_merge_tol {
            return true;
        }
        let l1 = a.dist(b);
        let l2 = b.dist(c);
        let span = a.dist(c);
        l1 >= 45.0
            && l2 >= 45.0
            && span > 1e-6
            && d <= (line_merge_tol * 1.65).clamp(0.45, 0.72)
            && (d / span) < 0.008
    };

    if let Some(anchor) = (0..vertices.len()).find(|&idx| !removable(&vertices, &kinds, idx)) {
        vertices.rotate_left(anchor);
        kinds.rotate_left(anchor);
    }

    let mut idx = 1usize;
    while idx < vertices.len() && vertices.len() > 3 {
        if removable(&vertices, &kinds, idx) {
            let m = vertices.len();
            let prev = (idx + m - 1) % m;
            let next = vertices[(idx + 1) % m];
            kinds[prev] = PathSegment::Line { to: next };
            vertices.remove(idx);
            kinds.remove(idx);
            idx = idx.saturating_sub(1).max(1);
        } else {
            idx += 1;
        }
    }

    let total = vertices.len();
    let segments = (0..total)
        .map(|slot| {
            let end = vertices[(slot + 1) % total];
            match kinds[slot] {
                PathSegment::Line { .. } => PathSegment::Line { to: end },
                PathSegment::Cubic { c1, c2, .. } => PathSegment::Cubic { c1, c2, to: end },
            }
        })
        .collect();

    FittedChain {
        start: vertices[0],
        segments,
        closed: true,
    }
}

fn chain_max_dist_to_poly(chain: &FittedChain, pts: &[Point2]) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let m = pts.len();
    let dist_poly = |p: Point2| -> f64 {
        let mut best = f64::MAX;
        for i in 0..m {
            let a = pts[i];
            let b = pts[(i + 1) % m];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len2 = dx * dx + dy * dy;
            let d = if len2 < 1e-12 {
                p.dist(a)
            } else {
                let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0);
                p.dist(Point2::new(a.x + t * dx, a.y + t * dy))
            };
            if d < best {
                best = d;
            }
        }
        best
    };

    let mut cur = chain.start;
    let mut worst = 0.0f64;
    for seg in &chain.segments {
        match *seg {
            PathSegment::Line { to } => {
                for s in [0.25, 0.5, 0.75, 1.0] {
                    worst = worst.max(dist_poly(lerp_pt(cur, to, s)));
                }
                cur = to;
            }
            PathSegment::Cubic { c1, c2, to } => {
                for s in [0.25, 0.5, 0.75, 1.0] {
                    worst = worst.max(dist_poly(evaluate_bezier(cur, c1, c2, to, s)));
                }
                cur = to;
            }
        }
    }
    worst
}

fn dist_point_to_segment(p: Point2, a: Point2, b: Point2) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-12 {
        return p.dist(a);
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0);
    p.dist(Point2::new(a.x + t * dx, a.y + t * dy))
}

fn dp_mark_slice(pts: &[Point2], start: usize, end: usize, tol: f64, keep: &mut [bool]) {
    if end <= start + 1 {
        return;
    }
    let a = pts[start];
    let b = pts[end];
    let mut best_idx = start;
    let mut best_d = -1.0f64;
    for idx in (start + 1)..end {
        let d = dist_point_to_segment(pts[idx], a, b);
        if d > best_d {
            best_d = d;
            best_idx = idx;
        }
    }
    if best_d > tol {
        keep[best_idx] = true;
        dp_mark_slice(pts, start, best_idx, tol, keep);
        dp_mark_slice(pts, best_idx, end, tol, keep);
    }
}

fn try_fit_clean_polygon(raw_pts: &[Point2], err_tol: f64) -> Option<FittedChain> {
    let n = raw_pts.len();
    if n < 4 {
        return None;
    }
    let perim: f64 = (0..n).map(|i| raw_pts[i].dist(raw_pts[(i + 1) % n])).sum();
    if perim < 24.0 {
        return None;
    }

    let mut ex = [0usize; 8];
    let mut best_s = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for (i, p) in raw_pts.iter().enumerate() {
        let vals = [
            p.x,
            p.x,
            p.y,
            p.y,
            p.x + p.y,
            p.x + p.y,
            p.x - p.y,
            p.x - p.y,
        ];
        for slot in [0usize, 2, 4, 6] {
            if vals[slot] < best_s[slot] {
                best_s[slot] = vals[slot];
                ex[slot] = i;
            }
        }
        for slot in [1usize, 3, 5, 7] {
            if vals[slot] > best_s[slot] {
                best_s[slot] = vals[slot];
                ex[slot] = i;
            }
        }
    }

    let mut ia = 0usize;
    let mut ib = n / 2;
    let mut best_pair_d = -1.0f64;
    for &u in &ex {
        for &v in &ex {
            let d = raw_pts[u].dist(raw_pts[v]);
            if d > best_pair_d {
                best_pair_d = d;
                ia = u;
                ib = v;
            }
        }
    }
    if ia == ib {
        return None;
    }
    if ia > ib {
        std::mem::swap(&mut ia, &mut ib);
    }

    let dp_tol = (err_tol * 1.85).clamp(0.70, 1.35);
    let half1: Vec<Point2> = raw_pts[ia..=ib].to_vec();
    let mut keep1 = vec![false; half1.len()];
    keep1[0] = true;
    keep1[half1.len() - 1] = true;
    dp_mark_slice(&half1, 0, half1.len() - 1, dp_tol, &mut keep1);

    let mut half2 = Vec::with_capacity(n - ib + ia + 1);
    half2.extend_from_slice(&raw_pts[ib..]);
    half2.extend_from_slice(&raw_pts[..=ia]);
    let mut keep2 = vec![false; half2.len()];
    keep2[0] = true;
    keep2[half2.len() - 1] = true;
    dp_mark_slice(&half2, 0, half2.len() - 1, dp_tol, &mut keep2);

    let mut poly = Vec::new();
    for (i, &p) in half1.iter().enumerate() {
        if keep1[i] {
            poly.push(p);
        }
    }
    for (i, &p) in half2.iter().enumerate().skip(1) {
        if i + 1 < half2.len() && keep2[i] {
            poly.push(p);
        }
    }
    if poly.len() < 3 || poly.len() > 24 {
        return None;
    }

    poly = collapse_short_corner_chamfers(&poly, err_tol);
    poly = collapse_collinear_straight_runs(&poly, err_tol * 1.4, true);

    let mut changed = true;
    while changed && poly.len() >= 4 {
        changed = false;
        let m = poly.len();
        for gap_edges in 1usize..=2usize {
            if m <= gap_edges + 2 {
                continue;
            }
            for i in 0..m {
                let p_prev = poly[(i + m - 1) % m];
                let p_a = poly[i];
                let p_b = poly[(i + gap_edges) % m];
                let p_next = poly[(i + gap_edges + 1) % m];
                let l1 = p_a.dist(p_prev);
                let l2 = p_next.dist(p_b);
                let min_leg = l1.min(l2);
                if min_leg < 28.0 {
                    continue;
                }
                let mut gap_len = 0.0f64;
                for k in 0..gap_edges {
                    gap_len += poly[(i + k) % m].dist(poly[(i + k + 1) % m]);
                }
                if gap_len < 1e-6 || gap_len > 10.0_f64.min(0.16 * min_leg) {
                    continue;
                }
                let d1 = ((p_a.x - p_prev.x) / l1, (p_a.y - p_prev.y) / l1);
                let d2 = ((p_next.x - p_b.x) / l2, (p_next.y - p_b.y) / l2);
                let cos_a = d1.0 * d2.0 + d1.1 * d2.1;
                if cos_a > 0.78 {
                    continue;
                }
                let denom = d1.0 * d2.1 - d1.1 * d2.0;
                if denom.abs() < 1e-6 {
                    continue;
                }
                let t = ((p_b.x - p_a.x) * d2.1 - (p_b.y - p_a.y) * d2.0) / denom;
                let inter = Point2::new(p_a.x + t * d1.0, p_a.y + t * d1.1);
                let mid = lerp_pt(p_a, p_b, 0.5);
                let max_inter_dist = if cos_a < -0.15 && min_leg >= 35.0 { 7.5 } else { 4.8 };
                if inter.dist(mid) <= max_inter_dist {
                    poly[i] = inter;
                    let mut rm: Vec<usize> = (1..=gap_edges).map(|k| (i + k) % m).collect();
                    rm.sort_unstable_by(|u, v| v.cmp(u));
                    for idx in rm {
                        poly.remove(idx);
                    }
                    changed = true;
                    break;
                }
            }
            if changed {
                break;
            }
        }
    }
    poly = collapse_collinear_straight_runs(&poly, err_tol * 1.4, true);

    let mut shallow_dissolved = true;
    while shallow_dissolved && poly.len() > 3 {
        shallow_dissolved = false;
        let pm = poly.len();
        for i in 0..pm {
            let a = poly[(i + pm - 1) % pm];
            let b = poly[i];
            let c = poly[(i + 1) % pm];
            let l1 = a.dist(b);
            let l2 = b.dist(c);
            let span = a.dist(c);
            if l1 < 1e-6 || l2 < 1e-6 || span < 1e-6 {
                continue;
            }
            let forward = (b.x - a.x) * (c.x - b.x) + (b.y - a.y) * (c.y - b.y) > 0.0;
            let d = dist_point_to_line(b, a, c);
            if forward && d <= 1.8 && (d / span) < 0.012 {
                poly.remove(i);
                shallow_dissolved = true;
                break;
            }
        }
    }

    let m = poly.len();
    if !(3..=12).contains(&m) {
        return None;
    }
    let poly_perim: f64 = (0..m).map(|i| poly[i].dist(poly[(i + 1) % m])).sum();
    let min_edge = (0..m)
        .map(|i| poly[i].dist(poly[(i + 1) % m]))
        .fold(f64::INFINITY, f64::min);
    if min_edge < 16.0 || min_edge < poly_perim * 0.05 {
        return None;
    }

    for i in 0..m {
        let prev = poly[(i + m - 1) % m];
        let cur = poly[i];
        let next = poly[(i + 1) % m];
        let l1 = cur.dist(prev);
        let l2 = next.dist(cur);
        if l1 < 1e-6 || l2 < 1e-6 {
            return None;
        }
        let cos_t = ((cur.x - prev.x) * (next.x - cur.x) + (cur.y - prev.y) * (next.y - cur.y))
            / (l1 * l2);
        if cos_t > 0.90 {
            return None;
        }
    }

    let dist_to_poly = |p: Point2| -> f64 {
        let mut best = f64::MAX;
        for i in 0..m {
            let d = dist_point_to_segment(p, poly[i], poly[(i + 1) % m]);
            if d < best {
                best = d;
            }
        }
        best
    };

    let mut max_d = 0.0f64;
    let mut near_cnt = 0usize;
    let mut near_125 = 0usize;
    let mut sample_cnt = 0usize;
    for i in 0..n {
        let p = raw_pts[i];
        let nxt = raw_pts[(i + 1) % n];
        let edge_l = p.dist(nxt);
        let steps = (edge_l / 4.0).ceil().clamp(1.0, 40.0) as usize;
        for st in 0..steps {
            let sp = lerp_pt(p, nxt, st as f64 / steps as f64);
            let d = dist_to_poly(sp);
            max_d = max_d.max(d);
            if d <= 0.95 {
                near_cnt += 1;
            }
            if d <= 1.35 {
                near_125 += 1;
            }
            sample_cnt += 1;
        }
    }

    let strict_max = (err_tol * 1.5).clamp(0.65, 1.15);
    let near_frac = near_cnt as f64 / sample_cnt.max(1) as f64;
    let near_125_frac = near_125 as f64 / sample_cnt.max(1) as f64;
    let raw_area = signed_area(raw_pts).abs();
    let poly_area = signed_area(&poly).abs();
    let area_ok = raw_area > 1e-6 && (0.95..=1.06).contains(&(poly_area / raw_area));

    let accepted = max_d <= strict_max
        || (min_edge >= 35.0
            && max_d <= 7.2
            && (near_frac >= 0.88 || near_125_frac >= 0.86)
            && area_ok);
    if !accepted {
        return None;
    }

    let segments = (1..=m)
        .map(|k| PathSegment::Line { to: poly[k % m] })
        .collect();
    Some(FittedChain {
        start: poly[0],
        segments,
        closed: true,
    })
}

fn is_monotonic_arc_bow(sp: &[Point2], a: Point2, b: Point2) -> bool {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-6 || sp.len() < 3 {
        return false;
    }
    let nx = -dy / len;
    let ny = dx / len;
    let mut sum_signed = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut interior = 0usize;
    for &p in &sp[1..(sp.len() - 1)] {
        let s = (p.x - a.x) * nx + (p.y - a.y) * ny;
        sum_signed += s;
        max_abs = max_abs.max(s.abs());
        interior += 1;
    }
    let mean_signed = sum_signed / interior.max(1) as f64;
    max_abs > 0.25 && mean_signed.abs() > 0.55 * max_abs
}

fn fit_tls_line_weighted(pts: &[Point2]) -> Option<(Point2, (f64, f64))> {
    if pts.len() < 2 {
        return None;
    }
    let mut samples: Vec<(Point2, f64)> = Vec::with_capacity(pts.len() * 2);
    for w in pts.windows(2) {
        let len = w[0].dist(w[1]);
        if len < 1e-9 {
            continue;
        }
        let steps = (len / 2.5).ceil().clamp(1.0, 24.0) as usize;
        let wt = len / steps as f64;
        for s in 0..steps {
            let t = (s as f64 + 0.5) / steps as f64;
            samples.push((lerp_pt(w[0], w[1], t), wt));
        }
    }
    if samples.len() < 2 {
        return None;
    }
    let (mut sw, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for &(p, w) in &samples {
        sw += w;
        sx += p.x * w;
        sy += p.y * w;
    }
    if sw <= 1e-9 {
        return None;
    }
    let mx = sx / sw;
    let my = sy / sw;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for &(p, w) in &samples {
        let dx = p.x - mx;
        let dy = p.y - my;
        sxx += w * dx * dx;
        syy += w * dy * dy;
        sxy += w * dx * dy;
    }
    if sxx + syy < 1e-9 {
        return None;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let mut tx = theta.cos();
    let mut ty = theta.sin();
    let end = *pts.last().unwrap();
    let start = pts[0];
    if (end.x - start.x) * tx + (end.y - start.y) * ty < 0.0 {
        tx = -tx;
        ty = -ty;
    }
    Some((Point2::new(mx, my), (tx, ty)))
}

fn eval_tls_straight_span(span: &[Point2], err_tol: f64) -> Option<(Point2, (f64, f64))> {
    if span.len() < 3 {
        return None;
    }
    let a = span[0];
    let b = *span.last().unwrap();
    let chord = a.dist(b);
    if chord < 8.0 {
        return None;
    }
    let (mean, dir) = fit_tls_line_weighted(span)?;
    let nrm = (-dir.1, dir.0);

    let mut prev_s = -1e9f64;
    let total_s = (b.x - a.x) * dir.0 + (b.y - a.y) * dir.1;
    if total_s < chord * 0.85 {
        return None;
    }
    for &p in span {
        let s = (p.x - a.x) * dir.0 + (p.y - a.y) * dir.1;
        if s < prev_s - 0.85 || s < -0.85 || s > total_s + 0.85 {
            return None;
        }
        prev_s = s;
    }

    let cdir = ((b.x - a.x) / chord, (b.y - a.y) / chord);
    let cnrm = (-cdir.1, cdir.0);

    let mut arc_len = 0.0f64;
    let mut cum = Vec::with_capacity(span.len());
    cum.push(0.0);
    for w in span.windows(2) {
        arc_len += w[0].dist(w[1]);
        cum.push(arc_len);
    }
    if arc_len < 1e-6 || arc_len > chord * 2.2 {
        return None;
    }

    let mut dense: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..(span.len() - 1) {
        let p0 = span[i];
        let p1 = span[i + 1];
        let seg_l = p0.dist(p1);
        let steps = (seg_l / 1.5).ceil().clamp(1.0, 20.0) as usize;
        for st in 0..=steps {
            if i > 0 && st == 0 {
                continue;
            }
            let t = st as f64 / steps as f64;
            let pt = lerp_pt(p0, p1, t);
            let u = (cum[i] + t * seg_l) / arc_len;
            let r_tls = (pt.x - mean.x) * nrm.0 + (pt.y - mean.y) * nrm.1;
            let r_ch = (pt.x - a.x) * cnrm.0 + (pt.y - a.y) * cnrm.1;
            dense.push((u, r_tls, r_ch));
        }
    }

    let mut max_abs_tls = 0.0f64;
    let mut sq_tls = 0.0f64;
    let mut max_abs_ch = 0.0f64;
    let mut mid_sum_ch = 0.0f64;
    let mut mid_cnt = 0usize;
    let mut sign_flips = 0usize;
    let mut prev_sign = 0i8;

    for &(u, rt, rc) in &dense {
        max_abs_tls = max_abs_tls.max(rt.abs());
        sq_tls += rt * rt;
        max_abs_ch = max_abs_ch.max(rc.abs());
        if (0.20..=0.80).contains(&u) {
            mid_sum_ch += rc;
            mid_cnt += 1;
        }
        let sgn = if rt > 0.14 {
            1
        } else if rt < -0.14 {
            -1
        } else {
            0
        };
        if sgn != 0 {
            if prev_sign != 0 && sgn != prev_sign {
                sign_flips += 1;
            }
            prev_sign = sgn;
        }
    }

    let rms_tls = (sq_tls / dense.len().max(1) as f64).sqrt();
    let (max_allowed, rms_allowed) = if chord < 24.0 {
        ((err_tol * 0.80).clamp(0.32, 0.55), 0.34)
    } else {
        (
            (err_tol * 2.35).clamp(0.80, 1.55),
            (err_tol * 1.48).clamp(0.55, 0.98),
        )
    };
    if max_abs_tls > max_allowed || rms_tls > rms_allowed {
        return None;
    }

    if chord < 14.0 && max_abs_tls > 0.55 {
        return None;
    }

    // Curve-vs-noise guard: never collapse real smooth arcs/curves with consistent sagitta.
    let mid_mean_ch = if mid_cnt > 0 {
        mid_sum_ch / mid_cnt as f64
    } else {
        0.0
    };
    if max_abs_ch > 0.36 && mid_mean_ch.abs() > 0.38 && mid_mean_ch.abs() >= 0.40 * max_abs_ch {
        return None;
    }
    if max_abs_tls > 0.42 && chord >= 20.0 && sign_flips < 2 {
        return None;
    }

    // Prevent absorbing the entry/exit transition into a curved corner (e.g. rounded rect)
    // when the interior itself is clean (non-oscillating).
    if sign_flips < 2 || max_abs_tls < 0.45 {
        let tail_samples: Vec<f64> = dense
            .iter()
            .filter(|&&(u, _, _)| u >= 0.82)
            .map(|&(_, rt, _)| rt)
            .collect();
        if tail_samples.len() >= 3 {
            let last = *tail_samples.last().unwrap();
            let first_t = tail_samples[0];
            if last.abs() > 0.45 && last.abs() > first_t.abs() + 0.20 && last * first_t > 0.0 {
                return None;
            }
        }
    }

    Some((mean, dir))
}

fn project_onto_line(p: Point2, origin: Point2, dir: (f64, f64)) -> Point2 {
    let s = (p.x - origin.x) * dir.0 + (p.y - origin.y) * dir.1;
    Point2::new(origin.x + s * dir.0, origin.y + s * dir.1)
}

/// Detect maximal noisy or clean straight runs via orthogonal regression (TLS),
/// preserving real curves (`mid_mean_ch` sagitta guard) and exact open-chain anchors.
fn simplify_noisy_straight_runs_tls(pts: &[Point2], err_tol: f64, closed: bool) -> Vec<Point2> {
    let n = pts.len();
    if n < 4 {
        return pts.to_vec();
    }

    let start_idx = if closed {
        let mut best_i = 0usize;
        let mut best_score = -1.0f64;
        let step = (n / 20).clamp(1, 5);
        for i in 0..n {
            let p_prev = pts[(i + n - step) % n];
            let p_cur = pts[i];
            let p_next = pts[(i + step) % n];
            let l1 = p_cur.dist(p_prev);
            let l2 = p_next.dist(p_cur);
            if l1 < 1e-6 || l2 < 1e-6 {
                continue;
            }
            let cos_t = ((p_cur.x - p_prev.x) * (p_next.x - p_cur.x)
                + (p_cur.y - p_prev.y) * (p_next.y - p_cur.y))
                / (l1 * l2);
            let score = (1.0 - cos_t) * l1.min(l2);
            if score > best_score {
                best_score = score;
                best_i = i;
            }
        }
        best_i
    } else {
        0
    };

    let mut ordered = Vec::with_capacity(if closed { n + 1 } else { n });
    for off in 0..n {
        ordered.push(pts[(start_idx + off) % n]);
    }
    if closed {
        ordered.push(ordered[0]);
    }
    let m = ordered.len();
    let last_target = m - 1;

    struct RunSpec {
        pt: Point2,
        dir: Option<(f64, f64)>,
        origin: Point2,
    }

    let mut out_runs: Vec<RunSpec> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < (if closed { m - 1 } else { m }) {
        if !closed && i == m - 1 {
            out_runs.push(RunSpec {
                pt: ordered[i],
                dir: None,
                origin: ordered[i],
            });
            break;
        }
        let max_j = if closed && i == 0 {
            last_target - 1
        } else {
            last_target
        };
        let mut best: Option<(usize, Point2, (f64, f64))> = None;
        if i + 2 <= max_j {
            let a = ordered[i];
            let mut reach_j = i + 2;
            for j in (i + 2)..=max_j {
                let b = ordered[j];
                let chord = a.dist(b);
                if chord > 1.0 {
                    let mut far = false;
                    for k in (i + 1)..j {
                        if dist_point_to_line(ordered[k], a, b) > 5.0 {
                            far = true;
                            break;
                        }
                    }
                    if far {
                        break;
                    }
                }
                reach_j = j;
            }
            for j in (i + 2..=reach_j).rev() {
                if closed && j == last_target && out_runs.len() < 2 {
                    continue;
                }
                if let Some((mean, dir)) = eval_tls_straight_span(&ordered[i..=j], err_tol) {
                    best = Some((j, mean, dir));
                    break;
                }
            }
        }
        if let Some((j, mean, dir)) = best {
            let p_start = if !closed && i == 0 {
                ordered[0]
            } else {
                project_onto_line(ordered[i], mean, dir)
            };
            out_runs.push(RunSpec {
                pt: p_start,
                dir: Some(dir),
                origin: mean,
            });
            if closed && j == last_target {
                break;
            }
            if !closed && j == last_target {
                out_runs.push(RunSpec {
                    pt: ordered[last_target],
                    dir: None,
                    origin: ordered[last_target],
                });
                break;
            }
            i = j;
        } else {
            out_runs.push(RunSpec {
                pt: ordered[i],
                dir: None,
                origin: ordered[i],
            });
            i += 1;
        }
    }

    if closed && out_runs.len() < 3 {
        return pts.to_vec();
    }

    // Refine corners where two consecutive TLS straight runs meet cleanly.
    let rc = out_runs.len();
    if closed && rc >= 3 {
        for k in 0..rc {
            let prev = (k + rc - 1) % rc;
            if let (Some(d1), Some(d2)) = (out_runs[prev].dir, out_runs[k].dir) {
                let cos_a = d1.0 * d2.0 + d1.1 * d2.1;
                if cos_a <= 0.85 {
                    let denom = d1.0 * d2.1 - d1.1 * d2.0;
                    if denom.abs() > 1e-4 {
                        let o1 = out_runs[prev].origin;
                        let o2 = out_runs[k].origin;
                        let t = ((o2.x - o1.x) * d2.1 - (o2.y - o1.y) * d2.0) / denom;
                        let inter = Point2::new(o1.x + t * d1.0, o1.y + t * d1.1);
                        if inter.dist(out_runs[k].pt) <= 3.5 {
                            out_runs[k].pt = inter;
                        }
                    }
                }
            }
        }
    }

    out_runs.into_iter().map(|r| r.pt).collect()
}
