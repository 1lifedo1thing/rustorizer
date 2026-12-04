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


use super::line_trace::{
    collapse_blunted_straight_corners, collapse_collinear_straight_runs,
    collapse_short_corner_chamfers, is_monotonic_arc_bow, simplify_noisy_straight_runs_tls,
    straighten_chain, try_fit_clean_polygon, turn_angle_arc,
};

#[inline]
pub(crate) fn lerp_pt(a: Point2, b: Point2, t: f64) -> Point2 {
    Point2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

#[inline]
pub(crate) fn dist_point_to_line(p: Point2, a: Point2, b: Point2) -> f64 {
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
    let mut mids_exit = Vec::with_capacity(n);
    let mut mids_entry = Vec::with_capacity(n);
    for i in 0..n {
        let p_prev = pts[(i + n - 1) % n];
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let p_after = pts[(i + 2) % n];
        let len = a.dist(b);
        let prev_len = a.dist(p_prev);
        let next_len = b.dist(p_after);
        let mut t_start = 0.5 * len;
        let mut t_end = 0.5 * len;
        if len >= 14.0 {
            if prev_len < 0.45 * len {
                t_start = t_start.min((prev_len * 1.15).clamp(2.0, 16.5));
            }
            if next_len < 0.45 * len {
                t_end = t_end.min((next_len * 1.15).clamp(2.0, 16.5));
            }
            if t_start + t_end > len {
                let s = 0.5 * len;
                t_start = s;
                t_end = s;
            }
        }
        let u0 = if len > 1e-9 { t_start / len } else { 0.5 };
        let u1 = if len > 1e-9 { (len - t_end) / len } else { 0.5 };
        mids_exit.push(lerp_pt(a, b, u0));
        mids_entry.push(lerp_pt(a, b, u1));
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

    let signed_turn_at = |k: usize| -> f64 {
        let a = pts[(k + n - 1) % n];
        let b = pts[k];
        let c = pts[(k + 1) % n];
        let ax = b.x - a.x;
        let ay = b.y - a.y;
        let bx = c.x - b.x;
        let by = c.y - b.y;
        (ax * by - ay * bx).atan2(ax * bx + ay * by)
    };

    for i in 0..n {
        let p_prev = pts[(i + n - 1) % n];
        let p_cur = pts[i];
        let p_next = pts[(i + 1) % n];
        let m_prev = mids_entry[(i + n - 1) % n];
        let m_next = mids_exit[i];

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
        let cur_turn = signed_turn_at(i);
        let prev_turn = signed_turn_at((i + n - 1) % n);
        let next_turn = signed_turn_at((i + 1) % n);
        let smooth_curve_neighbor = cos_turn >= 0.34
            && ((cur_turn * prev_turn > 0.0 && prev_turn.abs() >= 0.17)
                || (cur_turn * next_turn > 0.0 && next_turn.abs() >= 0.17));

        let long_sharp = l1.min(l2) >= 14.0 && cos_turn < 0.25;
        let short_smooth_fillet = (l1.min(l2) < 16.0 && cos_turn > 0.35) || smooth_curve_neighbor;
        let mut scale_corner = false;
        let mut arc_like = smooth_curve_neighbor;
        let probe_d = (l1.min(l2) * 0.48).clamp(scale_d.max(1.5), 14.0);
        if probe_d > 0.2 && perim > probe_d * 4.2 && !short_smooth_fillet {
            let ang_s = turn_angle_arc(pts, &cum, perim, cum[i], probe_d);
            let ang_l = turn_angle_arc(pts, &cum, perim, cum[i], probe_d * 2.0);
            let ratio = if ang_l > 1e-6 { ang_s / ang_l } else { 1.0 };
            if ang_s >= 0.48 && ratio >= 0.78 {
                scale_corner = true;
            } else if cos_turn > 0.20 && ratio < 0.74 {
                arc_like = true;
            }
        }
        let obtuse_poly_corner =
            l1.min(l2) >= 26.0 && cos_turn < 0.88 && !arc_like && (cos_turn < 0.50 || scale_corner);
        let thin_bar_corner = cos_turn.abs() <= 0.15
            && l1 >= 1.0
            && l2 >= 1.0
            && l1.max(l2) >= 6.0
            && ((l1 <= 2.5 && prev_turn * cur_turn > 0.0 && prev_turn.abs() >= 1.2)
                || (l2 <= 2.5 && next_turn * cur_turn > 0.0 && next_turn.abs() >= 1.2));
        let alpha_corner = alpha >= alpha_max
            && !short_smooth_fillet
            && !arc_like
            && (l1.min(l2) <= 4.5 || cos_turn < 0.25 || scale_corner);

        if long_sharp || obtuse_poly_corner || scale_corner || alpha_corner || thin_bar_corner {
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
        if m_next.dist(mids_entry[i]) > 1e-4 {
            pieces.push(Piece {
                seg: PathSegment::Line { to: mids_entry[i] },
                is_corner: false,
            });
        }
    }

    // Rotate so start sits on a sharp corner if one exists (keeps straight rectangle edges intact).
    let mut start_pt = mids_entry[n - 1];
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

    let has_long_straight = (0..n).any(|i| pts[i].dist(pts[(i + 1) % n]) >= 14.0);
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
    let mut mids_exit = Vec::with_capacity(n - 1);
    let mut mids_entry = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let a = pts[i];
        let b = pts[i + 1];
        let len = a.dist(b);
        let mut t_start = 0.5 * len;
        let mut t_end = 0.5 * len;
        if len >= 14.0 {
            if i > 0 {
                let pl = a.dist(pts[i - 1]);
                if pl < 0.45 * len {
                    t_start = t_start.min((pl * 1.15).clamp(2.0, 16.5));
                }
            }
            if i + 2 < n {
                let nl = b.dist(pts[i + 2]);
                if nl < 0.45 * len {
                    t_end = t_end.min((nl * 1.15).clamp(2.0, 16.5));
                }
            }
            if t_start + t_end > len {
                let s = 0.5 * len;
                t_start = s;
                t_end = s;
            }
        }
        let u0 = if len > 1e-9 { t_start / len } else { 0.5 };
        let u1 = if len > 1e-9 { (len - t_end) / len } else { 0.5 };
        mids_exit.push(lerp_pt(a, b, u0));
        mids_entry.push(lerp_pt(a, b, u1));
    }

    let mut segs: Vec<PathSegment> = Vec::with_capacity(n * 2);
    let mut prev_pt = pts[0];
    let mut start_smooth = false;
    if n >= 3 && pts[0].dist(pts[1]) < 16.0 {
        let d0 = pts[1].dist(pts[0]);
        let d1 = pts[2].dist(pts[1]);
        if d0 > 1e-6 && d1 > 1e-6 {
            let cos0 = ((pts[1].x - pts[0].x) * (pts[2].x - pts[1].x)
                + (pts[1].y - pts[0].y) * (pts[2].y - pts[1].y))
                / (d0 * d1);
            if cos0 > 0.34 {
                start_smooth = true;
            }
        }
    }
    if !start_smooth && prev_pt.dist(mids_entry[0]) > 1e-6 {
        segs.push(PathSegment::Line { to: mids_entry[0] });
        prev_pt = mids_entry[0];
    }

    for i in 1..(n - 1) {
        let p_prev = pts[i - 1];
        let p_cur = pts[i];
        let p_next = pts[i + 1];
        let m_prev = if i == 1 && start_smooth { pts[0] } else { mids_entry[i - 1] };
        let is_last_smooth = i == n - 2
            && n >= 3
            && p_next.dist(p_cur) < 16.0
            && {
                let d0 = p_cur.dist(p_prev);
                let d1 = p_next.dist(p_cur);
                d0 > 1e-6
                    && d1 > 1e-6
                    && ((p_cur.x - p_prev.x) * (p_next.x - p_cur.x)
                        + (p_cur.y - p_prev.y) * (p_next.y - p_cur.y))
                        / (d0 * d1)
                        > 0.34
            };
        let m_next = if is_last_smooth { p_next } else { mids_exit[i] };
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
        let long_sharp = (l1.min(l2) >= 14.0 && cos_turn < 0.25)
            || (l1.min(l2) >= 28.0 && cos_turn < 0.65);
        let short_smooth_fillet = l1.min(l2) < 16.0 && cos_turn > 0.35;
        let alpha_corner =
            alpha >= alpha_max && !short_smooth_fillet && (l1.min(l2) <= 4.5 || cos_turn < 0.25);

        if long_sharp || alpha_corner {
            if i == 1 && start_smooth && prev_pt.dist(mids_entry[0]) > 1e-6 {
                segs.push(PathSegment::Line { to: mids_entry[0] });
                prev_pt = mids_entry[0];
            }
            if prev_pt.dist(p_cur) > 1e-6 {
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
        if !is_last_smooth && m_next.dist(mids_entry[i]) > 1e-4 {
            segs.push(PathSegment::Line { to: mids_entry[i] });
            prev_pt = mids_entry[i];
        }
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
                let mut j = i;
                while j < segs.len() && matches!(segs[j], PathSegment::Cubic { .. }) {
                    j += 1;
                }
                out.extend(merge_cubic_run(cur_start, &segs[i..j], err_tol));
                if let PathSegment::Cubic { to, .. } = segs[j - 1] {
                    cur_start = to;
                }
                i = j;
            }
        }
    }

    out
}

/// Refit a run of G1-joined cubics with fewer cubics, never exceeding `err_tol`.
/// If the whole run cannot be fitted within tolerance it is split in half and each half
/// is tried again; otherwise the original segments are kept.
fn merge_cubic_run(start: Point2, run: &[PathSegment], err_tol: f64) -> Vec<PathSegment> {
    if run.len() == 1 {
        return vec![run[0]];
    }
    let mut samples = vec![start];
    let mut t_start_dir = (0.0, 0.0);
    let mut t_end_dir = (0.0, 0.0);
    let mut p0 = start;
    for (k, seg) in run.iter().enumerate() {
        if let PathSegment::Cubic { c1, c2, to } = *seg {
            if k == 0 {
                t_start_dir = normalize(c1.x - p0.x, c1.y - p0.y);
            }
            t_end_dir = normalize(c2.x - to.x, c2.y - to.y);
            for step in 1..=6 {
                samples.push(evaluate_bezier(p0, c1, c2, to, step as f64 / 6.0));
            }
            p0 = to;
        }
    }
    let mut fitted = Vec::new();
    let ok = fit_cubic_subchain(&samples, t_start_dir, t_end_dir, err_tol, 0, &mut fitted);
    if ok {
        return if fitted.len() < run.len() { fitted } else { run.to_vec() };
    }
    if run.len() >= 4 {
        let mid = run.len() / 2;
        let mid_pt = match run[mid - 1] {
            PathSegment::Line { to } | PathSegment::Cubic { to, .. } => to,
        };
        let mut v = merge_cubic_run(start, &run[..mid], err_tol);
        v.extend(merge_cubic_run(mid_pt, &run[mid..], err_tol));
        return v;
    }
    run.to_vec()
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


pub(crate) fn evaluate_bezier(p0: Point2, p1: Point2, p2: Point2, p3: Point2, u: f64) -> Point2 {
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
) -> bool {
    let n = pts.len();
    if n < 2 {
        return true;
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
        return true;
    }

    let mut u = vec![0.0; n];
    for i in 1..n {
        u[i] = u[i - 1] + pts[i - 1].dist(pts[i]);
    }
    let total = u[n - 1];
    if total < 1e-9 {
        return true;
    }
    for val in &mut u {
        *val /= total;
    }

    let (mut p0, mut p1, mut p2, mut p3) = generate_cubic(pts, &u, t_left, t_right);
    let (mut err, mut split) = max_fit_error(p0, p1, p2, p3, pts, &u);

    if err > err_tol && err < err_tol * 12.0 {
        for _ in 0..4 {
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
        // Hitting the depth limit with a bad fit used to be accepted silently, which could
        // turn a long run of curves (e.g. a gear outline) into one huge, wrong Bezier.
        return err <= err_tol;
    }

    let split_idx = split.clamp(1, n - 2);
    let t_mid_backward = normalize(pts[split_idx - 1].x - pts[split_idx + 1].x, pts[split_idx - 1].y - pts[split_idx + 1].y);
    let t_mid_forward = (-t_mid_backward.0, -t_mid_backward.1);

    let left_ok = fit_cubic_subchain(&pts[..=split_idx], t_left, t_mid_backward, err_tol, depth + 1, out);
    let right_ok = fit_cubic_subchain(&pts[split_idx..], t_mid_forward, t_right, err_tol, depth + 1, out);
    left_ok && right_ok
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
    let _ = fit_cubic_subchain(&dense, t_seam, (-t_seam.0, -t_seam.1), err_tol, 0, &mut segs);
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
        let both_corners = breaks[bi].1 && breaks[(bi + 1) % sc].1;
        let dir = if sp.len() == 2 {
            if both_corners || sp[0].dist(sp[1]) >= 24.0_f64.max(perim * 0.08) {
                let d = normalize(sp[1].x - sp[0].x, sp[1].y - sp[0].y);
                (d != (0.0, 0.0)).then_some(d)
            } else {
                None
            }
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
            let _ = fit_cubic_subchain(&dense, t_start, t_end, err_tol, 0, &mut segs);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A closed run of many G1-joined cubics (a wavy ring, like the teeth of a gear drawn with
    /// smooth curves) must be merged without ever straying from the original outline.
    /// Regression: `fit_cubic_subchain` used to accept a bad fit at its recursion limit, which
    /// produced one huge Bezier across dozens of teeth.
    #[test]
    fn merging_long_closed_cubic_run_stays_on_the_outline() {
        let waves = 34usize;
        let per_wave = 5usize;
        let n = waves * per_wave;
        let r = |th: f64| 400.0 + 28.0 * (th * waves as f64).sin();
        let pt = |k: usize| {
            let th = k as f64 / n as f64 * std::f64::consts::TAU;
            Point2::new(480.0 + r(th) * th.cos(), 480.0 + r(th) * th.sin())
        };
        // Catmull-Rom style cubics through the sample points (G1 at every joint).
        let mut segs = Vec::new();
        for k in 0..n {
            let (p0, p1, p2, p3) = (pt((k + n - 1) % n), pt(k), pt((k + 1) % n), pt((k + 2) % n));
            let c1 = Point2::new(p1.x + (p2.x - p0.x) / 6.0, p1.y + (p2.y - p0.y) / 6.0);
            let c2 = Point2::new(p2.x - (p3.x - p1.x) / 6.0, p2.y - (p3.y - p1.y) / 6.0);
            segs.push(PathSegment::Cubic { c1, c2, to: p2 });
        }
        let start = pt(0);
        let mut dense = Vec::new();
        let mut p = start;
        for s in &segs {
            if let PathSegment::Cubic { c1, c2, to } = *s {
                for step in 0..6 {
                    dense.push(evaluate_bezier(p, c1, c2, to, step as f64 / 6.0));
                }
                p = to;
            }
        }
        let merged = merge_smooth_cubics(start, &segs, true, 0.65);
        let chain = FittedChain { start, segments: merged, closed: true };
        let worst = chain_max_dist_to_poly(&chain, &dense);
        assert!(worst < 1.0, "merged curve strays {worst:.1}px from the outline");
    }
}
