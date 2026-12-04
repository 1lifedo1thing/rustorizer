use crate::curve_fit::{signed_area, FittedChain, PathSegment};
use crate::smooth::Point2;
use crate::topology::GridPt;

#[derive(Clone, Copy, Debug)]
pub struct CircleFit {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
    pub max_radial_err: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct EllipseFit {
    pub cx: f64,
    pub cy: f64,
    pub rx: f64,
    pub ry: f64,
    pub rotation: f64,
    pub max_err: f64,
}

/// Attempt a Taubin algebraic circle fit on a closed smoothed polygon.
/// Returns `Some(CircleFit)` when the loop matches a full circle within radial tolerance.
fn detect_circle_with_tol(pts: &[Point2], roundness: u8, raw_grid: bool) -> Option<CircleFit> {
    if roundness == 0 || pts.len() < 6 {
        return None;
    }

    let n = pts.len() as f64;
    let (mut mx, mut my) = (0.0, 0.0);
    for p in pts {
        mx += p.x;
        my += p.y;
    }
    mx /= n;
    my /= n;

    let (mut mxx, mut myy, mut mxy, mut mxz, mut myz, mut mzz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let xi = p.x - mx;
        let yi = p.y - my;
        let zi = xi * xi + yi * yi;
        mxx += xi * xi;
        myy += yi * yi;
        mxy += xi * yi;
        mxz += xi * zi;
        myz += yi * zi;
        mzz += zi * zi;
    }
    mxx /= n;
    myy /= n;
    mxy /= n;
    mxz /= n;
    myz /= n;
    mzz /= n;

    let mz = mxx + myy;
    if mz < 1e-6 {
        return None;
    }
    let cov_xy = mxx * myy - mxy * mxy;
    let var_z = mzz - mz * mz;

    let a3 = 4.0 * mz;
    let a2 = -3.0 * mz * mz - mzz;
    let a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz;
    let a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy;
    let a22 = a2 + a2;
    let a33 = a3 + a3 + a3;

    let mut x = 0.0;
    let mut y = a0;
    for _ in 0..16 {
        let dy = a1 + x * (a22 + a33 * x);
        if dy.abs() < 1e-14 {
            break;
        }
        let x_new = x - y / dy;
        if (x_new - x).abs() <= 1e-12 || x_new.abs() > 1e12 {
            x = x_new;
            break;
        }
        let y_new = a0 + x_new * (a1 + x_new * (a2 + x_new * a3));
        if y_new.abs() >= y.abs() {
            break;
        }
        x = x_new;
        y = y_new;
    }

    let det = x * x - x * mz + cov_xy;
    if det.abs() < 1e-12 {
        return None;
    }
    let a = (mxz * (myy - x) - myz * mxy) / det / 2.0;
    let b = (myz * (mxx - x) - mxz * mxy) / det / 2.0;

    let cx = a + mx;
    let cy = b + my;
    let r = (a * a + b * b + mz).sqrt();
    if !r.is_finite() || r < 3.0 {
        return None;
    }

    let max_allowed = if raw_grid {
        if r <= 24.0 {
            1.05
        } else {
            (0.85_f64).max(0.030 * r).min(1.8)
        }
    } else {
        (0.85_f64).max(0.035 * r)
    };
    let rms_allowed = if raw_grid {
        if r <= 24.0 {
            0.55
        } else {
            (0.45_f64).max(0.015 * r).min(0.95)
        }
    } else {
        (0.45_f64).max(0.018 * r)
    };
    let mut max_err = 0.0f64;
    let mut sq_err = 0.0f64;
    let mut angles = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        let p = pts[i];
        let dx = p.x - cx;
        let dy = p.y - cy;
        let dist = (dx * dx + dy * dy).sqrt();
        let err = (dist - r).abs();
        if err > max_allowed {
            return None;
        }
        if err > max_err {
            max_err = err;
        }
        sq_err += err * err;
        angles.push(dy.atan2(dx));

        // Guard against polygons (e.g. hexagons/squares) matching circles only at vertices.
        let p_next = pts[(i + 1) % pts.len()];
        let mid_x = 0.5 * (p.x + p_next.x);
        let mid_y = 0.5 * (p.y + p_next.y);
        let mid_err = ((mid_x - cx).hypot(mid_y - cy) - r).abs();
        let mid_limit = if !raw_grid && r > 12.0 {
            max_allowed.max(0.032 * r)
        } else {
            max_allowed.max(0.065 * r)
        };
        if mid_err > mid_limit {
            return None;
        }
    }
    if (sq_err / n).sqrt() > rms_allowed {
        return None;
    }

    angles.sort_by(|u, v| u.total_cmp(v));
    let mut max_gap = (angles[0] + 2.0 * std::f64::consts::PI) - *angles.last().unwrap();
    for w in angles.windows(2) {
        let gap = w[1] - w[0];
        if gap > max_gap {
            max_gap = gap;
        }
    }
    if max_gap > std::f64::consts::PI / 3.0 {
        return None;
    }

    Some(CircleFit {
        cx,
        cy,
        r,
        max_radial_err: max_err,
    })
}

/// Convert a fitted circle into an exact 4-segment cubic Bézier closed loop (`κ = 0.55228475`).
/// `ccw_screen`: false -> standard clockwise in screen coords (hole), true -> outer boundary.
pub fn circle_to_bezier_chain(c: CircleFit, ccw_screen: bool) -> FittedChain {
    const KAPPA: f64 = 0.5522847498307936;
    let k = KAPPA * c.r;
    let r = c.r;
    let (cx, cy) = (c.cx, c.cy);

    let p_right = Point2::new(cx + r, cy);
    let p_bottom = Point2::new(cx, cy + r);
    let p_left = Point2::new(cx - r, cy);
    let p_top = Point2::new(cx, cy - r);

    let segments = if ccw_screen {
        vec![
            PathSegment::Cubic {
                c1: Point2::new(cx + r, cy - k),
                c2: Point2::new(cx + k, cy - r),
                to: p_top,
            },
            PathSegment::Cubic {
                c1: Point2::new(cx - k, cy - r),
                c2: Point2::new(cx - r, cy - k),
                to: p_left,
            },
            PathSegment::Cubic {
                c1: Point2::new(cx - r, cy + k),
                c2: Point2::new(cx - k, cy + r),
                to: p_bottom,
            },
            PathSegment::Cubic {
                c1: Point2::new(cx + k, cy + r),
                c2: Point2::new(cx + r, cy + k),
                to: p_right,
            },
        ]
    } else {
        vec![
            PathSegment::Cubic {
                c1: Point2::new(cx + r, cy + k),
                c2: Point2::new(cx + k, cy + r),
                to: p_bottom,
            },
            PathSegment::Cubic {
                c1: Point2::new(cx - k, cy + r),
                c2: Point2::new(cx - r, cy + k),
                to: p_left,
            },
            PathSegment::Cubic {
                c1: Point2::new(cx - r, cy - k),
                c2: Point2::new(cx - k, cy - r),
                to: p_top,
            },
            PathSegment::Cubic {
                c1: Point2::new(cx + k, cy - r),
                c2: Point2::new(cx + r, cy - k),
                to: p_right,
            },
        ]
    };

    FittedChain {
        start: p_right,
        segments,
        closed: true,
    }
}

/// Fit a circle or ellipse from precomputed sub-pixel contour points using tighter tolerances.
pub fn detect_primitive_from_pts(pts: &[Point2], roundness: u8) -> Option<FittedChain> {
    if roundness == 0 || pts.len() < 16 {
        return None;
    }
    let ccw_screen = signed_area(pts) < 0.0;
    if let Some(c) = detect_circle_with_tol(pts, roundness, false) {
        return Some(circle_to_bezier_chain(c, ccw_screen));
    }
    if let Some(e) = detect_ellipse_with_tol(pts, roundness, false) {
        return Some(ellipse_to_bezier_chain(e, ccw_screen));
    }
    None
}

/// Fit a circle or ellipse directly from an unsmoothed pixel boundary chain (`GridPt`),
/// recovering small blurry raster ovals/circles that corridor smoothing collapses into pentagons.
pub fn detect_primitive_from_raw(raw_pts: &[GridPt], roundness: u8) -> Option<FittedChain> {
    if roundness == 0 || raw_pts.len() < 16 {
        return None;
    }
    let pts: Vec<Point2> = raw_pts
        .iter()
        .map(|p| Point2::new(p.x as f64, p.y as f64))
        .collect();
    let ccw_screen = signed_area(&pts) < 0.0;

    if let Some(c) = detect_circle_with_tol(&pts, roundness, true) {
        return Some(circle_to_bezier_chain(c, ccw_screen));
    }
    if let Some(e) = detect_ellipse_with_tol(&pts, roundness, true) {
        return Some(ellipse_to_bezier_chain(e, ccw_screen));
    }
    None
}

pub fn detect_circle(pts: &[Point2], roundness: u8) -> Option<CircleFit> {
    detect_circle_with_tol(pts, roundness, false)
}

pub fn detect_ellipse(pts: &[Point2], roundness: u8) -> Option<EllipseFit> {
    detect_ellipse_with_tol(pts, roundness, false)
}

fn detect_ellipse_with_tol(pts: &[Point2], roundness: u8, raw_grid: bool) -> Option<EllipseFit> {
    if roundness == 0 || pts.len() < 6 {
        return None;
    }
    let area = signed_area(pts);
    if area.abs() < 24.0 {
        return None;
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    let mut ixx = 0.0;
    let mut iyy = 0.0;
    let mut ixy = 0.0;
    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let cr = a.x * b.y - b.x * a.y;
        cx += (a.x + b.x) * cr;
        cy += (a.y + b.y) * cr;
        ixx += (a.x * a.x + a.x * b.x + b.x * b.x) * cr;
        iyy += (a.y * a.y + a.y * b.y + b.y * b.y) * cr;
        ixy += (a.x * b.y + 2.0 * a.x * a.y + 2.0 * b.x * b.y + b.x * a.y) * cr;
    }
    cx /= 6.0 * area;
    cy /= 6.0 * area;
    let cxx = ixx / 12.0 / area - cx * cx;
    let cyy = iyy / 12.0 / area - cy * cy;
    let cxy = ixy / 24.0 / area - cx * cy;
    if !(cxx.is_finite() && cyy.is_finite() && cxy.is_finite()) {
        return None;
    }

    let half_trace = (cxx + cyy) * 0.5;
    let det = cxx * cyy - cxy * cxy;
    let gap_sq = half_trace * half_trace - det;
    if gap_sq < 0.0 {
        return None;
    }
    let gap = gap_sq.sqrt();
    let l_maj = half_trace + gap;
    let l_min = half_trace - gap;
    if l_min <= 1e-9 {
        return None;
    }
    let rx = 2.0 * l_maj.sqrt();
    let ry = 2.0 * l_min.sqrt();
    if !rx.is_finite() || !ry.is_finite() || ry < 3.0 || rx / ry <= 1.03 {
        return None;
    }

    let rotation = if cxy.abs() > 1e-12 {
        (l_maj - cxx).atan2(cxy)
    } else if cxx >= cyy {
        0.0
    } else {
        std::f64::consts::FRAC_PI_2
    };
    let (sin, cos) = rotation.sin_cos();
    let max_allowed = if raw_grid {
        if rx <= 24.0 {
            1.05
        } else {
            (0.58_f64).max(0.026 * rx).min(1.6)
        }
    } else if n < 10 {
        (0.75_f64).max(0.045 * rx)
    } else {
        (0.58_f64).max(0.032 * rx)
    };
    let rms_allowed = if raw_grid {
        if rx <= 24.0 {
            0.56
        } else {
            (0.42_f64).max(0.016 * rx).min(0.85)
        }
    } else {
        (0.42_f64).max(0.022 * rx)
    };
    let mut max_err = 0.0f64;
    let mut sq_err = 0.0f64;
    let mut angles = Vec::with_capacity(n);

    let ellipse_err = |p: Point2| -> Option<(f64, f64, f64)> {
        let ox = p.x - cx;
        let oy = p.y - cy;
        let lx = ox * cos + oy * sin;
        let ly = -ox * sin + oy * cos;
        let val = (lx / rx).powi(2) + (ly / ry).powi(2) - 1.0;
        let gx = 2.0 * lx / (rx * rx);
        let gy = 2.0 * ly / (ry * ry);
        let glen = (gx * gx + gy * gy).sqrt();
        if glen < 1e-12 {
            return None;
        }
        Some(((val / glen).abs(), lx, ly))
    };

    for i in 0..n {
        let p = pts[i];
        let (err, lx, ly) = ellipse_err(p)?;
        if err > max_allowed {
            return None;
        }
        if err > max_err {
            max_err = err;
        }
        sq_err += err * err;
        angles.push((ly / ry).atan2(lx / rx));

        // Verify chord midpoints stay on the ellipse so polygons/chamfered rects are never fitted.
        let p_next = pts[(i + 1) % n];
        let mid = Point2::new(0.5 * (p.x + p_next.x), 0.5 * (p.y + p_next.y));
        let (mid_err, mlx, mly) = ellipse_err(mid)?;
        let local_scale = ((mlx / rx).abs() * rx).hypot((mly / ry).abs() * ry).max(ry);
        if mid_err > max_allowed.max(0.065 * local_scale) {
            return None;
        }
    }
    if (sq_err / n as f64).sqrt() > rms_allowed {
        return None;
    }

    angles.sort_by(|u, v| u.total_cmp(v));
    let mut max_gap = (angles[0] + std::f64::consts::TAU) - *angles.last().unwrap();
    for w in angles.windows(2) {
        let gap = w[1] - w[0];
        if gap > max_gap {
            max_gap = gap;
        }
    }
    if max_gap > std::f64::consts::FRAC_PI_3 {
        return None;
    }

    Some(EllipseFit {
        cx,
        cy,
        rx,
        ry,
        rotation,
        max_err,
    })
}

pub fn ellipse_to_bezier_chain(e: EllipseFit, ccw_screen: bool) -> FittedChain {
    const KAPPA: f64 = 0.5522847498307936;
    let (sin, cos) = e.rotation.sin_cos();
    let to_world = |lx: f64, ly: f64| -> Point2 {
        Point2::new(e.cx + lx * cos - ly * sin, e.cy + lx * sin + ly * cos)
    };
    let rx = e.rx;
    let ry = e.ry;
    let kx = KAPPA * rx;
    let ky = KAPPA * ry;

    let p_right = to_world(rx, 0.0);
    let p_bottom = to_world(0.0, ry);
    let p_left = to_world(-rx, 0.0);
    let p_top = to_world(0.0, -ry);

    let segments = if ccw_screen {
        vec![
            PathSegment::Cubic { c1: to_world(rx, -ky), c2: to_world(kx, -ry), to: p_top },
            PathSegment::Cubic { c1: to_world(-kx, -ry), c2: to_world(-rx, -ky), to: p_left },
            PathSegment::Cubic { c1: to_world(-rx, ky), c2: to_world(-kx, ry), to: p_bottom },
            PathSegment::Cubic { c1: to_world(kx, ry), c2: to_world(rx, ky), to: p_right },
        ]
    } else {
        vec![
            PathSegment::Cubic { c1: to_world(rx, ky), c2: to_world(kx, ry), to: p_bottom },
            PathSegment::Cubic { c1: to_world(-kx, ry), c2: to_world(-rx, ky), to: p_left },
            PathSegment::Cubic { c1: to_world(-rx, -ky), c2: to_world(-kx, -ry), to: p_top },
            PathSegment::Cubic { c1: to_world(kx, -ry), c2: to_world(rx, -ky), to: p_right },
        ]
    };

    FittedChain {
        start: p_right,
        segments,
        closed: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taubin_recovers_circle_accurately() {
        let mut pts = Vec::new();
        for i in 0..36 {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / 36.0;
            pts.push(Point2::new(50.0 + 25.0 * th.cos(), 60.0 + 25.0 * th.sin()));
        }
        let fit = detect_circle(&pts, 5).expect("expected circle detection");
        assert!((fit.cx - 50.0).abs() < 1e-3);
        assert!((fit.cy - 60.0).abs() < 1e-3);
        assert!((fit.r - 25.0).abs() < 1e-3);
    }

    #[test]
    fn moment_recovers_rotated_ellipse_accurately() {
        let rot = 0.52f64;
        let (sin, cos) = rot.sin_cos();
        let (rx, ry) = (36.0, 18.0);
        let mut pts = Vec::new();
        for i in 0..48 {
            let th = std::f64::consts::TAU * (i as f64) / 48.0;
            let lx = rx * th.cos();
            let ly = ry * th.sin();
            pts.push(Point2::new(60.0 + lx * cos - ly * sin, 50.0 + lx * sin + ly * cos));
        }
        let fit = detect_ellipse(&pts, 5).expect("expected ellipse detection");
        assert!((fit.cx - 60.0).abs() < 0.25);
        assert!((fit.cy - 50.0).abs() < 0.25);
        assert!((fit.rx - 36.0).abs() < 0.35);
        assert!((fit.ry - 18.0).abs() < 0.35);
    }
}
