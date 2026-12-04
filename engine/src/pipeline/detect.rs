use image::RgbaImage;
use serde::{Deserialize, Serialize};

use crate::color::{build_5bit_histogram, ciede2000, Lab, Rgb8};
use crate::config::{DeAntialiasing, GradientFit, Model, VectorizeConfig};

/// High-level image category inferred before preprocessing and vectorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageCategory {
    SimpleShapes,
    Screenshot,
    LineArt,
    Gradient,
    MeshGradient,
    MixedFlatAndGradient,
    Illustration,
    Photo,
}

/// Quantitative features extracted quickly across the raw image and spatial tiles.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ImageMetrics {
    pub width: u32,
    pub height: u32,
    pub opaque_frac: f32,
    pub strict_flat_frac: f32,
    pub flat_area_frac: f32,
    pub smooth_grad_1px_frac: f32,
    pub smooth_grad_4px_frac: f32,
    pub edge_density: f32,
    pub axis_edge_ratio: f32,
    pub bg_coverage: f32,
    pub median_stroke_width: f32,
    pub thin_stroke_frac: f32,
    pub unique_5bit_buckets: usize,
    pub major_lab_peaks: usize,
    pub chromatic_peaks: usize,
    pub mean_chroma: f32,
    pub luma_range: f32,
    pub gradient_tile_frac: f32,
    pub flat_tile_frac: f32,
    pub multi_angle_divergence: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKind {
    Empty,
    Flat,
    Gradient,
    EdgeOrLine,
    Textured,
}

/// Coarse spatial region map separating flat areas from continuous gradient fills.
#[derive(Clone, Debug)]
pub struct RegionTileGrid {
    pub img_w: u32,
    pub img_h: u32,
    pub cols: usize,
    pub rows: usize,
    pub tile_w: usize,
    pub tile_h: usize,
    pub kinds: Vec<TileKind>,
}

impl RegionTileGrid {
    pub fn has_gradient_tiles(&self) -> bool {
        self.kinds.iter().any(|&k| k == TileKind::Gradient)
    }

    pub fn is_gradient_pixel(&self, x: u32, y: u32) -> bool {
        if self.cols == 0 || self.rows == 0 || self.tile_w == 0 || self.tile_h == 0 {
            return false;
        }
        let tx = ((x as usize) / self.tile_w).min(self.cols - 1);
        let ty = ((y as usize) / self.tile_h).min(self.rows - 1);
        self.kinds[ty * self.cols + tx] == TileKind::Gradient
    }
}

/// Complete pre-trace image detection result.
#[derive(Clone, Debug)]
pub struct ImageDetection {
    pub category: ImageCategory,
    pub confidence: f32,
    pub uncertain_alternative: Option<ImageCategory>,
    pub metrics: ImageMetrics,
    pub tiles: RegionTileGrid,
}

/// Analyze raw RGBA pixels (fast stride-sampled global + spatial tile features) before tracing.
pub fn analyze_image(img: &RgbaImage, cfg: &VectorizeConfig) -> ImageDetection {
    analyze_buffer(img.as_raw(), img.width(), img.height(), cfg)
}

/// Analyze an arbitrary RGBA buffer (`rgba` of `w * h * 4` bytes) with alpha mask threshold.
pub fn analyze_buffer(rgba: &[u8], w: u32, h: u32, cfg: &VectorizeConfig) -> ImageDetection {
    let n = (w * h) as usize;
    let mut opaque = vec![false; n];
    let mut opaque_cnt = 0usize;
    for i in 0..n {
        if rgba[i * 4 + 3] >= cfg.alpha_threshold {
            opaque[i] = true;
            opaque_cnt += 1;
        }
    }
    analyze_rgba_with_opaque(rgba, &opaque, w, h, opaque_cnt as u32)
}

pub(crate) fn analyze_rgba_with_opaque(
    rgba: &[u8],
    opaque: &[bool],
    w: u32,
    h: u32,
    total_opaque: u32,
) -> ImageDetection {
    let wi = w as usize;
    let hi = h as usize;
    let n = wi * hi;
    let empty_tiles = RegionTileGrid {
        img_w: w,
        img_h: h,
        cols: 0,
        rows: 0,
        tile_w: 1,
        tile_h: 1,
        kinds: Vec::new(),
    };
    if wi < 4 || hi < 4 || total_opaque == 0 {
        return ImageDetection {
            category: ImageCategory::SimpleShapes,
            confidence: 0.9,
            uncertain_alternative: None,
            metrics: ImageMetrics {
                width: w,
                height: h,
                ..Default::default()
            },
            tiles: empty_tiles,
        };
    }

    let mut buckets = build_5bit_histogram(rgba, opaque);
    buckets.sort_by(|a, b| b.count.cmp(&a.count));

    let opaque_frac = total_opaque as f32 / n.max(1) as f32;
    let transparent_bg = opaque_frac <= 0.55;
    let bg_color = buckets.first().map_or(Rgb8::WHITE, |b| b.mode_color);
    let bg_cnt = buckets.first().map_or(0, |b| b.count);
    let bg_coverage = if transparent_bg {
        1.0 - opaque_frac
    } else {
        bg_cnt as f32 / total_opaque.max(1) as f32
    };

    let min_peak_cnt = (total_opaque / 450).max(10);
    let mut major_peaks: Vec<(Lab, f32)> = Vec::new();
    let mut chroma_sum = 0.0f64;
    let mut chroma_w = 0u64;
    let mut min_l = 100.0f32;
    let mut max_l = 0.0f32;
    for b in &buckets {
        let c = (b.lab.a * b.lab.a + b.lab.b * b.lab.b).sqrt();
        chroma_sum += c as f64 * b.count as f64;
        chroma_w += b.count as u64;
        min_l = min_l.min(b.lab.l);
        max_l = max_l.max(b.lab.l);
        if b.count >= min_peak_cnt
            && major_peaks.len() < 16
            && major_peaks
                .iter()
                .all(|&(pl, _)| ciede2000(b.lab, pl) > 6.5)
        {
            major_peaks.push((b.lab, c));
        }
    }
    let chromatic_peaks = major_peaks.iter().filter(|&&(_, c)| c >= 14.0).count();
    let mean_chroma = (chroma_sum / chroma_w.max(1) as f64) as f32;
    let luma_range = (max_l - min_l).max(0.0);

    // Coarse spatial tile grid (8x8 down to 4x4 on small canvases).
    let cols = if wi < 64 { 3 } else if wi < 128 { 5 } else { 8 };
    let rows = if hi < 64 { 3 } else if hi < 128 { 5 } else { 8 };
    let tile_w = (wi + cols - 1) / cols;
    let tile_h = (hi + rows - 1) / rows;
    let num_tiles = cols * rows;

    #[derive(Clone, Default)]
    struct TileStats {
        samples: u32,
        strict_flat: u32,
        near_flat: u32,
        grad1: u32,
        grad4: u32,
        hard_edges: u32,
        sxx: f64,
        sxy: f64,
        syy: f64,
        sx_l: f64,
        sy_l: f64,
        sx: f64,
        sy: f64,
        sl: f64,
        min_c: [i32; 3],
        max_c: [i32; 3],
    }

    let mut tstats = vec![
        TileStats {
            min_c: [255, 255, 255],
            max_c: [0, 0, 0],
            ..Default::default()
        };
        num_tiles
    ];

    let step = if n > 900_000 {
        3usize
    } else if n > 200_000 {
        2usize
    } else {
        1usize
    };

    let rgb_at = |x: usize, y: usize| -> [i32; 3] {
        let off = (y * wi + x) * 4;
        [rgba[off] as i32, rgba[off + 1] as i32, rgba[off + 2] as i32]
    };
    let chan_max = |a: [i32; 3], b: [i32; 3]| -> i32 {
        (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())
    };
    let luma_i = |c: [i32; 3]| -> f64 { 0.299 * c[0] as f64 + 0.587 * c[1] as f64 + 0.114 * c[2] as f64 };

    let mut sampled = 0u32;
    let mut strict_flat = 0u32;
    let mut near_flat = 0u32;
    let mut grad1_total = 0u32;
    let mut grad4_total = 0u32;
    let mut hard_edges_total = 0u32;
    let mut axis_edges = 0u32;
    let mut diag_edges = 0u32;

    if wi >= 5 && hi >= 5 {
        for y in (2..(hi - 2)).step_by(step) {
            let ty = (y / tile_h).min(rows - 1);
            for x in (2..(wi - 2)).step_by(step) {
                let idx = y * wi + x;
                if !opaque[idx]
                    || !opaque[idx - 1]
                    || !opaque[idx + 1]
                    || !opaque[idx - wi]
                    || !opaque[idx + wi]
                {
                    continue;
                }
                let tx = (x / tile_w).min(cols - 1);
                let ti = ty * cols + tx;
                let ts = &mut tstats[ti];

                let c = rgb_at(x, y);
                let l = rgb_at(x - 1, y);
                let r = rgb_at(x + 1, y);
                let u = rgb_at(x, y - 1);
                let d = rgb_at(x, y + 1);

                let dx_max = chan_max(c, l).max(chan_max(c, r));
                let dy_max = chan_max(c, u).max(chan_max(c, d));
                let max_d = dx_max.max(dy_max);

                sampled += 1;
                ts.samples += 1;
                for ch in 0..3 {
                    ts.min_c[ch] = ts.min_c[ch].min(c[ch]);
                    ts.max_c[ch] = ts.max_c[ch].max(c[ch]);
                }
                let fx = x as f64;
                let fy = y as f64;
                let fl = luma_i(c);
                ts.sx += fx;
                ts.sy += fy;
                ts.sl += fl;
                ts.sxx += fx * fx;
                ts.sxy += fx * fy;
                ts.syy += fy * fy;
                ts.sx_l += fx * fl;
                ts.sy_l += fy * fl;

                if max_d <= 1 {
                    strict_flat += 1;
                    near_flat += 1;
                    ts.strict_flat += 1;
                    ts.near_flat += 1;
                } else if max_d <= 10 {
                    near_flat += 1;
                    ts.near_flat += 1;

                    let l2 = rgb_at(x - 2, y);
                    let r2 = rgb_at(x + 2, y);
                    let u2 = rgb_at(x, y - 2);
                    let d2 = rgb_at(x, y + 2);
                    let mono5 = |p2: [i32; 3], p1: [i32; 3], mid: [i32; 3], n1: [i32; 3], n2: [i32; 3]| -> bool {
                        for ch in 0..3 {
                            let d_a = p1[ch] - p2[ch];
                            let d_b = mid[ch] - p1[ch];
                            let d_c = n1[ch] - mid[ch];
                            let d_d = n2[ch] - n1[ch];
                            if d_b.abs() >= 1
                                && d_c.abs() >= 1
                                && d_a * d_b > 0
                                && d_b * d_c > 0
                                && d_c * d_d > 0
                                && (d_a.abs() + d_b.abs() + d_c.abs() + d_d.abs()) <= 36
                            {
                                return true;
                            }
                        }
                        false
                    };
                    if (opaque[idx - 2] && opaque[idx + 2] && mono5(l2, l, c, r, r2))
                        || (opaque[idx - 2 * wi] && opaque[idx + 2 * wi] && mono5(u2, u, c, d, d2))
                    {
                        grad1_total += 1;
                        ts.grad1 += 1;
                    }
                } else if max_d >= 28 {
                    hard_edges_total += 1;
                    ts.hard_edges += 1;
                    let ul = rgb_at(x - 1, y - 1);
                    let ur = rgb_at(x + 1, y - 1);
                    let pure_h = dx_max <= 3 && dy_max >= 28;
                    let pure_v = dy_max <= 3 && dx_max >= 28;
                    if pure_h || pure_v {
                        axis_edges += 1;
                    } else if chan_max(c, ul) >= 24 || chan_max(c, ur) >= 24 {
                        diag_edges += 1;
                    }
                }

                // Spaced 4px and scale-adaptive multi-span monotonic gradient tests detect both steep
                // small-canvas ramps and subtle wide-canvas ramps (e.g. 1200px logos) without firing
                // on sharp step edges or discrete flat stripes.
                let mut hit_grad4 = false;
                if x >= 6 && x + 6 < wi && y >= 6 && y + 6 < hi {
                    let s4_mono = |a: [i32; 3], b: [i32; 3], c0: [i32; 3], d0: [i32; 3]| -> bool {
                        for ch in 0..3 {
                            let s1 = b[ch] - a[ch];
                            let s2 = c0[ch] - b[ch];
                            let s3 = d0[ch] - c0[ch];
                            if s1.abs() >= 2
                                && s2.abs() >= 2
                                && s3.abs() >= 2
                                && s1 * s2 > 0
                                && s2 * s3 > 0
                                && (s1 - s2).abs() <= 10
                                && (s2 - s3).abs() <= 10
                                && (s1.abs() + s2.abs() + s3.abs()) <= 64
                            {
                                return true;
                            }
                        }
                        false
                    };
                    let lx = rgb_at(x - 6, y);
                    let lx2 = rgb_at(x - 2, y);
                    let rx2 = rgb_at(x + 2, y);
                    let rx = rgb_at(x + 6, y);
                    let uy = rgb_at(x, y - 6);
                    let uy2 = rgb_at(x, y - 2);
                    let dy2 = rgb_at(x, y + 2);
                    let dy6 = rgb_at(x, y + 6);
                    if (opaque[y * wi + x - 6] && opaque[y * wi + x + 6] && s4_mono(lx, lx2, rx2, rx))
                        || (opaque[(y - 6) * wi + x]
                            && opaque[(y + 6) * wi + x]
                            && s4_mono(uy, uy2, dy2, dy6))
                    {
                        grad4_total += 1;
                        ts.grad4 += 1;
                        hit_grad4 = true;
                    }
                }
                if !hit_grad4 && max_d <= 6 {
                    let min_dim = wi.min(hi);
                    let wide_spans = if min_dim >= 240 {
                        let h1 = (min_dim / 72).clamp(6, 20);
                        let h2 = (min_dim / 36).clamp(14, 48);
                        [h1, h2]
                    } else {
                        [0, 0]
                    };
                    let wide_mono_7 = |pts: [[i32; 3]; 7]| -> bool {
                        for ch in 0..3 {
                            let tot = pts[6][ch] - pts[0][ch];
                            if tot.abs() < 6 {
                                continue;
                            }
                            let dir = if tot > 0 { 1 } else { -1 };
                            let u = [
                                (pts[1][ch] - pts[0][ch]) * dir,
                                (pts[2][ch] - pts[1][ch]) * dir,
                                (pts[3][ch] - pts[2][ch]) * dir,
                                (pts[4][ch] - pts[3][ch]) * dir,
                                (pts[5][ch] - pts[4][ch]) * dir,
                                (pts[6][ch] - pts[5][ch]) * dir,
                            ];
                            if u.iter().any(|&v| v < -1) {
                                continue;
                            }
                            let nonzero_u = u.iter().filter(|&&v| v >= 1).count();
                            let s1 = u[0] + u[1];
                            let s2 = u[2] + u[3];
                            let s3 = u[4] + u[5];
                            if s1 < 3 || s2 < 3 || s3 < 3 || nonzero_u < 4 {
                                continue;
                            }
                            if tot.abs() > 140 {
                                continue;
                            }
                            let min_p = s1.min(s2).min(s3);
                            let max_p = s1.max(s2).max(s3);
                            let max_u = *u.iter().max().unwrap();
                            if (max_p - min_p) <= (max_p / 2).max(4) + 2
                                && max_u <= 24
                                && max_u <= (max_p * 3 / 4).max(4) + 2
                            {
                                return true;
                            }
                        }
                        false
                    };
                    for &h_sp in &wide_spans {
                        if h_sp == 0 {
                            continue;
                        }
                        let mut matched = false;
                        if x >= 3 * h_sp && x + 3 * h_sp < wi {
                            let ok_op = opaque[idx - 3 * h_sp]
                                && opaque[idx - 2 * h_sp]
                                && opaque[idx - h_sp]
                                && opaque[idx + h_sp]
                                && opaque[idx + 2 * h_sp]
                                && opaque[idx + 3 * h_sp];
                            if ok_op {
                                let pts = [
                                    rgb_at(x - 3 * h_sp, y),
                                    rgb_at(x - 2 * h_sp, y),
                                    rgb_at(x - h_sp, y),
                                    c,
                                    rgb_at(x + h_sp, y),
                                    rgb_at(x + 2 * h_sp, y),
                                    rgb_at(x + 3 * h_sp, y),
                                ];
                                if wide_mono_7(pts) {
                                    matched = true;
                                }
                            }
                        }
                        if !matched && y >= 3 * h_sp && y + 3 * h_sp < hi {
                            let s1 = h_sp * wi;
                            let s2 = 2 * s1;
                            let s3 = 3 * s1;
                            let ok_op = opaque[idx - s3]
                                && opaque[idx - s2]
                                && opaque[idx - s1]
                                && opaque[idx + s1]
                                && opaque[idx + s2]
                                && opaque[idx + s3];
                            if ok_op {
                                let pts = [
                                    rgb_at(x, y - 3 * h_sp),
                                    rgb_at(x, y - 2 * h_sp),
                                    rgb_at(x, y - h_sp),
                                    c,
                                    rgb_at(x, y + h_sp),
                                    rgb_at(x, y + 2 * h_sp),
                                    rgb_at(x, y + 3 * h_sp),
                                ];
                                if wide_mono_7(pts) {
                                    matched = true;
                                }
                            }
                        }
                        if matched {
                            grad4_total += 1;
                            ts.grad4 += 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    // Measure foreground stroke run lengths along sparse horizontal and vertical scanlines.
    let mut stroke_runs: Vec<u16> = Vec::new();
    let scan_step_y = (hi / 24).max(1);
    let scan_step_x = (wi / 24).max(1);
    let is_fg = |x: usize, y: usize| -> bool {
        let idx = y * wi + x;
        if !opaque[idx] {
            return false;
        }
        if transparent_bg {
            return true;
        }
        let c = rgb_at(x, y);
        let dr = c[0] - bg_color.r as i32;
        let dg = c[1] - bg_color.g as i32;
        let db = c[2] - bg_color.b as i32;
        dr * dr + dg * dg + db * db > 900
    };
    for y in (0..hi).step_by(scan_step_y) {
        let mut run = 0u16;
        for x in 0..wi {
            if is_fg(x, y) {
                run = run.saturating_add(1);
            } else if run > 0 {
                stroke_runs.push(run);
                run = 0;
            }
        }
        if run > 0 {
            stroke_runs.push(run);
        }
    }
    for x in (0..wi).step_by(scan_step_x) {
        let mut run = 0u16;
        for y in 0..hi {
            if is_fg(x, y) {
                run = run.saturating_add(1);
            } else if run > 0 {
                stroke_runs.push(run);
                run = 0;
            }
        }
        if run > 0 {
            stroke_runs.push(run);
        }
    }
    let (median_stroke_width, thin_stroke_frac) = if stroke_runs.is_empty() {
        (0.0f32, 0.0f32)
    } else {
        stroke_runs.sort_unstable();
        let med = stroke_runs[stroke_runs.len() / 2] as f32;
        let thin = stroke_runs.iter().filter(|&&r| r <= 6).count() as f32 / stroke_runs.len() as f32;
        (med, thin)
    };

    // Classify individual spatial tiles & track gradient vector angular spread.
    let mut tile_kinds = vec![TileKind::Empty; num_tiles];
    let mut grad_vectors: Vec<(f64, f64)> = Vec::new();
    let mut active_tiles = 0usize;
    let mut grad_tiles = 0usize;
    let mut flat_tiles = 0usize;

    for (ti, ts) in tstats.iter().enumerate() {
        if ts.samples < 12 {
            continue;
        }
        active_tiles += 1;
        let denom = ts.samples as f32;
        let t_flat = ts.near_flat as f32 / denom;
        let t_strict = ts.strict_flat as f32 / denom;
        let t_grad = (ts.grad1.max(ts.grad4) as f32) / denom;
        let t_edge = ts.hard_edges as f32 / denom;
        let span = (ts.max_c[0] - ts.min_c[0])
            .max(ts.max_c[1] - ts.min_c[1])
            .max(ts.max_c[2] - ts.min_c[2]);

        let is_grad_tile =
            span >= 14 && (ts.grad1 >= 4 || ts.grad4 >= 4) && t_grad >= 0.14 && t_edge < 0.25;
        if is_grad_tile {
            tile_kinds[ti] = TileKind::Gradient;
            grad_tiles += 1;

            let fn_ = ts.samples as f64;
            let mx = ts.sx / fn_;
            let my = ts.sy / fn_;
            let ml = ts.sl / fn_;
            let cxx = ts.sxx - fn_ * mx * mx;
            let cxy = ts.sxy - fn_ * mx * my;
            let cyy = ts.syy - fn_ * my * my;
            let det = cxx * cyy - cxy * cxy;
            if det.abs() > 1e-3 {
                let cxl = ts.sx_l - fn_ * mx * ml;
                let cyl = ts.sy_l - fn_ * my * ml;
                let gx = (cxl * cyy - cyl * cxy) / det;
                let gy = (cxx * cyl - cxy * cxl) / det;
                let gm = gx.hypot(gy);
                if gm > 0.05 {
                    grad_vectors.push((gx / gm, gy / gm));
                }
            }
        } else if t_flat >= 0.72 && (t_strict >= 0.40 || t_edge < 0.12) {
            tile_kinds[ti] = TileKind::Flat;
            flat_tiles += 1;
        } else if t_edge >= 0.12 {
            tile_kinds[ti] = TileKind::EdgeOrLine;
        } else {
            tile_kinds[ti] = TileKind::Textured;
        }
    }

    // Measure angular spread across gradient tile vectors to separate 1D linear ramps from
    // radial glows / curved multi-stop meshes.
    let multi_angle_divergence = if grad_vectors.len() >= 2 {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        for &(vx, vy) in &grad_vectors {
            sx += vx;
            sy += vy;
        }
        let mean_len = (sx * sx + sy * sy).sqrt() / grad_vectors.len() as f64;
        (1.0 - mean_len).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    let s_denom = sampled.max(1) as f32;
    let strict_flat_frac = strict_flat as f32 / s_denom;
    let flat_area_frac = near_flat as f32 / s_denom;
    let smooth_grad_1px_frac = grad1_total as f32 / s_denom;
    let smooth_grad_4px_frac = grad4_total as f32 / s_denom;
    let edge_density = hard_edges_total as f32 / s_denom;
    let axis_edge_ratio = if axis_edges + diag_edges > 0 {
        axis_edges as f32 / (axis_edges + diag_edges) as f32
    } else {
        0.0
    };
    let gradient_tile_frac = grad_tiles as f32 / active_tiles.max(1) as f32;
    let flat_tile_frac = flat_tiles as f32 / active_tiles.max(1) as f32;

    let metrics = ImageMetrics {
        width: w,
        height: h,
        opaque_frac: total_opaque as f32 / n.max(1) as f32,
        strict_flat_frac,
        flat_area_frac,
        smooth_grad_1px_frac,
        smooth_grad_4px_frac,
        edge_density,
        axis_edge_ratio,
        bg_coverage,
        median_stroke_width,
        thin_stroke_frac,
        unique_5bit_buckets: buckets.len(),
        major_lab_peaks: major_peaks.len(),
        chromatic_peaks,
        mean_chroma,
        luma_range,
        gradient_tile_frac,
        flat_tile_frac,
        multi_angle_divergence,
    };

    let tiles = RegionTileGrid {
        img_w: w,
        img_h: h,
        cols,
        rows,
        tile_w,
        tile_h,
        kinds: tile_kinds,
    };

    let (category, confidence, uncertain_alternative) = classify_from_metrics(&metrics, grad_tiles);

    ImageDetection {
        category,
        confidence,
        uncertain_alternative,
        metrics,
        tiles,
    }
}

fn classify_from_metrics(
    m: &ImageMetrics,
    grad_tiles: usize,
) -> (ImageCategory, f32, Option<ImageCategory>) {
    let grad_strength = m.smooth_grad_1px_frac.max(m.smooth_grad_4px_frac);

    // 1. Line art / wireframe / sketch: dominant background, narrow foreground strokes, low gradient.
    if grad_tiles <= 1
        && grad_strength < 0.05
        && m.bg_coverage >= 0.55
        && m.median_stroke_width > 0.0
        && m.median_stroke_width <= 6.5
        && m.thin_stroke_frac >= 0.52
        && m.chromatic_peaks <= 3
        && m.major_lab_peaks <= 5
    {
        return (ImageCategory::LineArt, 0.86, None);
    }

    // 2. Gradient / MeshGradient / MixedFlatAndGradient detection.
    let strong_global_grad = grad_strength >= 0.08 && m.gradient_tile_frac >= 0.30;
    let strong_region_grad = grad_tiles >= 2 && m.gradient_tile_frac >= 0.10;

    if strong_global_grad || strong_region_grad {
        if m.flat_tile_frac >= 0.20 && m.gradient_tile_frac <= 0.72 {
            let conf = if grad_tiles >= 3 && m.flat_tile_frac >= 0.25 {
                0.85
            } else {
                0.60
            };
            let alt = (conf < 0.68).then_some(ImageCategory::SimpleShapes);
            return (ImageCategory::MixedFlatAndGradient, conf, alt);
        }
        if m.multi_angle_divergence >= 0.14 || (m.unique_5bit_buckets >= 60 && m.gradient_tile_frac >= 0.55 && m.smooth_grad_1px_frac >= 0.15) {
            return (ImageCategory::MeshGradient, 0.88, None);
        }
        return (ImageCategory::Gradient, 0.88, None);
    }

    // 3. Natural photo: low flat coverage, many quantized color buckets, textured.
    if m.flat_area_frac < 0.52 && m.unique_5bit_buckets > 200 {
        let conf = if m.flat_area_frac < 0.35 && m.unique_5bit_buckets > 400 {
            0.90
        } else {
            0.62
        };
        let alt = (conf < 0.68).then_some(ImageCategory::Illustration);
        return (ImageCategory::Photo, conf, alt);
    }

    // 4. Multicolor illustration: 7+ well-separated color surfaces with clean flat regions.
    if m.major_lab_peaks >= 7 {
        let border_grad = grad_strength >= 0.035;
        let conf = if border_grad { 0.58 } else { 0.86 };
        let alt = border_grad.then_some(ImageCategory::Gradient);
        return (ImageCategory::Illustration, conf, alt);
    }

    // 5. Screenshot vs SimpleShapes.
    if m.strict_flat_frac >= 0.72 && m.unique_5bit_buckets <= 96 && m.axis_edge_ratio < 0.68 {
        if grad_strength >= 0.03 {
            return (ImageCategory::SimpleShapes, 0.62, Some(ImageCategory::Gradient));
        }
        return (ImageCategory::SimpleShapes, 0.90, None);
    }

    if m.axis_edge_ratio >= 0.58 || (m.strict_flat_frac < 0.72 && m.flat_area_frac >= 0.74) {
        return (ImageCategory::Screenshot, 0.84, None);
    }

    if grad_strength >= 0.03 {
        return (
            ImageCategory::SimpleShapes,
            0.60,
            Some(ImageCategory::MixedFlatAndGradient),
        );
    }

    (ImageCategory::SimpleShapes, 0.78, None)
}

/// Choose the best configuration for `detection` while honoring explicit user overrides,
/// returning a primary config and an optional tie-breaker candidate when confidence is low.
pub fn recommend_config(
    base: &VectorizeConfig,
    detection: &ImageDetection,
) -> (VectorizeConfig, Option<VectorizeConfig>) {
    let mut primary = base.clone();
    let user_grad = base.resolved_gradient_fit();
    let is_default_model = base.model == Model::Clipart && !base.fit_gradients;

    match detection.category {
        ImageCategory::Gradient | ImageCategory::MeshGradient => {
            if user_grad == GradientFit::Auto {
                if is_default_model {
                    primary.gradient_fit = GradientFit::On;
                    primary.model = Model::Photo;
                    primary.deantialiasing = DeAntialiasing::Off;
                    if base.tolerance == 20 {
                        primary.tolerance = 22;
                    }
                } else if matches!(base.model, Model::Photo) {
                    // Explicit Model::Photo without gradient request keeps full tonal photo detail.
                    primary.gradient_fit = GradientFit::Off;
                } else {
                    primary.gradient_fit = GradientFit::On;
                }
            }
        }
        ImageCategory::MixedFlatAndGradient => {
            if user_grad == GradientFit::Auto {
                if matches!(base.model, Model::Photo) {
                    primary.gradient_fit = GradientFit::Off;
                } else {
                    primary.gradient_fit = GradientFit::On;
                }
            }
        }
        ImageCategory::LineArt => {
            if is_default_model && (base.min_area - 5.0).abs() < 0.1 {
                primary.min_area = 2.0;
            }
            if user_grad == GradientFit::Auto {
                primary.gradient_fit = GradientFit::Off;
            }
        }
        ImageCategory::Photo => {
            if is_default_model {
                primary.model = Model::Photo;
                primary.deantialiasing = DeAntialiasing::Off;
            }
            if user_grad == GradientFit::Auto {
                primary.gradient_fit = GradientFit::Off;
            }
        }
        ImageCategory::SimpleShapes | ImageCategory::Screenshot | ImageCategory::Illustration => {
            if user_grad == GradientFit::Auto {
                primary.gradient_fit = GradientFit::Off;
            }
        }
    }

    let alternative = if user_grad == GradientFit::Auto
        && base.custom_palette.is_none()
        && base.drawing_thresholds.is_none()
    {
        detection.uncertain_alternative.map(|alt_cat| {
            let alt_det = ImageDetection {
                category: alt_cat,
                confidence: 1.0,
                uncertain_alternative: None,
                metrics: detection.metrics.clone(),
                tiles: detection.tiles.clone(),
            };
            let mut forced_base = base.clone();
            forced_base.gradient_fit = GradientFit::Auto;
            recommend_config(&forced_base, &alt_det).0
        })
    } else {
        None
    };

    (primary, alternative)
}
