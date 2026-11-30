use image::RgbaImage;

use crate::color::{ciede2000, Rgb8};
use crate::config::{CropRect, DeAntialiasing, DrawingThresholds, NoiseReduction, VectorizeConfig};

#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub opaque: Vec<bool>,
}

/// Apply alpha thresholding, background flood-fill removal, optional scaling/blur,
/// edge-preserving noise reduction, and anti-aliased edge snapping.
pub fn preprocess_image(img: &RgbaImage, cfg: &VectorizeConfig) -> PreprocessedImage {
    let mut width = img.width();
    let mut height = img.height();
    let mut rgba = img.as_raw().clone();

    if let Some(crop) = cfg.crop {
        (width, height, rgba) = crop_rgba(&rgba, width, height, crop);
    }

    if cfg.step_filter > 0 {
        let factor = (cfg.step_filter as u32 + 1).min(5);
        (width, height, rgba) = box_downscale(&rgba, width, height, factor);
    }

    if cfg.upscale_4x {
        (width, height, rgba) = scale2x_epx(&rgba, width, height);
        (width, height, rgba) = scale2x_epx(&rgba, width, height);
    } else if cfg.upscale_2x {
        (width, height, rgba) = scale2x_epx(&rgba, width, height);
    }

    let n = (width * height) as usize;
    let mut opaque = vec![true; n];

    for i in 0..n {
        let off = i * 4;
        if rgba[off + 3] < cfg.alpha_threshold {
            if let Some(rep) = cfg.replace_transparency {
                rgba[off] = rep.r;
                rgba[off + 1] = rep.g;
                rgba[off + 2] = rep.b;
                rgba[off + 3] = 255;
            } else {
                opaque[i] = false;
                rgba[off + 3] = 0;
            }
        } else {
            rgba[off + 3] = 255;
        }
    }

    if let Some((key_rgb, thresh)) = cfg.chroma_key {
        let thresh_sq = thresh.max(0.0) * thresh.max(0.0);
        for i in 0..n {
            if !opaque[i] {
                continue;
            }
            let off = i * 4;
            let px = Rgb8::new(rgba[off], rgba[off + 1], rgba[off + 2]);
            if px.sq_dist_rgb(key_rgb) <= thresh_sq {
                opaque[i] = false;
                rgba[off + 3] = 0;
            }
        }
    }

    if cfg.remove_background {
        remove_border_background(
            &mut rgba,
            &mut opaque,
            width,
            height,
            cfg.background_color,
            cfg.background_threshold,
        );
    }

    if let Some(dt) = cfg.drawing_thresholds {
        apply_drawing_thresholds(&mut rgba, &mut opaque, dt);
    }

    if cfg.blur_filter > 0 {
        let sigma = match cfg.blur_filter {
            1 => 0.5,
            2 => 0.85,
            3 => 1.2,
            4 => 1.8,
            _ => 2.5,
        };
        gaussian_blur_opaque(&mut rgba, &opaque, width, height, sigma);
    }

    match cfg.noise_reduction {
        NoiseReduction::Off => {}
        NoiseReduction::Low => bilateral_filter(&mut rgba, &opaque, width, height, 1.5, 16.0),
        NoiseReduction::High => bilateral_filter(&mut rgba, &opaque, width, height, 2.5, 28.0),
    }

    if cfg.deantialiasing != DeAntialiasing::Off && !cfg.fit_gradients && cfg.model != crate::config::Model::Photo {
        let strength = match cfg.deantialiasing {
            DeAntialiasing::Off => 0.0,
            DeAntialiasing::Min => 0.45,
            DeAntialiasing::Low => 0.65,
            DeAntialiasing::Mid => 0.85,
            DeAntialiasing::High | DeAntialiasing::Max => 1.0,
            DeAntialiasing::Smart => 0.9,
        };
        snap_antialiased_edges(&mut rgba, &opaque, width, height, strength, 2);
        snap_antialiased_edges(&mut rgba, &opaque, width, height, strength, 1);
    }

    PreprocessedImage {
        width,
        height,
        rgba,
        opaque,
    }
}

fn crop_rgba(rgba: &[u8], w: u32, h: u32, rect: CropRect) -> (u32, u32, Vec<u8>) {
    if w == 0 || h == 0 {
        return (w, h, rgba.to_vec());
    }
    let x0 = rect.x.min(w - 1);
    let y0 = rect.y.min(h - 1);
    let min_w = 16u32.min(w - x0);
    let min_h = 16u32.min(h - y0);
    let cw = rect.w.max(min_w).min(w - x0);
    let ch = rect.h.max(min_h).min(h - y0);
    let mut out = vec![0u8; (cw * ch * 4) as usize];
    for row in 0..ch {
        let src_start = (((y0 + row) * w + x0) * 4) as usize;
        let dst_start = ((row * cw) * 4) as usize;
        let row_bytes = (cw * 4) as usize;
        out[dst_start..dst_start + row_bytes].copy_from_slice(&rgba[src_start..src_start + row_bytes]);
    }
    (cw, ch, out)
}

fn apply_drawing_thresholds(rgba: &mut [u8], opaque: &mut [bool], dt: DrawingThresholds) {
    let mut mask = [true; 256];
    let mut lut = [Rgb8::BLACK; 256];
    if let Some((from, to)) = dt.black {
        for g in from.min(to)..=from.max(to) {
            mask[g as usize] = false;
            lut[g as usize] = Rgb8::BLACK;
        }
    }
    if let Some((from, to)) = dt.white {
        for g in from.min(to)..=from.max(to) {
            mask[g as usize] = false;
            lut[g as usize] = Rgb8::WHITE;
        }
    }
    for (idx, is_op) in opaque.iter_mut().enumerate() {
        if !*is_op {
            continue;
        }
        let off = idx * 4;
        let gray = ((rgba[off] as u16 + rgba[off + 1] as u16 + rgba[off + 2] as u16) / 3) as usize;
        if mask[gray] {
            *is_op = false;
            rgba[off + 3] = 0;
        } else {
            let c = lut[gray];
            rgba[off] = c.r;
            rgba[off + 1] = c.g;
            rgba[off + 2] = c.b;
        }
    }
}

/// Ported from `CmpBackground.removeBackground` (`bundle.js` L5234–5374) with CIEDE2000 matching.
fn remove_border_background(
    rgba: &mut [u8],
    opaque: &mut [bool],
    w: u32,
    h: u32,
    explicit_color: Option<Rgb8>,
    threshold: f32,
) {
    if w == 0 || h == 0 {
        return;
    }
    let wi = w as usize;
    let hi = h as usize;
    let mut seeds = Vec::new();
    let dx = (wi / 16).max(1);
    let dy = (hi / 16).max(1);
    for x in (0..wi).step_by(dx) {
        seeds.push((x, 0));
        seeds.push((x, hi - 1));
    }
    for y in (0..hi).step_by(dy) {
        seeds.push((0, y));
        seeds.push((wi - 1, y));
    }

    let bg_color = if let Some(c) = explicit_color {
        c
    } else {
        let mut border_colors: Vec<(Rgb8, u32)> = Vec::new();
        for &(x, y) in &seeds {
            let idx = y * wi + x;
            if !opaque[idx] {
                continue;
            }
            let off = idx * 4;
            let c = Rgb8::new(rgba[off], rgba[off + 1], rgba[off + 2]);
            border_colors.push((c, 1));
        }
        if border_colors.is_empty() {
            return;
        }
        let mut best_c = border_colors[0].0;
        let mut best_count = 0u32;
        for i in 0..border_colors.len() {
            let mut cnt = 1u32;
            for j in (i + 1)..border_colors.len() {
                if border_colors[i].0.sq_dist_rgb(border_colors[j].0) < 81.0 {
                    cnt += 1;
                }
            }
            if cnt > best_count {
                best_count = cnt;
                best_c = border_colors[i].0;
            }
        }
        best_c
    };

    let bg_lab = bg_color.to_lab();
    let mut visited = vec![false; wi * hi];
    let mut stack = Vec::with_capacity(wi * 2 + hi * 2);
    for x in 0..wi {
        stack.push((x, 0));
        stack.push((x, hi - 1));
    }
    for y in 0..hi {
        stack.push((0, y));
        stack.push((wi - 1, y));
    }

    let matches_bg = |rgba: &[u8], opaque: &[bool], idx: usize| -> bool {
        if !opaque[idx] {
            return false;
        }
        let off = idx * 4;
        let c = Rgb8::new(rgba[off], rgba[off + 1], rgba[off + 2]);
        ciede2000(c.to_lab(), bg_lab) < threshold
    };

    while let Some((sx, sy)) = stack.pop() {
        let mut x = sx;
        let mut idx = sy * wi + x;
        if visited[idx] || !matches_bg(rgba, opaque, idx) {
            continue;
        }
        while x > 0 && !visited[idx - 1] && matches_bg(rgba, opaque, idx - 1) {
            x -= 1;
            idx -= 1;
        }
        let mut span_up = false;
        let mut span_down = false;
        while x < wi && !visited[idx] && matches_bg(rgba, opaque, idx) {
            visited[idx] = true;
            opaque[idx] = false;
            rgba[idx * 4 + 3] = 0;

            if sy > 0 {
                let up_idx = idx - wi;
                let up_ok = !visited[up_idx] && matches_bg(rgba, opaque, up_idx);
                if up_ok && !span_up {
                    stack.push((x, sy - 1));
                    span_up = true;
                } else if !up_ok {
                    span_up = false;
                }
            }
            if sy + 1 < hi {
                let dn_idx = idx + wi;
                let dn_ok = !visited[dn_idx] && matches_bg(rgba, opaque, dn_idx);
                if dn_ok && !span_down {
                    stack.push((x, sy + 1));
                    span_down = true;
                } else if !dn_ok {
                    span_down = false;
                }
            }
            x += 1;
            idx += 1;
        }
    }
}

fn box_downscale(rgba: &[u8], w: u32, h: u32, factor: u32) -> (u32, u32, Vec<u8>) {
    let nw = (w / factor).max(1);
    let nh = (h / factor).max(1);
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    for ny in 0..nh {
        for nx in 0..nw {
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut sa = 0u32;
            let mut cnt = 0u32;
            for dy in 0..factor {
                for dx in 0..factor {
                    let sx = (nx * factor + dx).min(w - 1);
                    let sy = (ny * factor + dy).min(h - 1);
                    let off = ((sy * w + sx) * 4) as usize;
                    sr += rgba[off] as u32;
                    sg += rgba[off + 1] as u32;
                    sb += rgba[off + 2] as u32;
                    sa += rgba[off + 3] as u32;
                    cnt += 1;
                }
            }
            let doff = ((ny * nw + nx) * 4) as usize;
            out[doff] = (sr / cnt) as u8;
            out[doff + 1] = (sg / cnt) as u8;
            out[doff + 2] = (sb / cnt) as u8;
            out[doff + 3] = (sa / cnt) as u8;
        }
    }
    (nw, nh, out)
}

/// Edge-preserving EPX / Scale2x upscaler for small crisp clipart.
fn scale2x_epx(rgba: &[u8], w: u32, h: u32) -> (u32, u32, Vec<u8>) {
    let nw = w * 2;
    let nh = h * 2;
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    let get = |x: i32, y: i32| -> [u8; 4] {
        let cx = x.clamp(0, w as i32 - 1) as u32;
        let cy = y.clamp(0, h as i32 - 1) as u32;
        let off = ((cy * w + cx) * 4) as usize;
        [rgba[off], rgba[off + 1], rgba[off + 2], rgba[off + 3]]
    };
    let close = |a: [u8; 4], b: [u8; 4]| -> bool {
        let dr = a[0] as i32 - b[0] as i32;
        let dg = a[1] as i32 - b[1] as i32;
        let db = a[2] as i32 - b[2] as i32;
        let da = a[3] as i32 - b[3] as i32;
        dr * dr + dg * dg + db * db + da * da <= 120
    };

    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let p = get(x, y);
            let a = get(x, y - 1);
            let b = get(x + 1, y);
            let c = get(x - 1, y);
            let d = get(x, y + 1);

            let (p1, p2, p3, p4) = if !close(c, b) && !close(a, d) {
                (
                    if close(c, a) { a } else { p },
                    if close(a, b) { b } else { p },
                    if close(c, d) { c } else { p },
                    if close(d, b) { d } else { p },
                )
            } else {
                (p, p, p, p)
            };

            let set = |out: &mut [u8], dx: u32, dy: u32, px: [u8; 4]| {
                let off = (((y as u32 * 2 + dy) * nw + (x as u32 * 2 + dx)) * 4) as usize;
                out[off..off + 4].copy_from_slice(&px);
            };
            set(&mut out, 0, 0, p1);
            set(&mut out, 1, 0, p2);
            set(&mut out, 0, 1, p3);
            set(&mut out, 1, 1, p4);
        }
    }
    (nw, nh, out)
}

fn gaussian_blur_opaque(rgba: &mut [u8], opaque: &[bool], w: u32, h: u32, sigma: f32) {
    let radius = (sigma * 2.5).ceil() as i32;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut ksum = 0.0f32;
    for d in -radius..=radius {
        let v = (-(d * d) as f32 / (2.0 * sigma * sigma)).exp();
        kernel.push(v);
        ksum += v;
    }
    for v in &mut kernel {
        *v /= ksum;
    }

    let wi = w as i32;
    let hi = h as i32;
    let mut tmp = vec![0.0f32; (w * h * 3) as usize];

    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            if !opaque[idx] {
                continue;
            }
            let (mut sr, mut sg, mut sb, mut ws) = (0.0, 0.0, 0.0, 0.0);
            for (ki, dx) in (-radius..=radius).enumerate() {
                let sx = (x + dx).clamp(0, wi - 1);
                let sidx = (y * wi + sx) as usize;
                if opaque[sidx] {
                    let wt = kernel[ki];
                    let off = sidx * 4;
                    sr += rgba[off] as f32 * wt;
                    sg += rgba[off + 1] as f32 * wt;
                    sb += rgba[off + 2] as f32 * wt;
                    ws += wt;
                }
            }
            if ws > 0.0 {
                let toff = idx * 3;
                tmp[toff] = sr / ws;
                tmp[toff + 1] = sg / ws;
                tmp[toff + 2] = sb / ws;
            }
        }
    }

    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            if !opaque[idx] {
                continue;
            }
            let (mut sr, mut sg, mut sb, mut ws) = (0.0, 0.0, 0.0, 0.0);
            for (ki, dy) in (-radius..=radius).enumerate() {
                let sy = (y + dy).clamp(0, hi - 1);
                let sidx = (sy * wi + x) as usize;
                if opaque[sidx] {
                    let wt = kernel[ki];
                    let toff = sidx * 3;
                    sr += tmp[toff] * wt;
                    sg += tmp[toff + 1] * wt;
                    sb += tmp[toff + 2] * wt;
                    ws += wt;
                }
            }
            if ws > 0.0 {
                let off = idx * 4;
                rgba[off] = sr.clamp(0.0, 255.0).round() as u8;
                rgba[off + 1] = sg.clamp(0.0, 255.0).round() as u8;
                rgba[off + 2] = sb.clamp(0.0, 255.0).round() as u8;
            }
        }
    }
}

/// Edge-preserving bilateral filter in RGB space.
fn bilateral_filter(rgba: &mut [u8], opaque: &[bool], w: u32, h: u32, sigma_s: f32, sigma_r: f32) {
    let radius = (sigma_s * 2.0).ceil() as i32;
    let src = rgba.to_vec();
    let wi = w as i32;
    let hi = h as i32;
    let inv_2s2 = 1.0 / (2.0 * sigma_s * sigma_s);
    let inv_2r2 = 1.0 / (2.0 * sigma_r * sigma_r);

    for y in 0..hi {
        for x in 0..wi {
            let idx = (y * wi + x) as usize;
            if !opaque[idx] {
                continue;
            }
            let coff = idx * 4;
            let cr = src[coff] as f32;
            let cg = src[coff + 1] as f32;
            let cb = src[coff + 2] as f32;
            let (mut sr, mut sg, mut sb, mut ws) = (0.0, 0.0, 0.0, 0.0);

            for dy in -radius..=radius {
                let sy = (y + dy).clamp(0, hi - 1);
                for dx in -radius..=radius {
                    let sx = (x + dx).clamp(0, wi - 1);
                    let sidx = (sy * wi + sx) as usize;
                    if !opaque[sidx] {
                        continue;
                    }
                    let soff = sidx * 4;
                    let nr = src[soff] as f32;
                    let ng = src[soff + 1] as f32;
                    let nb = src[soff + 2] as f32;
                    let dr = nr - cr;
                    let dg = ng - cg;
                    let db = nb - cb;
                    let d2_rgb = dr * dr + dg * dg + db * db;
                    let d2_sp = (dx * dx + dy * dy) as f32;
                    let wt = (-d2_sp * inv_2s2 - d2_rgb * inv_2r2).exp();
                    sr += nr * wt;
                    sg += ng * wt;
                    sb += nb * wt;
                    ws += wt;
                }
            }
            if ws > 0.0 {
                rgba[coff] = (sr / ws).round() as u8;
                rgba[coff + 1] = (sg / ws).round() as u8;
                rgba[coff + 2] = (sb / ws).round() as u8;
            }
        }
    }
}

/// Detect anti-aliased edge pixels lying near linear RGB segments between opposite neighbors
/// and snap them cleanly to their dominant side, eliminating halo/fringe bands.
fn snap_antialiased_edges(rgba: &mut [u8], opaque: &[bool], w: u32, h: u32, strength: f32, radius: isize) {
    let min_dim = (radius as u32) * 2 + 1;
    if w < min_dim || h < min_dim || strength <= 0.0 {
        return;
    }
    let src = rgba.to_vec();
    let wi = w as usize;
    let hi = h as usize;

    let pairs: [(isize, isize, isize, isize); 4] = [
        (-radius, 0, radius, 0),
        (0, -radius, 0, radius),
        (-radius, -radius, radius, radius),
        (-radius, radius, radius, -radius),
    ];

    let max_perp_sq = 20.0 * 20.0;
    let min_contrast_sq = 32.0 * 32.0;
    let r_usize = radius as usize;

    for y in r_usize..(hi - r_usize) {
        for x in r_usize..(wi - r_usize) {
            let idx = y * wi + x;
            if !opaque[idx] {
                continue;
            }
            let off = idx * 4;
            let pr = src[off] as f32;
            let pg = src[off + 1] as f32;
            let pb = src[off + 2] as f32;

            let mut best_target: Option<[u8; 3]> = None;
            let mut best_score = f32::MAX;

            for &(dx1, dy1, dx2, dy2) in &pairs {
                let idx_a = ((y as isize + dy1) as usize) * wi + ((x as isize + dx1) as usize);
                let idx_b = ((y as isize + dy2) as usize) * wi + ((x as isize + dx2) as usize);
                if !opaque[idx_a] || !opaque[idx_b] {
                    continue;
                }
                let oa = idx_a * 4;
                let ob = idx_b * 4;
                let ar = src[oa] as f32;
                let ag = src[oa + 1] as f32;
                let ab = src[oa + 2] as f32;
                let br = src[ob] as f32;
                let bg = src[ob + 1] as f32;
                let bb = src[ob + 2] as f32;

                let vr = br - ar;
                let vg = bg - ag;
                let vb = bb - ab;
                let len2 = vr * vr + vg * vg + vb * vb;
                if len2 < min_contrast_sq {
                    continue;
                }

                let wr = pr - ar;
                let wg = pg - ag;
                let wb = pb - ab;
                let t = ((wr * vr + wg * vg + wb * vb) / len2).clamp(0.0, 1.0);
                if t <= 0.04 || t >= 0.96 {
                    continue;
                }

                let proj_r = ar + t * vr;
                let proj_g = ag + t * vg;
                let proj_b = ab + t * vb;
                let dr = pr - proj_r;
                let dg = pg - proj_g;
                let db = pb - proj_b;
                let perp_sq = dr * dr + dg * dg + db * db;

                if perp_sq < max_perp_sq && perp_sq < best_score {
                    best_score = perp_sq;
                    best_target = Some(if t < 0.5 {
                        [src[oa], src[oa + 1], src[oa + 2]]
                    } else {
                        [src[ob], src[ob + 1], src[ob + 2]]
                    });
                }
            }

            if let Some([tr, tg, tb]) = best_target {
                rgba[off] = (pr + (tr as f32 - pr) * strength).round() as u8;
                rgba[off + 1] = (pg + (tg as f32 - pg) * strength).round() as u8;
                rgba[off + 2] = (pb + (tb as f32 - pb) * strength).round() as u8;
            }
        }
    }
}
