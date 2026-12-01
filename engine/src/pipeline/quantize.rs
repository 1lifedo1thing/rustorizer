use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::color::{build_5bit_histogram, ciede2000, rgb_to_lab, BucketEntry, Lab, Rgb8};
use crate::config::{Model, SortMode, VectorizeConfig};
use crate::preprocess::PreprocessedImage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetectedImageKind {
    FlatGraphic,
    ScreenshotOrNoisyFlat,
    Illustration,
    SmoothGradient,
    Photo,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChildColor {
    pub color: Rgb8,
    pub area_pct: f32,
    pub pixel_count: u32,
    pub index: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColorGroup {
    pub fill: Rgb8,
    pub area_pct: f32,
    pub pixel_count: u32,
    pub children: Vec<ChildColor>,
    pub enabled: bool,
}

#[derive(Clone, Debug)]
pub struct QuantizedImage {
    pub width: u32,
    pub height: u32,
    /// Per-pixel index into `groups` (`None` = transparent).
    pub group_grid: Vec<Option<usize>>,
    pub groups: Vec<ColorGroup>,
    pub initial_palette: Vec<Rgb8>,
}

/// Quantize preprocessed pixels in CIE Lab and hierarchically merge into `ColorGroup`s.
pub fn quantize_image(pre: &PreprocessedImage, cfg: &VectorizeConfig) -> QuantizedImage {
    let n = (pre.width * pre.height) as usize;
    let total_opaque = pre.opaque.iter().filter(|&&o| o).count() as u32;
    if total_opaque == 0 {
        return QuantizedImage {
            width: pre.width,
            height: pre.height,
            group_grid: vec![None; n],
            groups: Vec::new(),
            initial_palette: Vec::new(),
        };
    }

    let buckets = if cfg.custom_palette.is_none() {
        let mut b = build_5bit_histogram(&pre.rgba, &pre.opaque);
        b.sort_by(|a, bkt| bkt.count.cmp(&a.count));
        b
    } else {
        Vec::new()
    };

    let image_kind = if cfg.custom_palette.is_some() {
        DetectedImageKind::FlatGraphic
    } else {
        classify_image_type(pre, &buckets, total_opaque, cfg)
    };

    let uses_surface_mode = cfg.custom_palette.is_none()
        && cfg.max_colors.is_none()
        && cfg.tolerance > 0
        && matches!(
            image_kind,
            DetectedImageKind::FlatGraphic
                | DetectedImageKind::ScreenshotOrNoisyFlat
                | DetectedImageKind::Illustration
        );

    let initial_palette: Vec<Rgb8> = if let Some(custom) = &cfg.custom_palette {
        custom.clone()
    } else if uses_surface_mode {
        extract_surface_palette(pre, &buckets, total_opaque, image_kind, cfg)
    } else {
        extract_initial_palette_from_buckets(pre, &buckets, cfg)
    };

    let pal_labs: Vec<Lab> = initial_palette.iter().map(|&c| rgb_to_lab(c)).collect();

    let mut pixel_pal = vec![None; n];
    let mut pal_counts = vec![0u32; initial_palette.len()];
    let p_len = initial_palette.len();
    let chunk_size = if n >= 32_768 {
        (n / rayon::current_num_threads().max(2)).clamp(8192, 65536)
    } else {
        n.max(1)
    };
    let chunk_counts: Vec<Vec<u32>> = pixel_pal
        .par_chunks_mut(chunk_size)
        .enumerate()
        .map(|(ci, out_chunk)| {
            let start = ci * chunk_size;
            let mut local_counts = vec![0u32; p_len];
            let mut cache: HashMap<u32, usize> = HashMap::with_capacity(512);
            let mut last_key = u32::MAX;
            let mut last_idx = 0usize;
            for (local_i, slot) in out_chunk.iter_mut().enumerate() {
                let idx = start + local_i;
                if !pre.opaque[idx] {
                    continue;
                }
                let off = idx * 4;
                let c = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]);
                let key = c.to_u32();
                let best_idx = if key == last_key {
                    last_idx
                } else if let Some(&cached) = cache.get(&key) {
                    last_key = key;
                    last_idx = cached;
                    cached
                } else {
                    let lab = rgb_to_lab(c);
                    let mut best = 0;
                    let mut best_d = f32::MAX;
                    for (pi, &plab) in pal_labs.iter().enumerate() {
                        let d = lab.sq_dist(plab);
                        if d < best_d {
                            best_d = d;
                            best = pi;
                        }
                    }
                    cache.insert(key, best);
                    last_key = key;
                    last_idx = best;
                    best
                };
                *slot = Some(best_idx);
                local_counts[best_idx] += 1;
            }
            local_counts
        })
        .collect();
    for lc in chunk_counts {
        for (pi, cnt) in lc.into_iter().enumerate() {
            pal_counts[pi] += cnt;
        }
    }

    if cfg.mrf_denoise && initial_palette.len() >= 3 && pre.width >= 3 && pre.height >= 3 {
        refine_edge_labels_mrf(
            pre,
            &initial_palette,
            &pal_labs,
            &mut pixel_pal,
            &mut pal_counts,
        );
    }

    let mut children: Vec<ChildColor> = initial_palette
        .iter()
        .enumerate()
        .filter(|(i, _)| pal_counts[*i] > 0)
        .map(|(i, &color)| ChildColor {
            color,
            area_pct: 100.0 * pal_counts[i] as f32 / total_opaque as f32,
            pixel_count: pal_counts[i],
            index: i,
        })
        .collect();
    children.sort_by(|a, b| b.pixel_count.cmp(&a.pixel_count));

    let max_de = if cfg.custom_palette.is_some() {
        0.0
    } else if uses_surface_mode {
        surface_merge_de(cfg.tolerance, image_kind)
    } else if cfg.fit_gradients {
        (cfg.tolerance as f32) * 0.75
    } else if matches!(cfg.model, Model::Photo) {
        (cfg.tolerance as f32) * 0.25
    } else {
        (cfg.tolerance as f32) * 0.42
    };

    let mut groups: Vec<ColorGroup> = Vec::new();
    let mut group_labs: Vec<Lab> = Vec::new();
    let mut pal_to_group = vec![0usize; initial_palette.len()];

    for child in children {
        let child_lab = child.color.to_lab();
        let child_c = (child_lab.a * child_lab.a + child_lab.b * child_lab.b).sqrt();
        let mut target_g = None;
        let mut best_de = f32::MAX;
        for (gi, &glab) in group_labs.iter().enumerate() {
            let gc = (glab.a * glab.a + glab.b * glab.b).sqrt();
            if (child_c < 9.0 && gc > 18.0) || (gc < 9.0 && child_c > 18.0) {
                continue;
            }
            let g_is_white = glab.l > 91.0 && gc < 7.0;
            let c_is_white = child_lab.l > 91.0 && child_c < 7.0;
            if g_is_white != c_is_white && cfg.fit_gradients {
                continue;
            }
            let de = ciede2000(child_lab, glab);
            let neutral_white_merge = cfg.custom_palette.is_none()
                && cfg.tolerance >= 6
                && (cfg.fit_gradients || matches!(cfg.model, Model::Photo))
                && child_c < 7.0
                && gc < 7.0
                && child_lab.l > 91.0
                && glab.l > 91.0
                && de <= 6.5;
            if (de <= max_de || neutral_white_merge) && de < best_de {
                best_de = de;
                target_g = Some(gi);
            }
        }
        if let Some(gi) = target_g {
            pal_to_group[child.index] = gi;
            groups[gi].pixel_count += child.pixel_count;
            groups[gi].area_pct += child.area_pct;
            groups[gi].children.push(child);
        } else {
            let gi = groups.len();
            pal_to_group[child.index] = gi;
            group_labs.push(child_lab);
            groups.push(ColorGroup {
                fill: child.color,
                area_pct: child.area_pct,
                pixel_count: child.pixel_count,
                children: vec![child],
                enabled: true,
            });
        }
    }

    if cfg.custom_palette.is_none()
        && cfg.tolerance > 0
        && !cfg.fit_gradients
        && !matches!(cfg.model, Model::Photo)
        && groups.len() >= 3
    {
        let mut remap: Vec<usize> = (0..groups.len()).collect();
        let max_aa_pixels = ((total_opaque as f32).sqrt() * 2.0).round().max(80.0) as u32;
        for gi in 0..groups.len() {
            if groups[gi].area_pct >= 0.75 || groups[gi].pixel_count >= max_aa_pixels {
                continue;
            }
            let pc = groups[gi].fill;
            let p_lab = pc.to_lab();
            let mut best_target = None;
            let mut best_de = f32::MAX;
            for a in 0..groups.len() {
                if a == gi || groups[a].area_pct < 5.0 {
                    continue;
                }
                for b in (a + 1)..groups.len() {
                    if b == gi || groups[b].area_pct < 5.0 {
                        continue;
                    }
                    let ca = groups[a].fill;
                    let cb = groups[b].fill;
                    let vr = cb.r as f32 - ca.r as f32;
                    let vg = cb.g as f32 - ca.g as f32;
                    let vb = cb.b as f32 - ca.b as f32;
                    let len2 = vr * vr + vg * vg + vb * vb;
                    if len2 < 900.0 {
                        continue;
                    }
                    let wr = pc.r as f32 - ca.r as f32;
                    let wg = pc.g as f32 - ca.g as f32;
                    let wb = pc.b as f32 - ca.b as f32;
                    let t = ((wr * vr + wg * vg + wb * vb) / len2).clamp(0.0, 1.0);
                    let pr = ca.r as f32 + t * vr;
                    let pg = ca.g as f32 + t * vg;
                    let pb = ca.b as f32 + t * vb;
                    let perp_sq = (pc.r as f32 - pr).powi(2)
                        + (pc.g as f32 - pg).powi(2)
                        + (pc.b as f32 - pb).powi(2);
                    if perp_sq <= 144.0 {
                        let de_a = ciede2000(p_lab, ca.to_lab());
                        let de_b = ciede2000(p_lab, cb.to_lab());
                        let (tgt, de) = if de_a <= de_b { (a, de_a) } else { (b, de_b) };
                        if de < best_de {
                            best_de = de;
                            best_target = Some(tgt);
                        }
                    }
                }
            }
            if let Some(tgt) = best_target {
                remap[gi] = tgt;
            }
        }
        if remap.iter().enumerate().any(|(i, &r)| i != r) {
            let mut merged: Vec<ColorGroup> = Vec::new();
            let mut old_to_merged = vec![0usize; groups.len()];
            for (i, &r) in remap.iter().enumerate() {
                if i == r {
                    old_to_merged[i] = merged.len();
                    merged.push(groups[i].clone());
                }
            }
            for (i, &r) in remap.iter().enumerate() {
                if i != r {
                    let m_idx = old_to_merged[r];
                    old_to_merged[i] = m_idx;
                    merged[m_idx].pixel_count += groups[i].pixel_count;
                    merged[m_idx].area_pct += groups[i].area_pct;
                    merged[m_idx].children.extend(groups[i].children.clone());
                }
            }
            for slot in &mut pal_to_group {
                *slot = old_to_merged[*slot];
            }
            groups = merged;
        }
    }

    if uses_surface_mode && groups.len() >= 3 {
        refine_group_fills_from_interior(pre, &pixel_pal, &pal_to_group, &mut groups);
        absorb_spatial_fringes_and_refine_fills(
            pre,
            &pixel_pal,
            &mut pal_to_group,
            &mut groups,
            total_opaque,
            image_kind,
            cfg.tolerance,
        );
        merge_duplicate_fill_groups(
            &mut pal_to_group,
            &mut groups,
            surface_merge_de(cfg.tolerance, image_kind),
        );
    } else if uses_surface_mode {
        refine_group_fills_from_interior(pre, &pixel_pal, &pal_to_group, &mut groups);
        merge_duplicate_fill_groups(
            &mut pal_to_group,
            &mut groups,
            surface_merge_de(cfg.tolerance, image_kind),
        );
    }

    let mut order: Vec<usize> = (0..groups.len()).collect();
    order.sort_by(|&a, &b| match cfg.sort {
        SortMode::ByBrightnessAsc => groups[a].fill.luminance().total_cmp(&groups[b].fill.luminance()),
        SortMode::ByBrightnessDesc => groups[b].fill.luminance().total_cmp(&groups[a].fill.luminance()),
        SortMode::ByAreaDesc => groups[b].pixel_count.cmp(&groups[a].pixel_count),
        SortMode::ByAreaAsc => groups[a].pixel_count.cmp(&groups[b].pixel_count),
        SortMode::ByColorAsc => groups[a].fill.hue().total_cmp(&groups[b].fill.hue()),
        SortMode::ByColorDesc => groups[b].fill.hue().total_cmp(&groups[a].fill.hue()),
    });

    let mut old_to_new = vec![0usize; groups.len()];
    let mut sorted_groups = Vec::with_capacity(groups.len());
    for (new_idx, &old_idx) in order.iter().enumerate() {
        old_to_new[old_idx] = new_idx;
        sorted_groups.push(groups[old_idx].clone());
    }

    let mut group_grid = vec![None; n];
    for i in 0..n {
        if let Some(pi) = pixel_pal[i] {
            group_grid[i] = Some(old_to_new[pal_to_group[pi]]);
        }
    }

    QuantizedImage {
        width: pre.width,
        height: pre.height,
        group_grid,
        groups: sorted_groups,
        initial_palette,
    }
}

fn classify_image_type(
    pre: &PreprocessedImage,
    buckets: &[BucketEntry],
    total_opaque: u32,
    cfg: &VectorizeConfig,
) -> DetectedImageKind {
    if cfg.fit_gradients {
        return DetectedImageKind::SmoothGradient;
    }
    if matches!(cfg.model, Model::Photo) {
        return DetectedImageKind::Photo;
    }

    let wi = pre.width as usize;
    let hi = pre.height as usize;
    let mut exact: HashMap<u32, ()> = HashMap::with_capacity(96);
    for (idx, &op) in pre.opaque.iter().enumerate() {
        if !op {
            continue;
        }
        let off = idx * 4;
        let key = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]).to_u32();
        exact.insert(key, ());
        if exact.len() > 64 {
            break;
        }
    }

    let mut sampled = 0u32;
    let mut strict_flat = 0u32;
    let mut near_flat = 0u32;
    let mut grad_coherent = 0u32;

    if wi >= 5 && hi >= 5 {
        let step = if wi * hi > 160_000 { 2 } else { 1 };
        let rgb_at = |x: usize, y: usize| -> [i32; 3] {
            let off = (y * wi + x) * 4;
            [pre.rgba[off] as i32, pre.rgba[off + 1] as i32, pre.rgba[off + 2] as i32]
        };
        let chan_max = |a: [i32; 3], b: [i32; 3]| -> i32 {
            (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs())
        };

        for y in (2..(hi - 2)).step_by(step) {
            for x in (2..(wi - 2)).step_by(step) {
                let idx = y * wi + x;
                if !pre.opaque[idx]
                    || !pre.opaque[idx - 1]
                    || !pre.opaque[idx + 1]
                    || !pre.opaque[idx - wi]
                    || !pre.opaque[idx + wi]
                {
                    continue;
                }
                sampled += 1;
                let c = rgb_at(x, y);
                let l = rgb_at(x - 1, y);
                let r = rgb_at(x + 1, y);
                let u = rgb_at(x, y - 1);
                let d = rgb_at(x, y + 1);
                let max_d = chan_max(c, l)
                    .max(chan_max(c, r))
                    .max(chan_max(c, u))
                    .max(chan_max(c, d));

                if max_d <= 1 {
                    strict_flat += 1;
                    near_flat += 1;
                } else if max_d <= 10 {
                    near_flat += 1;
                    if max_d >= 1 && max_d <= 12 {
                        let l2 = rgb_at(x - 2, y);
                        let r2 = rgb_at(x + 2, y);
                        let u2 = rgb_at(x, y - 2);
                        let d2 = rgb_at(x, y + 2);
                        let mono_axis = |p2: [i32; 3], p1: [i32; 3], mid: [i32; 3], n1: [i32; 3], n2: [i32; 3]| -> bool {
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
                        if (pre.opaque[idx - 2] && pre.opaque[idx + 2] && mono_axis(l2, l, c, r, r2))
                            || (pre.opaque[idx - 2 * wi] && pre.opaque[idx + 2 * wi] && mono_axis(u2, u, c, d, d2))
                        {
                            grad_coherent += 1;
                        }
                    }
                }
            }
        }
    }

    let denom = sampled.max(1) as f32;
    let strict_flat_frac = strict_flat as f32 / denom;
    let near_flat_frac = near_flat as f32 / denom;
    let grad_frac = grad_coherent as f32 / denom;

    if grad_frac >= 0.08 {
        return DetectedImageKind::SmoothGradient;
    }

    if near_flat_frac < 0.50 && buckets.len() > 200 {
        return DetectedImageKind::Photo;
    }

    let min_peak_cnt = (total_opaque / 400).max(12);
    let mut major_peaks: Vec<Lab> = Vec::new();
    for b in buckets {
        if b.count < min_peak_cnt {
            break;
        }
        if major_peaks.iter().all(|&pl| ciede2000(b.lab, pl) > 6.5) {
            major_peaks.push(b.lab);
            if major_peaks.len() >= 10 {
                break;
            }
        }
    }

    if strict_flat_frac >= 0.72 && exact.len() <= 64 {
        if major_peaks.len() >= 7 {
            DetectedImageKind::Illustration
        } else {
            DetectedImageKind::FlatGraphic
        }
    } else if major_peaks.len() >= 7 {
        DetectedImageKind::Illustration
    } else {
        DetectedImageKind::ScreenshotOrNoisyFlat
    }
}

fn surface_merge_de(tolerance: u8, kind: DetectedImageKind) -> f32 {
    if tolerance == 0 {
        return 0.0;
    }
    let base_at_20 = match kind {
        DetectedImageKind::FlatGraphic => 1.6,
        DetectedImageKind::Illustration => 2.2,
        DetectedImageKind::ScreenshotOrNoisyFlat => 2.0,
        _ => 2.5,
    };
    let t = tolerance as f32;
    if t <= 20.0 {
        base_at_20 * (t / 20.0)
    } else {
        base_at_20 + (t - 20.0) * 0.45
    }
}

fn extract_surface_palette(
    pre: &PreprocessedImage,
    buckets: &[BucketEntry],
    total_opaque: u32,
    kind: DetectedImageKind,
    cfg: &VectorizeConfig,
) -> Vec<Rgb8> {
    // Fast exact path for ultra-clean small-palette flat images.
    if matches!(kind, DetectedImageKind::FlatGraphic) {
        let mut exact: HashMap<u32, (Rgb8, u32)> = HashMap::new();
        for (idx, &opaque) in pre.opaque.iter().enumerate() {
            if !opaque {
                continue;
            }
            let off = idx * 4;
            let c = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]);
            exact.entry(c.to_u32()).and_modify(|e| e.1 += 1).or_insert((c, 1));
            if exact.len() > 36 {
                break;
            }
        }
        if exact.len() <= 36 {
            let mut cols: Vec<(Rgb8, u32)> = exact.into_values().collect();
            cols.sort_by(|a, b| b.1.cmp(&a.1));
            return cols.into_iter().map(|(c, _)| c).collect();
        }
    }

    let merge_de = surface_merge_de(cfg.tolerance, kind);
    let max_peaks = match kind {
        DetectedImageKind::Illustration => 48usize,
        _ => 24usize,
    };
    let min_surface_px = ((total_opaque / 600).clamp(6, 48)).min((total_opaque / 4).max(1));

    let mut peaks: Vec<(Rgb8, Lab)> = Vec::new();
    for b in buckets {
        if b.count < min_surface_px {
            break;
        }
        let rep = if b.mode_color.sq_dist_rgb(b.color) <= 64.0 {
            b.mode_color
        } else {
            b.color
        };
        let rep_lab = rep.to_lab();
        let rep_c = (rep_lab.a * rep_lab.a + rep_lab.b * rep_lab.b).sqrt();

        let is_duplicate = peaks.iter().any(|&(_, plab)| {
            let pc = (plab.a * plab.a + plab.b * plab.b).sqrt();
            if (rep_c < 9.0 && pc > 18.0) || (pc < 9.0 && rep_c > 18.0) {
                return false;
            }
            ciede2000(rep_lab, plab) <= merge_de
        });
        if !is_duplicate {
            peaks.push((rep, rep_lab));
            if peaks.len() >= max_peaks {
                break;
            }
        }
    }

    if peaks.is_empty() {
        for b in buckets.iter().take(4) {
            peaks.push((b.mode_color, b.mode_color.to_lab()));
        }
    }

    if cfg.accent_recovery && peaks.len() < max_peaks + 4 {
        let min_accent_px = (total_opaque / 2500).clamp(5, 18);
        let max_add = (max_peaks + 4).saturating_sub(peaks.len());
        let mut candidates: Vec<(Rgb8, Lab)> = Vec::new();
        for b in buckets {
            if b.count < min_accent_px {
                break;
            }
            let rep = if b.mode_color.sq_dist_rgb(b.color) <= 64.0 {
                b.mode_color
            } else {
                b.color
            };
            let rep_lab = rep.to_lab();
            let min_de = peaks
                .iter()
                .chain(candidates.iter())
                .map(|&(_, plab)| ciede2000(rep_lab, plab))
                .fold(f32::MAX, f32::min);
            if min_de > (merge_de * 2.2).max(11.5) {
                candidates.push((rep, rep_lab));
                if candidates.len() >= max_add * 3 {
                    break;
                }
            }
        }
        if !candidates.is_empty() {
            let rgbs: Vec<Rgb8> = candidates.iter().map(|&(c, _)| c).collect();
            let supported = batch_compact_interior_support(pre, &rgbs);
            for ((rep, rep_lab), ok) in candidates.into_iter().zip(supported) {
                if ok {
                    peaks.push((rep, rep_lab));
                    if peaks.len() >= max_peaks + 4 {
                        break;
                    }
                }
            }
        }
    }

    peaks.into_iter().map(|(c, _)| c).collect()
}

/// Checks in one parallel integer pass which accent candidates form at least a small compact core
/// rather than a 1-pixel edge/compression ringing halo.
fn batch_compact_interior_support(pre: &PreprocessedImage, targets: &[Rgb8]) -> Vec<bool> {
    let wi = pre.width as usize;
    let hi = pre.height as usize;
    let m = targets.len();
    if wi < 3 || hi < 3 || m == 0 {
        return vec![false; m];
    }
    let trgb: Vec<[i32; 3]> = targets
        .iter()
        .map(|t| [t.r as i32, t.g as i32, t.b as i32])
        .collect();

    let chunk_rows = (hi / rayon::current_num_threads().max(2)).clamp(32, 256);
    let y_starts: Vec<usize> = (1..(hi - 1)).step_by(chunk_rows).collect();
    let partials: Vec<Vec<(u32, u32)>> = y_starts
        .into_par_iter()
        .map(|ys| {
            let ye = (ys + chunk_rows).min(hi - 1);
            let mut counts = vec![(0u32, 0u32); m]; // (match_pixels, core_pixels)
            let is_close = |pidx: usize, t: [i32; 3]| -> bool {
                if !pre.opaque[pidx] {
                    return false;
                }
                let o = pidx * 4;
                let dr = pre.rgba[o] as i32 - t[0];
                let dg = pre.rgba[o + 1] as i32 - t[1];
                let db = pre.rgba[o + 2] as i32 - t[2];
                dr.abs() <= 16 && dg.abs() <= 16 && db.abs() <= 16 && (dr * dr + dg * dg + db * db) <= 256
            };
            for y in ys..ye {
                let row = y * wi;
                for x in 1..(wi - 1) {
                    let idx = row + x;
                    if !pre.opaque[idx] {
                        continue;
                    }
                    let off = idx * 4;
                    let r = pre.rgba[off] as i32;
                    let g = pre.rgba[off + 1] as i32;
                    let b = pre.rgba[off + 2] as i32;
                    for (ci, &t) in trgb.iter().enumerate() {
                        if counts[ci].1 >= 4 {
                            continue;
                        }
                        let dr = r - t[0];
                        if dr.abs() > 16 {
                            continue;
                        }
                        let dg = g - t[1];
                        if dg.abs() > 16 {
                            continue;
                        }
                        let db = b - t[2];
                        if db.abs() > 16 || dr * dr + dg * dg + db * db > 256 {
                            continue;
                        }
                        counts[ci].0 += 1;
                        let same_nbrs = is_close(idx - 1, t) as u8
                            + is_close(idx + 1, t) as u8
                            + is_close(idx - wi, t) as u8
                            + is_close(idx + wi, t) as u8;
                        if same_nbrs >= 2 {
                            counts[ci].1 += 1;
                        }
                    }
                }
            }
            counts
        })
        .collect();

    let mut totals = vec![(0u32, 0u32); m];
    for p in partials {
        for (ci, (mp, cp)) in p.into_iter().enumerate() {
            totals[ci].0 += mp;
            totals[ci].1 += cp;
        }
    }
    totals
        .into_iter()
        .map(|(mp, cp)| cp >= 4 || (mp >= 6 && cp >= 2))
        .collect()
}

fn absorb_spatial_fringes_and_refine_fills(
    pre: &PreprocessedImage,
    pixel_pal: &[Option<usize>],
    pal_to_group: &mut [usize],
    groups: &mut Vec<ColorGroup>,
    total_opaque: u32,
    kind: DetectedImageKind,
    tolerance: u8,
) {
    let wi = pre.width as usize;
    let hi = pre.height as usize;
    let n = wi * hi;
    let g_len = groups.len();
    if g_len < 3 || wi < 3 || hi < 3 {
        refine_group_fills_from_interior(pre, pixel_pal, pal_to_group, groups);
        return;
    }

    let merge_de = surface_merge_de(tolerance, kind);
    let max_minor_px = ((total_opaque as f32).sqrt() * 2.5).round().max(90.0) as u32;

    for _pass in 0..3 {
        let g_cur = groups.len();
        if g_cur < 3 {
            break;
        }
        let mut px_group: Vec<Option<usize>> = vec![None; n];
        for i in 0..n {
            if let Some(pi) = pixel_pal[i] {
                px_group[i] = Some(pal_to_group[pi]);
            }
        }

        let mut interior_cnt = vec![0u32; g_cur];
        let mut adj: Vec<HashMap<usize, u32>> = vec![HashMap::new(); g_cur];

        for y in 0..hi {
            let row = y * wi;
            for x in 0..wi {
                let idx = row + x;
                let Some(gi) = px_group[idx] else {
                    continue;
                };
                if x > 0 && x + 1 < wi && y > 0 && y + 1 < hi {
                    let lg = px_group[idx - 1];
                    let rg = px_group[idx + 1];
                    let ug = px_group[idx - wi];
                    let dg = px_group[idx + wi];
                    if lg == Some(gi) && rg == Some(gi) && ug == Some(gi) && dg == Some(gi) {
                        interior_cnt[gi] += 1;
                        continue;
                    }
                    let mut same = 0u8;
                    for g_opt in [lg, rg, ug, dg] {
                        if let Some(gj) = g_opt {
                            if gj == gi {
                                same += 1;
                            } else {
                                *adj[gi].entry(gj).or_insert(0) += 1;
                            }
                        }
                    }
                    if same >= 3 {
                        interior_cnt[gi] += 1;
                    }
                } else {
                    let mut same = 0u8;
                    if x > 0 {
                        if let Some(gj) = px_group[idx - 1] {
                            if gj == gi { same += 1; } else { *adj[gi].entry(gj).or_insert(0) += 1; }
                        }
                    }
                    if x + 1 < wi {
                        if let Some(gj) = px_group[idx + 1] {
                            if gj == gi { same += 1; } else { *adj[gi].entry(gj).or_insert(0) += 1; }
                        }
                    }
                    if y > 0 {
                        if let Some(gj) = px_group[idx - wi] {
                            if gj == gi { same += 1; } else { *adj[gi].entry(gj).or_insert(0) += 1; }
                        }
                    }
                    if y + 1 < hi {
                        if let Some(gj) = px_group[idx + wi] {
                            if gj == gi { same += 1; } else { *adj[gi].entry(gj).or_insert(0) += 1; }
                        }
                    }
                    if same >= 3 {
                        interior_cnt[gi] += 1;
                    }
                }
            }
        }

        let mut remap: Vec<usize> = (0..g_cur).collect();

        for gi in 0..g_cur {
            if groups[gi].area_pct >= 2.5 && groups[gi].pixel_count >= max_minor_px {
                continue;
            }
            let mut nbr_list: Vec<(usize, u32)> = adj[gi].iter().map(|(&k, &v)| (k, v)).collect();
            nbr_list.sort_by(|a, b| b.1.cmp(&a.1));
            if nbr_list.is_empty() {
                continue;
            }

            let core_frac = interior_cnt[gi] as f32 / groups[gi].pixel_count.max(1) as f32;
            let total_border: u32 = nbr_list.iter().map(|x| x.1).sum();
            let n1 = nbr_list[0].0;
            let n1_border = nbr_list[0].1;
            let gc = groups[gi].fill;
            let g_lab = gc.to_lab();

            let mut target: Option<usize> = None;

            // Bridge / AA / JPEG ringing between two larger adjacent surfaces.
            if nbr_list.len() >= 2 {
                'pair: for a_idx in 0..nbr_list.len().min(3) {
                    let ga = nbr_list[a_idx].0;
                    if groups[ga].pixel_count < groups[gi].pixel_count * 2 {
                        continue;
                    }
                    for b_idx in (a_idx + 1)..nbr_list.len().min(4) {
                        let gb = nbr_list[b_idx].0;
                        if groups[gb].pixel_count < groups[gi].pixel_count * 2 {
                            continue;
                        }
                        let ca = groups[ga].fill;
                        let cb = groups[gb].fill;
                        let vr = cb.r as f32 - ca.r as f32;
                        let vg = cb.g as f32 - ca.g as f32;
                        let vb = cb.b as f32 - ca.b as f32;
                        let len2 = vr * vr + vg * vg + vb * vb;
                        if len2 < 144.0 {
                            continue;
                        }
                        let wr = gc.r as f32 - ca.r as f32;
                        let wg = gc.g as f32 - ca.g as f32;
                        let wb = gc.b as f32 - ca.b as f32;
                        let t = ((wr * vr + wg * vg + wb * vb) / len2).clamp(-0.1, 1.1);
                        let tc = t.clamp(0.0, 1.0);
                        let pr = ca.r as f32 + tc * vr;
                        let pg = ca.g as f32 + tc * vg;
                        let pb = ca.b as f32 + tc * vb;
                        let perp_sq = (gc.r as f32 - pr).powi(2)
                            + (gc.g as f32 - pg).powi(2)
                            + (gc.b as f32 - pb).powi(2);

                        let between_ratio =
                            (nbr_list[a_idx].1 + nbr_list[b_idx].1) as f32 / total_border.max(1) as f32;
                        if (perp_sq <= 36.0 * 36.0 && (core_frac < 0.35 || groups[gi].area_pct < 0.65))
                            || (between_ratio >= 0.70 && core_frac < 0.22)
                        {
                            let de_a = ciede2000(g_lab, ca.to_lab());
                            let de_b = ciede2000(g_lab, cb.to_lab());
                            target = Some(if de_a <= de_b { ga } else { gb });
                            break 'pair;
                        }
                    }
                }
            }

            // Single-sided 1px ringing crust or near-identical ragged sibling band.
            if target.is_none() {
                let sibling_de_cap = (merge_de * 2.4).max(5.5);
                let mut best_sib: Option<(usize, f32)> = None;
                for &(nk, nk_border) in &nbr_list {
                    if groups[nk].pixel_count < groups[gi].pixel_count * 3 {
                        continue;
                    }
                    if nk_border * 4 < total_border {
                        continue;
                    }
                    let de_nk = ciede2000(g_lab, groups[nk].fill.to_lab());
                    let minor_near_dup =
                        groups[gi].area_pct < 2.0 && de_nk <= (merge_de * 1.55).max(3.0);
                    let minor_fringey = groups[gi].area_pct < 1.8
                        && groups[nk].pixel_count >= groups[gi].pixel_count * 6
                        && core_frac < 0.75
                        && de_nk <= sibling_de_cap;
                    let ringing_band = groups[gi].area_pct < 0.8
                        && groups[nk].pixel_count >= groups[gi].pixel_count * 6
                        && core_frac < 0.25
                        && de_nk <= (merge_de * 4.0).max(8.5);
                    if minor_near_dup || minor_fringey || ringing_band {
                        if best_sib.map_or(true, |(_, bd)| de_nk < bd) {
                            best_sib = Some((nk, de_nk));
                        }
                    }
                }
                if let Some((nk, _)) = best_sib {
                    target = Some(nk);
                } else if groups[n1].pixel_count > groups[gi].pixel_count {
                    let de_n1 = ciede2000(g_lab, groups[n1].fill.to_lab());
                    let tiny_crust = groups[gi].area_pct < 0.40
                        && core_frac < 0.18
                        && n1_border * 2 >= total_border
                        && de_n1 <= 24.0;
                    let noisy_patch = core_frac < 0.35 && de_n1 <= merge_de * 1.45;
                    if tiny_crust || noisy_patch {
                        target = Some(n1);
                    }
                }
            }

            if let Some(tgt) = target {
                remap[gi] = tgt;
            }
        }

        if !remap.iter().enumerate().any(|(i, &r)| i != r) {
            break;
        }

        for gi in 0..g_cur {
            let mut cur = gi;
            for _ in 0..g_cur {
                let nxt = remap[cur];
                if nxt == cur {
                    break;
                }
                if groups[nxt].pixel_count < groups[cur].pixel_count {
                    remap[cur] = cur;
                    break;
                }
                cur = nxt;
            }
            remap[gi] = cur;
        }

        let mut merged: Vec<ColorGroup> = Vec::new();
        let mut old_to_merged = vec![0usize; g_cur];
        for i in 0..g_cur {
            if remap[i] == i {
                old_to_merged[i] = merged.len();
                merged.push(groups[i].clone());
            }
        }
        for i in 0..g_cur {
            let r = remap[i];
            if r != i {
                let m_idx = old_to_merged[r];
                old_to_merged[i] = m_idx;
                merged[m_idx].pixel_count += groups[i].pixel_count;
                merged[m_idx].area_pct += groups[i].area_pct;
                merged[m_idx].children.extend(groups[i].children.clone());
            }
        }
        for slot in pal_to_group.iter_mut() {
            *slot = old_to_merged[*slot];
        }
        *groups = merged;
    }

    refine_group_fills_from_interior(pre, pixel_pal, pal_to_group, groups);
}

fn refine_group_fills_from_interior(
    pre: &PreprocessedImage,
    pixel_pal: &[Option<usize>],
    pal_to_group: &[usize],
    groups: &mut [ColorGroup],
) {
    let wi = pre.width as usize;
    let hi = pre.height as usize;
    if wi < 3 || hi < 3 || groups.is_empty() {
        return;
    }
    let mut interior_modes: Vec<HashMap<u32, (Rgb8, u32)>> = vec![HashMap::new(); groups.len()];
    let mut all_modes: Vec<HashMap<u32, (Rgb8, u32)>> = vec![HashMap::new(); groups.len()];

    let step = if wi * hi > 400_000 { 2usize } else { 1usize };
    for y in (0..hi).step_by(step) {
        for x in (0..wi).step_by(step) {
            let idx = y * wi + x;
            let Some(pi) = pixel_pal[idx] else {
                continue;
            };
            let gi = pal_to_group[pi];
            let off = idx * 4;
            let c = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]);
            all_modes[gi]
                .entry(c.to_u32())
                .and_modify(|e| e.1 += 1)
                .or_insert((c, 1));

            if x > 0 && x + 1 < wi && y > 0 && y + 1 < hi {
                let same = [idx - 1, idx + 1, idx - wi, idx + wi]
                    .into_iter()
                    .filter(|&nidx| pixel_pal[nidx].is_some_and(|npi| pal_to_group[npi] == gi))
                    .count();
                if same >= 3 {
                    interior_modes[gi]
                        .entry(c.to_u32())
                        .and_modify(|e| e.1 += 1)
                        .or_insert((c, 1));
                }
            }
        }
    }

    for (gi, g) in groups.iter_mut().enumerate() {
        let pick = if !interior_modes[gi].is_empty() {
            interior_modes[gi].values().max_by_key(|v| v.1).map(|v| v.0)
        } else {
            all_modes[gi].values().max_by_key(|v| v.1).map(|v| v.0)
        };
        if let Some(best_c) = pick {
            if ciede2000(best_c.to_lab(), g.fill.to_lab()) <= 5.0 {
                g.fill = best_c;
            }
        }
    }
}

fn merge_duplicate_fill_groups(
    pal_to_group: &mut [usize],
    groups: &mut Vec<ColorGroup>,
    merge_de: f32,
) {
    if groups.len() < 2 {
        return;
    }
    let g_len = groups.len();
    let mut remap: Vec<usize> = (0..g_len).collect();
    for i in 0..g_len {
        for j in 0..i {
            if remap[j] != j {
                continue;
            }
            let same_hex = groups[i].fill == groups[j].fill;
            let small_idx = if groups[i].pixel_count < groups[j].pixel_count { i } else { j };
            let big_idx = if small_idx == i { j } else { i };
            let minor_dup_cap = if groups[small_idx].area_pct < 1.8
                && groups[big_idx].pixel_count >= groups[small_idx].pixel_count * 4
            {
                (merge_de * 1.35).max(2.6)
            } else {
                (merge_de * 0.65).min(1.6)
            };
            let near_fill = ciede2000(groups[i].fill.to_lab(), groups[j].fill.to_lab())
                <= minor_dup_cap;
            if same_hex || near_fill {
                if groups[j].pixel_count >= groups[i].pixel_count {
                    remap[i] = j;
                } else {
                    remap[j] = i;
                }
                break;
            }
        }
    }
    if !remap.iter().enumerate().any(|(i, &r)| i != r) {
        return;
    }
    for i in 0..g_len {
        let mut cur = i;
        while remap[cur] != cur {
            cur = remap[cur];
        }
        remap[i] = cur;
    }
    let mut merged: Vec<ColorGroup> = Vec::new();
    let mut old_to_merged = vec![0usize; g_len];
    for i in 0..g_len {
        if remap[i] == i {
            old_to_merged[i] = merged.len();
            merged.push(groups[i].clone());
        }
    }
    for i in 0..g_len {
        let r = remap[i];
        if r != i {
            let m_idx = old_to_merged[r];
            old_to_merged[i] = m_idx;
            merged[m_idx].pixel_count += groups[i].pixel_count;
            merged[m_idx].area_pct += groups[i].area_pct;
            merged[m_idx].children.extend(groups[i].children.clone());
        }
    }
    for slot in pal_to_group.iter_mut() {
        *slot = old_to_merged[*slot];
    }
    *groups = merged;
}

fn extract_initial_palette_from_buckets(
    pre: &PreprocessedImage,
    buckets: &[BucketEntry],
    cfg: &VectorizeConfig,
) -> Vec<Rgb8> {
    let mut exact: HashMap<u32, (Rgb8, u32)> = HashMap::new();
    for (idx, &opaque) in pre.opaque.iter().enumerate() {
        if !opaque {
            continue;
        }
        let off = idx * 4;
        let c = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]);
        exact.entry(c.to_u32()).and_modify(|e| e.1 += 1).or_insert((c, 1));
        if exact.len() > 32 {
            break;
        }
    }
    if exact.len() <= 32 && cfg.max_colors.map_or(true, |m| exact.len() <= m) {
        let mut cols: Vec<(Rgb8, u32)> = exact.into_values().collect();
        cols.sort_by(|a, b| b.1.cmp(&a.1));
        return cols.into_iter().map(|(c, _)| c).collect();
    }

    let k_target = cfg.max_colors.unwrap_or_else(|| match cfg.model {
        Model::Photo if cfg.tolerance <= 12 => 48,
        Model::Photo => 32,
        Model::Clipart if buckets.len() > 220 => 24,
        _ => 16,
    });
    let k = k_target.min(buckets.len()).max(1);

    let mut palette = weighted_kmeans_lab(buckets, k, cfg.model);
    if cfg.accent_recovery && cfg.max_colors.map_or(true, |m| palette.len() < m) {
        let total_opaque: u32 = buckets.iter().map(|b| b.count).sum();
        let cap = cfg.max_colors.unwrap_or(k + 2);
        recover_uncovered_accents(buckets, &mut palette, total_opaque, cap);
    }
    palette
}

pub fn suggest_palette_candidates(pre: &PreprocessedImage, counts: &[usize]) -> Vec<Vec<Rgb8>> {
    let mut buckets = build_5bit_histogram(&pre.rgba, &pre.opaque);
    if buckets.is_empty() {
        return Vec::new();
    }
    buckets.sort_by(|a, b| b.count.cmp(&a.count));
    counts
        .iter()
        .copied()
        .filter(|&k| k >= 1)
        .map(|k| weighted_kmeans_lab(&buckets, k.min(buckets.len()), Model::Clipart))
        .collect()
}

fn recover_uncovered_accents(
    buckets: &[BucketEntry],
    palette: &mut Vec<Rgb8>,
    total_opaque: u32,
    cap: usize,
) {
    let min_cnt = (total_opaque / 1000).max(16);
    let min_sq_dist = 18.0f32 * 18.0f32;
    let mut pal_labs: Vec<Lab> = palette.iter().map(|&c| rgb_to_lab(c)).collect();

    while palette.len() < cap {
        let mut best: Option<(u32, Rgb8)> = None;
        for b in buckets {
            if b.count < min_cnt {
                continue;
            }
            let min_d = pal_labs
                .iter()
                .map(|&pl| b.lab.sq_dist(pl))
                .fold(f32::MAX, f32::min);
            if min_d > min_sq_dist && best.map_or(true, |(bc, _)| b.count > bc) {
                best = Some((b.count, b.mode_color));
            }
        }
        let Some((_, color)) = best else {
            break;
        };
        if palette.contains(&color) {
            break;
        }
        pal_labs.push(rgb_to_lab(color));
        palette.push(color);
    }
}

fn refine_edge_labels_mrf(
    pre: &PreprocessedImage,
    palette: &[Rgb8],
    pal_labs: &[Lab],
    pixel_pal: &mut [Option<usize>],
    pal_counts: &mut [u32],
) {
    let wi = pre.width as usize;
    let hi = pre.height as usize;
    let p_len = palette.len();

    let rows: Vec<Vec<(usize, Vec<(usize, f32, f32)>)>> = (0..hi)
        .into_par_iter()
        .map(|y| {
            let mut row_hits = Vec::new();
            let row = y * wi;
            for x in 0..wi {
                let idx = row + x;
                let Some(cur_pi) = pixel_pal[idx] else {
                    continue;
                };

                let mut cands_buf = [0usize; 8];
                cands_buf[0] = cur_pi;
                let mut cands_len = 1usize;

                let y0 = y.saturating_sub(2);
                let y1 = (y + 2).min(hi - 1);
                let x0 = x.saturating_sub(2);
                let x1 = (x + 2).min(wi - 1);
                for ny in y0..=y1 {
                    let nrow = ny * wi;
                    for nx in x0..=x1 {
                        if let Some(npi) = pixel_pal[nrow + nx] {
                            if !cands_buf[..cands_len].contains(&npi) {
                                if cands_len < 8 {
                                    cands_buf[cands_len] = npi;
                                    cands_len += 1;
                                }
                            }
                        }
                    }
                }
                if cands_len < 2 {
                    continue;
                }
                let cands = &cands_buf[..cands_len];

                let off = idx * 4;
                let pc = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]);
                let p_lab = rgb_to_lab(pc);

                let mut bracketed_by_others = false;
                let mut best_bracket: Option<(usize, f32)> = None;
                for i in 0..cands.len() {
                    if cands[i] == cur_pi {
                        continue;
                    }
                    let ca = palette[cands[i]];
                    for j in (i + 1)..cands.len() {
                        if cands[j] == cur_pi {
                            continue;
                        }
                        let cb = palette[cands[j]];
                        let vr = cb.r as f32 - ca.r as f32;
                        let vg = cb.g as f32 - ca.g as f32;
                        let vb = cb.b as f32 - ca.b as f32;
                        let len2 = vr * vr + vg * vg + vb * vb;
                        if len2 < 900.0 {
                            continue;
                        }
                        let wr = pc.r as f32 - ca.r as f32;
                        let wg = pc.g as f32 - ca.g as f32;
                        let wb = pc.b as f32 - ca.b as f32;
                        let t = (wr * vr + wg * vg + wb * vb) / len2;
                        if !(0.05..=0.95).contains(&t) {
                            continue;
                        }
                        let pr = ca.r as f32 + t * vr;
                        let pg = ca.g as f32 + t * vg;
                        let pb = ca.b as f32 + t * vb;
                        let perp_sq = (pc.r as f32 - pr).powi(2)
                            + (pc.g as f32 - pg).powi(2)
                            + (pc.b as f32 - pb).powi(2);
                        if perp_sq <= 196.0 {
                            bracketed_by_others = true;
                            let target = if t < 0.5 { cands[i] } else { cands[j] };
                            if best_bracket.map_or(true, |(_, bd)| perp_sq < bd) {
                                best_bracket = Some((target, perp_sq));
                            }
                        }
                    }
                }
                if bracketed_by_others && best_bracket.is_some() {
                    let non_cur = cands.iter().filter(|&&pi| pi != cur_pi).count();
                    if non_cur >= 2 {
                        let target = best_bracket.unwrap().0;
                        row_hits.push((idx, vec![(target, 1.0, 0.0)]));
                        continue;
                    }
                }
                if p_lab.sq_dist(pal_labs[cur_pi]) < 2.0 {
                    continue;
                }

                let mut min_d = [0.0f32; 8];
                for (ci, &pi) in cands.iter().enumerate() {
                    min_d[ci] = ciede2000(p_lab, pal_labs[pi]);
                }

                for i in 0..cands.len() {
                    let ca = palette[cands[i]];
                    for j in (i + 1)..cands.len() {
                        let cb = palette[cands[j]];
                        let vr = cb.r as f32 - ca.r as f32;
                        let vg = cb.g as f32 - ca.g as f32;
                        let vb = cb.b as f32 - ca.b as f32;
                        let len2 = vr * vr + vg * vg + vb * vb;
                        if len2 < 64.0 {
                            continue;
                        }
                        let wr = pc.r as f32 - ca.r as f32;
                        let wg = pc.g as f32 - ca.g as f32;
                        let wb = pc.b as f32 - ca.b as f32;
                        let t = (wr * vr + wg * vg + wb * vb) / len2;
                        if !(-0.05..=1.05).contains(&t) {
                            continue;
                        }
                        let tc = t.clamp(0.0, 1.0);
                        let nr = (ca.r as f32 + tc * vr).round().clamp(0.0, 255.0) as u8;
                        let ng = (ca.g as f32 + tc * vg).round().clamp(0.0, 255.0) as u8;
                        let nb = (ca.b as f32 + tc * vb).round().clamp(0.0, 255.0) as u8;
                        let line_d = ciede2000(p_lab, Rgb8::new(nr, ng, nb).to_lab());
                        if t < 0.5 && line_d < min_d[i] {
                            min_d[i] = line_d;
                        } else if t >= 0.5 && line_d < min_d[j] {
                            min_d[j] = line_d;
                        }
                    }
                }

                let mut entry: Vec<(usize, f32, f32)> = Vec::with_capacity(cands.len());
                let mut total_w = 0.0f32;
                for (ci, &pi) in cands.iter().enumerate() {
                    let w = (-0.05 * min_d[ci]).exp();
                    total_w += w;
                    entry.push((pi, w, min_d[ci]));
                }
                if total_w > 0.0 {
                    for item in &mut entry {
                        item.1 /= total_w;
                    }
                }
                row_hits.push((idx, entry));
            }
            row_hits
        })
        .collect();

    let mut border_indices = Vec::new();
    let mut probs: HashMap<usize, Vec<(usize, f32, f32)>> = HashMap::new();
    for row_hits in rows {
        for (idx, entry) in row_hits {
            border_indices.push(idx);
            probs.insert(idx, entry);
        }
    }

    if border_indices.is_empty() {
        return;
    }

    let prob_of = |idx: usize, target: usize, probs: &HashMap<usize, Vec<(usize, f32, f32)>>| -> f32 {
        if let Some(list) = probs.get(&idx) {
            list.iter().find(|x| x.0 == target).map_or(0.0, |x| x.1)
        } else if pixel_pal[idx] == Some(target) {
            1.0
        } else {
            0.0
        }
    };

    let mut updates: Vec<(usize, usize)> = Vec::with_capacity(border_indices.len());
    for &idx in &border_indices {
        let x = idx % wi;
        let y = idx / wi;
        let Some(list) = probs.get(&idx) else {
            continue;
        };
        let mut best_pi = pixel_pal[idx].unwrap_or(0);
        let mut best_p = -1.0f32;

        for &(pi, p_self, d_self) in list {
            if d_self >= 12.0 || pi >= p_len {
                continue;
            }
            let mut sum_nbr = 0.0f32;
            let mut cnt_nbr = 0.0f32;
            if x > 0 {
                sum_nbr += prob_of(idx - 1, pi, &probs);
                cnt_nbr += 1.0;
            }
            if x + 1 < wi {
                sum_nbr += prob_of(idx + 1, pi, &probs);
                cnt_nbr += 1.0;
            }
            if y > 0 {
                sum_nbr += prob_of(idx - wi, pi, &probs);
                cnt_nbr += 1.0;
            }
            if y + 1 < hi {
                sum_nbr += prob_of(idx + wi, pi, &probs);
                cnt_nbr += 1.0;
            }
            let avg_nbr = if cnt_nbr > 0.0 { sum_nbr / cnt_nbr } else { p_self };
            let relaxed = (2.0 * p_self + avg_nbr) / 3.0;
            if relaxed > best_p {
                best_p = relaxed;
                best_pi = pi;
            }
        }
        if Some(best_pi) != pixel_pal[idx] && best_p > 0.0 {
            updates.push((idx, best_pi));
        }
    }

    for (idx, new_pi) in updates {
        if let Some(old_pi) = pixel_pal[idx] {
            pal_counts[old_pi] = pal_counts[old_pi].saturating_sub(1);
        }
        pixel_pal[idx] = Some(new_pi);
        pal_counts[new_pi] += 1;
    }
}

fn weighted_kmeans_lab(buckets: &[BucketEntry], k: usize, model: Model) -> Vec<Rgb8> {
    if buckets.is_empty() {
        return Vec::new();
    }
    if buckets.len() <= k {
        return buckets.iter().map(|b| b.mode_color).collect();
    }

    let mut centers: Vec<Lab> = Vec::with_capacity(k);
    centers.push(buckets[0].lab);
    let mut min_dist = vec![f32::MAX; buckets.len()];

    for _ in 1..k {
        let last = *centers.last().unwrap();
        let mut best_idx = 0usize;
        let mut best_score = -1.0f64;
        for (i, b) in buckets.iter().enumerate() {
            let d = b.lab.sq_dist(last);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
            let score = (min_dist[i] as f64) * (b.count as f64).sqrt();
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        centers.push(buckets[best_idx].lab);
    }

    let mut assign = vec![0usize; buckets.len()];
    for _iter in 0..12 {
        let mut changed = false;
        for (i, b) in buckets.iter().enumerate() {
            let mut best = 0;
            let mut best_d = f32::MAX;
            for (ci, &clab) in centers.iter().enumerate() {
                let d = b.lab.sq_dist(clab);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            if assign[i] != best {
                assign[i] = best;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut sl = vec![0.0f64; k];
        let mut sa = vec![0.0f64; k];
        let mut sb = vec![0.0f64; k];
        let mut sw = vec![0.0f64; k];
        for (i, b) in buckets.iter().enumerate() {
            let ci = assign[i];
            let w = b.count as f64;
            sl[ci] += b.lab.l as f64 * w;
            sa[ci] += b.lab.a as f64 * w;
            sb[ci] += b.lab.b as f64 * w;
            sw[ci] += w;
        }
        for ci in 0..k {
            if sw[ci] > 0.0 {
                centers[ci] = Lab {
                    l: (sl[ci] / sw[ci]) as f32,
                    a: (sa[ci] / sw[ci]) as f32,
                    b: (sb[ci] / sw[ci]) as f32,
                };
            }
        }
    }

    let mut best_bucket = vec![None::<(u32, Rgb8)>; k];
    let mut sum_r = vec![0u64; k];
    let mut sum_g = vec![0u64; k];
    let mut sum_b = vec![0u64; k];
    let mut sum_w = vec![0u64; k];

    for (i, b) in buckets.iter().enumerate() {
        let ci = assign[i];
        let c = b.count;
        sum_r[ci] += b.color.r as u64 * c as u64;
        sum_g[ci] += b.color.g as u64 * c as u64;
        sum_b[ci] += b.color.b as u64 * c as u64;
        sum_w[ci] += c as u64;
        match best_bucket[ci] {
            Some((bc, _)) if bc >= c => {}
            _ => best_bucket[ci] = Some((c, b.mode_color)),
        }
    }

    let mut result = Vec::new();
    for ci in 0..k {
        if sum_w[ci] == 0 {
            continue;
        }
        let color = match model {
            Model::Photo => Rgb8::new(
                (sum_r[ci] / sum_w[ci]) as u8,
                (sum_g[ci] / sum_w[ci]) as u8,
                (sum_b[ci] / sum_w[ci]) as u8,
            ),
            _ => best_bucket[ci].unwrap().1,
        };
        if !result.contains(&color) {
            result.push(color);
        }
    }
    result
}
