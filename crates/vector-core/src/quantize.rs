use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::color::{build_5bit_histogram, ciede2000, rgb_to_lab, BucketEntry, Lab, Rgb8};
use crate::config::{Model, SortMode, VectorizeConfig};
use crate::preprocess::PreprocessedImage;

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

    let initial_palette: Vec<Rgb8> = if let Some(custom) = &cfg.custom_palette {
        custom.clone()
    } else {
        extract_initial_palette(pre, cfg)
    };

    let pal_labs: Vec<Lab> = initial_palette.iter().map(|&c| rgb_to_lab(c)).collect();

    let mut cache: HashMap<u32, usize> = HashMap::with_capacity(2048);
    let mut pixel_pal = vec![None; n];
    let mut pal_counts = vec![0u32; initial_palette.len()];

    for i in 0..n {
        if !pre.opaque[i] {
            continue;
        }
        let off = i * 4;
        let c = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]);
        let key = c.to_u32();
        let best_idx = if let Some(&cached) = cache.get(&key) {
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
            best
        };
        pixel_pal[i] = Some(best_idx);
        pal_counts[best_idx] += 1;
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

fn extract_initial_palette(pre: &PreprocessedImage, cfg: &VectorizeConfig) -> Vec<Rgb8> {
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

    let mut buckets = build_5bit_histogram(&pre.rgba, &pre.opaque);
    buckets.sort_by(|a, b| b.count.cmp(&a.count));

    let k_target = cfg.max_colors.unwrap_or_else(|| match cfg.model {
        Model::Photo if cfg.tolerance <= 12 => 48,
        Model::Photo => 32,
        Model::Clipart if buckets.len() > 220 => 24,
        _ => 16,
    });
    let k = k_target.min(buckets.len()).max(1);

    let mut palette = weighted_kmeans_lab(&buckets, k, cfg.model);
    if cfg.accent_recovery && cfg.max_colors.map_or(true, |m| palette.len() < m) {
        let total_opaque: u32 = buckets.iter().map(|b| b.count).sum();
        let cap = cfg.max_colors.unwrap_or(k + 2);
        recover_uncovered_accents(&buckets, &mut palette, total_opaque, cap);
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

    let mut border_indices = Vec::new();
    let mut probs: HashMap<usize, Vec<(usize, f32, f32)>> = HashMap::new();

    for y in 0..hi {
        for x in 0..wi {
            let idx = y * wi + x;
            let Some(cur_pi) = pixel_pal[idx] else {
                continue;
            };
            let off = idx * 4;
            let pc = Rgb8::new(pre.rgba[off], pre.rgba[off + 1], pre.rgba[off + 2]);
            let p_lab = rgb_to_lab(pc);

            let mut cands = Vec::with_capacity(8);
            cands.push(cur_pi);
            for dy in -2isize..=2 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= hi as isize {
                    continue;
                }
                for dx in -2isize..=2 {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= wi as isize {
                        continue;
                    }
                    if let Some(npi) = pixel_pal[ny as usize * wi + nx as usize] {
                        if !cands.contains(&npi) && cands.len() < 8 {
                            cands.push(npi);
                        }
                    }
                }
            }
            if cands.len() < 2 {
                continue;
            }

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
                // Ensure the transition pixel isn't deep inside a uniform 5x5 patch of `cur_pi`.
                let non_cur = (0..cands.len()).filter(|&k| cands[k] != cur_pi).count();
                if non_cur >= 2 {
                    let target = best_bracket.unwrap().0;
                    border_indices.push(idx);
                    probs.insert(idx, vec![(target, 1.0, 0.0)]);
                    continue;
                }
            }
            if p_lab.sq_dist(pal_labs[cur_pi]) < 2.0 {
                continue;
            }

            let mut min_d: Vec<f32> = cands
                .iter()
                .map(|&pi| ciede2000(p_lab, pal_labs[pi]))
                .collect();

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
