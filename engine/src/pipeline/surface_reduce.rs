use std::collections::HashMap;

use rayon::prelude::*;

use crate::color::{ciede2000, BucketEntry, Lab, Rgb8};
use crate::config::VectorizeConfig;
use crate::preprocess::PreprocessedImage;

use super::quantize::{ColorGroup, DetectedImageKind};

pub(crate) fn surface_merge_de(tolerance: u8, kind: DetectedImageKind) -> f32 {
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

pub(crate) fn extract_surface_palette(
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
            cols.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_u32().cmp(&b.0.to_u32())));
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
        let min_accent_px = (total_opaque / 2500).clamp(5, 14);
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

pub(crate) fn absorb_spatial_fringes_and_refine_fills(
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

        let track_diag = groups
            .iter()
            .any(|g| g.area_pct < 0.40 && g.pixel_count < max_minor_px);
        let mut interior_cnt = vec![0u32; g_cur];
        let mut conn8_cnt = if track_diag { vec![0u32; g_cur] } else { Vec::new() };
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
                    if track_diag && groups[gi].area_pct < 0.40 && groups[gi].pixel_count < max_minor_px {
                        if same >= 2 {
                            conn8_cnt[gi] += 1;
                        } else {
                            let mut diag_same = 0u8;
                            for dg_opt in [
                                px_group[idx - wi - 1],
                                px_group[idx - wi + 1],
                                px_group[idx + wi - 1],
                                px_group[idx + wi + 1],
                            ] {
                                if dg_opt == Some(gi) {
                                    diag_same += 1;
                                }
                            }
                            if same + diag_same >= 2 {
                                conn8_cnt[gi] += 1;
                            }
                        }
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
            nbr_list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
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
                    let conn8_frac = if track_diag {
                        conn8_cnt[gi] as f32 / groups[gi].pixel_count.max(1) as f32
                    } else {
                        0.0
                    };
                    let is_thin_stroke = groups[gi].pixel_count >= 12
                        && conn8_frac >= 0.78
                        && n1_border * 20 >= total_border * 19;
                    let tiny_crust = !is_thin_stroke
                        && groups[gi].area_pct < 0.40
                        && core_frac < 0.18
                        && n1_border * 2 >= total_border
                        && de_n1 <= 24.0;
                    let noisy_patch = !is_thin_stroke && core_frac < 0.35 && de_n1 <= merge_de * 1.45;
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

pub(crate) fn refine_group_fills_from_interior(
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
            interior_modes[gi]
                .values()
                .max_by_key(|v| (v.1, std::cmp::Reverse(v.0.to_u32())))
                .map(|v| v.0)
        } else {
            all_modes[gi]
                .values()
                .max_by_key(|v| (v.1, std::cmp::Reverse(v.0.to_u32())))
                .map(|v| v.0)
        };
        if let Some(best_c) = pick {
            if ciede2000(best_c.to_lab(), g.fill.to_lab()) <= 5.0 {
                g.fill = best_c;
            }
        }
    }
}

pub(crate) fn merge_duplicate_fill_groups(
    pal_to_group: &mut [usize],
    groups: &mut Vec<ColorGroup>,
    merge_de: f32,
) {
    if groups.len() < 2 {
        return;
    }
    let g_len = groups.len();
    let labs: Vec<Lab> = groups.iter().map(|g| g.fill.to_lab()).collect();
    let mut order: Vec<usize> = (0..g_len).collect();
    order.sort_by(|&a, &b| {
        groups[a]
            .pixel_count
            .cmp(&groups[b].pixel_count)
            .then_with(|| groups[a].fill.to_u32().cmp(&groups[b].fill.to_u32()))
    });

    let mut remap: Vec<usize> = (0..g_len).collect();
    for i in order {
        let mut best: Option<(usize, f32)> = None;
        for j in 0..g_len {
            if j == i || remap[j] != j {
                continue;
            }
            let i_key = (groups[i].pixel_count, std::cmp::Reverse(groups[i].fill.to_u32()), std::cmp::Reverse(i));
            let j_key = (groups[j].pixel_count, std::cmp::Reverse(groups[j].fill.to_u32()), std::cmp::Reverse(j));
            if j_key <= i_key {
                continue;
            }
            let same_hex = groups[i].fill == groups[j].fill;
            let minor_dup_cap = if groups[i].area_pct < 1.8
                && groups[j].pixel_count >= groups[i].pixel_count * 4
            {
                (merge_de * 1.35).max(2.6)
            } else if groups[i].area_pct < 6.0
                && groups[j].pixel_count >= groups[i].pixel_count * 8
                && groups[i].fill.sq_dist_rgb(groups[j].fill) <= 49.0
            {
                (merge_de * 1.35).max(2.6)
            } else {
                (merge_de * 0.65).min(1.6)
            };
            let de = if same_hex { 0.0 } else { ciede2000(labs[i], labs[j]) };
            if same_hex || de <= minor_dup_cap {
                if best.map_or(true, |(_, bde)| de < bde) {
                    best = Some((j, de));
                }
            }
        }
        if let Some((target, _)) = best {
            remap[i] = target;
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

