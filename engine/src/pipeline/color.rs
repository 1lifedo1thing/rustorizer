use std::f32::consts::PI;
use std::sync::LazyLock;

use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Rgb8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb8 {
    pub const BLACK: Self = Self { r: 0, g: 0, b: 0 };
    pub const WHITE: Self = Self { r: 255, g: 255, b: 255 };

    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    pub fn from_hex(hex: &str) -> Result<Self, String> {
        let s = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
        if s.len() != 6 {
            return Err(format!("invalid hex color '{hex}'"));
        }
        let r = u8::from_str_radix(&s[0..2], 16).map_err(|e| e.to_string())?;
        let g = u8::from_str_radix(&s[2..4], 16).map_err(|e| e.to_string())?;
        let b = u8::from_str_radix(&s[4..6], 16).map_err(|e| e.to_string())?;
        Ok(Self { r, g, b })
    }

    pub fn to_hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }

    pub fn to_u32(self) -> u32 {
        ((self.r as u32) << 16) | ((self.g as u32) << 8) | (self.b as u32)
    }

    /// Relative luminance (ITU-R BT.709).
    pub fn luminance(self) -> f32 {
        0.2126 * (self.r as f32) + 0.7152 * (self.g as f32) + 0.0722 * (self.b as f32)
    }

    /// HSV hue in [0, 360).
    pub fn hue(self) -> f32 {
        let r = self.r as f32 / 255.0;
        let g = self.g as f32 / 255.0;
        let b = self.b as f32 / 255.0;
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let delta = max - min;
        if delta < 1e-6 {
            return 0.0;
        }
        let mut h = if (max - r).abs() < 1e-6 {
            60.0 * (((g - b) / delta) % 6.0)
        } else if (max - g).abs() < 1e-6 {
            60.0 * ((b - r) / delta + 2.0)
        } else {
            60.0 * ((r - g) / delta + 4.0)
        };
        if h < 0.0 {
            h += 360.0;
        }
        h
    }

    #[inline]
    pub fn sq_dist_rgb(self, other: Self) -> f32 {
        let dr = self.r as f32 - other.r as f32;
        let dg = self.g as f32 - other.g as f32;
        let db = self.b as f32 - other.b as f32;
        dr * dr + dg * dg + db * db
    }

    #[inline]
    pub fn to_lab(self) -> Lab {
        rgb_to_lab(self)
    }
}

impl Serialize for Rgb8 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Rgb8 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Rgb8::from_hex(&s).map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Lab {
    #[inline]
    pub fn sq_dist(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        dl * dl + da * da + db * db
    }
}

static SRGB_TO_LINEAR: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let s = i as f32 / 255.0;
        *slot = if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
});

#[inline]
pub(crate) fn srgb_to_linear(v: u8) -> f32 {
    SRGB_TO_LINEAR[v as usize]
}

#[inline]
pub(crate) fn linear_to_srgb(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
fn f_lab(t: f32) -> f32 {
    const EPS: f32 = 216.0 / 24389.0;
    const KAPPA: f32 = 24389.0 / 27.0;
    if t > EPS {
        t.cbrt()
    } else {
        (KAPPA * t + 16.0) / 116.0
    }
}

/// Convert sRGB (`Rgb8`) to CIE L*a*b* (D65 illuminant).
pub fn rgb_to_lab(c: Rgb8) -> Lab {
    let lut = &*SRGB_TO_LINEAR;
    let r = lut[c.r as usize];
    let g = lut[c.g as usize];
    let b = lut[c.b as usize];

    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    let fx = f_lab(x);
    let fy = f_lab(y);
    let fz = f_lab(z);

    Lab {
        l: 116.0 * fy - 16.0,
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
    }
}

/// Standard Sharma, Wu, Dalal (2005) CIEDE2000 perceptual color difference.
pub fn ciede2000(lab1: Lab, lab2: Lab) -> f32 {
    let l1 = lab1.l as f64;
    let a1 = lab1.a as f64;
    let b1 = lab1.b as f64;
    let l2 = lab2.l as f64;
    let a2 = lab2.a as f64;
    let b2 = lab2.b as f64;

    let c1 = (a1 * a1 + b1 * b1).sqrt();
    let c2 = (a2 * a2 + b2 * b2).sqrt();
    let avg_c = 0.5 * (c1 + c2);
    let avg_c7 = avg_c.powi(7);
    let pow25_7 = 25.0_f64.powi(7);
    let g = 0.5 * (1.0 - (avg_c7 / (avg_c7 + pow25_7)).sqrt());

    let a1_p = (1.0 + g) * a1;
    let a2_p = (1.0 + g) * a2;
    let c1_p = (a1_p * a1_p + b1 * b1).sqrt();
    let c2_p = (a2_p * a2_p + b2 * b2).sqrt();

    let h1_p = if c1_p < 1e-12 {
        0.0
    } else {
        b1.atan2(a1_p).rem_euclid(2.0 * std::f64::consts::PI)
    };
    let h2_p = if c2_p < 1e-12 {
        0.0
    } else {
        b2.atan2(a2_p).rem_euclid(2.0 * std::f64::consts::PI)
    };

    let d_l_p = l2 - l1;
    let d_c_p = c2_p - c1_p;

    let prod_c = c1_p * c2_p;
    let d_h_p_rad = if prod_c < 1e-12 {
        0.0
    } else {
        let diff = h2_p - h1_p;
        if diff.abs() <= std::f64::consts::PI {
            diff
        } else if diff > std::f64::consts::PI {
            diff - 2.0 * std::f64::consts::PI
        } else {
            diff + 2.0 * std::f64::consts::PI
        }
    };
    let d_cap_h_p = 2.0 * prod_c.sqrt() * (0.5 * d_h_p_rad).sin();

    let avg_l_p = 0.5 * (l1 + l2);
    let avg_c_p = 0.5 * (c1_p + c2_p);
    let avg_h_p = if prod_c < 1e-12 {
        h1_p + h2_p
    } else if (h1_p - h2_p).abs() <= std::f64::consts::PI {
        0.5 * (h1_p + h2_p)
    } else if (h1_p + h2_p) < 2.0 * std::f64::consts::PI {
        0.5 * (h1_p + h2_p + 2.0 * std::f64::consts::PI)
    } else {
        0.5 * (h1_p + h2_p - 2.0 * std::f64::consts::PI)
    };

    let pi64 = PI as f64;
    let t = 1.0 - 0.17 * (avg_h_p - pi64 / 6.0).cos()
        + 0.24 * (2.0 * avg_h_p).cos()
        + 0.32 * (3.0 * avg_h_p + pi64 / 30.0).cos()
        - 0.20 * (4.0 * avg_h_p - 63.0 * pi64 / 180.0).cos();

    let d_theta = (30.0 * pi64 / 180.0)
        * (-((avg_h_p * 180.0 / pi64 - 275.0) / 25.0).powi(2)).exp();
    let avg_c_p7 = avg_c_p.powi(7);
    let r_c = 2.0 * (avg_c_p7 / (avg_c_p7 + pow25_7)).sqrt();

    let l_term = (avg_l_p - 50.0).powi(2);
    let s_l = 1.0 + (0.015 * l_term) / (20.0 + l_term).sqrt();
    let s_c = 1.0 + 0.045 * avg_c_p;
    let s_h = 1.0 + 0.015 * avg_c_p * t;
    let r_t = -(2.0 * d_theta).sin() * r_c;

    let dl_s = d_l_p / s_l;
    let dc_s = d_c_p / s_c;
    let dh_s = d_cap_h_p / s_h;

    (dl_s * dl_s + dc_s * dc_s + dh_s * dh_s + r_t * dc_s * dh_s)
        .max(0.0)
        .sqrt() as f32
}

/// 5-bit RGB bucketed histogram (`32,768` buckets), ported from `CmpCustomPaletteEditor`.
#[derive(Clone, Debug)]
pub struct BucketEntry {
    pub color: Rgb8,
    pub mode_color: Rgb8,
    pub lab: Lab,
    pub count: u32,
}

pub fn build_5bit_histogram(rgba: &[u8], opaque_mask: &[bool]) -> Vec<BucketEntry> {
    const BUCKETS: usize = 32768;
    struct HistAcc {
        counts: Vec<u32>,
        sum_r: Vec<u64>,
        sum_g: Vec<u64>,
        sum_b: Vec<u64>,
        first_rgb: Vec<u32>,
        multi: Vec<bool>,
    }
    impl HistAcc {
        fn new() -> Self {
            Self {
                counts: vec![0u32; BUCKETS],
                sum_r: vec![0u64; BUCKETS],
                sum_g: vec![0u64; BUCKETS],
                sum_b: vec![0u64; BUCKETS],
                first_rgb: vec![u32::MAX; BUCKETS],
                multi: vec![false; BUCKETS],
            }
        }
        #[inline]
        fn push_pixel(&mut self, r: u8, g: u8, b: u8) {
            let rgb24 = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
            let k = (((r as usize) >> 3) << 10) | (((g as usize) >> 3) << 5) | ((b as usize) >> 3);
            if self.counts[k] == 0 {
                self.first_rgb[k] = rgb24;
            } else if !self.multi[k] && self.first_rgb[k] != rgb24 {
                self.multi[k] = true;
            }
            self.counts[k] += 1;
            self.sum_r[k] += r as u64;
            self.sum_g[k] += g as u64;
            self.sum_b[k] += b as u64;
        }
        fn merge_from(&mut self, other: &Self) {
            for k in 0..BUCKETS {
                let oc = other.counts[k];
                if oc == 0 {
                    continue;
                }
                if self.counts[k] == 0 {
                    self.first_rgb[k] = other.first_rgb[k];
                    self.multi[k] = other.multi[k];
                } else if !self.multi[k]
                    && (other.multi[k] || self.first_rgb[k] != other.first_rgb[k])
                {
                    self.multi[k] = true;
                }
                self.counts[k] += oc;
                self.sum_r[k] += other.sum_r[k];
                self.sum_g[k] += other.sum_g[k];
                self.sum_b[k] += other.sum_b[k];
            }
        }
    }

    let n = opaque_mask.len();
    let acc = if n >= 32_768 {
        const CHUNK: usize = 16_384;
        (0..n)
            .into_par_iter()
            .step_by(CHUNK)
            .fold(HistAcc::new, |mut h, start| {
                let end = (start + CHUNK).min(n);
                for idx in start..end {
                    if !opaque_mask[idx] {
                        continue;
                    }
                    let off = idx * 4;
                    h.push_pixel(rgba[off], rgba[off + 1], rgba[off + 2]);
                }
                h
            })
            .reduce(HistAcc::new, |mut a, b| {
                a.merge_from(&b);
                a
            })
    } else {
        let mut h = HistAcc::new();
        for idx in 0..n {
            if !opaque_mask[idx] {
                continue;
            }
            let off = idx * 4;
            h.push_pixel(rgba[off], rgba[off + 1], rgba[off + 2]);
        }
        h
    };

    // Resolve exact true mode for mixed 5-bit buckets deterministically regardless of thread count.
    let mut mixed_slot = vec![u32::MAX; BUCKETS];
    let mut mixed_count = 0usize;
    for k in 0..BUCKETS {
        if acc.counts[k] > 0 && acc.multi[k] {
            mixed_slot[k] = mixed_count as u32;
            mixed_count += 1;
        }
    }

    let mut mixed_modes: Vec<Rgb8> = Vec::new();
    if mixed_count > 0 && mixed_count <= 2048 {
        let total_sub = mixed_count * 512;
        let sub_counts = if n >= 32_768 {
            const CHUNK: usize = 16_384;
            (0..n)
                .into_par_iter()
                .step_by(CHUNK)
                .fold(
                    || vec![0u32; total_sub],
                    |mut sub, start| {
                        let end = (start + CHUNK).min(n);
                        for idx in start..end {
                            if !opaque_mask[idx] {
                                continue;
                            }
                            let off = idx * 4;
                            let r = rgba[off];
                            let g = rgba[off + 1];
                            let b = rgba[off + 2];
                            let k = (((r as usize) >> 3) << 10)
                                | (((g as usize) >> 3) << 5)
                                | ((b as usize) >> 3);
                            let slot = mixed_slot[k];
                            if slot != u32::MAX {
                                let sub9 = (((r as usize) & 7) << 6)
                                    | (((g as usize) & 7) << 3)
                                    | ((b as usize) & 7);
                                sub[slot as usize * 512 + sub9] += 1;
                            }
                        }
                        sub
                    },
                )
                .reduce(
                    || vec![0u32; total_sub],
                    |mut a, b| {
                        for (av, &bv) in a.iter_mut().zip(b.iter()) {
                            *av += bv;
                        }
                        a
                    },
                )
        } else {
            let mut sub = vec![0u32; total_sub];
            for (idx, &opaque) in opaque_mask.iter().enumerate() {
                if !opaque {
                    continue;
                }
                let off = idx * 4;
                let r = rgba[off];
                let g = rgba[off + 1];
                let b = rgba[off + 2];
                let k = (((r as usize) >> 3) << 10)
                    | (((g as usize) >> 3) << 5)
                    | ((b as usize) >> 3);
                let slot = mixed_slot[k];
                if slot != u32::MAX {
                    let sub9 =
                        (((r as usize) & 7) << 6) | (((g as usize) & 7) << 3) | ((b as usize) & 7);
                    sub[slot as usize * 512 + sub9] += 1;
                }
            }
            sub
        };

        mixed_modes.reserve(mixed_count);
        for k in 0..BUCKETS {
            let slot = mixed_slot[k];
            if slot == u32::MAX {
                continue;
            }
            let base_r = ((k >> 10) & 31) << 3;
            let base_g = ((k >> 5) & 31) << 3;
            let base_b = (k & 31) << 3;
            let base = slot as usize * 512;
            let mut best_sub = 0usize;
            let mut best_cnt = 0u32;
            for sub9 in 0..512 {
                let c = sub_counts[base + sub9];
                if c > best_cnt {
                    best_cnt = c;
                    best_sub = sub9;
                }
            }
            mixed_modes.push(Rgb8::new(
                (base_r | ((best_sub >> 6) & 7)) as u8,
                (base_g | ((best_sub >> 3) & 7)) as u8,
                (base_b | (best_sub & 7)) as u8,
            ));
        }
    } else if mixed_count > 0 {
        let mut slot_rgb_counts: Vec<std::collections::HashMap<u32, u32>> =
            vec![std::collections::HashMap::new(); mixed_count];
        for (idx, &opaque) in opaque_mask.iter().enumerate() {
            if !opaque {
                continue;
            }
            let off = idx * 4;
            let r = rgba[off];
            let g = rgba[off + 1];
            let b = rgba[off + 2];
            let k = (((r as usize) >> 3) << 10) | (((g as usize) >> 3) << 5) | ((b as usize) >> 3);
            let slot = mixed_slot[k];
            if slot != u32::MAX {
                let rgb24 = ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                *slot_rgb_counts[slot as usize].entry(rgb24).or_insert(0) += 1;
            }
        }
        mixed_modes.reserve(mixed_count);
        for map in slot_rgb_counts {
            let best_rgb = map
                .into_iter()
                .max_by_key(|&(rgb, cnt)| (cnt, std::cmp::Reverse(rgb)))
                .map(|(rgb, _)| rgb)
                .unwrap_or(0);
            mixed_modes.push(Rgb8::new(
                ((best_rgb >> 16) & 0xff) as u8,
                ((best_rgb >> 8) & 0xff) as u8,
                (best_rgb & 0xff) as u8,
            ));
        }
    }

    let mut out = Vec::new();
    for k in 0..BUCKETS {
        let c = acc.counts[k];
        if c == 0 {
            continue;
        }
        let avg = Rgb8::new(
            (acc.sum_r[k] / c as u64) as u8,
            (acc.sum_g[k] / c as u64) as u8,
            (acc.sum_b[k] / c as u64) as u8,
        );
        let mode_color = if !acc.multi[k] {
            let rgb24 = acc.first_rgb[k];
            Rgb8::new(
                ((rgb24 >> 16) & 0xff) as u8,
                ((rgb24 >> 8) & 0xff) as u8,
                (rgb24 & 0xff) as u8,
            )
        } else {
            mixed_modes[mixed_slot[k] as usize]
        };
        out.push(BucketEntry {
            color: avg,
            mode_color,
            lab: avg.to_lab(),
            count: c,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ciede2000_sharma_reference_pairs() {
        let p1 = Lab { l: 50.0, a: 2.6772, b: -79.7751 };
        let p2 = Lab { l: 50.0, a: 0.0, b: -82.7485 };
        let d1 = ciede2000(p1, p2);
        assert!((d1 - 2.0425).abs() < 1e-3, "got {d1}");

        let q1 = Lab { l: 50.0, a: 2.5, b: 0.0 };
        let q2 = Lab { l: 50.0, a: 0.0, b: -2.5 };
        let d2 = ciede2000(q1, q2);
        assert!((d2 - 4.3065).abs() < 1e-3, "got {d2}");
    }
}
