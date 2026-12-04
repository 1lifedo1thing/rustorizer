pub mod geometry;
pub mod pipeline;
pub mod render;

pub use geometry::{centerline, circle, curve_fit, line_trace, smooth, topology};
pub use pipeline::{color, config, detect, preprocess, quantize, surface_reduce};
pub use render::{extras, gradient, mesh, stack, svg};

use std::time::Instant;

use image::RgbaImage;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::color::Rgb8;
use crate::config::VectorizeConfig;
use crate::detect::{analyze_image, recommend_config, ImageCategory, ImageDetection};
use crate::preprocess::{preprocess_image, preprocess_image_with_detection, PreprocessedImage};
use crate::quantize::{quantize_image_with_detection, suggest_palette_candidates, ColorGroup};
use crate::stack::assemble_vector_document_scored;
use crate::svg::{PaintByNumbersLabel, VectorDocument};
use crate::topology::build_region_map;

#[derive(Error, Debug)]
pub enum VectorizeError {
    #[error("image decode error: {0}")]
    ImageDecode(#[from] image::ImageError),
    #[error("empty image dimensions")]
    EmptyImage,
    #[error("image dimensions {width}x{height} exceed memory/size budget")]
    ImageTooLarge { width: u32, height: u32 },
}

/// Decode an encoded image buffer with bounded allocation/dimensions and applied EXIF orientation.
pub fn decode_image_bytes(bytes: &[u8], max_scale_factor: u32) -> Result<RgbaImage, VectorizeError> {
    use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
    use std::io::Cursor;

    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(image::ImageError::IoError)?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(256 * 1024 * 1024);
    reader.limits(limits);

    let mut decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 {
        return Err(VectorizeError::EmptyImage);
    }
    let scale = u64::from(max_scale_factor.max(1));
    let scaled_bytes = u64::from(w)
        .saturating_mul(u64::from(h))
        .saturating_mul(scale)
        .saturating_mul(scale)
        .saturating_mul(4);
    if scaled_bytes > 512 * 1024 * 1024 {
        return Err(VectorizeError::ImageTooLarge { width: w, height: h });
    }

    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)?;
    dyn_img.apply_orientation(orientation);
    Ok(dyn_img.to_rgba8())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineTimings {
    pub preprocess_ms: f64,
    pub quantize_ms: f64,
    pub topology_ms: f64,
    pub vectorize_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorizeResult {
    pub document: VectorDocument,
    pub colors: Vec<ColorGroup>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paint_by_numbers_labels: Vec<PaintByNumbersLabel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_category: Option<ImageCategory>,
    pub timings: PipelineTimings,
}

pub fn suggest_palette_candidates_bytes(bytes: &[u8], counts: &[usize]) -> Result<Vec<Vec<Rgb8>>, VectorizeError> {
    let img = decode_image_bytes(bytes, 1)?;
    let pre = preprocess_image(&img, &VectorizeConfig::default());
    Ok(suggest_palette_candidates(&pre, counts))
}

/// Vectorize an encoded image byte slice (PNG/JPEG/BMP/WebP/GIF).
pub fn vectorize_bytes(bytes: &[u8], cfg: &VectorizeConfig) -> Result<VectorizeResult, VectorizeError> {
    let upscale = if cfg.upscale_4x {
        4
    } else if cfg.upscale_2x {
        2
    } else {
        1
    };
    let img = decode_image_bytes(bytes, upscale)?;
    vectorize_rgba(&img, cfg)
}

fn run_from_pre(
    pre: &PreprocessedImage,
    cfg: &VectorizeConfig,
    detection: Option<&ImageDetection>,
) -> (VectorDocument, Vec<ColorGroup>, Vec<PaintByNumbersLabel>, f64, f64, f64, f64) {
    let t1 = Instant::now();
    let quant = quantize_image_with_detection(pre, cfg, detection);
    let quantize_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let regions = build_region_map(&quant, cfg.min_area);
    let topology_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    let (document, pbn_labels, recon_mse) =
        assemble_vector_document_scored(Some(pre), &quant, &regions, cfg);
    let vectorize_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let mut active_counts = vec![0u32; quant.groups.len()];
    let mut total_active = 0u32;
    for &reg_id in &regions.region_grid {
        if reg_id > 0 {
            if let Some(gi) = regions.region_group[reg_id as usize] {
                if gi < active_counts.len() {
                    active_counts[gi] += 1;
                    total_active += 1;
                }
            }
        }
    }

    let mut colors = quant.groups;
    let total_f = total_active.max(1) as f32;
    for (gi, g) in colors.iter_mut().enumerate() {
        g.pixel_count = active_counts[gi];
        g.area_pct = 100.0 * active_counts[gi] as f32 / total_f;
    }
    colors.retain(|g| g.pixel_count > 0);

    (document, colors, pbn_labels, quantize_ms, topology_ms, vectorize_ms, recon_mse)
}

fn sanitize_config(cfg: &VectorizeConfig) -> VectorizeConfig {
    let mut clean = cfg.clone();
    if !clean.min_area.is_finite() {
        clean.min_area = 5.0;
    }
    if !clean.background_threshold.is_finite() {
        clean.background_threshold = 18.0;
    }
    if !clean.centerline_min_spur.is_finite() {
        clean.centerline_min_spur = 3.0;
    }
    if let Some(tol) = clean.curve_error_tol {
        if !tol.is_finite() {
            clean.curve_error_tol = None;
        }
    }
    if let Some((col, thresh)) = clean.chroma_key {
        clean.chroma_key = Some((col, if thresh.is_finite() { thresh.max(0.0) } else { 0.0 }));
    }
    if let Some(mut pbn) = clean.paint_by_numbers {
        if !pbn.min_radius.is_finite() {
            pbn.min_radius = 6.0;
        }
        clean.paint_by_numbers = Some(pbn);
    }
    clean
}

/// Vectorize an RGBA image buffer end-to-end.
pub fn vectorize_rgba(img: &RgbaImage, cfg: &VectorizeConfig) -> Result<VectorizeResult, VectorizeError> {
    if img.width() == 0 || img.height() == 0 {
        return Err(VectorizeError::EmptyImage);
    }
    let t_start = Instant::now();
    let cfg = &sanitize_config(cfg);

    let detection = analyze_image(img, cfg);
    let (primary_cfg, alt_cfg) = recommend_config(cfg, &detection);

    let t0 = Instant::now();
    let pre = preprocess_image_with_detection(img, &primary_cfg, Some(&detection));
    let mut preprocess_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (
        mut document,
        mut colors,
        mut paint_by_numbers_labels,
        mut quantize_ms,
        mut topology_ms,
        mut vectorize_ms,
        recon_mse,
    ) = run_from_pre(&pre, &primary_cfg, Some(&detection));

    // When pre-trace detection is uncertain, compare the alternative strategy and pick the
    // cleaner lower-error reconstruction.
    if cfg.target_max_bytes.is_none() {
        if let Some(alt_c) = alt_cfg {
            let alt_det = detection.uncertain_alternative.map(|alt_cat| ImageDetection {
                category: alt_cat,
                confidence: 1.0,
                uncertain_alternative: None,
                metrics: detection.metrics.clone(),
                tiles: detection.tiles.clone(),
            });
            let t_ap = Instant::now();
            let alt_pre = preprocess_image_with_detection(img, &alt_c, alt_det.as_ref());
            preprocess_ms += t_ap.elapsed().as_secs_f64() * 1000.0;

            let (ad, ac, ap, aq, at, av, amse) =
                run_from_pre(&alt_pre, &alt_c, alt_det.as_ref());
            quantize_ms += aq;
            topology_ms += at;
            vectorize_ms += av;

            let primary_score = recon_mse + (colors.len() as f64) * 8.0;
            let alt_score = amse + (ac.len() as f64) * 8.0;
            if alt_score + 4.0 < primary_score {
                document = ad;
                colors = ac;
                paint_by_numbers_labels = ap;
            }
        }
    }

    if let Some(max_bytes) = cfg.target_max_bytes {
        if document.svg.len() > max_bytes {
            let mut try_cfg = primary_cfg.clone();
            let base_tol = primary_cfg.curve_error_tol.unwrap_or(0.65);
            let schedules: [(f32, f32, u8); 5] = [
                (base_tol.max(1.1), primary_cfg.min_area.max(12.0), 0),
                (base_tol.max(1.8), primary_cfg.min_area.max(24.0), 10),
                (base_tol.max(2.6), primary_cfg.min_area.max(48.0), 20),
                (base_tol.max(3.6), primary_cfg.min_area.max(96.0), 32),
                (base_tol.max(5.0), primary_cfg.min_area.max(180.0), 45),
            ];
            for &(err_tol, min_area, tol_boost) in &schedules {
                try_cfg.curve_error_tol = Some(err_tol);
                try_cfg.min_area = min_area;
                try_cfg.tolerance = primary_cfg.tolerance.saturating_add(tol_boost).min(85);
                if tol_boost > 0 && try_cfg.overlap_px > 1 {
                    try_cfg.overlap_px = 1;
                }
                let (d, c, p, qms, tms, vms, _) = run_from_pre(&pre, &try_cfg, Some(&detection));
                quantize_ms += qms;
                topology_ms += tms;
                vectorize_ms += vms;
                if d.svg.len() < document.svg.len() {
                    document = d;
                    colors = c;
                    paint_by_numbers_labels = p;
                }
                if document.svg.len() <= max_bytes {
                    break;
                }
            }
        }
    }

    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;

    Ok(VectorizeResult {
        document,
        colors,
        paint_by_numbers_labels,
        detected_category: Some(detection.category),
        timings: PipelineTimings {
            preprocess_ms,
            quantize_ms,
            topology_ms,
            vectorize_ms,
            total_ms,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Algorithm;
    use image::{Rgba, RgbaImage};

    #[test]
    fn end_to_end_synthetic_circle_and_square_all_modes() {
        let mut img = RgbaImage::from_pixel(64, 64, Rgba([255, 255, 255, 255]));
        for y in 16..48 {
            for x in 16..48 {
                let dx = x as f32 - 32.0;
                let dy = y as f32 - 32.0;
                if dx * dx + dy * dy <= 14.0 * 14.0 {
                    img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
                }
            }
        }

        for algo in [
            Algorithm::Overlap,
            Algorithm::Merge,
            Algorithm::NoOverlap,
            Algorithm::Single,
            Algorithm::Contour,
            Algorithm::Border,
            Algorithm::Centerline,
        ] {
            let mut cfg = VectorizeConfig::default();
            cfg.algorithm = algo;
            let res = vectorize_rgba(&img, &cfg).expect("vectorize failed");
            assert!(res.document.svg.contains("<svg"), "missing svg tag for {:?}", algo);
            assert!(!res.document.layers.is_empty(), "empty layers for {:?}", algo);
        }
    }
}
