use image::{Rgba, RgbaImage};
use vector_core::color::Rgb8;
use vector_core::config::{
    Algorithm, CropRect, DrawingThresholds, OutputSizeSpec, PaintByNumbersConfig, VectorizeConfig,
};
use vector_core::preprocess::preprocess_image;
use vector_core::{suggest_palette_candidates_bytes, vectorize_rgba};

#[test]
fn crop_chroma_key_and_drawing_thresholds_work() {
    let mut img = RgbaImage::from_pixel(64, 64, Rgba([0, 255, 0, 255]));
    for y in 20..44 {
        for x in 20..44 {
            let v = if x < 28 {
                40
            } else if x < 36 {
                150
            } else {
                235
            };
            img.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }

    let cfg = VectorizeConfig {
        crop: Some(CropRect {
            x: 16,
            y: 16,
            w: 32,
            h: 32,
        }),
        chroma_key: Some((Rgb8::new(0, 255, 0), 25.0)),
        drawing_thresholds: Some(DrawingThresholds {
            black: Some((0, 90)),
            white: Some((200, 255)),
        }),
        ..VectorizeConfig::default()
    };

    let pre = preprocess_image(&img, &cfg);
    assert_eq!(pre.width, 32);
    assert_eq!(pre.height, 32);
    assert!(!pre.opaque[0]);
    assert!(pre.opaque[(6 * 32 + 6) as usize]);
    assert!(!pre.opaque[(12 * 32 + 16) as usize]);
    assert!(pre.opaque[(12 * 32 + 24) as usize]);
}

#[test]
fn accent_recovery_preserves_small_bright_detail() {
    let mut img = RgbaImage::new(80, 80);
    for y in 0..80 {
        for x in 0..80 {
            let v = ((x + y) % 48) as u8 + 10;
            img.put_pixel(x, y, Rgba([v, v + 5, v + 12, 255]));
        }
    }
    for y in 36..44 {
        for x in 36..44 {
            img.put_pixel(x, y, Rgba([245, 25, 25, 255]));
        }
    }

    let cfg = VectorizeConfig {
        max_colors: Some(4),
        accent_recovery: true,
        min_area: 2.0,
        tolerance: 0,
        ..VectorizeConfig::default()
    };
    let res = vectorize_rgba(&img, &cfg).expect("vectorize with accent");
    let has_red = res
        .colors
        .iter()
        .any(|g| g.fill.r >= 200 && g.fill.g <= 60 && g.fill.b <= 60);
    assert!(has_red, "expected red accent in {:?}", res.colors);
}

#[test]
fn mrf_edge_disambiguation_suppresses_third_color_halo() {
    let mut img = RgbaImage::from_pixel(48, 48, Rgba([220, 20, 20, 255]));
    for y in 0..48 {
        for x in 24..48 {
            img.put_pixel(x, y, Rgba([20, 20, 220, 255]));
        }
        img.put_pixel(23, y, Rgba([135, 20, 105, 255]));
        img.put_pixel(24, y, Rgba([105, 20, 135, 255]));
    }

    let cfg = VectorizeConfig {
        custom_palette: Some(vec![
            Rgb8::new(220, 20, 20),
            Rgb8::new(20, 20, 220),
            Rgb8::new(115, 20, 115),
        ]),
        tolerance: 0,
        deantialiasing: vector_core::config::DeAntialiasing::Off,
        mrf_denoise: true,
        ..VectorizeConfig::default()
    };
    let res = vectorize_rgba(&img, &cfg).expect("mrf quantize");
    let mid_px: u32 = res
        .colors
        .iter()
        .filter(|g| g.fill == Rgb8::new(115, 20, 115))
        .map(|g| g.pixel_count)
        .sum();
    assert_eq!(mid_px, 0, "expected halo suppressed, got {:?}", res.colors);
}

#[test]
fn linear_gradient_fitting_emits_userspace_gradient() {
    let mut img = RgbaImage::from_pixel(80, 80, Rgba([0, 0, 0, 0]));
    for y in 8..72 {
        let t = (y - 8) as f32 / 63.0;
        let r = (20.0 + t * 210.0).round() as u8;
        let b = (230.0 - t * 200.0).round() as u8;
        for x in 8..72 {
            img.put_pixel(x, y, Rgba([r, 40, b, 255]));
        }
    }

    let cfg = VectorizeConfig {
        fit_gradients: true,
        tolerance: 90,
        deantialiasing: vector_core::config::DeAntialiasing::Off,
        ..VectorizeConfig::default()
    };
    let res = vectorize_rgba(&img, &cfg).expect("gradient fit");
    assert!(res.document.svg.contains("<linearGradient"), "{}", res.document.svg);
    assert!(res.document.svg.contains(r#"gradientUnits="userSpaceOnUse""#));
    assert!(res.document.svg.contains("url(#grad_"));
    assert!(res.document.svg.contains(r#"offset="50%""#));

    let mut badge = RgbaImage::from_pixel(96, 96, Rgba([255, 255, 255, 255]));
    for y in 20..76 {
        let t = (y - 20) as f32 / 55.0;
        let (r, g, b) = if t < 0.5 {
            let u = t * 2.0;
            (255u8, (165.0 * (1.0 - u) + 50.0 * u) as u8, (130.0 * u) as u8)
        } else {
            let u = (t - 0.5) * 2.0;
            ((255.0 * (1.0 - u) + 75.0 * u) as u8, (50.0 * (1.0 - u) + 25.0 * u) as u8, (130.0 * (1.0 - u) + 210.0 * u) as u8)
        };
        for x in 32..64 {
            badge.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    let badge_res = vectorize_rgba(&badge, &VectorizeConfig::default()).expect("default gradient badge");
    let has_orange = badge_res.colors.iter().any(|c| c.fill.r > 200 && c.fill.g > 100 && c.fill.b < 90);
    let has_purple = badge_res.colors.iter().any(|c| c.fill.b > 150 && c.fill.r < 140);
    assert!(has_orange, "orange lost at default settings: {:?}", badge_res.colors);
    assert!(has_purple, "purple lost at default settings: {:?}", badge_res.colors);
}

#[test]
fn paint_by_numbers_xray_circle_primitive_and_budget() {
    let mut img = RgbaImage::from_pixel(80, 80, Rgba([255, 255, 255, 255]));
    for y in 12..68 {
        for x in 12..68 {
            let dx = x as f32 - 40.0;
            let dy = y as f32 - 40.0;
            if dx * dx + dy * dy <= 24.0 * 24.0 {
                img.put_pixel(x, y, Rgba([30, 90, 210, 255]));
            }
        }
    }

    let pbn_cfg = VectorizeConfig {
        paint_by_numbers: Some(PaintByNumbersConfig { min_radius: 4.0 }),
        debug_xray: true,
        emit_circle_primitives: true,
        standalone_xml: true,
        output_size: Some(OutputSizeSpec {
            width: 80.0,
            height: 80.0,
            unit: "mm".to_string(),
        }),
        ..VectorizeConfig::default()
    };
    let pbn = vectorize_rgba(&img, &pbn_cfg).expect("pbn+xray");
    assert!(pbn.document.svg.starts_with(r#"<?xml version="1.0" encoding="UTF-8"?>"#));
    assert!(pbn.document.svg.contains(r#"width="80mm" height="80mm""#));
    assert!(pbn.document.svg.contains(r#"id="paintbynumberslabels""#));
    assert!(pbn.document.svg.contains(r#"id="xray""#));
    assert!(pbn.document.svg.contains("<circle"));
    assert!(!pbn.paint_by_numbers_labels.is_empty());

    let mut noisy = RgbaImage::from_pixel(96, 96, Rgba([255, 255, 255, 255]));
    for i in 0..16u32 {
        let bx = (i % 4) * 20 + 10;
        let by = (i / 4) * 20 + 10;
        for y in by..(by + 12) {
            for x in bx..(bx + 12) {
                noisy.put_pixel(x, y, Rgba([(i * 15) as u8, 40, (255 - i * 14) as u8, 255]));
            }
        }
    }
    let full = vectorize_rgba(
        &noisy,
        &VectorizeConfig {
            algorithm: Algorithm::NoOverlap,
            tolerance: 0,
            ..VectorizeConfig::default()
        },
    )
    .unwrap();
    let budgeted = vectorize_rgba(
        &noisy,
        &VectorizeConfig {
            algorithm: Algorithm::NoOverlap,
            tolerance: 0,
            target_max_bytes: Some((full.document.svg.len() / 2).max(400)),
            ..VectorizeConfig::default()
        },
    )
    .unwrap();
    assert!(
        budgeted.document.svg.len() < full.document.svg.len(),
        "expected smaller svg: {} vs {}",
        budgeted.document.svg.len(),
        full.document.svg.len()
    );

    let mut png_bytes = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut png_bytes);
    img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();
    let cands = suggest_palette_candidates_bytes(&png_bytes, &[2, 4]).unwrap();
    assert_eq!(cands.len(), 2);
}

#[test]
fn multicolor_gradient_emits_masked_filter_mesh_and_turbulence() {
    let mut img = RgbaImage::from_pixel(96, 96, Rgba([255, 255, 255, 255]));
    for y in 16..80 {
        for x in 16..80 {
            let dx = (x as f32 - 48.0) / 32.0;
            let dy = (y as f32 - 48.0) / 32.0;
            if dx * dx + dy * dy <= 1.0 {
                let u = ((x - 16) as f32 / 64.0).clamp(0.0, 1.0);
                let v = ((y - 16) as f32 / 64.0).clamp(0.0, 1.0);
                let glow = (1.0 - ((dx + 0.35).powi(2) + (dy + 0.35).powi(2)).sqrt().min(1.0)).powf(2.0);
                let r = (255.0 * (1.0 - v) + 60.0 * u * v + 50.0 * glow).min(255.0) as u8;
                let g = (190.0 * (1.0 - u) * (1.0 - v) + 210.0 * u * (1.0 - v) + 70.0 * glow).min(255.0) as u8;
                let b = (40.0 + 210.0 * v + 120.0 * u * (1.0 - v)).min(255.0) as u8;
                img.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
    }

    let cfg = VectorizeConfig {
        model: vector_core::config::Model::Photo,
        algorithm: Algorithm::Overlap,
        overlap_px: 2,
        tolerance: 22,
        deantialiasing: vector_core::config::DeAntialiasing::Off,
        fit_gradients: true,
        ..VectorizeConfig::default()
    };
    let res = vectorize_rgba(&img, &cfg).expect("filter mesh vectorize");
    assert!(res.document.svg.contains("<mask "), "{}", res.document.svg);
    assert!(res.document.svg.contains("<feGaussianBlur "), "{}", res.document.svg);
    assert!(res.document.svg.contains("<feTurbulence "), "{}", res.document.svg);
    assert!(res.document.svg.contains("<feBlend "), "{}", res.document.svg);
}
