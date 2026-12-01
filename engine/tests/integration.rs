use image::{Rgba, RgbaImage};
use vector_core::color::Rgb8;
use vector_core::config::{Algorithm, DeAntialiasing, Model, OutputSizeSpec, PaintByNumbersConfig, VectorizeConfig};
use vector_core::{suggest_palette_candidates_bytes, vectorize_rgba};

#[test]
fn integration_all_algorithms_succeed_on_multicolor_scene() {
    let mut img = RgbaImage::from_pixel(48, 48, Rgba([255, 255, 255, 255]));
    for y in 4..44 {
        for x in 4..24 {
            img.put_pixel(x, y, Rgba([20, 60, 180, 255]));
        }
        for x in 24..44 {
            img.put_pixel(x, y, Rgba([220, 50, 40, 255]));
        }
    }
    for y in 16..32 {
        for x in 16..32 {
            img.put_pixel(x, y, Rgba([250, 210, 30, 255]));
        }
    }

    for algo in [
        Algorithm::Overlap,
        Algorithm::Merge,
        Algorithm::NoOverlap,
        Algorithm::Single,
        Algorithm::StrokedSingle,
        Algorithm::Border,
        Algorithm::Contour,
        Algorithm::Centerline,
    ] {
        let cfg = VectorizeConfig { algorithm: algo, ..VectorizeConfig::default() };
        let res = vectorize_rgba(&img, &cfg).expect("vectorize failed");
        assert!(!res.document.layers.is_empty(), "empty layers for {algo:?}");
        assert!(res.document.svg.contains("</svg>"));
    }
}

#[test]
fn integration_accent_recovery_and_mrf_halo_suppression() {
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
    assert!(
        res.colors.iter().any(|g| g.fill.r >= 200 && g.fill.g <= 60 && g.fill.b <= 60),
        "expected red accent in {:?}",
        res.colors
    );

    let mut halo_img = RgbaImage::from_pixel(48, 48, Rgba([220, 20, 20, 255]));
    for y in 0..48 {
        for x in 24..48 {
            halo_img.put_pixel(x, y, Rgba([20, 20, 220, 255]));
        }
        halo_img.put_pixel(23, y, Rgba([135, 20, 105, 255]));
        halo_img.put_pixel(24, y, Rgba([105, 20, 135, 255]));
    }
    let mrf_cfg = VectorizeConfig {
        custom_palette: Some(vec![
            Rgb8::new(220, 20, 20),
            Rgb8::new(20, 20, 220),
            Rgb8::new(115, 20, 115),
        ]),
        tolerance: 0,
        deantialiasing: DeAntialiasing::Off,
        mrf_denoise: true,
        ..VectorizeConfig::default()
    };
    let mrf_res = vectorize_rgba(&halo_img, &mrf_cfg).expect("mrf quantize");
    let mid_px: u32 = mrf_res
        .colors
        .iter()
        .filter(|g| g.fill == Rgb8::new(115, 20, 115))
        .map(|g| g.pixel_count)
        .sum();
    assert_eq!(mid_px, 0, "expected halo suppressed, got {:?}", mrf_res.colors);
}

#[test]
fn integration_linear_and_mesh_gradient_rendering() {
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
        deantialiasing: DeAntialiasing::Off,
        ..VectorizeConfig::default()
    };
    let res = vectorize_rgba(&img, &cfg).expect("gradient fit");
    assert!(res.document.svg.contains("<linearGradient"), "{}", res.document.svg);
    assert!(res.document.svg.contains(r#"gradientUnits="userSpaceOnUse""#));
    assert!(res.document.svg.contains("url(#grad_"));

    let mut multi = RgbaImage::from_pixel(96, 96, Rgba([255, 255, 255, 255]));
    for y in 16..80 {
        for x in 16..80 {
            let dx = (x as f32 - 48.0) / 32.0;
            let dy = (y as f32 - 48.0) / 32.0;
            if dx * dx + dy * dy <= 1.0 {
                let u = ((x - 16) as f32 / 64.0).clamp(0.0, 1.0);
                let v = ((y - 16) as f32 / 64.0).clamp(0.0, 1.0);
                let glow = (1.0 - ((dx + 0.35).powi(2) + (dy + 0.35).powi(2)).sqrt().min(1.0)).powf(2.0);
                multi.put_pixel(
                    x,
                    y,
                    Rgba([
                        (255.0 * (1.0 - v) + 60.0 * u * v + 50.0 * glow).min(255.0) as u8,
                        (190.0 * (1.0 - u) * (1.0 - v) + 210.0 * u * (1.0 - v) + 70.0 * glow).min(255.0) as u8,
                        (40.0 + 210.0 * v + 120.0 * u * (1.0 - v)).min(255.0) as u8,
                        255,
                    ]),
                );
            }
        }
    }
    let mesh_res = vectorize_rgba(
        &multi,
        &VectorizeConfig {
            model: Model::Photo,
            algorithm: Algorithm::Overlap,
            overlap_px: 2,
            tolerance: 22,
            deantialiasing: DeAntialiasing::Off,
            fit_gradients: true,
            ..VectorizeConfig::default()
        },
    )
    .expect("filter mesh");
    assert!(mesh_res.document.svg.contains("<mask "));
    assert!(mesh_res.document.svg.contains("<feGaussianBlur "));
    assert!(mesh_res.document.svg.contains("<feTurbulence "));
    assert!(mesh_res.document.svg.contains("<feBlend "));
}

#[test]
fn integration_pbn_xray_circle_primitives_budget_and_palettes() {
    let mut img = RgbaImage::from_pixel(80, 80, Rgba([255, 255, 255, 255]));
    for y in 12..68 {
        for x in 12..68 {
            if ((x as f32 - 40.0).powi(2) + (y as f32 - 40.0).powi(2)) <= 24.0 * 24.0 {
                img.put_pixel(x, y, Rgba([30, 90, 210, 255]));
            }
        }
    }
    let pbn = vectorize_rgba(
        &img,
        &VectorizeConfig {
            paint_by_numbers: Some(PaintByNumbersConfig { min_radius: 4.0 }),
            debug_xray: true,
            emit_circle_primitives: true,
            standalone_xml: true,
            output_size: Some(OutputSizeSpec { width: 80.0, height: 80.0, unit: "mm".to_string() }),
            ..VectorizeConfig::default()
        },
    )
    .expect("pbn+xray");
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
    let full = vectorize_rgba(&noisy, &VectorizeConfig { algorithm: Algorithm::NoOverlap, tolerance: 0, ..VectorizeConfig::default() }).unwrap();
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
    assert!(budgeted.document.svg.len() < full.document.svg.len());

    let mut png_bytes = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
    assert_eq!(suggest_palette_candidates_bytes(&png_bytes, &[2, 4]).unwrap().len(), 2);
}

#[test]
fn integration_primitive_shapes_adapt_to_minimal_nodes() {
    let cfg = VectorizeConfig::default();

    let mut sq = RgbaImage::from_pixel(160, 160, Rgba([245, 245, 245, 255]));
    for y in 30..130 {
        for x in 30..130 {
            sq.put_pixel(x, y, Rgba([220, 40, 40, 255]));
        }
    }
    let sq_res = vectorize_rgba(&sq, &cfg).expect("square");
    assert_eq!(sq_res.document.layers[0].paths[0].segment_count, 4);
    assert_eq!(sq_res.document.layers[1].paths[0].segment_count, 8);
    assert!(!sq_res.document.svg.contains(" c"));

    let mut rc = RgbaImage::from_pixel(200, 140, Rgba([245, 245, 245, 255]));
    for y in 40..100 {
        for x in 30..170 {
            rc.put_pixel(x, y, Rgba([30, 110, 220, 255]));
        }
    }
    let rc_res = vectorize_rgba(&rc, &cfg).expect("rectangle");
    assert_eq!(rc_res.document.layers[0].paths[0].segment_count, 4);
    assert_eq!(rc_res.document.layers[1].paths[0].segment_count, 8);
}
