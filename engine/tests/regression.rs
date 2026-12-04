mod common;

use common::{
    count_path_ops, encode_decode_jpeg, make_5pt_star, make_aa_yellow_triangle, make_lens_curve,
    make_noisy_rect, make_ui_screenshot, run_staged_and_verify,
};
use vector_core::config::{Algorithm, VectorizeConfig};

#[test]
fn regression_aa_and_jpeg_yellow_triangle_is_two_colors_three_lines() {
    let aa_tri = make_aa_yellow_triangle(160, 160);
    let jpg_tri = encode_decode_jpeg(&aa_tri, 70);
    let report = run_staged_and_verify(&jpg_tri, Some(&aa_tri), &VectorizeConfig::default());

    assert_eq!(report.res.colors.len(), 2, "colors: {:?}", report.res.colors);
    assert_eq!(report.res.document.layers.len(), 2);
    assert_eq!(report.res.document.layers[0].paths[0].segment_count, 3);
    assert_eq!(report.cubics, 0, "svg: {}", report.res.document.svg);
    assert!(report.acc_at_24 >= 0.98, "acc={}", report.acc_at_24);
    assert!(report.rmse <= 10.0, "rmse={}", report.rmse);
}

#[test]
fn regression_compressed_screenshot_keeps_subtle_card_and_white_background() {
    let shot = make_ui_screenshot(280, 200);
    let shot_jpg = encode_decode_jpeg(&shot, 80);
    let report = run_staged_and_verify(&shot_jpg, Some(&shot), &VectorizeConfig::default());

    assert_eq!(report.res.colors.len(), 5, "colors: {:?}", report.res.colors);
    assert!(
        report
            .res
            .colors
            .iter()
            .any(|g| g.fill.r >= 252 && g.fill.g >= 252 && g.fill.b >= 252),
        "missing crisp white background: {:?}",
        report.res.colors
    );
    assert!(
        report
            .res
            .colors
            .iter()
            .any(|g| (238..=248).contains(&g.fill.r) && g.fill.r < 252),
        "missing subtle #f3f4f6 card surface: {:?}",
        report.res.colors
    );
    assert!(report.acc_at_24 >= 0.995, "acc={}", report.acc_at_24);
}

#[test]
fn regression_noisy_rect_simplifies_to_twelve_lines_in_both_modes() {
    let noisy_rect = make_noisy_rect(200, 160);

    let overlap = run_staged_and_verify(&noisy_rect, None, &VectorizeConfig::default());
    assert_eq!(overlap.segs, 12, "svg: {}", overlap.res.document.svg);
    assert_eq!(overlap.cubics, 0, "svg: {}", overlap.res.document.svg);
    assert!(!overlap.res.document.svg.contains(" c"), "svg: {}", overlap.res.document.svg);

    let no_overlap = run_staged_and_verify(
        &noisy_rect,
        None,
        &VectorizeConfig {
            algorithm: Algorithm::NoOverlap,
            ..VectorizeConfig::default()
        },
    );
    assert_eq!(no_overlap.segs, 12, "svg: {}", no_overlap.res.document.svg);
    assert_eq!(no_overlap.cubics, 0, "svg: {}", no_overlap.res.document.svg);
}

#[test]
fn regression_sharp_star_and_curved_lens_preserve_intended_geometry() {
    let def = VectorizeConfig::default();

    let star = make_5pt_star(200, 200);
    let star_report = run_staged_and_verify(&star, Some(&star), &def);
    assert_eq!(
        star_report.res.document.layers[0].paths[0].segment_count, 10,
        "svg: {}",
        star_report.res.document.svg
    );
    assert_eq!(star_report.cubics, 0, "svg: {}", star_report.res.document.svg);
    assert!(star_report.acc_at_24 >= 0.985, "acc={}", star_report.acc_at_24);

    let lens = make_lens_curve(200, 200);
    let lens_report = run_staged_and_verify(&lens, Some(&lens), &def);
    let (_lines, cubics) = count_path_ops(&lens_report.res.document.svg);
    assert!(cubics >= 2, "real curves flattened: {}", lens_report.res.document.svg);
    assert!(lens_report.acc_at_24 >= 0.99, "acc={}", lens_report.acc_at_24);
}

#[test]
fn regression_blurry_organic_curves_and_small_oval_eyes_stay_smooth() {
    use image::{imageops::blur, Rgba, RgbaImage};
    use vector_core::vectorize_rgba;

    let (w, h) = (140u32, 120u32);
    let mut img = RgbaImage::from_pixel(w, h, Rgba([168, 152, 245, 0]));
    for y in 0..h {
        for x in 0..w {
            let fx = (x as f32 / w as f32) * 2.0 - 1.0;
            let fy = (y as f32 / h as f32) * 2.0 - 1.0;
            let bx = fx - 0.12 * fy;
            let by = fy + 0.08;
            let in_top = (bx / 0.68).powi(2) + (by / 0.68).powi(2) <= 1.0 && fy <= 0.35;
            let l1 = ((fx + 0.42) / 0.24).powi(2) + ((fy - 0.36) / 0.38).powi(2) <= 1.0;
            let l2 = ((fx + 0.02) / 0.23).powi(2) + ((fy - 0.32) / 0.36).powi(2) <= 1.0;
            let l3 = ((fx - 0.38) / 0.24).powi(2) + ((fy - 0.26) / 0.34).powi(2) <= 1.0;
            let in_mid = bx.abs() <= 0.62 && fy >= -0.05 && fy <= 0.36;
            let body = in_top || in_mid || l1 || l2 || l3;
            let e1 = ((fx - 0.14) / 0.075).powi(2) + ((fy + 0.22) / 0.105).powi(2) <= 1.0;
            let e2 = ((fx - 0.38) / 0.075).powi(2) + ((fy + 0.22) / 0.105).powi(2) <= 1.0;
            if body && !e1 && !e2 {
                img.put_pixel(x, y, Rgba([168, 152, 245, 255]));
            }
        }
    }
    let blurry_ghost = blur(&img, 1.4);
    let res = vectorize_rgba(&blurry_ghost, &VectorizeConfig::default()).unwrap();
    let p_d = &res.document.layers[0].paths[0].d;

    // Outer body + 2 eye subpaths -> must contain smooth cubic curves on body AND eyes (no pentagon eyes).
    let cubic_cmds = p_d.bytes().filter(|&b| b == b'c' || b == b'C').count();
    let line_cmds = p_d.bytes().filter(|&b| b == b'l' || b == b'L').count();
    assert!(cubic_cmds >= 4, "expected smooth curves on body & eyes, got: {p_d}");
    assert!(line_cmds <= 5, "too many broken corner lines ({line_cmds}), got: {p_d}");
}

#[test]
fn regression_circle_primitives_keep_exact_radius_without_overlap() {
    use image::{Rgba, RgbaImage};
    use vector_core::config::Algorithm;
    use vector_core::vectorize_rgba;

    let (w, h) = (260u32, 260u32);
    let mut hard = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 + 0.5 - 110.0;
            let dy = y as f32 + 0.5 - 110.0;
            if dx * dx + dy * dy <= 70.0 * 70.0 {
                hard.put_pixel(x, y, Rgba([220, 40, 40, 255]));
            }
        }
    }

    let mut aa = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    for y in 0..h {
        for x in 0..w {
            let dist = ((x as f32 + 0.5 - 130.0).hypot(y as f32 + 0.5 - 130.0)) - 90.0;
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            let v = (255.0 * (1.0 - cov)).round() as u8;
            aa.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }

    for (img, expected_circle, algo) in [
        (&hard, r#"cx="1100.0" cy="1100.0" r="700.0""#, Algorithm::NoOverlap),
        (&hard, r#"cx="1100.0" cy="1100.0" r="700.0""#, Algorithm::Single),
        (&aa, r#"cx="1300.0" cy="1300.0" r="900.0""#, Algorithm::NoOverlap),
        (&aa, r#"cx="1300.0" cy="1300.0" r="900.0""#, Algorithm::Single),
    ] {
        let cfg = VectorizeConfig {
            algorithm: algo,
            roundness: 5,
            emit_circle_primitives: true,
            ..VectorizeConfig::default()
        };
        let res = vectorize_rgba(img, &cfg).unwrap();
        assert!(
            res.document.svg.contains(expected_circle),
            "expected {expected_circle} for {algo:?}, got: {}",
            res.document.svg
        );
    }
}

#[test]
fn regression_thin_1px_and_2px_lines_render_accurately_across_modes() {
    use image::{Rgba, RgbaImage};
    use vector_core::config::DeAntialiasing;

    let (w, h) = (200u32, 160u32);
    for (label, draw_fn) in [
        ("h1px", (|x: u32, y: u32| (20..180).contains(&x) && y == 40) as fn(u32, u32) -> bool),
        ("v1px", (|x: u32, y: u32| x == 50 && (20..140).contains(&y)) as fn(u32, u32) -> bool),
        ("h2px", (|x: u32, y: u32| (20..180).contains(&x) && (60..62).contains(&y)) as fn(u32, u32) -> bool),
        ("v2px", (|x: u32, y: u32| (80..82).contains(&x) && (20..140).contains(&y)) as fn(u32, u32) -> bool),
    ] {
        let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
        for y in 0..h {
            for x in 0..w {
                if draw_fn(x, y) {
                    img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
                }
            }
        }
        for algo in [
            Algorithm::Overlap,
            Algorithm::NoOverlap,
            Algorithm::Single,
            Algorithm::Centerline,
        ] {
            let cfg = VectorizeConfig {
                algorithm: algo,
                deantialiasing: DeAntialiasing::Smart,
                ..VectorizeConfig::default()
            };
            let report = run_staged_and_verify(&img, Some(&img), &cfg);
            assert!(
                report.acc_at_24 >= 0.99 && report.rmse <= 8.0,
                "{label} failed in {algo:?}: rmse={:.2}, acc={:.4}, svg={}",
                report.rmse,
                report.acc_at_24,
                report.res.document.svg
            );
        }
    }
}

#[test]
fn regression_gradient_end_stops_uncompressed_and_radial_clean() {
    use image::{Rgba, RgbaImage};
    use vector_core::config::{DeAntialiasing, GradientFit, Model};

    let (w, h) = (200u32, 120u32);
    let mut ramp = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let v = (255.0 * (x as f32 / (w - 1) as f32)).round() as u8;
            ramp.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    let grad_cfg = VectorizeConfig {
        model: Model::Photo,
        tolerance: 22,
        deantialiasing: DeAntialiasing::Off,
        fit_gradients: true,
        gradient_fit: GradientFit::On,
        ..VectorizeConfig::default()
    };
    let ramp_rep = run_staged_and_verify(&ramp, Some(&ramp), &grad_cfg);
    assert!(
        ramp_rep.res.document.svg.contains(r##"offset="0%" stop-color="#000000""##),
        "compressed start stop: {}",
        ramp_rep.res.document.svg
    );
    assert!(
        ramp_rep.res.document.svg.contains(r##"offset="100%" stop-color="#ffffff""##),
        "compressed end stop: {}",
        ramp_rep.res.document.svg
    );
    assert!(ramp_rep.rmse <= 2.5, "ramp rmse={}", ramp_rep.rmse);

    let mut rad = RgbaImage::from_pixel(200, 200, Rgba([255, 255, 255, 255]));
    for y in 0..200u32 {
        for x in 0..200u32 {
            let d = (x as f32 + 0.5 - 100.0).hypot(y as f32 + 0.5 - 100.0);
            if d <= 82.0 {
                let t = ((x as f32 + 0.5 - 82.0).hypot(y as f32 + 0.5 - 82.0) / 100.0).min(1.0);
                rad.put_pixel(
                    x,
                    y,
                    Rgba([
                        (255.0 - 130.0 * t).round() as u8,
                        (220.0 * (1.0 - t)).round() as u8,
                        (30.0 + 180.0 * t).round() as u8,
                        255,
                    ]),
                );
            }
        }
    }
    let rad_rep = run_staged_and_verify(&rad, Some(&rad), &grad_cfg);
    assert!(
        rad_rep.res.document.svg.contains("<radialGradient "),
        "expected radialGradient, got: {}",
        rad_rep.res.document.svg
    );
    assert!(
        !rad_rep.res.document.svg.contains("<feTurbulence "),
        "clean radial gradient should not fall back to noisy mesh: {}",
        rad_rep.res.document.svg
    );
    assert!(rad_rep.rmse <= 6.0, "radial rmse={}", rad_rep.rmse);
}

#[test]
fn regression_svg_security_empty_palette_and_edge_safety() {
    use image::{Rgba, RgbaImage};
    use vector_core::config::OutputSizeSpec;
    use vector_core::curve_fit::FittedChain;
    use vector_core::preprocess::preprocess_image;
    use vector_core::smooth::Point2;
    use vector_core::svg::{
        chains_to_path_data, render_svg_document_with_options, SvgRenderOptions, VectorLayer,
    };
    use vector_core::vectorize_rgba;

    let img = RgbaImage::from_pixel(16, 16, Rgba([20, 40, 200, 255]));
    let mut cfg = VectorizeConfig::default();
    cfg.output_size = Some(OutputSizeSpec {
        width: 100.0,
        height: 100.0,
        unit: r#"px" onload="alert(1)"#.to_string(),
    });
    cfg.custom_palette = Some(Vec::new());
    cfg.curve_error_tol = Some(f32::NAN);
    let res = vectorize_rgba(&img, &cfg).expect("empty custom_palette + NaN tol must not panic");
    assert!(res.document.svg.contains("&quot; onload=&quot;alert(1)"));
    assert!(!res.document.svg.contains(r#"width="100px" onload="#));
    assert!(!res.document.svg.contains("NaN"));

    let empty_layers: Vec<VectorLayer> = Vec::new();
    let big = render_svg_document_with_options(500_000_000, 10, &empty_layers, &SvgRenderOptions::default());
    assert_eq!(big.viewbox, "0 0 5000000000 100");

    let empty_chain = FittedChain {
        start: Point2::new(10.0, 10.0),
        segments: Vec::new(),
        closed: true,
    };
    let (d, segs) = chains_to_path_data(&[empty_chain.clone(), empty_chain]);
    assert_eq!(segs, 0);
    assert!(d.is_empty(), "degenerate chains emitted unexpected path: {d}");

    let zero = RgbaImage::new(0, 0);
    let pre_zero = preprocess_image(
        &zero,
        &VectorizeConfig {
            step_filter: 1,
            ..Default::default()
        },
    );
    assert_eq!((pre_zero.width, pre_zero.height), (0, 0));
}

#[test]
fn regression_isolated_gray_shape_and_1px_rule_preserved() {
    use image::{Rgba, RgbaImage};
    use vector_core::vectorize_rgba;

    // Isolated neutral gray square next to large black+white shapes must not be absorbed without shared edges.
    let mut img = RgbaImage::from_pixel(300, 300, Rgba([255, 255, 255, 255]));
    for y in 20..140 {
        for x in 20..280 {
            img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
        }
    }
    for y in 200..216 {
        for x in 140..156 {
            img.put_pixel(x, y, Rgba([110, 110, 110, 255]));
        }
    }
    let res = vectorize_rgba(&img, &VectorizeConfig::default()).unwrap();
    assert!(
        res.colors.iter().any(|g| g.fill.r > 40 && g.fill.r < 210),
        "isolated gray square lost: {:?}",
        res.colors
    );

    // Subtle 1px cardinal stroke (#b4b4b4 on white alongside a black rect, exercising surface_reduce tiny_crust).
    let mut diag = RgbaImage::from_pixel(160, 160, Rgba([255, 255, 255, 255]));
    for y in 16..56 {
        for x in 16..64 {
            diag.put_pixel(x, y, Rgba([0, 0, 0, 255]));
        }
    }
    for x in 20..120 {
        diag.put_pixel(x, 100, Rgba([180, 180, 180, 255]));
    }
    let diag_res = vectorize_rgba(&diag, &VectorizeConfig::default()).unwrap();
    assert!(
        diag_res.colors.iter().any(|g| g.fill.r > 120 && g.fill.r < 220),
        "1px #b4b4b4 rule was erased: {:?}",
        diag_res.colors
    );
}
