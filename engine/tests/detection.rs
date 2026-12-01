mod common;

use common::{
    count_path_ops, encode_decode_jpeg, make_aa_yellow_triangle, make_flat_logo,
    make_ui_screenshot, rasterize_svg, total_segments, visual_metrics,
};
use image::{Rgba, RgbaImage};
use vector_core::config::{GradientFit, VectorizeConfig};
use vector_core::detect::{analyze_image, ImageCategory};
use vector_core::vectorize_rgba;

fn make_linear_gradient(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let t = ((x as f32 / w as f32) * 0.7 + (y as f32 / h as f32) * 0.3).clamp(0.0, 1.0);
            img.put_pixel(
                x,
                y,
                Rgba([
                    (20.0 + 220.0 * t).round() as u8,
                    (70.0 + 135.0 * (1.0 - t)).round() as u8,
                    (230.0 - 150.0 * t).round() as u8,
                    255,
                ]),
            );
        }
    }
    img
}

fn make_mesh_gradient(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let glow = (1.0 - ((fx - 0.65).hypot(fy - 0.38) / 0.36)).max(0.0).powi(2);
            let r = (38.0 + 195.0 * fx + glow * 130.0).clamp(0.0, 255.0) as u8;
            let g = (48.0 + 165.0 * (1.0 - fy) + glow * 120.0).clamp(0.0, 255.0) as u8;
            let b = (185.0 * (1.0 - fx) + 80.0 * fy + glow * 45.0).clamp(0.0, 255.0) as u8;
            img.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    img
}

fn make_line_art(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([252, 252, 250, 255]));
    let draw_thick_line = |img: &mut RgbaImage, x0: f32, y0: f32, x1: f32, y1: f32, thick: f32| {
        let dx = x1 - x0;
        let dy = y1 - y0;
        let len2 = dx * dx + dy * dy;
        for y in 0..h {
            for x in 0..w {
                let px = x as f32;
                let py = y as f32;
                let t = (((px - x0) * dx + (py - y0) * dy) / len2).clamp(0.0, 1.0);
                let dist = px.sub(x0 + t * dx).hypot(py - (y0 + t * dy));
                if dist <= thick * 0.5 {
                    img.put_pixel(x, y, Rgba([20, 22, 26, 255]));
                }
            }
        }
    };
    draw_thick_line(&mut img, 28.0, 32.0, 192.0, 32.0, 2.5);
    draw_thick_line(&mut img, 192.0, 32.0, 192.0, 168.0, 2.5);
    draw_thick_line(&mut img, 192.0, 168.0, 28.0, 168.0, 2.5);
    draw_thick_line(&mut img, 28.0, 168.0, 28.0, 32.0, 2.5);
    draw_thick_line(&mut img, 28.0, 32.0, 192.0, 168.0, 2.2);
    draw_thick_line(&mut img, 192.0, 32.0, 28.0, 168.0, 2.2);
    for y in 0..h {
        for x in 0..w {
            let d = (x as f32 - 110.0).hypot(y as f32 - 100.0);
            if (d - 42.0).abs() <= 1.3 {
                img.put_pixel(x, y, Rgba([20, 22, 26, 255]));
            }
        }
    }
    img
}

trait SubExt {
    fn sub(self, o: Self) -> Self;
}
impl SubExt for f32 {
    fn sub(self, o: Self) -> Self {
        self - o
    }
}

fn make_illustration(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([135, 206, 235, 255]));
    for y in (h * 2 / 3)..h {
        for x in 0..w {
            img.put_pixel(x, y, Rgba([74, 163, 72, 255]));
        }
    }
    let rects = [
        (w / 4, h / 3, w * 3 / 4, h * 4 / 5, Rgba([238, 224, 198, 255])),
        (w / 5, h / 6, w * 4 / 5, h / 3, Rgba([192, 64, 52, 255])),
        (w * 4 / 9, h * 3 / 5, w * 5 / 9, h * 4 / 5, Rgba([115, 72, 44, 255])),
        (w / 3, h * 4 / 9, w * 4 / 9, h * 5 / 9, Rgba([60, 130, 195, 255])),
        (w * 4 / 5, h / 3, w * 9 / 10, h * 4 / 5, Rgba([34, 110, 54, 255])),
        (w / 10, h / 10, w / 5, h / 5, Rgba([253, 216, 53, 255])),
        (w * 2 / 3, h / 12, w * 5 / 6, h / 6, Rgba([252, 252, 255, 255])),
        (w / 4, h * 4 / 5, w * 3 / 4, h * 5 / 6, Rgba([52, 120, 50, 255])),
    ];
    for (x0, y0, x1, y1, col) in rects {
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, col);
            }
        }
    }
    img
}

fn make_textured_photo(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let hf = (((x * 13 + y * 29) % 19) as f32 - 9.0) * 2.4;
            let wave = (fx * 17.0).sin() * (fy * 13.0).cos() * 28.0;
            let (r, g, b) = if fy < 0.5 {
                (110.0 + 80.0 * fx + hf + wave * 0.5, 148.0 + 40.0 * fy + hf, 218.0 - 45.0 * fy + hf * 0.4)
            } else {
                (62.0 + 70.0 * fx + wave + hf, 120.0 + 45.0 * (1.0 - fy) + hf, 42.0 + 35.0 * fx + wave * 0.5)
            };
            img.put_pixel(
                x,
                y,
                Rgba([
                    r.clamp(0.0, 255.0) as u8,
                    g.clamp(0.0, 255.0) as u8,
                    b.clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    img
}

fn make_mixed_flat_and_gradient(w: u32, h: u32) -> RgbaImage {
    // Crisp flat canvas + flat dark sidebar + flat red square badge + smooth blue-to-pink gradient card.
    let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    for y in 0..h {
        for x in 0..(w / 5) {
            img.put_pixel(x, y, Rgba([24, 28, 42, 255]));
        }
    }
    for y in (h / 8)..(h * 3 / 8) {
        for x in (w / 4)..(w * 2 / 5) {
            img.put_pixel(x, y, Rgba([225, 62, 54, 255]));
        }
    }
    let gx0 = w / 4;
    let gx1 = w * 9 / 10;
    let gy0 = h * 9 / 20;
    let gy1 = h * 9 / 10;
    for y in gy0..gy1 {
        for x in gx0..gx1 {
            let t = ((x - gx0) as f32 / (gx1 - gx0).max(1) as f32 * 0.75
                + (y - gy0) as f32 / (gy1 - gy0).max(1) as f32 * 0.25)
                .clamp(0.0, 1.0);
            img.put_pixel(
                x,
                y,
                Rgba([
                    (36.0 + 198.0 * t).round() as u8,
                    (110.0 - 45.0 * t).round() as u8,
                    (238.0 - 70.0 * t).round() as u8,
                    255,
                ]),
            );
        }
    }
    img
}

fn make_large_chamfer_gradient_logo(w: u32, h: u32, dark_bg: Option<[u8; 4]>) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba(dark_bg.unwrap_or([0, 0, 0, 0])));
    let x0 = (w as f32 * 0.18) as i32;
    let x1 = (w as f32 * 0.78) as i32;
    let y0 = (h as f32 * 0.18) as i32;
    let y1 = (h as f32 * 0.82) as i32;
    let cut_y = (h as f32 * 0.45) as i32;
    let step_x = (w as f32 * 0.46) as i32;
    let step_y = (h as f32 * 0.72) as i32;
    for y in y0..y1 {
        for x in x0..x1 {
            // Top-left 45-deg chamfer from (x0, cut_y) to (x0 + (cut_y - y0), y0)
            let dx_chamf = (cut_y - y0) - (y - y0);
            if y < cut_y && x < x0 + dx_chamf {
                continue;
            }
            // Bottom-left cutout
            if y >= step_y && x < step_x {
                continue;
            }
            let fx = (x - x0) as f32 / (x1 - x0).max(1) as f32;
            let fy = (y - y0) as f32 / (y1 - y0).max(1) as f32;
            let t = (0.72 * fx + 0.28 * (1.0 - fy)).clamp(0.0, 1.0);
            let r = 255.0;
            let g = 88.0 + 115.0 * t;
            let b = 205.0 - 138.0 * t;
            img.put_pixel(x as u32, y as u32, Rgba([r as u8, g.round() as u8, b.round() as u8, 255]));
        }
    }
    img
}

#[test]
fn detect_accurately_classifies_all_image_types_and_mixed_cases() {
    let def = VectorizeConfig::default();

    let shapes = make_aa_yellow_triangle(180, 180);
    let logo = make_flat_logo(220, 220);
    let shot = encode_decode_jpeg(&make_ui_screenshot(320, 220), 82);
    let line = make_line_art(220, 200);
    let grad = make_linear_gradient(220, 180);
    let grad_jpg = encode_decode_jpeg(&grad, 78);
    let mesh = make_mesh_gradient(220, 200);
    let illus = make_illustration(240, 180);
    let photo = make_textured_photo(220, 180);
    let mixed = make_mixed_flat_and_gradient(280, 220);

    let cases: [(&str, RgbaImage, &[ImageCategory]); 10] = [
        ("SimpleShapes-tri", shapes, &[ImageCategory::SimpleShapes]),
        ("SimpleShapes-logo", logo, &[ImageCategory::SimpleShapes]),
        ("Screenshot-jpg", shot, &[ImageCategory::Screenshot]),
        ("LineArt", line, &[ImageCategory::LineArt]),
        ("Gradient-clean", grad, &[ImageCategory::Gradient]),
        ("Gradient-jpg", grad_jpg, &[ImageCategory::Gradient]),
        ("MeshGradient", mesh, &[ImageCategory::MeshGradient]),
        ("Illustration", illus, &[ImageCategory::Illustration]),
        ("Photo-textured", photo, &[ImageCategory::Photo]),
        (
            "MixedFlatAndGradient",
            mixed,
            &[ImageCategory::MixedFlatAndGradient],
        ),
    ];

    let mut correct = 0usize;
    for (name, img, expected) in &cases {
        let det = analyze_image(img, &def);
        let ok = expected.contains(&det.category);
        println!(
            "[DETECT-{name}] cat={:?} (expected={:?}) conf={:.2} flat={:.2} grad1={:.2} grad4={:.2} gtiles={:.2} stroke_w={:.1} buckets={} peaks={} ok={}",
            det.category,
            expected,
            det.confidence,
            det.metrics.flat_area_frac,
            det.metrics.smooth_grad_1px_frac,
            det.metrics.smooth_grad_4px_frac,
            det.metrics.gradient_tile_frac,
            det.metrics.median_stroke_width,
            det.metrics.unique_5bit_buckets,
            det.metrics.major_lab_peaks,
            ok
        );
        if ok {
            correct += 1;
        }
    }
    assert_eq!(
        correct,
        cases.len(),
        "classification mismatches ({correct}/{} passed)",
        cases.len()
    );
}

#[test]
fn detect_mixed_and_auto_gradient_improve_default_first_output_over_manual_off() {
    let grad = make_linear_gradient(200, 160);
    let mesh = make_mesh_gradient(220, 180);
    let mixed = make_mixed_flat_and_gradient(260, 200);
    let logo = make_flat_logo(200, 200);

    let cases = [
        ("LinearGrad-200x160", &grad, true),
        ("MeshGrad-220x180", &mesh, true),
        ("MixedFlatGrad-260x200", &mixed, true),
        ("FlatLogo-200x200", &logo, false),
    ];

    let off_cfg = VectorizeConfig {
        gradient_fit: GradientFit::Off,
        ..VectorizeConfig::default()
    };
    let auto_cfg = VectorizeConfig::default();

    for (label, img, expect_grad) in cases {
        let before = vectorize_rgba(img, &off_cfg).unwrap();
        let after = vectorize_rgba(img, &auto_cfg).unwrap();

        let (b_rmse, b_acc) = visual_metrics(
            &rasterize_svg(&before.document.svg, img.width(), img.height()),
            img,
        );
        let (a_rmse, a_acc) = visual_metrics(
            &rasterize_svg(&after.document.svg, img.width(), img.height()),
            img,
        );
        let (b_l, b_c) = count_path_ops(&before.document.svg);
        let (a_l, a_c) = count_path_ops(&after.document.svg);
        println!(
            "[DEFAULT-{label}] det={:?} | OFF(cols={}, segs={}, ops={}/{}, rmse={:.2}, acc={:.4}, {:.1}ms) -> AUTO(cols={}, segs={}, ops={}/{}, rmse={:.2}, acc={:.4}, {:.1}ms)",
            after.detected_category,
            before.colors.len(),
            total_segments(&before),
            b_l,
            b_c,
            b_rmse,
            b_acc,
            before.timings.total_ms,
            after.colors.len(),
            total_segments(&after),
            a_l,
            a_c,
            a_rmse,
            a_acc,
            after.timings.total_ms,
        );

        if expect_grad {
            assert!(
                after.document.svg.contains("<linearGradient")
                    || after.document.svg.contains("<feGaussianBlur"),
                "{label} default output did not auto-fit gradient: {}",
                after.document.svg
            );
            let max_rmse = if label.contains("Mesh") { 5.5 } else { 5.0 };
            assert!(a_rmse <= max_rmse, "{label} auto rmse too high: {a_rmse}");
            assert!(a_acc >= 0.985, "{label} auto acc too low: {a_acc}");
            assert!(
                a_rmse <= b_rmse + 0.5,
                "{label} auto should beat or match off: {a_rmse} vs {b_rmse}"
            );
        } else {
            // Flat logo must NEVER be treated as a gradient.
            assert!(!after.document.svg.contains("<linearGradient"));
            assert!(!after.document.svg.contains("<feGaussianBlur"));
            assert_eq!(after.colors.len(), 4);
            assert!(a_rmse <= 7.0);
        }
    }

    // Verify mixed flat+gradient kept the solid sidebar and red badge exact while gradient-fitting the card.
    let mixed_res = vectorize_rgba(&mixed, &auto_cfg).unwrap();
    assert!(
        mixed_res.document.svg.contains("<linearGradient"),
        "mixed image missing linearGradient: {}",
        mixed_res.document.svg
    );
    assert!(
        mixed_res.colors.iter().any(|c| c.fill.r <= 30 && c.fill.g <= 35 && c.fill.b <= 50),
        "mixed lost solid navy sidebar: {:?}",
        mixed_res.colors
    );
    assert!(
        mixed_res.colors.iter().any(|c| c.fill.r >= 215 && c.fill.g <= 75 && c.fill.b <= 65),
        "mixed lost solid red badge: {:?}",
        mixed_res.colors
    );
}

#[test]
fn detect_large_1200x1200_gradient_logo_auto_fits() {
    let transp = make_large_chamfer_gradient_logo(1200, 1200, None);
    let dark = make_large_chamfer_gradient_logo(1200, 1200, Some([40, 40, 40, 255]));
    let dark_jpg = encode_decode_jpeg(&dark, 80);
    let auto_cfg = VectorizeConfig::default();

    for (label, img) in [
        ("1200-transp", &transp),
        ("1200-darkbg", &dark),
        ("1200-darkbg-jpg", &dark_jpg),
    ] {
        let det = analyze_image(img, &auto_cfg);
        let res = vectorize_rgba(img, &auto_cfg).unwrap();
        let (rmse, acc) = visual_metrics(
            &rasterize_svg(&res.document.svg, img.width(), img.height()),
            img,
        );
        println!(
            "[{label}] cat={:?} conf={:.2} grad1={:.3} grad4={:.3} gtiles={:.3} ftiles={:.3} | cols={} segs={} has_grad={} rmse={:.2} acc={:.4}",
            det.category,
            det.confidence,
            det.metrics.smooth_grad_1px_frac,
            det.metrics.smooth_grad_4px_frac,
            det.metrics.gradient_tile_frac,
            det.metrics.flat_tile_frac,
            res.colors.len(),
            total_segments(&res),
            res.document.svg.contains("<linearGradient"),
            rmse,
            acc
        );
        assert!(
            matches!(
                det.category,
                ImageCategory::Gradient
                    | ImageCategory::MeshGradient
                    | ImageCategory::MixedFlatAndGradient
            ),
            "{label} misclassified as {:?} (grad1={}, grad4={}, gtiles={})",
            det.category,
            det.metrics.smooth_grad_1px_frac,
            det.metrics.smooth_grad_4px_frac,
            det.metrics.gradient_tile_frac,
        );
        assert!(
            res.document.svg.contains("<linearGradient")
                || res.document.svg.contains("<feGaussianBlur"),
            "{label} missing gradient in default output"
        );
        assert!(rmse <= 6.0, "{label} rmse too high: {rmse}");
    }
}
