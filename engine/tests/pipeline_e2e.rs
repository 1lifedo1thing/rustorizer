mod common;

use std::path::Path;

use common::{
    encode_decode_jpeg, make_aa_yellow_triangle, make_flat_logo, make_ui_screenshot,
    run_staged_and_verify,
};
use image::{Rgba, RgbaImage};
use vector_core::config::{Algorithm, DeAntialiasing, Model, VectorizeConfig};
use vector_core::vectorize_bytes;

#[test]
fn e2e_flat_logo_clean_and_compressed() {
    let logo = make_flat_logo(200, 200);
    let clean = run_staged_and_verify(&logo, Some(&logo), &VectorizeConfig::default());
    assert_eq!(clean.res.colors.len(), 4);
    assert!(clean.acc_at_24 >= 0.985, "acc={}", clean.acc_at_24);
    assert!(clean.rmse <= 7.0, "rmse={}", clean.rmse);

    let jpg = encode_decode_jpeg(&logo, 75);
    let compressed = run_staged_and_verify(&jpg, Some(&logo), &VectorizeConfig::default());
    assert_eq!(compressed.res.colors.len(), 4, "colors: {:?}", compressed.res.colors);
    assert!(compressed.acc_at_24 >= 0.985, "acc={}", compressed.acc_at_24);
    assert!(compressed.rmse <= 7.0, "rmse={}", compressed.rmse);
}

#[test]
fn e2e_screenshot_preserves_subtle_cards_and_crisp_text() {
    let shot = make_ui_screenshot(320, 220);
    let jpg = encode_decode_jpeg(&shot, 80);
    let r = run_staged_and_verify(&jpg, Some(&shot), &VectorizeConfig::default());
    assert_eq!(r.res.colors.len(), 5, "colors: {:?}", r.res.colors);
    assert!(r.acc_at_24 >= 0.995, "acc={}", r.acc_at_24);
    assert!(r.rmse <= 2.5, "rmse={}", r.rmse);
}

#[test]
fn e2e_illustration_preserves_intentional_colors_without_halos() {
    let mut illus = RgbaImage::from_pixel(240, 180, Rgba([135, 206, 235, 255]));
    for y in 120..180 { for x in 0..240 { illus.put_pixel(x, y, Rgba([74, 163, 72, 255])); } }
    for y in 18..58 { for x in 18..58 { if (x as f32 - 38.0).hypot(y as f32 - 38.0) <= 18.0 { illus.put_pixel(x, y, Rgba([253, 216, 53, 255])); } } }
    for y in 24..54 { for x in 130..200 { illus.put_pixel(x, y, Rgba([252, 252, 255, 255])); } }
    for y in 75..145 { for x in 70..160 { illus.put_pixel(x, y, Rgba([238, 224, 198, 255])); } }
    for y in 45..75 { for x in 65..165 { illus.put_pixel(x, y, Rgba([192, 64, 52, 255])); } }
    for y in 105..145 { for x in 105..128 { illus.put_pixel(x, y, Rgba([115, 72, 44, 255])); } }
    for y in 92..114 { for x in 80..98 { illus.put_pixel(x, y, Rgba([60, 130, 195, 255])); } }
    for y in 145..156 { for x in 70..160 { illus.put_pixel(x, y, Rgba([52, 120, 50, 255])); } }
    for y in 72..145 { for x in 182..212 { illus.put_pixel(x, y, Rgba([34, 110, 54, 255])); } }

    let jpg = encode_decode_jpeg(&illus, 82);
    let r = run_staged_and_verify(&jpg, Some(&illus), &VectorizeConfig::default());
    assert_eq!(r.res.colors.len(), 10, "colors: {:?}", r.res.colors);
    assert!(r.acc_at_24 >= 0.99, "acc={}", r.acc_at_24);
    assert!(r.rmse <= 5.0, "rmse={}", r.rmse);
}

#[test]
fn e2e_gradient_and_photo_modes_preserve_smooth_tonal_range() {
    let mut grad = RgbaImage::from_pixel(160, 160, Rgba([255, 255, 255, 255]));
    for y in 25..135u32 {
        for x in 25..135u32 {
            let t = ((x - 25) + (y - 25)) as f32 / 220.0;
            grad.put_pixel(
                x,
                y,
                Rgba([
                    (255.0 * (1.0 - t) + 88.0 * t) as u8,
                    (185.0 * (1.0 - t) + 20.0 * t) as u8,
                    (60.0 * (1.0 - t) + 190.0 * t) as u8,
                    255,
                ]),
            );
        }
    }
    let gr_default = run_staged_and_verify(&grad, Some(&grad), &VectorizeConfig::default());
    assert!(
        gr_default.res.document.svg.contains("<linearGradient"),
        "default config should auto-fit gradient: {}",
        gr_default.res.document.svg
    );
    assert!(gr_default.rmse <= 3.0, "rmse={}", gr_default.rmse);

    let gr_off = run_staged_and_verify(
        &grad,
        Some(&grad),
        &VectorizeConfig {
            gradient_fit: vector_core::config::GradientFit::Off,
            ..VectorizeConfig::default()
        },
    );
    assert!(!gr_off.res.document.svg.contains("<linearGradient"));
    assert!(gr_off.res.colors.len() >= 12);

    let gr_fit = run_staged_and_verify(
        &grad,
        Some(&grad),
        &VectorizeConfig {
            model: Model::Photo,
            tolerance: 22,
            deantialiasing: DeAntialiasing::Off,
            fit_gradients: true,
            ..VectorizeConfig::default()
        },
    );
    assert!(gr_fit.res.document.svg.contains("<linearGradient"));
    assert!(gr_fit.rmse <= 3.0);

    let mut photo = RgbaImage::new(200, 160);
    for y in 0..160u32 {
        for x in 0..200u32 {
            let fx = x as f32 / 200.0;
            let fy = y as f32 / 160.0;
            let wave = ((fx * 9.0).sin() * (fy * 7.0).cos()) * 18.0;
            let (r, g, b) = if fy < 0.55 {
                ((110.0 + 95.0 * fx + wave).clamp(0.0, 255.0) as u8, (150.0 + 50.0 * fy + wave * 0.5).clamp(0.0, 255.0) as u8, (220.0 - 40.0 * fy).clamp(0.0, 255.0) as u8)
            } else {
                ((55.0 + 70.0 * fx + wave).clamp(0.0, 255.0) as u8, (115.0 + 45.0 * (1.0 - fy) + wave).clamp(0.0, 255.0) as u8, (45.0 + 25.0 * fx).clamp(0.0, 255.0) as u8)
            };
            photo.put_pixel(x, y, Rgba([r, g, b, 255]));
        }
    }
    let pr = run_staged_and_verify(
        &photo,
        Some(&photo),
        &VectorizeConfig {
            model: Model::Photo,
            tolerance: 8,
            deantialiasing: DeAntialiasing::Off,
            ..VectorizeConfig::default()
        },
    );
    assert!(pr.res.colors.len() >= 24);
    assert!(pr.acc_at_24 >= 0.99);
    assert!(pr.rmse <= 6.0);
}

#[test]
fn e2e_low_quality_png_roundtrip_and_b1_fixture() {
    let tri = make_aa_yellow_triangle(180, 180);
    let r = run_staged_and_verify(&tri, Some(&tri), &VectorizeConfig::default());
    assert_eq!(r.res.colors.len(), 2);
    assert_eq!(r.segs, 10);

    let png_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("site/input/1hp2XxaKktBaRC/XuWNp1I0zha0oWUeaMhNOqUtLGX.png");
    if png_path.exists() {
        let bytes = std::fs::read(&png_path).expect("read b-1 png");
        let cfg = VectorizeConfig {
            model: Model::Drawing,
            algorithm: Algorithm::Overlap,
            overlap_px: 3,
            min_area: 5.0,
            roundness: 5,
            tolerance: 20,
            ..VectorizeConfig::default()
        };
        let res = vectorize_bytes(&bytes, &cfg).expect("vectorize b-1");
        assert_eq!(res.colors.len(), 2);
        assert_eq!(res.document.layers.len(), 2);
        assert!(res.document.svg.len() < 8192);
    }
}
