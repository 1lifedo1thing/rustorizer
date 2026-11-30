use image::{Rgba, RgbaImage};
use vector_core::color::{build_5bit_histogram, ciede2000, rgb_to_lab, Lab, Rgb8};
use vector_core::config::{DeAntialiasing, NoiseReduction, SortMode, VectorizeConfig};
use vector_core::preprocess::preprocess_image;
use vector_core::quantize::quantize_image;

#[test]
fn ciede2000_reference_values() {
    let p1 = Lab { l: 50.0, a: 2.6772, b: -79.7751 };
    let p2 = Lab { l: 50.0, a: 0.0, b: -82.7485 };
    assert!((ciede2000(p1, p2) - 2.0425).abs() < 1e-3);

    let q1 = Lab { l: 50.0, a: 2.5, b: 0.0 };
    let q2 = Lab { l: 50.0, a: 0.0, b: -2.5 };
    assert!((ciede2000(q1, q2) - 4.3065).abs() < 1e-3);

    assert_eq!(ciede2000(rgb_to_lab(Rgb8::BLACK), rgb_to_lab(Rgb8::BLACK)), 0.0);
}

#[test]
fn histogram_counts_opaque_pixels() {
    let rgba = vec![
        0, 0, 0, 255,
        0, 0, 0, 255,
        255, 255, 255, 255,
        120, 120, 120, 0,
    ];
    let opaque = vec![true, true, true, false];
    let hist = build_5bit_histogram(&rgba, &opaque);
    assert_eq!(hist.len(), 2);
    let total: u32 = hist.iter().map(|h| h.count).sum();
    assert_eq!(total, 3);
}

#[test]
fn background_flood_fill_preserves_enclosed_hole() {
    let mut img = RgbaImage::from_pixel(16, 16, Rgba([240, 240, 240, 255]));
    for y in 3..13 {
        for x in 3..13 {
            let border = x == 3 || x == 12 || y == 3 || y == 12;
            if border {
                img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
            } else {
                img.put_pixel(x, y, Rgba([240, 240, 240, 255]));
            }
        }
    }
    let mut cfg = VectorizeConfig::default();
    cfg.remove_background = true;
    cfg.deantialiasing = DeAntialiasing::Off;
    let pre = preprocess_image(&img, &cfg);
    assert!(!pre.opaque[0]);
    assert!(pre.opaque[8 * 16 + 8]);
}

#[test]
fn deantialiasing_snaps_gray_ramp_and_filters_run() {
    let mut img = RgbaImage::from_pixel(12, 12, Rgba([255, 255, 255, 255]));
    for y in 0..12 {
        for x in 0..5 {
            img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
        }
        img.put_pixel(5, y, Rgba([120, 120, 120, 255]));
    }
    let mut cfg = VectorizeConfig::default();
    cfg.deantialiasing = DeAntialiasing::Max;
    cfg.noise_reduction = NoiseReduction::Low;
    let pre = preprocess_image(&img, &cfg);
    let mid_r = pre.rgba[(6 * 12 + 5) * 4];
    assert!(mid_r < 30 || mid_r > 225, "expected snapped edge, got r={mid_r}");
}

#[test]
fn quantize_merges_and_sorts_groups() {
    let mut img = RgbaImage::from_pixel(20, 20, Rgba([255, 255, 255, 255]));
    for y in 0..10 {
        for x in 0..20 {
            img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
        }
    }
    for x in 0..20 {
        img.put_pixel(x, 10, Rgba([60, 60, 60, 255]));
    }

    let mut cfg = VectorizeConfig::default();
    cfg.tolerance = 35;
    cfg.sort = SortMode::ByBrightnessDesc;
    let pre = preprocess_image(&img, &cfg);
    let q = quantize_image(&pre, &cfg);
    assert_eq!(q.groups.len(), 2);
    assert!(q.groups[0].fill.luminance() > q.groups[1].fill.luminance());
}
