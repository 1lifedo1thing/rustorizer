use std::path::Path;

use image::{Rgba, RgbaImage};
use vector_core::config::{Algorithm, Model, VectorizeConfig};
use vector_core::{vectorize_bytes, vectorize_rgba};

#[test]
fn all_algorithms_succeed_on_multicolor_scene() {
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
        let mut cfg = VectorizeConfig::default();
        cfg.algorithm = algo;
        let res = vectorize_rgba(&img, &cfg).expect("vectorize failed");
        assert!(!res.document.layers.is_empty(), "empty layers for {algo:?}");
        assert!(res.document.svg.contains("</svg>"));
    }
}

#[test]
fn b1_reference_fixture_vectorizes_cleanly() {
    let png_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("site/input/1hp2XxaKktBaRC/XuWNp1I0zha0oWUeaMhNOqUtLGX.png");
    if !png_path.exists() {
        return;
    }

    let bytes = std::fs::read(&png_path).expect("read b-1 input png");
    let mut cfg = VectorizeConfig::default();
    cfg.model = Model::Drawing;
    cfg.algorithm = Algorithm::Overlap;
    cfg.overlap_px = 3;
    cfg.min_area = 5.0;
    cfg.roundness = 5;
    cfg.tolerance = 20;

    let res = vectorize_bytes(&bytes, &cfg).expect("vectorize b-1");
    assert_eq!(res.document.width, 258);
    assert_eq!(res.document.height, 270);
    assert_eq!(res.document.viewbox, "0 0 2580 2700");
    assert_eq!(res.colors.len(), 2);
    assert_eq!(res.document.layers.len(), 2);
    assert!(res.document.svg.len() < 8192, "unexpectedly large svg: {}", res.document.svg.len());
}
