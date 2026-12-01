use image::{Rgba, RgbaImage};
use vector_core::centerline::{euclidean_distance_transform, guo_hall_thinning, trace_centerline_mask};
use vector_core::circle::{circle_to_bezier_chain, detect_circle};
use vector_core::color::{build_5bit_histogram, ciede2000, rgb_to_lab, Lab, Rgb8};
use vector_core::config::{CropRect, DeAntialiasing, DrawingThresholds, NoiseReduction, SortMode, VectorizeConfig};
use vector_core::curve_fit::{fit_polygon_curves, PathSegment};
use vector_core::preprocess::preprocess_image;
use vector_core::quantize::{quantize_image, ColorGroup, QuantizedImage};
use vector_core::smooth::{smooth_boundary_chain, Point2, SmoothedPolygon};
use vector_core::svg::{chains_to_path_data, render_svg_document, VectorLayer, VectorPath};
use vector_core::topology::{build_region_map, extract_mask_loops, extract_planar_arcs, BoundaryChain, GridPt};

#[test]
fn unit_ciede2000_reference_values() {
    let p1 = Lab { l: 50.0, a: 2.6772, b: -79.7751 };
    let p2 = Lab { l: 50.0, a: 0.0, b: -82.7485 };
    assert!((ciede2000(p1, p2) - 2.0425).abs() < 1e-3);

    let q1 = Lab { l: 50.0, a: 2.5, b: 0.0 };
    let q2 = Lab { l: 50.0, a: 0.0, b: -2.5 };
    assert!((ciede2000(q1, q2) - 4.3065).abs() < 1e-3);

    assert_eq!(ciede2000(rgb_to_lab(Rgb8::BLACK), rgb_to_lab(Rgb8::BLACK)), 0.0);
}

#[test]
fn unit_histogram_counts_opaque_and_tracks_majority_mode() {
    let mut rgba = Vec::new();
    let mut opaque = Vec::new();
    // First pixel inside [248..255] bucket is noisy #f8f8f8, followed by 5 pure #ffffff pixels.
    rgba.extend_from_slice(&[248, 248, 248, 255]);
    opaque.push(true);
    for _ in 0..5 {
        rgba.extend_from_slice(&[255, 255, 255, 255]);
        opaque.push(true);
    }
    rgba.extend_from_slice(&[0, 0, 0, 255]);
    opaque.push(true);
    rgba.extend_from_slice(&[120, 120, 120, 0]);
    opaque.push(false);

    let hist = build_5bit_histogram(&rgba, &opaque);
    assert_eq!(hist.len(), 2);
    let total: u32 = hist.iter().map(|h| h.count).sum();
    assert_eq!(total, 7);
    let white_b = hist.iter().find(|h| h.count == 6).expect("white bucket");
    assert_eq!(white_b.mode_color, Rgb8::WHITE);
}

#[test]
fn unit_crop_chroma_key_and_drawing_thresholds() {
    let mut img = RgbaImage::from_pixel(64, 64, Rgba([0, 255, 0, 255]));
    for y in 20..44 {
        for x in 20..44 {
            let v = if x < 28 { 40 } else if x < 36 { 150 } else { 235 };
            img.put_pixel(x, y, Rgba([v, v, v, 255]));
        }
    }
    let cfg = VectorizeConfig {
        crop: Some(CropRect { x: 16, y: 16, w: 32, h: 32 }),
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
fn unit_background_flood_fill_preserves_enclosed_hole() {
    let mut img = RgbaImage::from_pixel(16, 16, Rgba([240, 240, 240, 255]));
    for y in 3..13 {
        for x in 3..13 {
            let border = x == 3 || x == 12 || y == 3 || y == 12;
            img.put_pixel(x, y, if border { Rgba([0, 0, 0, 255]) } else { Rgba([240, 240, 240, 255]) });
        }
    }
    let cfg = VectorizeConfig {
        remove_background: true,
        deantialiasing: DeAntialiasing::Off,
        ..VectorizeConfig::default()
    };
    let pre = preprocess_image(&img, &cfg);
    assert!(!pre.opaque[0]);
    assert!(pre.opaque[8 * 16 + 8]);
}

#[test]
fn unit_deantialiasing_snaps_gray_ramp_and_filters_run() {
    let mut img = RgbaImage::from_pixel(12, 12, Rgba([255, 255, 255, 255]));
    for y in 0..12 {
        for x in 0..5 {
            img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
        }
        img.put_pixel(5, y, Rgba([120, 120, 120, 255]));
    }
    let cfg = VectorizeConfig {
        deantialiasing: DeAntialiasing::Max,
        noise_reduction: NoiseReduction::Low,
        ..VectorizeConfig::default()
    };
    let pre = preprocess_image(&img, &cfg);
    let mid_r = pre.rgba[(6 * 12 + 5) * 4];
    assert!(mid_r < 30 || mid_r > 225, "expected snapped edge, got r={mid_r}");
}

#[test]
fn unit_quantize_merges_and_sorts_groups() {
    let mut img = RgbaImage::from_pixel(20, 20, Rgba([255, 255, 255, 255]));
    for y in 0..10 {
        for x in 0..20 {
            img.put_pixel(x, y, Rgba([0, 0, 0, 255]));
        }
    }
    for x in 0..20 {
        img.put_pixel(x, 10, Rgba([60, 60, 60, 255]));
    }
    let cfg = VectorizeConfig {
        tolerance: 35,
        sort: SortMode::ByBrightnessDesc,
        ..VectorizeConfig::default()
    };
    let pre = preprocess_image(&img, &cfg);
    let q = quantize_image(&pre, &cfg);
    assert_eq!(q.groups.len(), 2);
    assert!(q.groups[0].fill.luminance() > q.groups[1].fill.luminance());
}

#[test]
fn unit_min_area_merges_speckle_into_neighbor() {
    let mut grid = vec![Some(0); 100];
    grid[5 * 10 + 5] = Some(1);
    grid[5 * 10 + 6] = Some(1);

    let q = QuantizedImage {
        width: 10,
        height: 10,
        group_grid: grid,
        groups: vec![
            ColorGroup { fill: Rgb8::WHITE, area_pct: 98.0, pixel_count: 98, children: vec![], enabled: true },
            ColorGroup { fill: Rgb8::BLACK, area_pct: 2.0, pixel_count: 2, children: vec![], enabled: true },
        ],
        initial_palette: vec![Rgb8::WHITE, Rgb8::BLACK],
    };

    let regions = build_region_map(&q, 5.0);
    let unique_groups: std::collections::HashSet<usize> = regions
        .region_grid
        .iter()
        .filter_map(|&r| regions.region_group[r as usize])
        .collect();
    assert_eq!(unique_groups.len(), 1);
    assert!(unique_groups.contains(&0));
}

#[test]
fn unit_mask_loops_holes_and_planar_arcs() {
    let mut mask = vec![false; 25];
    for y in 0..5 {
        for x in 0..5 {
            mask[y * 5 + x] = !(x == 2 && y == 2);
        }
    }
    assert_eq!(extract_mask_loops(&mask, 5, 5).len(), 2);
    assert_eq!(extract_mask_loops(&[true, false, false, true], 2, 2).len(), 2);

    let grid = vec![
        Some(0), Some(0), Some(1), Some(1),
        Some(0), Some(0), Some(1), Some(1),
        Some(2), Some(2), Some(2), Some(2),
        Some(2), Some(2), Some(2), Some(2),
    ];
    let (arcs, group_arcs) = extract_planar_arcs(&grid, 4, 4);
    assert_eq!(group_arcs.len(), 3);
    assert!(arcs.iter().any(|a| !a.chain.closed));
}

#[test]
fn unit_corridor_smoother_simplifies_staircase() {
    let mut pts = Vec::new();
    for i in 0..30 {
        pts.push(GridPt::new(i, i));
        pts.push(GridPt::new(i + 1, i));
    }
    pts.push(GridPt::new(30, 30));
    let poly = smooth_boundary_chain(&BoundaryChain { points: pts, closed: false });
    assert_eq!(poly.points.len(), 2);
    assert_eq!(poly.points[0], Point2::new(0.0, 0.0));
    assert_eq!(poly.points[1], Point2::new(30.0, 30.0));
}

#[test]
fn unit_circle_curve_fitter_and_svg_serializer() {
    let pts: Vec<Point2> = (0..48)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * (i as f64) / 48.0;
            Point2::new(100.0 + 40.0 * a.cos(), 80.0 + 40.0 * a.sin())
        })
        .collect();
    let fit = detect_circle(&pts, 5).expect("circle");
    assert!((fit.cx - 100.0).abs() < 1e-2);
    assert!((fit.cy - 80.0).abs() < 1e-2);
    assert!((fit.r - 40.0).abs() < 1e-2);

    let chain = circle_to_bezier_chain(fit, true);
    assert_eq!(chain.segments.len(), 4);
    let (d, segs) = chains_to_path_data(&[chain]);
    assert_eq!(segs, 4);
    assert!(d.starts_with("M1400 800"));
    assert!(d.ends_with('z'));

    let wave: Vec<Point2> = (0..=30)
        .map(|i| {
            let t = i as f64 / 30.0 * std::f64::consts::PI;
            Point2::new(t * 20.0, 50.0 - 25.0 * t.sin())
        })
        .collect();
    let poly = SmoothedPolygon { points: wave, closed: false };
    assert_eq!(fit_polygon_curves(&poly, 0, false, None).segments.len(), 30);
    assert!(fit_polygon_curves(&poly, 5, false, Some(0.5)).segments.len() <= 6);

    let rect = SmoothedPolygon {
        points: vec![
            Point2::new(0.0, 0.0),
            Point2::new(10.0, 0.0),
            Point2::new(10.0, 10.0),
            Point2::new(0.0, 10.0),
        ],
        closed: true,
    };
    let fitted = fit_polygon_curves(&rect, 0, false, None);
    let (rd, rsegs) = chains_to_path_data(&[fitted]);
    let doc = render_svg_document(
        10,
        10,
        &[VectorLayer {
            id: "l0".to_string(),
            fill: Some(Rgb8::BLACK),
            stroke: None,
            stroke_width_10x: None,
            fill_rule: "evenodd".to_string(),
            paths: vec![VectorPath { id: "p0".to_string(), d: rd, segment_count: rsegs }],
        }],
    );
    assert!(doc.svg.contains(r#"viewBox="0 0 100 100""#));
    assert!(doc.svg.contains(r##"fill="#000000""##));
}

#[test]
fn unit_ellipse_and_chamfer_collapse() {
    let theta = 0.45_f64;
    let (st, ct) = theta.sin_cos();
    let e_pts: Vec<Point2> = (0..64)
        .map(|i| {
            let t = 2.0 * std::f64::consts::PI * (i as f64) / 64.0;
            let lx = 48.0 * t.cos();
            let ly = 22.0 * t.sin();
            Point2::new(80.0 + lx * ct - ly * st, 60.0 + lx * st + ly * ct)
        })
        .collect();
    let e_chain = fit_polygon_curves(&SmoothedPolygon { points: e_pts, closed: true }, 3, true, None);
    assert_eq!(e_chain.segments.len(), 4);
    assert!(e_chain.segments.iter().all(|s| matches!(s, PathSegment::Cubic { .. })));

    let chamfered = SmoothedPolygon {
        points: vec![
            Point2::new(2.0, 0.0),
            Point2::new(30.0, 0.0),
            Point2::new(60.0, 0.0),
            Point2::new(98.0, 0.0),
            Point2::new(100.0, 2.0),
            Point2::new(100.0, 40.0),
            Point2::new(100.0, 78.0),
            Point2::new(98.0, 80.0),
            Point2::new(50.0, 80.0),
            Point2::new(2.0, 80.0),
            Point2::new(0.0, 78.0),
            Point2::new(0.0, 40.0),
            Point2::new(0.0, 2.0),
        ],
        closed: true,
    };
    let rect_chain = fit_polygon_curves(&chamfered, 3, false, None);
    assert_eq!(rect_chain.segments.len(), 4);
    assert!(rect_chain.segments.iter().all(|s| matches!(s, PathSegment::Line { .. })));
}

#[test]
fn unit_edt_thinning_and_centerline_ring() {
    let w = 41usize;
    let h = 41usize;
    let mut mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let r = ((x as f64 - 20.0).powi(2) + (y as f64 - 20.0).powi(2)).sqrt();
            if (10.0..=15.0).contains(&r) {
                mask[y * w + x] = true;
            }
        }
    }
    let edt = euclidean_distance_transform(&mask, w, h);
    assert!(edt[20 * w + 32] >= 2.0);
    let skel = guo_hall_thinning(&mask, w, h);
    let skel_cnt = skel.iter().filter(|&&b| b).count();
    assert!(skel_cnt > 40 && skel_cnt < 150);

    let (chains, sw_10x) = trace_centerline_mask(&mask, w as u32, h as u32, &VectorizeConfig::default());
    assert!(!chains.is_empty());
    assert!((40..=75).contains(&sw_10x), "sw_10x={sw_10x}");
}
