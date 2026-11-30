use vector_core::centerline::{euclidean_distance_transform, guo_hall_thinning, trace_centerline_mask};
use vector_core::circle::{circle_to_bezier_chain, detect_circle};
use vector_core::color::Rgb8;
use vector_core::config::VectorizeConfig;
use vector_core::vectorize_rgba;
use vector_core::curve_fit::{fit_polygon_curves, PathSegment};
use vector_core::smooth::{Point2, SmoothedPolygon};
use vector_core::svg::{chains_to_path_data, render_svg_document, VectorLayer, VectorPath};

#[test]
fn circle_detection_and_bezier_encoding() {
    let pts: Vec<Point2> = (0..48)
        .map(|i| {
            let a = 2.0 * std::f64::consts::PI * (i as f64) / 48.0;
            Point2::new(100.0 + 40.0 * a.cos(), 80.0 + 40.0 * a.sin())
        })
        .collect();
    let fit = detect_circle(&pts, 5).expect("circle not detected");
    assert!((fit.cx - 100.0).abs() < 1e-2);
    assert!((fit.cy - 80.0).abs() < 1e-2);
    assert!((fit.r - 40.0).abs() < 1e-2);

    let chain = circle_to_bezier_chain(fit, true);
    assert_eq!(chain.segments.len(), 4);
    let (d, segs) = chains_to_path_data(&[chain]);
    assert_eq!(segs, 4);
    assert!(d.starts_with("M1400 800"));
    assert!(d.ends_with('z'));
}

#[test]
fn curve_fitter_handles_roundness_levels() {
    let pts: Vec<Point2> = (0..=30)
        .map(|i| {
            let t = i as f64 / 30.0 * std::f64::consts::PI;
            Point2::new(t * 20.0, 50.0 - 25.0 * t.sin())
        })
        .collect();
    let poly = SmoothedPolygon { points: pts, closed: false };

    let sharp = fit_polygon_curves(&poly, 0, false, None);
    let smooth = fit_polygon_curves(&poly, 5, false, Some(0.5));
    assert_eq!(sharp.segments.len(), 30);
    assert!(smooth.segments.len() <= 6);
}

#[test]
fn svg_serializer_formats_layers_on_10x_grid() {
    let outer = SmoothedPolygon {
        points: vec![
            Point2::new(0.0, 0.0),
            Point2::new(10.0, 0.0),
            Point2::new(10.0, 10.0),
            Point2::new(0.0, 10.0),
        ],
        closed: true,
    };
    let fitted = fit_polygon_curves(&outer, 0, false, None);
    let (d, segs) = chains_to_path_data(&[fitted]);
    let doc = render_svg_document(
        10,
        10,
        &[VectorLayer {
            id: "l0".to_string(),
            fill: Some(Rgb8::BLACK),
            stroke: None,
            stroke_width_10x: None,
            fill_rule: "evenodd".to_string(),
            paths: vec![VectorPath {
                id: "p0".to_string(),
                d,
                segment_count: segs,
            }],
        }],
    );
    assert!(doc.svg.contains(r#"viewBox="0 0 100 100""#));
    assert!(doc.svg.contains(r##"fill="#000000""##));
}

#[test]
fn edt_thinning_and_centerline_ring() {
    let w = 41usize;
    let h = 41usize;
    let mut mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - 20.0;
            let dy = y as f64 - 20.0;
            let r = (dx * dx + dy * dy).sqrt();
            if r >= 10.0 && r <= 15.0 {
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
    assert!(sw_10x >= 40 && sw_10x <= 75, "sw_10x={sw_10x}");
}

#[test]
fn ellipse_and_chamfer_node_reduction_in_normal_shapes() {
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
    let e_poly = SmoothedPolygon { points: e_pts, closed: true };
    let e_chain = fit_polygon_curves(&e_poly, 3, true, None);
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
    assert_eq!(rect_chain.segments.len(), 4, "expected 4 rectangle edges, got {:?}", rect_chain.segments);
    assert!(rect_chain.segments.iter().all(|s| matches!(s, PathSegment::Line { .. })));
}

#[test]
fn primitive_shapes_adapt_to_minimal_nodes() {
    use image::{Rgba, RgbaImage};
    let cfg = VectorizeConfig::default();

    let mut sq = RgbaImage::from_pixel(160, 160, Rgba([245, 245, 245, 255]));
    for y in 30..130 {
        for x in 30..130 {
            sq.put_pixel(x, y, Rgba([220, 40, 40, 255]));
        }
    }
    let sq_res = vectorize_rgba(&sq, &cfg).expect("square");
    assert_eq!(sq_res.document.layers[0].paths[0].segment_count, 4, "{}", sq_res.document.svg);
    assert_eq!(sq_res.document.layers[1].paths[0].segment_count, 8, "{}", sq_res.document.svg);
    assert!(!sq_res.document.svg.contains(" c"), "unexpected curve in square: {}", sq_res.document.svg);

    let mut rc = RgbaImage::from_pixel(200, 140, Rgba([245, 245, 245, 255]));
    for y in 40..100 {
        for x in 30..170 {
            rc.put_pixel(x, y, Rgba([30, 110, 220, 255]));
        }
    }
    let rc_res = vectorize_rgba(&rc, &cfg).expect("rectangle");
    assert_eq!(rc_res.document.layers[0].paths[0].segment_count, 4, "{}", rc_res.document.svg);
    assert_eq!(rc_res.document.layers[1].paths[0].segment_count, 8, "{}", rc_res.document.svg);

    let mut ci = RgbaImage::from_pixel(160, 160, Rgba([245, 245, 245, 255]));
    for y in 20..140 {
        for x in 20..140 {
            let dx = x as f32 - 80.0;
            let dy = y as f32 - 80.0;
            if dx * dx + dy * dy <= 45.0 * 45.0 {
                ci.put_pixel(x, y, Rgba([30, 180, 90, 255]));
            }
        }
    }
    let ci_res = vectorize_rgba(&ci, &cfg).expect("circle");
    assert!(ci_res.document.svg.contains("<circle"), "expected <circle> primitive: {}", ci_res.document.svg);
}
