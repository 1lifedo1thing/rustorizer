use vector_core::color::Rgb8;
use vector_core::quantize::{ColorGroup, QuantizedImage};
use vector_core::smooth::{smooth_boundary_chain, Point2};
use vector_core::topology::{
    build_region_map, extract_mask_loops, extract_planar_arcs, BoundaryChain, GridPt,
};

#[test]
fn min_area_merges_speckle_into_neighbor() {
    let mut grid = vec![Some(0); 100];
    grid[5 * 10 + 5] = Some(1);
    grid[5 * 10 + 6] = Some(1);

    let q = QuantizedImage {
        width: 10,
        height: 10,
        group_grid: grid,
        groups: vec![
            ColorGroup {
                fill: Rgb8::WHITE,
                area_pct: 98.0,
                pixel_count: 98,
                children: vec![],
                enabled: true,
            },
            ColorGroup {
                fill: Rgb8::BLACK,
                area_pct: 2.0,
                pixel_count: 2,
                children: vec![],
                enabled: true,
            },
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
fn mask_loops_handle_holes_and_checkerboard() {
    let mut mask = vec![false; 25];
    for y in 0..5 {
        for x in 0..5 {
            mask[y * 5 + x] = !(x == 2 && y == 2);
        }
    }
    let loops = extract_mask_loops(&mask, 5, 5);
    assert_eq!(loops.len(), 2);

    let diag = vec![
        true, false,
        false, true,
    ];
    let diag_loops = extract_mask_loops(&diag, 2, 2);
    assert_eq!(diag_loops.len(), 2);
}

#[test]
fn planar_arcs_share_exact_junction_endpoints() {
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
fn corridor_smoother_simplifies_staircase_and_preserves_anchors() {
    let mut pts = Vec::new();
    for i in 0..30 {
        pts.push(GridPt::new(i, i));
        pts.push(GridPt::new(i + 1, i));
    }
    pts.push(GridPt::new(30, 30));
    let poly = smooth_boundary_chain(&BoundaryChain {
        points: pts,
        closed: false,
    });
    assert_eq!(poly.points.len(), 2);
    assert_eq!(poly.points[0], Point2::new(0.0, 0.0));
    assert_eq!(poly.points[1], Point2::new(30.0, 30.0));
}
