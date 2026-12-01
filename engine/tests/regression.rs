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
