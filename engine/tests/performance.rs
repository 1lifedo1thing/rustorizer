mod common;

use common::{current_rss_kb, make_flat_logo, run_staged_and_verify};
use vector_core::config::{DeAntialiasing, Model, VectorizeConfig};

#[test]
fn perf_scaling_and_memory_budgets() {
    let rss_start = current_rss_kb().unwrap_or(0);

    for (label, w, h, max_ms) in [
        ("512x512", 512u32, 512u32, 1500.0_f64),
        ("1024x1024", 1024u32, 1024u32, 3500.0_f64),
        ("2048x1536", 2048u32, 1536u32, 8000.0_f64),
    ] {
        let img = make_flat_logo(w, h);
        let r = run_staged_and_verify(&img, Some(&img), &VectorizeConfig::default());
        let total_ms = r.preprocess_ms + r.quantize_ms + r.topology_ms + r.assemble_ms;
        let rss_now = current_rss_kb().unwrap_or(0);
        println!(
            "[PERF-{label}] total={total_ms:.1}ms (pre={:.1}, q={:.1}, topo={:.1}, asm={:.1}) colors={} segs={} rss_delta_kb={}",
            r.preprocess_ms,
            r.quantize_ms,
            r.topology_ms,
            r.assemble_ms,
            r.res.colors.len(),
            r.segs,
            rss_now.saturating_sub(rss_start)
        );
        assert_eq!(r.res.colors.len(), 4, "{label} colors: {:?}", r.res.colors);
        assert!(
            total_ms <= max_ms,
            "{label} exceeded budget ({total_ms:.1}ms > {max_ms:.1}ms)"
        );
    }

    // Also measure high-color Photo+Gradient path on 1024x768 to catch scaling bottlenecks.
    let mut grad = image::RgbaImage::new(1024, 768);
    for y in 0..768u32 {
        for x in 0..1024u32 {
            let fx = x as f32 / 1024.0;
            let fy = y as f32 / 768.0;
            let wave = (fx * 10.0).sin() * (fy * 8.0).cos() * 25.0;
            grad.put_pixel(
                x,
                y,
                image::Rgba([
                    (40.0 + 180.0 * fx + wave).clamp(0.0, 255.0) as u8,
                    (60.0 + 150.0 * fy - wave).clamp(0.0, 255.0) as u8,
                    (190.0 * (1.0 - 0.5 * fx)).clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }
    let photo_r = run_staged_and_verify(
        &grad,
        Some(&grad),
        &VectorizeConfig {
            model: Model::Photo,
            tolerance: 18,
            deantialiasing: DeAntialiasing::Off,
            fit_gradients: true,
            ..VectorizeConfig::default()
        },
    );
    let photo_ms =
        photo_r.preprocess_ms + photo_r.quantize_ms + photo_r.topology_ms + photo_r.assemble_ms;
    let rss_end = current_rss_kb().unwrap_or(0);
    println!(
        "[PERF-photo-1024x768] total={photo_ms:.1}ms (pre={:.1}, q={:.1}, topo={:.1}, asm={:.1}) colors={} segs={} rmse={:.2} rss_delta_kb={}",
        photo_r.preprocess_ms,
        photo_r.quantize_ms,
        photo_r.topology_ms,
        photo_r.assemble_ms,
        photo_r.res.colors.len(),
        photo_r.segs,
        photo_r.rmse,
        rss_end.saturating_sub(rss_start)
    );
    assert!(photo_ms <= 6000.0, "photo 1024x768 too slow: {photo_ms:.1}ms");
    let rss_delta_mb = rss_end.saturating_sub(rss_start) as f64 / 1024.0;
    assert!(
        rss_delta_mb < 600.0,
        "excessive RSS growth during benchmark: {rss_delta_mb:.1} MB"
    );
}
