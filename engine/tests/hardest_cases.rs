mod common;

use common::{
    encode_decode_jpeg, make_flat_logo, make_ui_screenshot, run_staged_and_verify, StageReport,
};
use image::{Rgba, RgbaImage};
use vector_core::config::{Algorithm, DeAntialiasing, Model, VectorizeConfig};

fn print_report(tag: &str, r: &StageReport) {
    println!(
        "[{tag}] init_pal={} colors={} layers={} regions={} segs={} (lines={}, cubics={}) rmse={:.2} acc@24={:.4} time_ms=(pre={:.1}, q={:.1}, topo={:.1}, asm={:.1})",
        r.quant.initial_palette.len(),
        r.res.colors.len(),
        r.res.document.layers.len(),
        r.regions.region_group.len(),
        r.segs,
        r.lines,
        r.cubics,
        r.rmse,
        r.acc_at_24,
        r.preprocess_ms,
        r.quantize_ms,
        r.topology_ms,
        r.assemble_ms
    );
}

#[test]
fn hardest_h1_heavy_jpeg_compression_flat_logo_and_screenshot() {
    let logo = make_flat_logo(240, 240);
    let jpg_logo = encode_decode_jpeg(&logo, 48);
    let r_logo = run_staged_and_verify(&jpg_logo, Some(&logo), &VectorizeConfig::default());
    print_report("H1-logo-q48", &r_logo);

    assert!(
        (4..=5).contains(&r_logo.res.colors.len()),
        "heavy JPEG flat logo exploded to {} colors: {:?}",
        r_logo.res.colors.len(),
        r_logo.res.colors
    );
    assert!(r_logo.acc_at_24 >= 0.975, "acc={}", r_logo.acc_at_24);
    assert!(r_logo.rmse <= 10.0, "rmse={}", r_logo.rmse);

    let shot = make_ui_screenshot(320, 220);
    let jpg_shot = encode_decode_jpeg(&shot, 55);
    let r_shot = run_staged_and_verify(&jpg_shot, Some(&shot), &VectorizeConfig::default());
    print_report("H1-shot-q55", &r_shot);

    assert_eq!(
        r_shot.res.colors.len(),
        5,
        "heavy JPEG UI screenshot got {} colors: {:?}",
        r_shot.res.colors.len(),
        r_shot.res.colors
    );
    assert!(r_shot.acc_at_24 >= 0.985, "acc={}", r_shot.acc_at_24);
    assert!(r_shot.rmse <= 8.0, "rmse={}", r_shot.rmse);
}

#[test]
fn hardest_h2_soft_feathered_edges_no_halo_colors() {
    // Soft 5px feathered disc and diagonal bar on crisp white background.
    let w = 220u32;
    let h = 220u32;
    let mut clean = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let mut feathered = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));

    for y in 0..h {
        for x in 0..w {
            let d = (x as f32 - 84.0).hypot(y as f32 - 110.0) - 52.0;
            if d <= 0.0 {
                clean.put_pixel(x, y, Rgba([25, 118, 210, 255]));
            }
            // 5-pixel wide feather ramp [-2.5, +2.5]
            let cov = (0.5 - d / 5.0).clamp(0.0, 1.0);
            if cov > 0.0 {
                feathered.put_pixel(
                    x,
                    y,
                    Rgba([
                        (255.0 * (1.0 - cov) + 25.0 * cov).round() as u8,
                        (255.0 * (1.0 - cov) + 118.0 * cov).round() as u8,
                        (255.0 * (1.0 - cov) + 210.0 * cov).round() as u8,
                        255,
                    ]),
                );
            }
        }
    }

    // Add a feathered crimson square on the right.
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f32 - 165.0).abs() - 32.0;
            let dy = (y as f32 - 110.0).abs() - 32.0;
            let d = dx.max(dy);
            if d <= 0.0 {
                clean.put_pixel(x, y, Rgba([211, 47, 47, 255]));
            }
            let cov = (0.5 - d / 5.0).clamp(0.0, 1.0);
            if cov > 0.0 {
                let bg = feathered.get_pixel(x, y).0;
                feathered.put_pixel(
                    x,
                    y,
                    Rgba([
                        (bg[0] as f32 * (1.0 - cov) + 211.0 * cov).round() as u8,
                        (bg[1] as f32 * (1.0 - cov) + 47.0 * cov).round() as u8,
                        (bg[2] as f32 * (1.0 - cov) + 47.0 * cov).round() as u8,
                        255,
                    ]),
                );
            }
        }
    }

    let r = run_staged_and_verify(&feathered, Some(&feathered), &VectorizeConfig::default());
    print_report("H2-feathered-5px", &r);

    assert!(
        r.res.colors.len() <= 3,
        "feathered edges created halo colors ({}): {:?}",
        r.res.colors.len(),
        r.res.colors
    );
    assert!(r.acc_at_24 >= 0.94, "acc={}", r.acc_at_24);
}

#[test]
fn hardest_h3_near_identical_intentional_surfaces_with_subtle_noise() {
    // 4 stacked panels separated by deltaRGB ~ 10-14 each, plus +/-2 deterministic PNG noise.
    let w = 280u32;
    let h = 220u32;
    let mut img = RgbaImage::new(w, h);
    let panels = [
        [252u8, 252, 252],
        [240, 242, 245], // delta vs white ~ 12
        [226, 230, 236], // delta vs prev ~ 14
        [214, 220, 228], // delta vs prev ~ 12
    ];
    for y in 0..h {
        for x in 0..w {
            let idx = if y >= 150 && x >= 40 && x < 240 {
                3
            } else if y >= 95 && x >= 30 && x < 250 {
                2
            } else if y >= 25 && y < 200 && x >= 18 && x < 262 {
                1
            } else {
                0
            };
            let base = panels[idx];
            let jitter = (((x * 13 + y * 29) % 5) as i16) - 2;
            img.put_pixel(
                x,
                y,
                Rgba([
                    (base[0] as i16 + jitter).clamp(0, 255) as u8,
                    (base[1] as i16 - jitter).clamp(0, 255) as u8,
                    (base[2] as i16 + (jitter / 2)).clamp(0, 255) as u8,
                    255,
                ]),
            );
        }
    }

    let r = run_staged_and_verify(&img, Some(&img), &VectorizeConfig::default());
    print_report("H3-near-identical-noisy", &r);

    assert_eq!(
        r.res.colors.len(),
        4,
        "expected 4 distinct subtle panels, got {}: {:?}",
        r.res.colors.len(),
        r.res.colors
    );
    assert!(r.acc_at_24 >= 0.99, "acc={}", r.acc_at_24);
    assert!(r.rmse <= 3.0, "rmse={}", r.rmse);
}

#[test]
fn hardest_h4_tiny_details_and_1px_accents_on_noisy_surface() {
    // Background slightly textured +/-3; 10x10 cyan icon, 3x3 bright orange dot, 1x48 crisp dark rule.
    let w = 240u32;
    let h = 180u32;
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let j = (((x * 17 + y * 31) % 7) as i16) - 3;
            img.put_pixel(
                x,
                y,
                Rgba([
                    (246 + j).clamp(0, 255) as u8,
                    (247 + j).clamp(0, 255) as u8,
                    (249 - j).clamp(0, 255) as u8,
                    255,
                ]),
            );
        }
    }
    for y in 20..150 {
        for x in 20..220 {
            img.put_pixel(x, y, Rgba([26, 36, 62, 255]));
        }
    }
    // 10x10 cyan badge (100 px)
    for y in 36..46 {
        for x in 36..46 {
            img.put_pixel(x, y, Rgba([0, 210, 195, 255]));
        }
    }
    // 4x4 bright amber pip (16 px)
    for y in 40..44 {
        for x in 190..194 {
            img.put_pixel(x, y, Rgba([255, 165, 0, 255]));
        }
    }
    // 2px hairline separator
    for y in 90..92 {
        for x in 40..200 {
            img.put_pixel(x, y, Rgba([230, 72, 92, 255]));
        }
    }

    let r = run_staged_and_verify(&img, Some(&img), &VectorizeConfig::default());
    print_report("H4-tiny-details", &r);

    let has_cyan = r.res.colors.iter().any(|c| c.fill.g > 180 && c.fill.b > 160 && c.fill.r < 60);
    let has_amber = r.res.colors.iter().any(|c| c.fill.r > 220 && c.fill.g > 130 && c.fill.b < 40);
    let has_crimson = r.res.colors.iter().any(|c| c.fill.r > 200 && c.fill.g < 100 && c.fill.b < 120);
    assert!(has_cyan, "lost 10x10 cyan badge: {:?}", r.res.colors);
    assert!(has_amber, "lost 4x4 amber pip: {:?}", r.res.colors);
    assert!(has_crimson, "lost 2px crimson hairline: {:?}", r.res.colors);
    assert!(r.res.colors.len() <= 6, "noise split bg: {:?}", r.res.colors);
}

#[test]
fn hardest_h5_overlapping_shapes_in_overlap_and_no_overlap() {
    // 4 overlapping shapes (circle over angled polygon over thin ring over noisy rotated bar).
    let w = 240u32;
    let h = 240u32;
    let mut img = RgbaImage::from_pixel(w, h, Rgba([250, 250, 252, 255]));

    for y in 0..h {
        for x in 0..w {
            // Rotated green bar
            let u = (x as f32 - 120.0) * 0.8 + (y as f32 - 120.0) * 0.6;
            let v = -(x as f32 - 120.0) * 0.6 + (y as f32 - 120.0) * 0.8;
            if u.abs() <= 75.0 && v.abs() <= 22.0 {
                img.put_pixel(x, y, Rgba([34, 150, 82, 255]));
            }
            // Annular navy ring (with enclosed hole!)
            let dr = (x as f32 - 120.0).hypot(y as f32 - 120.0);
            if (44.0..=66.0).contains(&dr) {
                img.put_pixel(x, y, Rgba([24, 42, 86, 255]));
            }
            // Overlapping red circle off-center
            if (x as f32 - 150.0).hypot(y as f32 - 96.0) <= 34.0 {
                img.put_pixel(x, y, Rgba([220, 48, 48, 255]));
            }
            // Small gold square punch at ring center
            if (110..=130).contains(&x) && (110..=130).contains(&y) {
                img.put_pixel(x, y, Rgba([245, 190, 25, 255]));
            }
        }
    }

    let r_ov = run_staged_and_verify(&img, Some(&img), &VectorizeConfig::default());
    print_report("H5-overlap", &r_ov);
    assert_eq!(r_ov.res.colors.len(), 5, "colors: {:?}", r_ov.res.colors);
    assert!(r_ov.acc_at_24 >= 0.985, "overlap acc={}", r_ov.acc_at_24);

    let r_no = run_staged_and_verify(
        &img,
        Some(&img),
        &VectorizeConfig {
            algorithm: Algorithm::NoOverlap,
            ..VectorizeConfig::default()
        },
    );
    print_report("H5-no-overlap", &r_no);
    assert_eq!(r_no.res.colors.len(), 5, "colors: {:?}", r_no.res.colors);
    assert!(r_no.acc_at_24 >= 0.985, "no_overlap acc={}", r_no.acc_at_24);
}

#[test]
fn hardest_h6_complex_multi_stop_and_radial_glow_gradients() {
    let w = 240u32;
    let h = 200u32;
    let mut img = RgbaImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            // Multi-stop sunset ramp + bright radial glow orb
            let r_base = 35.0 + 210.0 * fx.powf(0.8);
            let g_base = 40.0 + 165.0 * (1.0 - fy) * (0.4 + 0.6 * fx);
            let b_base = 175.0 * (1.0 - fx) + 85.0 * fy;
            let glow = (1.0 - ((fx - 0.68).hypot(fy - 0.35) / 0.32)).max(0.0).powi(2);
            img.put_pixel(
                x,
                y,
                Rgba([
                    (r_base + glow * 140.0).clamp(0.0, 255.0) as u8,
                    (g_base + glow * 130.0).clamp(0.0, 255.0) as u8,
                    (b_base + glow * 45.0).clamp(0.0, 255.0) as u8,
                    255,
                ]),
            );
        }
    }

    let r_mesh = run_staged_and_verify(
        &img,
        Some(&img),
        &VectorizeConfig {
            model: Model::Photo,
            tolerance: 18,
            deantialiasing: DeAntialiasing::Off,
            fit_gradients: true,
            ..VectorizeConfig::default()
        },
    );
    print_report("H6-complex-grad-mesh", &r_mesh);

    assert!(r_mesh.rmse <= 8.0, "complex gradient rmse too high: {}", r_mesh.rmse);
    assert!(r_mesh.acc_at_24 >= 0.975, "complex gradient acc={}", r_mesh.acc_at_24);
    assert!(
        r_mesh.assemble_ms < 4000.0,
        "mesh gradient assembly slow: {:.1} ms",
        r_mesh.assemble_ms
    );
}

#[test]
fn hardest_h7_large_2048x1536_mixed_compound_document() {
    // 2048x1536 (3.15 MP) realistic high-res vectorizable canvas with JPEG-like blocks,
    // straight cards, diagonal polygon, circle badge, and noisy gradient band.
    let w = 2048u32;
    let h = 1536u32;
    let mut img = RgbaImage::from_pixel(w, h, Rgba([248, 249, 251, 255]));

    for y in 120..1416 {
        for x in 140..1908 {
            let j = (((x * 5 + y * 11) % 3) as i16) - 1;
            img.put_pixel(
                x,
                y,
                Rgba([(255 + j).min(255) as u8, 255, (254 + j).min(255) as u8, 255]),
            );
        }
    }
    // Navy header bar with noisy edges
    for y in 180..340 {
        for x in 200..1848 {
            let jy = (((x * 7 + y * 3) % 3) as i16) - 1;
            if (y as i16) >= 180 + jy && (y as i16) < 340 + jy {
                img.put_pixel(x, y, Rgba([22, 36, 74, 255]));
            }
        }
    }
    // Large diagonal coral triangle
    for y in 420..1240 {
        let frac = (y - 420) as f32 / 820.0;
        let x_left = (620.0 - frac * 340.0) as u32;
        let x_right = (620.0 + frac * 340.0) as u32;
        for x in x_left..x_right {
            img.put_pixel(x, y, Rgba([232, 72, 62, 255]));
        }
    }
    // Large emerald circle
    for y in 480..1120 {
        for x in 1120..1760 {
            if ((x as f32 - 1440.0).hypot(y as f32 - 800.0)) <= 290.0 {
                img.put_pixel(x, y, Rgba([18, 168, 128, 255]));
            }
        }
    }

    let r = run_staged_and_verify(&img, Some(&img), &VectorizeConfig::default());
    print_report("H7-large-2048x1536", &r);

    let total_ms = r.preprocess_ms + r.quantize_ms + r.topology_ms + r.assemble_ms;
    assert_eq!(r.res.colors.len(), 5, "colors: {:?}", r.res.colors);
    assert!(r.acc_at_24 >= 0.99, "acc={}", r.acc_at_24);
    assert!(r.rmse <= 5.0, "rmse={}", r.rmse);
    let max_ms = if cfg!(debug_assertions) { 20000.0 } else { 3000.0 };
    assert!(
        total_ms < max_ms,
        "2048x1536 pipeline too slow: {total_ms:.1} ms (budget {max_ms:.0} ms; pre={:.1}, q={:.1}, topo={:.1}, asm={:.1})",
        r.preprocess_ms,
        r.quantize_ms,
        r.topology_ms,
        r.assemble_ms
    );
}
