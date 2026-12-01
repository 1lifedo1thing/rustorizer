#![allow(dead_code, unreachable_pub)]

use std::time::Instant;

use image::{ImageFormat, Rgba, RgbaImage};
use resvg::usvg;
use tiny_skia::Pixmap;
use vector_core::config::VectorizeConfig;
use vector_core::geometry::topology::{build_region_map, RegionMap};
use vector_core::pipeline::preprocess::{preprocess_image, PreprocessedImage};
use vector_core::pipeline::quantize::{quantize_image, QuantizedImage};
use vector_core::render::stack::assemble_vector_document_full;
use vector_core::{vectorize_rgba, VectorizeResult};

pub struct StageReport {
    pub pre: PreprocessedImage,
    pub quant: QuantizedImage,
    pub regions: RegionMap,
    pub res: VectorizeResult,
    pub segs: usize,
    pub lines: usize,
    pub cubics: usize,
    pub rmse: f64,
    pub acc_at_24: f64,
    pub preprocess_ms: f64,
    pub quantize_ms: f64,
    pub topology_ms: f64,
    pub assemble_ms: f64,
}

pub fn run_staged_and_verify(
    img: &RgbaImage,
    reference: Option<&RgbaImage>,
    cfg: &VectorizeConfig,
) -> StageReport {
    let t0 = Instant::now();
    let pre = preprocess_image(img, cfg);
    let preprocess_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let quant = quantize_image(&pre, cfg);
    let quantize_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let regions = build_region_map(&quant, cfg.min_area);
    let topology_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    let (_doc, _pbn) = assemble_vector_document_full(Some(&pre), &quant, &regions, cfg);
    let assemble_ms = t3.elapsed().as_secs_f64() * 1000.0;

    let res = vectorize_rgba(img, cfg).expect("end-to-end vectorize_rgba failed");
    assert!(res.document.svg.contains("<svg"));
    assert!(res.document.svg.contains("</svg>"));
    assert!(
        res.colors.iter().all(|c| c.pixel_count > 0),
        "found 0-pixel ghost color in {:?}",
        res.colors
    );

    let pm = rasterize_svg(&res.document.svg, img.width(), img.height());
    let ref_img = reference.unwrap_or(img);
    let (rmse, acc_at_24) = visual_metrics(&pm, ref_img);
    let (lines, cubics) = count_path_ops(&res.document.svg);
    let segs = total_segments(&res);

    StageReport {
        pre,
        quant,
        regions,
        res,
        segs,
        lines,
        cubics,
        rmse,
        acc_at_24,
        preprocess_ms,
        quantize_ms,
        topology_ms,
        assemble_ms,
    }
}

pub fn encode_decode_jpeg(img: &RgbaImage, quality: u8) -> RgbaImage {
    let mut buf = Vec::new();
    let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, quality);
    enc.encode_image(&rgb).unwrap();
    image::load_from_memory_with_format(&buf, ImageFormat::Jpeg)
        .unwrap()
        .to_rgba8()
}

pub fn rasterize_svg(svg_str: &str, w: u32, h: u32) -> Pixmap {
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg_str, &opt).expect("valid generated SVG");
    let mut pm = Pixmap::new(w, h).expect("pixmap allocation");
    let sx = w as f32 / tree.size().width();
    let sy = h as f32 / tree.size().height();
    resvg::render(&tree, tiny_skia::Transform::from_scale(sx, sy), &mut pm.as_mut());
    pm
}

pub fn visual_metrics(ours: &Pixmap, target: &RgbaImage) -> (f64, f64) {
    let a = ours.data();
    let b = target.as_raw();
    let n = (target.width() * target.height()) as usize;
    let mut se = 0.0f64;
    let mut close = 0usize;
    let mut op_cnt = 0usize;
    for i in 0..n {
        let off = i * 4;
        if b[off + 3] < 128 {
            continue;
        }
        op_cnt += 1;
        let dr = (a[off] as f64 - b[off] as f64).abs();
        let dg = (a[off + 1] as f64 - b[off + 1] as f64).abs();
        let db = (a[off + 2] as f64 - b[off + 2] as f64).abs();
        se += dr * dr + dg * dg + db * db;
        if dr <= 24.0 && dg <= 24.0 && db <= 24.0 {
            close += 1;
        }
    }
    let denom = op_cnt.max(1) as f64;
    ((se / (denom * 3.0)).sqrt(), close as f64 / denom)
}

pub fn count_path_ops(svg: &str) -> (usize, usize) {
    let mut lines = 0usize;
    let mut cubics = 0usize;
    for path_part in svg.split(" d=\"").skip(1) {
        if let Some((d, _)) = path_part.split_once('"') {
            for tok in d.split_whitespace() {
                let first = tok.chars().next().unwrap_or('\0');
                if first == 'l' || first == 'L' {
                    lines += 1;
                } else if first == 'c' || first == 'C' {
                    cubics += 1;
                }
            }
        }
    }
    (lines, cubics)
}

pub fn total_segments(res: &VectorizeResult) -> usize {
    res.document
        .layers
        .iter()
        .flat_map(|l| &l.paths)
        .map(|p| p.segment_count)
        .sum()
}

pub fn current_rss_kb() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok()
}

pub fn make_aa_yellow_triangle(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let a = (w as f32 * 0.5, h as f32 * 0.14);
    let b = (w as f32 * 0.86, h as f32 * 0.84);
    let c = (w as f32 * 0.14, h as f32 * 0.84);
    let sign = |px: f32, py: f32, x1: f32, y1: f32, x2: f32, y2: f32| {
        (px - x2) * (y1 - y2) - (x1 - x2) * (py - y2)
    };
    for y in 0..h {
        for x in 0..w {
            let mut inside = 0u32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let px = x as f32 + (sx as f32 + 0.5) / 4.0;
                    let py = y as f32 + (sy as f32 + 0.5) / 4.0;
                    let d1 = sign(px, py, a.0, a.1, b.0, b.1);
                    let d2 = sign(px, py, b.0, b.1, c.0, c.1);
                    let d3 = sign(px, py, c.0, c.1, a.0, a.1);
                    if !((d1 < 0.0 || d2 < 0.0 || d3 < 0.0) && (d1 > 0.0 || d2 > 0.0 || d3 > 0.0)) {
                        inside += 1;
                    }
                }
            }
            let t = inside as f32 / 16.0;
            img.put_pixel(
                x,
                y,
                Rgba([
                    (255.0 * (1.0 - t) + 254.0 * t).round() as u8,
                    (255.0 * (1.0 - t) + 203.0 * t).round() as u8,
                    (255.0 * (1.0 - t) + 54.0 * t).round() as u8,
                    255,
                ]),
            );
        }
    }
    img
}

pub fn make_flat_logo(w: u32, h: u32) -> RgbaImage {
    let mut logo = RgbaImage::from_pixel(w, h, Rgba([252, 252, 253, 255]));
    let cx = w as f32 * 0.40;
    let cy = h as f32 * 0.50;
    let rad = w.min(h) as f32 * 0.24;
    let rx0 = (w as f32 * 0.52) as u32;
    let rx1 = (w as f32 * 0.85) as u32;
    let ry0 = (h as f32 * 0.30) as u32;
    let ry1 = (h as f32 * 0.70) as u32;
    let ax = w as f32 * 0.78;
    let ay = h as f32 * 0.22;
    let ar = (w.min(h) as f32 * 0.035).max(3.5);

    for y in 0..h {
        for x in 0..w {
            let d = ((x as f32 - cx).hypot(y as f32 - cy) - rad).clamp(-1.0, 1.0);
            let cov = (0.5 - 0.5 * d).clamp(0.0, 1.0);
            if cov > 0.0 {
                logo.put_pixel(
                    x,
                    y,
                    Rgba([
                        (252.0 * (1.0 - cov) + 220.0 * cov) as u8,
                        (252.0 * (1.0 - cov) + 45.0 * cov) as u8,
                        (253.0 * (1.0 - cov) + 50.0 * cov) as u8,
                        255,
                    ]),
                );
            }
            if (rx0..=rx1).contains(&x) && (ry0..=ry1).contains(&y) {
                logo.put_pixel(x, y, Rgba([22, 42, 92, 255]));
            }
            if (x as f32 - ax).hypot(y as f32 - ay) <= ar {
                logo.put_pixel(x, y, Rgba([16, 185, 165, 255]));
            }
        }
    }
    logo
}

pub fn make_ui_screenshot(w: u32, h: u32) -> RgbaImage {
    let mut shot = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    for y in (h / 10)..(h * 9 / 10) {
        for x in (w / 16)..(w * 15 / 16) {
            shot.put_pixel(x, y, Rgba([243, 244, 246, 255]));
        }
    }
    for y in (h * 18 / 100)..(h * 32 / 100) {
        for x in (w / 8)..(w * 44 / 100) {
            shot.put_pixel(x, y, Rgba([24, 24, 27, 255]));
        }
    }
    for y in (h * 58 / 100)..(h * 76 / 100) {
        for x in (w / 8)..(w / 2) {
            shot.put_pixel(x, y, Rgba([37, 99, 235, 255]));
        }
    }
    for y in (h * 19 / 100)..(h * 28 / 100) {
        for x in (w * 78 / 100)..(w * 88 / 100) {
            shot.put_pixel(x, y, Rgba([239, 68, 68, 255]));
        }
    }
    shot
}

pub fn make_noisy_rect(w: u32, h: u32) -> RgbaImage {
    let mut img = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let x0 = (w / 6) as i32;
    let x1 = (w * 5 / 6) as i32;
    let y0 = (h / 5) as i32;
    let y1 = (h * 4 / 5) as i32;
    for y in 0..h {
        for x in 0..w {
            let jx = (((x * 7 + y * 13) % 5) as i32 - 2).clamp(-1, 1);
            let jy = (((x * 11 + y * 5) % 5) as i32 - 2).clamp(-1, 1);
            if (x as i32) >= x0 + jx
                && (x as i32) < x1 + jx
                && (y as i32) >= y0 + jy
                && (y as i32) < y1 + jy
            {
                img.put_pixel(x, y, Rgba([220, 50, 40, 255]));
            }
        }
    }
    img
}

pub fn make_5pt_star(w: u32, h: u32) -> RgbaImage {
    let mut star = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let outer = w.min(h) as f32 * 0.41;
    let inner = w.min(h) as f32 * 0.17;
    let mut verts = Vec::new();
    for i in 0..10 {
        let ang = -std::f32::consts::FRAC_PI_2 + (i as f32) * std::f32::consts::PI / 5.0;
        let rad = if i % 2 == 0 { outer } else { inner };
        verts.push((cx + rad * ang.cos(), cy + rad * ang.sin()));
    }
    for y in 0..h {
        for x in 0..w {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let mut inside = false;
            let mut j = verts.len() - 1;
            for i in 0..verts.len() {
                let (xi, yi) = verts[i];
                let (xj, yj) = verts[j];
                if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
                    inside = !inside;
                }
                j = i;
            }
            if inside {
                star.put_pixel(x, y, Rgba([15, 15, 15, 255]));
            }
        }
    }
    star
}

pub fn make_lens_curve(w: u32, h: u32) -> RgbaImage {
    let mut lens = RgbaImage::from_pixel(w, h, Rgba([255, 255, 255, 255]));
    let cx = w as f32 * 0.5;
    let cy1 = h as f32 * 0.90;
    let cy2 = h as f32 * 0.10;
    let r = w.min(h) as f32 * 0.65;
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 - cx;
            let dy1 = y as f32 - cy1;
            let dy2 = y as f32 - cy2;
            if dx * dx + dy1 * dy1 <= r * r && dx * dx + dy2 * dy2 <= r * r {
                lens.put_pixel(x, y, Rgba([40, 90, 200, 255]));
            }
        }
    }
    lens
}
