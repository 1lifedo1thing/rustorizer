use std::fs;
use std::path::PathBuf;

use clap::{Parser, ValueEnum};
use resvg::usvg;
use tiny_skia::Pixmap;
use vector_core::config::{
    Algorithm, DeAntialiasing, GradientFit, Model, NoiseReduction, PaintByNumbersConfig,
    VectorizeConfig,
};
use vector_core::vectorize_bytes;

#[derive(Copy, Clone, ValueEnum)]
enum CliModel {
    Clipart,
    Photo,
    Sketch,
    Drawing,
}

impl From<CliModel> for Model {
    fn from(m: CliModel) -> Self {
        match m {
            CliModel::Clipart => Model::Clipart,
            CliModel::Photo => Model::Photo,
            CliModel::Sketch => Model::Sketch,
            CliModel::Drawing => Model::Drawing,
        }
    }
}

#[derive(Copy, Clone, ValueEnum)]
enum CliAlgorithm {
    Overlap,
    Merge,
    NoOverlap,
    Single,
    StrokedSingle,
    Border,
    Contour,
    Centerline,
}

impl From<CliAlgorithm> for Algorithm {
    fn from(a: CliAlgorithm) -> Self {
        match a {
            CliAlgorithm::Overlap => Algorithm::Overlap,
            CliAlgorithm::Merge => Algorithm::Merge,
            CliAlgorithm::NoOverlap => Algorithm::NoOverlap,
            CliAlgorithm::Single => Algorithm::Single,
            CliAlgorithm::StrokedSingle => Algorithm::StrokedSingle,
            CliAlgorithm::Border => Algorithm::Border,
            CliAlgorithm::Contour => Algorithm::Contour,
            CliAlgorithm::Centerline => Algorithm::Centerline,
        }
    }
}

#[derive(Copy, Clone, ValueEnum)]
enum CliDeAa {
    Off,
    Min,
    Low,
    Mid,
    High,
    Max,
    Smart,
}

impl From<CliDeAa> for DeAntialiasing {
    fn from(d: CliDeAa) -> Self {
        match d {
            CliDeAa::Off => DeAntialiasing::Off,
            CliDeAa::Min => DeAntialiasing::Min,
            CliDeAa::Low => DeAntialiasing::Low,
            CliDeAa::Mid => DeAntialiasing::Mid,
            CliDeAa::High => DeAntialiasing::High,
            CliDeAa::Max => DeAntialiasing::Max,
            CliDeAa::Smart => DeAntialiasing::Smart,
        }
    }
}

#[derive(Copy, Clone, ValueEnum)]
enum CliNoise {
    Off,
    Low,
    High,
}

impl From<CliNoise> for NoiseReduction {
    fn from(n: CliNoise) -> Self {
        match n {
            CliNoise::Off => NoiseReduction::Off,
            CliNoise::Low => NoiseReduction::Low,
            CliNoise::High => NoiseReduction::High,
        }
    }
}

#[derive(Copy, Clone, ValueEnum)]
enum CliPreset {
    Clipart,
    Gradient,
    Photo,
    Line,
}

#[derive(Parser)]
#[command(
    name = "rustorizer",
    about = "Convert PNG/JPEG/WebP/BMP/GIF images to clean, minimal SVGs",
    after_help = "Examples:\n  rustorizer logo.png\n  rustorizer logo.png out.svg\n  rustorizer icon.png --preset gradient\n  rustorizer ui\n  rustorizer --benchmark-suite"
)]
struct Args {
    /// Input image path, or "ui" to launch the local web workbench
    #[arg(value_name = "INPUT")]
    input_pos: Option<PathBuf>,

    /// Optional output SVG path (defaults to <INPUT>.svg)
    #[arg(value_name = "OUTPUT")]
    output_pos: Option<PathBuf>,

    #[arg(short, long)]
    input: Option<PathBuf>,

    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Quick preset matching Studio Workbench (clipart, gradient, photo, line)
    #[arg(short, long, value_enum)]
    preset: Option<CliPreset>,

    /// Launch local Studio web workbench
    #[arg(long, default_value_t = false)]
    ui: bool,

    /// Host interface for `rustorizer ui` / `--ui` (use 0.0.0.0 to expose on LAN/server)
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port for `rustorizer ui` / `--ui` (default 8080)
    #[arg(long, default_value_t = 8080)]
    port: u16,

    #[arg(long, value_enum)]
    model: Option<CliModel>,

    #[arg(long, value_enum)]
    algorithm: Option<CliAlgorithm>,

    #[arg(long)]
    overlap: Option<u8>,

    #[arg(long, default_value_t = 5)]
    roundness: u8,

    #[arg(long)]
    min_area: Option<f32>,

    #[arg(long)]
    tolerance: Option<u8>,

    #[arg(long, value_enum)]
    deantialiasing: Option<CliDeAa>,

    #[arg(long, value_enum, default_value_t = CliNoise::Off)]
    noise_reduction: CliNoise,

    #[arg(long, default_value_t = false)]
    upscale_2x: bool,

    #[arg(long, default_value_t = false)]
    upscale_4x: bool,

    #[arg(long, default_value_t = false)]
    no_circles: bool,

    #[arg(long, default_value_t = false, hide = true)]
    emit_circles: bool,

    #[arg(long, default_value_t = false)]
    no_emit_circles: bool,

    #[arg(long, default_value_t = false)]
    remove_background: bool,

    #[arg(long, default_value_t = false)]
    no_mrf_denoise: bool,

    #[arg(long, default_value_t = false)]
    fit_gradients: bool,

    #[arg(long, default_value_t = false)]
    no_fit_gradients: bool,

    #[arg(long)]
    target_max_bytes: Option<usize>,

    #[arg(long, default_value_t = false)]
    paint_by_numbers: bool,

    #[arg(long, default_value_t = 4.0)]
    pbn_min_radius: f32,

    #[arg(long, default_value_t = false)]
    debug_xray: bool,

    #[arg(long, default_value_t = false)]
    standalone_xml: bool,

    /// Optional rendered PNG path for visual inspection of the vectorized SVG.
    #[arg(long)]
    render_png: Option<PathBuf>,

    /// Measure pixel accuracy of the vectorized SVG against the original input raster.
    #[arg(long, default_value_t = false)]
    benchmark_self: bool,

    /// Optional reference SVG path to rasterize and compare pixel IoU/RMSE against.
    #[arg(long)]
    benchmark_ref: Option<PathBuf>,

    /// Run multi-shape quality benchmark suite (sharp corners, curves, circles, multicolor, centerline).
    #[arg(long, default_value_t = false)]
    benchmark_suite: bool,
}

fn rasterize_svg(svg_str: &str, width: u32, height: u32) -> Result<Pixmap, String> {
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg_str, &opt).map_err(|e| e.to_string())?;
    let mut pixmap = Pixmap::new(width, height).ok_or("failed to allocate pixmap")?;
    let sx = width as f32 / tree.size().width();
    let sy = height as f32 / tree.size().height();
    let transform = tiny_skia::Transform::from_scale(sx, sy);
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    Ok(pixmap)
}

fn boundary_mask_rgba(pm: &Pixmap) -> Vec<bool> {
    let w = pm.width() as usize;
    let h = pm.height() as usize;
    let d = pm.data();
    let mut out = vec![false; w * h];
    let diff = |i: usize, j: usize| -> i32 {
        let a = i * 4;
        let b = j * 4;
        (d[a] as i32 - d[b] as i32)
            .abs()
            .max((d[a + 1] as i32 - d[b + 1] as i32).abs())
            .max((d[a + 2] as i32 - d[b + 2] as i32).abs())
            .max((d[a + 3] as i32 - d[b + 3] as i32).abs())
    };
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let idx = y * w + x;
            if diff(idx, idx - 1) > 28
                || diff(idx, idx + 1) > 28
                || diff(idx, idx - w) > 28
                || diff(idx, idx + w) > 28
            {
                out[idx] = true;
            }
        }
    }
    out
}

fn edge_f1_mask(ea: &[bool], eb: &[bool], w: usize, h: usize) -> f64 {
    let has_nbr = |mask: &[bool], x: usize, y: usize| -> bool {
        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                    if mask[ny as usize * w + nx as usize] {
                        return true;
                    }
                }
            }
        }
        false
    };
    let (mut tp_a, mut tot_a, mut tp_b, mut tot_b) = (0u64, 0u64, 0u64, 0u64);
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if ea[idx] {
                tot_a += 1;
                if has_nbr(eb, x, y) {
                    tp_a += 1;
                }
            }
            if eb[idx] {
                tot_b += 1;
                if has_nbr(ea, x, y) {
                    tp_b += 1;
                }
            }
        }
    }
    let prec = if tot_a == 0 { 1.0 } else { tp_a as f64 / tot_a as f64 };
    let rec = if tot_b == 0 { 1.0 } else { tp_b as f64 / tot_b as f64 };
    if prec + rec == 0.0 { 0.0 } else { 2.0 * prec * rec / (prec + rec) }
}

fn compare_pixmaps(a: &Pixmap, b: &Pixmap) -> (f64, f64, f64) {
    let pa = a.data();
    let pb = b.data();
    let mut se_sum = 0.0f64;
    let mut inter = 0u64;
    let mut union = 0u64;
    let w = a.width() as usize;
    let h = a.height() as usize;
    let n = w * h;

    for i in 0..n {
        let off = i * 4;
        for c in 0..4 {
            let d = pa[off + c] as f64 - pb[off + c] as f64;
            se_sum += d * d;
        }
        let a_dark = (pa[off] as u32 + pa[off + 1] as u32 + pa[off + 2] as u32) < 384 && pa[off + 3] >= 128;
        let b_dark = (pb[off] as u32 + pb[off + 1] as u32 + pb[off + 2] as u32) < 384 && pb[off + 3] >= 128;
        if a_dark && b_dark {
            inter += 1;
        }
        if a_dark || b_dark {
            union += 1;
        }
    }

    let ea = boundary_mask_rgba(a);
    let eb = boundary_mask_rgba(b);
    let edge_f1 = edge_f1_mask(&ea, &eb, w, h);

    let rmse = (se_sum / (n as f64 * 4.0)).sqrt();
    let iou = if union == 0 { 1.0 } else { inter as f64 / union as f64 };
    (iou, edge_f1, rmse)
}

fn color_accuracy(a: &Pixmap, b: &Pixmap) -> f64 {
    let pa = a.data();
    let pb = b.data();
    let n = (a.width() * a.height()) as usize;
    let mut matches = 0usize;
    for i in 0..n {
        let off = i * 4;
        let dr = (pa[off] as i32 - pb[off] as i32).abs();
        let dg = (pa[off + 1] as i32 - pb[off + 1] as i32).abs();
        let db = (pa[off + 2] as i32 - pb[off + 2] as i32).abs();
        let da = (pa[off + 3] as i32 - pb[off + 3] as i32).abs();
        if dr <= 16 && dg <= 16 && db <= 16 && da <= 16 {
            matches += 1;
        }
    }
    matches as f64 / n as f64
}

fn run_benchmark_suite() -> Result<(), Box<dyn std::error::Error>> {
    struct Case {
        name: &'static str,
        svg: String,
        w: u32,
        h: u32,
        cfg: VectorizeConfig,
        multicolor: bool,
        noise_amp: i16,
        hard_gate: bool,
    }

    let gear_path = {
        let mut d = String::from("M");
        let teeth = 16usize;
        for i in 0..(teeth * 4) {
            let th = (i as f64) * std::f64::consts::TAU / ((teeth * 4) as f64);
            let r = match i % 4 {
                0 | 1 => 102.0,
                _ => 80.0,
            };
            let x = 140.0 + r * th.cos();
            let y = 140.0 + r * th.sin();
            if i == 0 {
                d.push_str(&format!("{x:.2} {y:.2}"));
            } else {
                d.push_str(&format!(" L{x:.2} {y:.2}"));
            }
        }
        d.push_str(" Z M140 94 A46 46 0 1 0 140 186 A46 46 0 1 0 140 94 Z");
        d
    };

    let cases = vec![
        Case {
            name: "sharp_star_and_hole",
            w: 200,
            h: 200,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">
                <rect width="200" height="200" fill="#ffffff"/>
                <path fill="#000000" fill-rule="evenodd" d="M100 12 L124 72 L188 76 L138 118 L154 182 L100 146 L46 182 L62 118 L12 76 L76 72 Z M100 72 A28 28 0 1 0 100 128 A28 28 0 1 0 100 72 Z"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig {
                algorithm: Algorithm::Overlap,
                roundness: 5,
                tolerance: 20,
                ..VectorizeConfig::default()
            },
            multicolor: false,
            noise_amp: 0,
            hard_gate: true,
        },
        Case {
            name: "smooth_s_curve_ribbon",
            w: 220,
            h: 220,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="220" height="220" viewBox="0 0 220 220">
                <rect width="220" height="220" fill="#ffffff"/>
                <path fill="#111111" d="M35 170 C35 90, 185 130, 185 45 L150 45 C150 105, 70 75, 70 170 Z"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig {
                algorithm: Algorithm::NoOverlap,
                roundness: 5,
                tolerance: 20,
                ..VectorizeConfig::default()
            },
            multicolor: false,
            noise_amp: 0,
            hard_gate: true,
        },
        Case {
            name: "concentric_circles",
            w: 200,
            h: 200,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">
                <rect width="200" height="200" fill="#ffffff"/>
                <circle cx="100" cy="100" r="78" fill="#000000"/>
                <circle cx="100" cy="100" r="46" fill="#ffffff"/>
                <circle cx="100" cy="100" r="22" fill="#000000"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig {
                algorithm: Algorithm::Overlap,
                roundness: 5,
                circle_detection: true,
                ..VectorizeConfig::default()
            },
            multicolor: false,
            noise_amp: 0,
            hard_gate: true,
        },
        Case {
            name: "multicolor_emblem_no_overlap",
            w: 200,
            h: 200,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200" viewBox="0 0 200 200">
                <rect width="200" height="200" fill="#ffffff"/>
                <circle cx="80" cy="100" r="55" fill="#d93829"/>
                <circle cx="120" cy="100" r="55" fill="#1e64c8"/>
                <rect x="75" y="75" width="50" height="50" fill="#f5c418"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig {
                algorithm: Algorithm::NoOverlap,
                roundness: 5,
                tolerance: 15,
                ..VectorizeConfig::default()
            },
            multicolor: true,
            noise_amp: 0,
            hard_gate: true,
        },
        Case {
            name: "gear_and_rounded_rects",
            w: 280,
            h: 280,
            svg: format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" width="280" height="280" viewBox="0 0 280 280">
                    <rect width="280" height="280" fill="#f7f7f7"/>
                    <path fill="#cf5b24" fill-rule="evenodd" d="{gear_path}"/>
                    <rect x="14" y="14" width="64" height="30" rx="5" ry="5" fill="#1f2937"/>
                    <rect x="202" y="236" width="64" height="30" rx="12" ry="12" fill="#2563eb"/>
                </svg>"##
            ),
            cfg: VectorizeConfig::default(),
            multicolor: true,
            noise_amp: 0,
            hard_gate: false,
        },
        Case {
            name: "fine_serif_and_thin_strokes",
            w: 320,
            h: 180,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" viewBox="0 0 320 180">
                <rect width="320" height="180" fill="#ffffff"/>
                <path fill="#18181b" fill-rule="evenodd" d="M30 140 L30 35 L78 35 C106 35 120 50 120 69 C120 83 111 94 98 98 L124 140 L103 140 L80 101 L49 101 L49 140 Z M49 52 L49 85 L76 85 C92 85 101 79 101 68 C101 57 92 52 76 52 Z"/>
                <circle cx="176" cy="96" r="44" fill="#18181b"/>
                <circle cx="176" cy="96" r="27" fill="#ffffff"/>
                <path fill="none" stroke="#dc2626" stroke-width="2" d="M236 42 L292 140 M236 140 L292 42"/>
                <rect x="28" y="152" width="264" height="2" fill="#2563eb"/>
                <circle cx="176" cy="40" r="2.2" fill="#dc2626"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig::default(),
            multicolor: true,
            noise_amp: 0,
            hard_gate: false,
        },
        Case {
            name: "aa_multicolor_logo_curves",
            w: 300,
            h: 300,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300" viewBox="0 0 300 300">
                <rect width="300" height="300" fill="#fafafa"/>
                <path fill="#0f766e" d="M40 190 C40 90, 140 35, 250 85 C200 115, 165 145, 165 235 C105 235, 55 215, 40 190 Z"/>
                <path fill="#f59e0b" d="M120 250 C145 155, 195 100, 265 95 C270 185, 210 255, 120 250 Z"/>
                <path fill="#e11d48" d="M90 120 A32 32 0 1 1 90 184 A32 32 0 1 1 90 120 Z"/>
                <path fill="none" stroke="#111827" stroke-width="2.5" d="M42 190 C60 110, 145 55, 248 87"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig::default(),
            multicolor: true,
            noise_amp: 0,
            hard_gate: false,
        },
        Case {
            name: "gradient_shield_and_orb",
            w: 280,
            h: 280,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="280" height="280" viewBox="0 0 280 280">
                <defs>
                    <linearGradient id="g1" x1="0%" y1="0%" x2="100%" y2="100%">
                        <stop offset="0%" stop-color="#1d4ed8"/>
                        <stop offset="50%" stop-color="#3b82f6"/>
                        <stop offset="100%" stop-color="#9333ea"/>
                    </linearGradient>
                    <radialGradient id="g2" cx="35%" cy="35%" r="65%">
                        <stop offset="0%" stop-color="#fef08a"/>
                        <stop offset="45%" stop-color="#f97316"/>
                        <stop offset="100%" stop-color="#991b1b"/>
                    </radialGradient>
                </defs>
                <rect width="280" height="280" fill="#f3f4f6"/>
                <path fill="url(#g1)" d="M45 45 L235 45 L235 150 C235 210, 140 250, 140 250 C140 250, 45 210, 45 150 Z"/>
                <circle cx="140" cy="135" r="54" fill="url(#g2)"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig::default(),
            multicolor: true,
            noise_amp: 0,
            hard_gate: false,
        },
        Case {
            name: "noisy_ui_card_and_icons",
            w: 300,
            h: 220,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="300" height="220" viewBox="0 0 300 220">
                <rect width="300" height="220" fill="#eef2f6"/>
                <rect x="24" y="24" width="252" height="172" rx="14" fill="#ffffff"/>
                <circle cx="64" cy="64" r="20" fill="#2563eb"/>
                <rect x="98" y="50" width="130" height="10" rx="5" fill="#1e293b"/>
                <rect x="98" y="68" width="90" height="8" rx="4" fill="#94a3b8"/>
                <rect x="44" y="104" width="212" height="2" fill="#cbd5e1"/>
                <rect x="44" y="126" width="94" height="44" rx="8" fill="#10b981"/>
                <rect x="156" y="126" width="100" height="44" rx="8" fill="#f43f5e"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig::default(),
            multicolor: true,
            noise_amp: 6,
            hard_gate: false,
        },
        Case {
            name: "transparent_alpha_emblem",
            w: 240,
            h: 240,
            svg: r##"<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240" viewBox="0 0 240 240">
                <circle cx="120" cy="120" r="88" fill="#0ea5e9"/>
                <circle cx="120" cy="120" r="56" fill="#ffffff"/>
                <path fill="#0f172a" d="M104 92 L152 120 L104 148 Z"/>
            </svg>"##.to_string(),
            cfg: VectorizeConfig::default(),
            multicolor: true,
            noise_amp: 0,
            hard_gate: false,
        },
    ];

    println!("=== Multi-Shape Vectorizer Quality Benchmark Suite (1x + 4x Supersampled) ===");
    let mut all_pass = true;
    let mut sum_rmse_4x = 0.0f64;
    let mut sum_edge_4x = 0.0f64;
    for c in &cases {
        let gt1x = rasterize_svg(&c.svg, c.w, c.h)?;
        let gt4x = rasterize_svg(&c.svg, c.w * 4, c.h * 4)?;
        let mut raw = unpremultiply_rgba(gt1x.data());
        if c.noise_amp > 0 {
            for (idx, chunk) in raw.chunks_exact_mut(4).enumerate() {
                if chunk[3] == 255 {
                    let h = ((idx as u32).wrapping_mul(1664525).wrapping_add(1013904223) >> 24) as i16;
                    let delta = (h % (c.noise_amp * 2 + 1)) - c.noise_amp;
                    chunk[0] = (chunk[0] as i16 + delta).clamp(0, 255) as u8;
                    chunk[1] = (chunk[1] as i16 + delta).clamp(0, 255) as u8;
                    chunk[2] = (chunk[2] as i16 + delta).clamp(0, 255) as u8;
                }
            }
        }
        let img = image::RgbaImage::from_raw(c.w, c.h, raw).unwrap();
        let res = vector_core::vectorize_rgba(&img, &c.cfg)?;
        let ours1x = rasterize_svg(&res.document.svg, c.w, c.h)?;
        let ours4x = rasterize_svg(&res.document.svg, c.w * 4, c.h * 4)?;
        let (iou1x, edge1x, rmse1x) = compare_pixmaps(&ours1x, &gt1x);
        let (_, edge4x, rmse4x) = compare_pixmaps(&ours4x, &gt4x);
        let color_acc = color_accuracy(&ours1x, &gt1x);
        let segs: usize = res.document.layers.iter().flat_map(|l| &l.paths).map(|p| p.segment_count).sum();
        let score = if c.multicolor { color_acc } else { iou1x };
        let pass = if c.hard_gate {
            score >= 0.90 && edge1x >= 0.90
        } else {
            rmse4x <= 18.0 && edge4x >= 0.85
        };
        if c.hard_gate && !pass {
            all_pass = false;
        }
        sum_rmse_4x += rmse4x;
        sum_edge_4x += edge4x;
        println!(
            "[{:4}] {:28} | score={:.4} | e1x={:.4} | e4x={:.4} | rmse1={:5.2} | rmse4={:5.2} | segs={:4} | bytes={:6} | {:.1} ms",
            if pass { "PASS" } else { "FAIL" },
            c.name,
            score,
            edge1x,
            edge4x,
            rmse1x,
            rmse4x,
            segs,
            res.document.svg.len(),
            res.timings.total_ms
        );
        if std::env::var("BENCHMARK_VERBOSE").is_ok() {
            println!("  SVG {}: {}", c.name, res.document.svg);
        }
    }
    let n_f = cases.len() as f64;
    println!(
        "Summary: avg_rmse4x={:.2}, avg_edge4x={:.4}",
        sum_rmse_4x / n_f,
        sum_edge_4x / n_f
    );
    if !all_pass {
        return Err("one or more core benchmark cases fell below target".into());
    }
    Ok(())
}

fn is_loopback(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]")
}

fn unpremultiply_rgba(data: &[u8]) -> Vec<u8> {
    let mut raw = data.to_vec();
    for chunk in raw.chunks_exact_mut(4) {
        let a = chunk[3] as u32;
        if a > 0 && a < 255 {
            chunk[0] = ((chunk[0] as u32 * 255 + a / 2) / a).min(255) as u8;
            chunk[1] = ((chunk[1] as u32 * 255 + a / 2) / a).min(255) as u8;
            chunk[2] = ((chunk[2] as u32 * 255 + a / 2) / a).min(255) as u8;
        }
    }
    raw
}

fn format_host_port(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

fn studio_url(host: &str, port: u16) -> String {
    let host = match host {
        "0.0.0.0" => "127.0.0.1",
        "::" | "[::]" => "::1",
        other => other,
    };
    format!("http://{}/studio", format_host_port(host, port))
}

fn open_in_browser(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("cmd")
        .args(["/C", "start", "", url])
        .spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(url).spawn();
}

fn serve_ui(host: &str, port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let bind = std::env::var("VECTOR_API_BIND").unwrap_or_else(|_| format_host_port(host, port));
    let url = studio_url(host, port);

    if is_loopback(host) {
        let url = url.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(500));
            open_in_browser(&url);
        });
    }

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(vector_api::serve(&bind))?;
    Ok(())
}

fn build_config_from_args(args: &Args) -> VectorizeConfig {
    let mut cfg = VectorizeConfig::default();
    if let Some(preset) = args.preset {
        match preset {
            CliPreset::Clipart => {
                cfg.model = Model::Clipart;
                cfg.algorithm = Algorithm::Overlap;
                cfg.overlap_px = 2;
                cfg.tolerance = 18;
                cfg.min_area = 5.0;
                cfg.deantialiasing = DeAntialiasing::Smart;
                cfg.fit_gradients = false;
                cfg.gradient_fit = GradientFit::Off;
            }
            CliPreset::Gradient => {
                cfg.model = Model::Photo;
                cfg.algorithm = Algorithm::Overlap;
                cfg.overlap_px = 2;
                cfg.tolerance = 22;
                cfg.min_area = 4.0;
                cfg.deantialiasing = DeAntialiasing::Off;
                cfg.fit_gradients = true;
                cfg.gradient_fit = GradientFit::On;
            }
            CliPreset::Photo => {
                cfg.model = Model::Photo;
                cfg.algorithm = Algorithm::Overlap;
                cfg.overlap_px = 2;
                cfg.tolerance = 8;
                cfg.min_area = 4.0;
                cfg.deantialiasing = DeAntialiasing::Off;
                cfg.fit_gradients = false;
                cfg.gradient_fit = GradientFit::Off;
            }
            CliPreset::Line => {
                cfg.model = Model::Drawing;
                cfg.algorithm = Algorithm::Overlap;
                cfg.overlap_px = 3;
                cfg.tolerance = 20;
                cfg.min_area = 5.0;
                cfg.deantialiasing = DeAntialiasing::Smart;
                cfg.fit_gradients = false;
                cfg.gradient_fit = GradientFit::Off;
            }
        }
    }

    if let Some(m) = args.model {
        cfg.model = m.into();
    }
    if let Some(a) = args.algorithm {
        cfg.algorithm = a.into();
    }
    if let Some(ov) = args.overlap {
        cfg.overlap_px = ov;
    }
    cfg.roundness = args.roundness;
    if let Some(ma) = args.min_area {
        cfg.min_area = ma;
    }
    if let Some(t) = args.tolerance {
        cfg.tolerance = t;
    }
    if let Some(da) = args.deantialiasing {
        cfg.deantialiasing = da.into();
    }
    cfg.noise_reduction = args.noise_reduction.into();
    cfg.upscale_2x = args.upscale_2x;
    cfg.upscale_4x = args.upscale_4x;
    cfg.circle_detection = !args.no_circles;
    cfg.emit_circle_primitives = !args.no_emit_circles || args.emit_circles;
    cfg.remove_background = args.remove_background;
    cfg.mrf_denoise = !args.no_mrf_denoise;
    if args.fit_gradients {
        cfg.fit_gradients = true;
        cfg.gradient_fit = GradientFit::On;
    } else if args.no_fit_gradients {
        cfg.fit_gradients = false;
        cfg.gradient_fit = GradientFit::Off;
    }
    cfg.target_max_bytes = args.target_max_bytes;
    cfg.paint_by_numbers = args.paint_by_numbers.then_some(PaintByNumbersConfig {
        min_radius: args.pbn_min_radius,
    });
    cfg.debug_xray = args.debug_xray;
    cfg.standalone_xml = args.standalone_xml;
    cfg
}

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let wants_ui = args.ui
        || (args.input.is_none()
            && args
                .input_pos
                .as_deref()
                .and_then(|p| p.to_str())
                .is_some_and(|s| matches!(s, "ui" | "serve")));
    if wants_ui {
        return serve_ui(&args.host, args.port);
    }

    let raw_input = args.input.clone().or_else(|| args.input_pos.clone());
    if args.benchmark_suite {
        run_benchmark_suite()?;
        if raw_input.is_none() {
            return Ok(());
        }
    }
    let input = raw_input.ok_or("missing input image (e.g. `rustorizer input.png`, `rustorizer ui`, or `--help`)")?;
    let bytes = fs::read(&input)?;

    let cfg = build_config_from_args(&args);

    let res = vectorize_bytes(&bytes, &cfg)?;
    let out_path = args
        .output
        .or(args.output_pos)
        .or_else(|| if args.input.is_some() { args.input_pos.clone() } else { None })
        .unwrap_or_else(|| input.with_extension("svg"));
    fs::write(&out_path, &res.document.svg)?;

    let total_segs: usize = res
        .document
        .layers
        .iter()
        .flat_map(|l| &l.paths)
        .map(|p| p.segment_count)
        .sum();

    println!("Output: {}", out_path.display());
    println!(
        "Dimensions: {}x{} (viewBox {})",
        res.document.width, res.document.height, res.document.viewbox
    );
    println!(
        "Colors: {} | Layers: {} | Segments: {} | SVG bytes: {}",
        res.colors.len(),
        res.document.layers.len(),
        total_segs,
        res.document.svg.len()
    );
    println!(
        "Timings (ms): preprocess={:.2}, quantize={:.2}, topology={:.2}, vectorize={:.2}, total={:.2}",
        res.timings.preprocess_ms,
        res.timings.quantize_ms,
        res.timings.topology_ms,
        res.timings.vectorize_ms,
        res.timings.total_ms
    );

    if let Some(png_out) = args.render_png {
        let pm = rasterize_svg(&res.document.svg, res.document.width, res.document.height)?;
        pm.save_png(&png_out)?;
        println!("Rendered PNG: {}", png_out.display());
    }

    if args.benchmark_self {
        let decoded = vector_core::decode_image_bytes(&bytes, 1)?;
        let orig = if decoded.width() == res.document.width && decoded.height() == res.document.height {
            decoded
        } else {
            image::imageops::resize(
                &decoded,
                res.document.width.max(1),
                res.document.height.max(1),
                image::imageops::FilterType::Triangle,
            )
        };
        let our_pm = rasterize_svg(&res.document.svg, res.document.width, res.document.height)?;
        let pa_unpremul = unpremultiply_rgba(our_pm.data());
        let pa = pa_unpremul.as_slice();
        let pb = orig.as_raw();
        let n = ((res.document.width as usize) * (res.document.height as usize))
            .min(pa.len() / 4)
            .min(pb.len() / 4);
        let mut se_rgb = 0.0f64;
        let mut se_bg = 0.0f64;
        let mut se_fg = 0.0f64;
        let (mut op_cnt, mut bg_cnt, mut fg_cnt) = (0usize, 0usize, 0usize);
        let (mut match_20, mut match_fg_20) = (0usize, 0usize);
        for i in 0..n {
            let off = i * 4;
            if pb[off + 3] < 245 {
                continue;
            }
            op_cnt += 1;
            let dr = (pa[off] as f64 - pb[off] as f64).abs();
            let dg = (pa[off + 1] as f64 - pb[off + 1] as f64).abs();
            let db = (pa[off + 2] as f64 - pb[off + 2] as f64).abs();
            let sq = dr * dr + dg * dg + db * db;
            se_rgb += sq;
            let is_bg = pb[off] > 235 && pb[off + 1] > 235 && pb[off + 2] > 235;
            if is_bg {
                bg_cnt += 1;
                se_bg += sq;
            } else {
                fg_cnt += 1;
                se_fg += sq;
                if dr <= 20.0 && dg <= 20.0 && db <= 20.0 {
                    match_fg_20 += 1;
                }
            }
            if dr <= 20.0 && dg <= 20.0 && db <= 20.0 {
                match_20 += 1;
            }
        }
        let rmse = (se_rgb / (op_cnt.max(1) as f64 * 3.0)).sqrt();
        let bg_rmse = (se_bg / (bg_cnt.max(1) as f64 * 3.0)).sqrt();
        let fg_rmse = (se_fg / (fg_cnt.max(1) as f64 * 3.0)).sqrt();
        let acc = match_20 as f64 / op_cnt.max(1) as f64;
        let fg_acc = match_fg_20 as f64 / fg_cnt.max(1) as f64;
        println!(
            "Self-Benchmark ({op_cnt} px): total_RMSE={rmse:.2}, acc@20={acc:.4} | bg({bg_cnt})_RMSE={bg_rmse:.2} | fg({fg_cnt})_RMSE={fg_rmse:.2}, fg_acc@20={fg_acc:.4}"
        );
    }

    if let Some(ref_path) = args.benchmark_ref {
        let ref_svg = fs::read_to_string(&ref_path)?;
        let our_pm = rasterize_svg(&res.document.svg, res.document.width, res.document.height)?;
        let ref_pm = rasterize_svg(&ref_svg, res.document.width, res.document.height)?;
        let (iou, edge_f1, rmse) = compare_pixmaps(&our_pm, &ref_pm);
        println!(
            "Benchmark vs {}: dark_IoU={:.4}, edge_F1={:.4}, RGB_RMSE={:.2}, size_ratio={:.2}x",
            ref_path.display(),
            iou,
            edge_f1,
            rmse,
            res.document.svg.len() as f64 / ref_svg.len().max(1) as f64
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_supports_positional_presets_and_ui_mode() {
        let simple = Args::try_parse_from(["rustorizer", "logo.png"]).unwrap();
        assert_eq!(simple.input_pos, Some(PathBuf::from("logo.png")));
        assert_eq!(simple.output_pos, None);

        let two = Args::try_parse_from(["rustorizer", "a.png", "b.svg", "--preset", "gradient"]).unwrap();
        assert_eq!(two.input_pos, Some(PathBuf::from("a.png")));
        assert_eq!(two.output_pos, Some(PathBuf::from("b.svg")));
        let cfg = build_config_from_args(&two);
        assert_eq!(cfg.model, Model::Photo);
        assert!(cfg.fit_gradients);
        assert_eq!(cfg.tolerance, 22);

        let ui = Args::try_parse_from(["rustorizer", "ui", "--port", "9090"]).unwrap();
        assert_eq!(ui.input_pos, Some(PathBuf::from("ui")));
        assert_eq!(ui.port, 9090);

        assert_eq!(format_host_port("::1", 8080), "[::1]:8080");
        assert_eq!(studio_url("::", 8080), "http://[::1]:8080/studio");

        let flag_in = Args::try_parse_from(["rustorizer", "-i", "in.png", "custom.svg"]).unwrap();
        assert_eq!(flag_in.input, Some(PathBuf::from("in.png")));
        assert_eq!(flag_in.input_pos, Some(PathBuf::from("custom.svg")));
    }
}
