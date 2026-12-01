use serde::{Deserialize, Serialize};

use crate::color::Rgb8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Model {
    Clipart = 0,
    Photo = 1,
    Sketch = 2,
    Drawing = 3,
}

impl Default for Model {
    fn default() -> Self {
        Self::Clipart
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Algorithm {
    /// Stacked layers with slight border expansion underneath upper layers.
    Overlap = 0,
    /// Stacked layers where lower layers fill the entire union of upper layers.
    Merge = 1,
    /// Planar shared-boundary topology: zero overlap and zero hairline gaps.
    NoOverlap = 2,
    /// Independent per-color layers without stacking expansion.
    Single = 3,
    /// Stroked outlines of individual color layers.
    StrokedSingle = 4,
    /// Shared topological boundary edges drawn once as strokes.
    Border = 5,
    /// Union of all enabled foreground colors traced as outer contours.
    Contour = 6,
    /// Medial-axis skeleton tracing for line art and sketches.
    Centerline = 7,
}

impl Default for Algorithm {
    fn default() -> Self {
        Self::Overlap
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeAntialiasing {
    Off,
    Min,
    Low,
    Mid,
    High,
    Max,
    Smart,
}

impl Default for DeAntialiasing {
    fn default() -> Self {
        Self::Smart
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoiseReduction {
    Off,
    Low,
    High,
}

impl Default for NoiseReduction {
    fn default() -> Self {
        Self::Off
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortMode {
    ByBrightnessAsc,
    ByBrightnessDesc,
    ByAreaDesc,
    ByAreaAsc,
    ByColorAsc,
    ByColorDesc,
}

impl Default for SortMode {
    fn default() -> Self {
        Self::ByBrightnessAsc
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DrawingThresholds {
    pub black: Option<(u8, u8)>,
    pub white: Option<(u8, u8)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PaintByNumbersConfig {
    pub min_radius: f32,
}

impl Default for PaintByNumbersConfig {
    fn default() -> Self {
        Self { min_radius: 4.0 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GradientFit {
    #[default]
    Auto,
    On,
    Off,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputSizeSpec {
    pub width: f64,
    pub height: f64,
    pub unit: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct VectorizeConfig {
    pub model: Model,
    pub algorithm: Algorithm,
    /// Border overlap width in pixels for `Overlap` mode (1..=5, 0 means Merge).
    pub overlap_px: u8,
    /// Corner smoothness / curve roundness (0 = sharp polygons, 5 = smoothest curves).
    pub roundness: u8,
    /// Minimum connected component area in pixels^2 before merging into neighbors.
    pub min_area: f32,
    /// Color merge tolerance (0..=100%).
    pub tolerance: u8,
    /// Optional explicit max color count override during initial quantization.
    pub max_colors: Option<usize>,
    /// Optional user-pinned palette (bypasses automatic quantization).
    pub custom_palette: Option<Vec<Rgb8>>,
    pub deantialiasing: DeAntialiasing,
    pub noise_reduction: NoiseReduction,
    pub upscale_2x: bool,
    pub upscale_4x: bool,
    /// Gaussian blur level (0..=5).
    pub blur_filter: u8,
    /// Integer downscale divisor (0 = off, 1 = 1/2, 2 = 1/3, 3 = 1/4, 4 = 1/5).
    pub step_filter: u8,
    pub circle_detection: bool,
    pub alpha_threshold: u8,
    pub crop: Option<CropRect>,
    pub replace_transparency: Option<Rgb8>,
    pub chroma_key: Option<(Rgb8, f32)>,
    pub drawing_thresholds: Option<DrawingThresholds>,
    pub remove_background: bool,
    pub background_color: Option<Rgb8>,
    pub background_threshold: f32,
    pub sort: SortMode,
    /// Curve fitting error tolerance in pixels (derived from `roundness` if None).
    pub curve_error_tol: Option<f32>,
    /// Emit exact `<circle>` elements instead of 4-cubic paths when circles are detected.
    pub emit_circle_primitives: bool,
    /// Minimum spur length for centerline skeleton pruning.
    pub centerline_min_spur: f32,
    pub mrf_denoise: bool,
    pub accent_recovery: bool,
    pub fit_gradients: bool,
    pub gradient_fit: GradientFit,
    pub target_max_bytes: Option<usize>,
    pub paint_by_numbers: Option<PaintByNumbersConfig>,
    pub debug_xray: bool,
    pub standalone_xml: bool,
    pub output_size: Option<OutputSizeSpec>,
}

impl Default for VectorizeConfig {
    fn default() -> Self {
        Self {
            model: Model::Clipart,
            algorithm: Algorithm::Overlap,
            overlap_px: 2,
            roundness: 5,
            min_area: 5.0,
            tolerance: 20,
            max_colors: None,
            custom_palette: None,
            deantialiasing: DeAntialiasing::Smart,
            noise_reduction: NoiseReduction::Off,
            upscale_2x: false,
            upscale_4x: false,
            blur_filter: 0,
            step_filter: 0,
            circle_detection: true,
            alpha_threshold: 128,
            crop: None,
            replace_transparency: None,
            chroma_key: None,
            drawing_thresholds: None,
            remove_background: false,
            background_color: None,
            background_threshold: 18.0,
            sort: SortMode::ByBrightnessAsc,
            curve_error_tol: None,
            emit_circle_primitives: true,
            centerline_min_spur: 3.0,
            mrf_denoise: true,
            accent_recovery: true,
            fit_gradients: false,
            gradient_fit: GradientFit::Auto,
            target_max_bytes: None,
            paint_by_numbers: None,
            debug_xray: false,
            standalone_xml: false,
            output_size: None,
        }
    }
}

impl VectorizeConfig {
    /// Resolve gradient fitting behavior while keeping legacy `fit_gradients: true` support.
    pub fn resolved_gradient_fit(&self) -> GradientFit {
        if self.fit_gradients {
            GradientFit::On
        } else {
            self.gradient_fit
        }
    }
}
