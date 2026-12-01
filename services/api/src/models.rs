use serde::{Deserialize, Serialize};
use vector_core::color::Rgb8;
use vector_core::config::VectorizeConfig;

#[derive(Deserialize, Default)]
#[serde(default)]
pub struct ApiOptions {
    #[serde(flatten)]
    pub config: VectorizeConfig,
    pub format: OutputFormat,
}

#[derive(Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OutputFormat {
    #[default]
    Json,
    Svg,
}

#[derive(Deserialize)]
pub struct JsonVectorizeRequest {
    pub image_base64: String,
    #[serde(default)]
    pub options: ApiOptions,
}

#[derive(Deserialize)]
pub struct PaletteRequest {
    pub image_base64: String,
    #[serde(default = "default_palette_counts")]
    pub counts: Vec<usize>,
}

fn default_palette_counts() -> Vec<usize> {
    vec![4, 8, 12, 16, 24]
}

#[derive(Serialize)]
pub(crate) struct PaletteResponse {
    pub(crate) palettes: Vec<Vec<Rgb8>>,
}

#[derive(Serialize)]
pub(crate) struct HealthResponse {
    pub(crate) status: &'static str,
    pub(crate) version: &'static str,
}

#[derive(Serialize)]
pub(crate) struct ErrorResponse {
    pub(crate) error: String,
}
