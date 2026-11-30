use axum::{
    extract::Multipart,
    http::{header, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::Engine;
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;
use tower_http::limit::RequestBodyLimitLayer;
use vector_core::color::Rgb8;
use vector_core::config::VectorizeConfig;
use vector_core::{suggest_palette_candidates_bytes, vectorize_bytes};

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
struct PaletteResponse {
    palettes: Vec<Vec<Rgb8>>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

pub fn build_router() -> Router {
    Router::new()
        .route("/", get(studio_index))
        .route("/health", get(health))
        .route("/v1/vectorize", post(vectorize_multipart))
        .route("/v1/vectorize/json", post(vectorize_json))
        .route("/v1/palettes", post(palettes_json))
        .layer(RequestBodyLimitLayer::new(20 * 1024 * 1024))
        .layer(CorsLayer::permissive())
}

async fn studio_index() -> Html<&'static str> {
    Html(include_str!("studio.html"))
}

async fn palettes_json(Json(req): Json<PaletteRequest>) -> Response {
    let b64 = req
        .image_base64
        .split_once(',')
        .map_or(req.image_base64.as_str(), |(_, rhs)| rhs);
    let bytes = match base64::engine::general_purpose::STANDARD.decode(b64.trim()) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: format!("invalid base64 image: {e}"),
                }),
            )
                .into_response();
        }
    };
    let counts = req.counts;
    match tokio::task::spawn_blocking(move || suggest_palette_candidates_bytes(&bytes, &counts)).await {
        Ok(Ok(palettes)) => (StatusCode::OK, Json(PaletteResponse { palettes })).into_response(),
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("worker panicked: {e}"),
            }),
        )
            .into_response(),
    }
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
    })
}

async fn vectorize_json(Json(req): Json<JsonVectorizeRequest>) -> Response {
    let b64 = req
        .image_base64
        .split_once(',')
        .map_or(req.image_base64.as_str(), |(_, rhs)| rhs);
    let bytes = match base64::engine::general_purpose::STANDARD.decode(b64.trim()) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse {
                    error: format!("invalid base64 image: {e}"),
                }),
            )
                .into_response();
        }
    };
    run_vectorize_response(bytes, req.options).await
}

async fn vectorize_multipart(mut multipart: Multipart) -> Response {
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut options = ApiOptions::default();

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" || name == "image" {
            match field.bytes().await {
                Ok(b) => image_bytes = Some(b.to_vec()),
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: format!("failed reading file field: {e}"),
                        }),
                    )
                        .into_response();
                }
            }
        } else if name == "options" {
            if let Ok(txt) = field.text().await {
                match serde_json::from_str::<ApiOptions>(&txt) {
                    Ok(opt) => options = opt,
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(ErrorResponse {
                                error: format!("invalid options JSON: {e}"),
                            }),
                        )
                            .into_response();
                    }
                }
            }
        }
    }

    let Some(bytes) = image_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "missing multipart 'file' field".to_string(),
            }),
        )
            .into_response();
    };

    run_vectorize_response(bytes, options).await
}

async fn run_vectorize_response(bytes: Vec<u8>, options: ApiOptions) -> Response {
    let cfg = options.config;
    let result = tokio::task::spawn_blocking(move || vectorize_bytes(&bytes, &cfg)).await;

    match result {
        Ok(Ok(res)) => {
            if options.format == OutputFormat::Svg {
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "image/svg+xml; charset=utf-8")],
                    res.document.svg,
                )
                    .into_response()
            } else {
                (StatusCode::OK, Json(res)).into_response()
            }
        }
        Ok(Err(e)) => (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: e.to_string(),
            }),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("worker panicked: {e}"),
            }),
        )
            .into_response(),
    }
}

pub async fn serve(bind: &str) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(bind).await?;
    println!("Rustorizer listening on http://{bind}");
    axum::serve(listener, build_router()).await
}
