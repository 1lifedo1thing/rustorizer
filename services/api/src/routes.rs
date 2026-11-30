use axum::{
    extract::Multipart,
    http::{header, StatusCode},
    response::{Html, IntoResponse, Response},
    Json,
};
use base64::Engine;
use vector_core::{suggest_palette_candidates_bytes, vectorize_bytes};

use crate::models::{
    ApiOptions, ErrorResponse, HealthResponse, JsonVectorizeRequest, OutputFormat, PaletteRequest,
    PaletteResponse,
};

pub async fn site_index() -> Html<&'static str> {
    Html(include_str!("../../../web/index.html"))
}

pub async fn studio_page() -> Html<&'static str> {
    Html(include_str!("../../../web/studio.html"))
}

pub async fn docs_page() -> Html<&'static str> {
    Html(include_str!("../../../web/docs/index.html"))
}

pub async fn saans_font() -> Response {
    static FONT: &[u8] = include_bytes!("../../../web/font/SaansVariable.woff2");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "font/woff2"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        FONT,
    )
        .into_response()
}

pub async fn logo_svg() -> Response {
    static LOGO: &[u8] = include_bytes!("../../../web/logo/logo.svg");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/svg+xml"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        LOGO,
    )
        .into_response()
}

pub async fn og_image() -> Response {
    static OG: &[u8] = include_bytes!("../../../web/logo/og.png");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        OG,
    )
        .into_response()
}

pub async fn favicon_ico() -> Response {
    static ICO: &[u8] = include_bytes!("../../../web/logo/favicon.ico");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/x-icon"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        ICO,
    )
        .into_response()
}

pub async fn favicon_svg() -> Response {
    static SVG: &[u8] = include_bytes!("../../../web/logo/favicon.svg");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/svg+xml"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        SVG,
    )
        .into_response()
}

pub async fn favicon_16() -> Response {
    static PNG: &[u8] = include_bytes!("../../../web/logo/favicon-16x16.png");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        PNG,
    )
        .into_response()
}

pub async fn favicon_32() -> Response {
    static PNG: &[u8] = include_bytes!("../../../web/logo/favicon-32x32.png");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        PNG,
    )
        .into_response()
}

pub async fn favicon_48() -> Response {
    static PNG: &[u8] = include_bytes!("../../../web/logo/favicon-48x48.png");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        PNG,
    )
        .into_response()
}

pub async fn apple_touch_icon() -> Response {
    static PNG: &[u8] = include_bytes!("../../../web/logo/apple-touch-icon.png");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        PNG,
    )
        .into_response()
}

pub async fn android_chrome_192() -> Response {
    static PNG: &[u8] = include_bytes!("../../../web/logo/android-chrome-192x192.png");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        PNG,
    )
        .into_response()
}

pub async fn android_chrome_512() -> Response {
    static PNG: &[u8] = include_bytes!("../../../web/logo/android-chrome-512x512.png");
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "image/png"),
            (header::CACHE_CONTROL, "public, max-age=86400"),
        ],
        PNG,
    )
        .into_response()
}

pub async fn robots_txt() -> Response {
    static ROBOTS: &[u8] = include_bytes!("../../../web/robots.txt");
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        ROBOTS,
    )
        .into_response()
}

pub async fn sitemap_xml() -> Response {
    static SITEMAP: &[u8] = include_bytes!("../../../web/sitemap.xml");
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/xml; charset=utf-8")],
        SITEMAP,
    )
        .into_response()
}

pub async fn webmanifest() -> Response {
    static MANIFEST: &[u8] = include_bytes!("../../../web/site.webmanifest");
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/manifest+json")],
        MANIFEST,
    )
        .into_response()
}

pub async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
    })
}

pub async fn palettes_json(Json(req): Json<PaletteRequest>) -> Response {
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

pub async fn vectorize_json(Json(req): Json<JsonVectorizeRequest>) -> Response {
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

pub async fn vectorize_multipart(mut multipart: Multipart) -> Response {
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
