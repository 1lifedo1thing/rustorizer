use std::sync::LazyLock;

use axum::{
    extract::Multipart,
    http::{header, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::get,
    Json, Router,
};
use base64::Engine;
use vector_core::{suggest_palette_candidates_bytes, vectorize_bytes};

use crate::models::{
    ApiOptions, ErrorResponse, HealthResponse, JsonVectorizeRequest, OutputFormat, PaletteRequest,
    PaletteResponse,
};

static CHANGELOG_HTML: LazyLock<String> = LazyLock::new(|| {
    include_str!("../../../web/changelog/index.html").replace(
        "__RUSTORIZER_RELEASES_JSON__",
        include_str!("../../../web/changelog/releases.json"),
    )
});

async fn changelog_page() -> Html<&'static str> {
    Html(CHANGELOG_HTML.as_str())
}

/// Mount all embedded `web/` HTML pages and static assets onto `router`.
///
/// Adding a new static HTML page or asset only requires appending one entry here.
pub(crate) fn mount_web_routes(mut router: Router) -> Router {
    const PAGES: &[(&str, &str)] = &[
        ("/", include_str!("../../../web/index.html")),
        ("/studio", include_str!("../../../web/studio/index.html")),
        ("/studio/", include_str!("../../../web/studio/index.html")),
        ("/docs", include_str!("../../../web/docs/index.html")),
    ];
    for &(route_path, html) in PAGES {
        router = router.route(route_path, get(move || async move { Html(html) }));
    }

    router = router.route("/changelog", get(changelog_page));

    const ASSETS: &[(&str, &str, &str, &[u8])] = &[
        (
            "/changelog/releases.json",
            "application/json; charset=utf-8",
            "no-cache",
            include_bytes!("../../../web/changelog/releases.json"),
        ),
        (
            "/font/SaansVariable.woff2",
            "font/woff2",
            "public, max-age=31536000, immutable",
            include_bytes!("../../../web/font/SaansVariable.woff2"),
        ),
        (
            "/logo/logo.svg",
            "image/svg+xml",
            "public, max-age=31536000, immutable",
            include_bytes!("../../../web/logo/logo.svg"),
        ),
        (
            "/logo/og.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/og.png"),
        ),
        (
            "/logo/docs-og.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/docs-og.png"),
        ),
        (
            "/logo/changelog-og.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/changelog-og.png"),
        ),
        (
            "/logo/studio-og.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/studio-og.png"),
        ),
        (
            "/favicon.ico",
            "image/x-icon",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/favicon.ico"),
        ),
        (
            "/logo/favicon.ico",
            "image/x-icon",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/favicon.ico"),
        ),
        (
            "/logo/favicon.svg",
            "image/svg+xml",
            "public, max-age=31536000, immutable",
            include_bytes!("../../../web/logo/favicon.svg"),
        ),
        (
            "/logo/favicon-16x16.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/favicon-16x16.png"),
        ),
        (
            "/logo/favicon-32x32.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/favicon-32x32.png"),
        ),
        (
            "/logo/favicon-48x48.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/favicon-48x48.png"),
        ),
        (
            "/logo/apple-touch-icon.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/apple-touch-icon.png"),
        ),
        (
            "/logo/android-chrome-192x192.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/android-chrome-192x192.png"),
        ),
        (
            "/logo/android-chrome-512x512.png",
            "image/png",
            "public, max-age=86400",
            include_bytes!("../../../web/logo/android-chrome-512x512.png"),
        ),
        (
            "/robots.txt",
            "text/plain; charset=utf-8",
            "public, max-age=3600",
            include_bytes!("../../../web/robots.txt"),
        ),
        (
            "/sitemap.xml",
            "application/xml; charset=utf-8",
            "public, max-age=3600",
            include_bytes!("../../../web/sitemap.xml"),
        ),
        (
            "/site.webmanifest",
            "application/manifest+json",
            "public, max-age=86400",
            include_bytes!("../../../web/site.webmanifest"),
        ),
    ];

    for &(route_path, content_type, cache_control, bytes) in ASSETS {
        router = router.route(
            route_path,
            get(move || async move {
                (
                    StatusCode::OK,
                    [
                        (header::CONTENT_TYPE, content_type),
                        (header::CACHE_CONTROL, cache_control),
                    ],
                    bytes,
                )
                    .into_response()
            }),
        );
    }

    router
}

pub(crate) async fn health() -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
    })
}

pub(crate) async fn palettes_json(Json(req): Json<PaletteRequest>) -> Response {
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

pub(crate) async fn vectorize_json(Json(req): Json<JsonVectorizeRequest>) -> Response {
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

pub(crate) async fn vectorize_multipart(mut multipart: Multipart) -> Response {
    let mut image_bytes: Option<Vec<u8>> = None;
    let mut options = ApiOptions::default();

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: format!("invalid multipart stream: {e}"),
                    }),
                )
                    .into_response();
            }
        };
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
            let txt = match field.text().await {
                Ok(t) => t,
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: format!("failed reading options field: {e}"),
                        }),
                    )
                        .into_response();
                }
            };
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
