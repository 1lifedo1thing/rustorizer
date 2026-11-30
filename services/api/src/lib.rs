mod models;
mod routes;

use axum::{
    routing::{get, post},
    Router,
};
use tower_http::cors::CorsLayer;
use tower_http::limit::RequestBodyLimitLayer;

pub use models::{ApiOptions, JsonVectorizeRequest, OutputFormat, PaletteRequest};

pub fn build_router() -> Router {
    Router::new()
        .route("/", get(routes::site_index))
        .route("/studio", get(routes::studio_page))
        .route("/docs", get(routes::docs_page))
        .route("/font/SaansVariable.woff2", get(routes::saans_font))
        .route("/logo/logo.svg", get(routes::logo_svg))
        .route("/logo/og.png", get(routes::og_image))
        .route("/favicon.ico", get(routes::favicon_ico))
        .route("/logo/favicon.ico", get(routes::favicon_ico))
        .route("/logo/favicon.svg", get(routes::favicon_svg))
        .route("/logo/favicon-16x16.png", get(routes::favicon_16))
        .route("/logo/favicon-32x32.png", get(routes::favicon_32))
        .route("/logo/favicon-48x48.png", get(routes::favicon_48))
        .route("/logo/apple-touch-icon.png", get(routes::apple_touch_icon))
        .route("/logo/android-chrome-192x192.png", get(routes::android_chrome_192))
        .route("/logo/android-chrome-512x512.png", get(routes::android_chrome_512))
        .route("/robots.txt", get(routes::robots_txt))
        .route("/sitemap.xml", get(routes::sitemap_xml))
        .route("/site.webmanifest", get(routes::webmanifest))
        .route("/health", get(routes::health))
        .route("/v1/vectorize", post(routes::vectorize_multipart))
        .route("/v1/vectorize/json", post(routes::vectorize_json))
        .route("/v1/palettes", post(routes::palettes_json))
        .layer(RequestBodyLimitLayer::new(20 * 1024 * 1024))
        .layer(CorsLayer::permissive())
}

pub async fn serve(bind: &str) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let shown = bind.replace("0.0.0.0", "127.0.0.1");
    println!("Rustorizer Studio: http://{shown}/studio (website: /)");
    axum::serve(listener, build_router()).await
}
