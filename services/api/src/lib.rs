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
        .route("/health", get(routes::health))
        .route("/v1/vectorize", post(routes::vectorize_multipart))
        .route("/v1/vectorize/json", post(routes::vectorize_json))
        .route("/v1/palettes", post(routes::palettes_json))
        .layer(RequestBodyLimitLayer::new(20 * 1024 * 1024))
        .layer(CorsLayer::permissive())
}

pub async fn serve(bind: &str) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(bind).await?;
    println!("Rustorizer listening on http://{bind} (website: /, studio: /studio)");
    axum::serve(listener, build_router()).await
}
