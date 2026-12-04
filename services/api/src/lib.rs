mod models;
mod routes;

use axum::{
    extract::DefaultBodyLimit,
    routing::{get, post},
    Router,
};
use tower_http::cors::CorsLayer;
use tower_http::limit::RequestBodyLimitLayer;

pub use models::{ApiOptions, JsonVectorizeRequest, OutputFormat, PaletteRequest};

pub fn build_router() -> Router {
    routes::mount_web_routes(Router::new())
        .route("/health", get(routes::health))
        .route("/v1/vectorize", post(routes::vectorize_multipart))
        .route("/v1/vectorize/json", post(routes::vectorize_json))
        .route("/v1/palettes", post(routes::palettes_json))
        .layer(DefaultBodyLimit::max(20 * 1024 * 1024))
        .layer(RequestBodyLimitLayer::new(20 * 1024 * 1024))
        .layer(CorsLayer::permissive())
}

pub async fn serve(bind: &str) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let shown = bind.replace("0.0.0.0", "127.0.0.1");
    println!("Rustorizer Studio: http://{shown}/studio (website: /)");
    axum::serve(listener, build_router()).await
}
