use vector_api::build_router;

#[tokio::main]
async fn main() {
    let bind = std::env::var("VECTOR_API_BIND").unwrap_or_else(|_| "127.0.0.1:8080".to_string());
    let listener = tokio::net::TcpListener::bind(&bind)
        .await
        .expect("failed to bind TCP listener");
    println!("vector-api listening on http://{bind}");
    axum::serve(listener, build_router()).await.expect("server error");
}
