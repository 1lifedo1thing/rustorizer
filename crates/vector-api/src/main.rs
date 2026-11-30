#[tokio::main]
async fn main() {
    let bind = std::env::var("VECTOR_API_BIND").unwrap_or_else(|_| {
        std::env::var("PORT")
            .map(|p| format!("0.0.0.0:{p}"))
            .unwrap_or_else(|_| "127.0.0.1:8080".to_string())
    });
    vector_api::serve(&bind).await.expect("server error");
}
