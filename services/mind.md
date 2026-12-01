# `services/` Mind Map

Runtime HTTP server and CLI wrappers over `vector-core`.

## `services/api/` (`vector-api`)

Axum web service embedding `web/` assets at compile time for single-binary deployment.

* `src/lib.rs`: `build_router()` (20 MB `RequestBodyLimitLayer`, permissive `CorsLayer`) and `serve(bind)`.
  * Routes: `/`, `/studio`, `/docs`, `/changelog`, `/health`, `/font/SaansVariable.woff2`, `/logo/*`, `/favicon.ico`, `/robots.txt`, `/sitemap.xml`, `/site.webmanifest`, `POST /v1/vectorize` (multipart), `POST /v1/vectorize/json`, `POST /v1/palettes`.
* `src/main.rs`: binds `VECTOR_API_BIND` -> `PORT` (`0.0.0.0:$PORT`) -> `127.0.0.1:8080`.
* `src/models.rs`: `ApiOptions`, `OutputFormat`, `JsonVectorizeRequest`, `PaletteRequest`, `PaletteResponse`, `HealthResponse`, `ErrorResponse`.
* `src/routes.rs`: static asset responders + `tokio::task::spawn_blocking` wrappers around `vectorize_bytes` and `suggest_palette_candidates_bytes`.
* `tests/api_endpoints.rs`: in-process Axum router tests (`tower::Service`).

## `services/cli/` (`vector-cli` & `rustorizer`)

* `src/bin/rustorizer.rs` / `src/bin/vector-cli.rs`: thin binary entrypoints calling `vector_cli::run()`.
* `src/lib.rs`:
  * Presets: `clipart`, `gradient`, `photo`, `line`.
  * Interactive Workbench mode: `rustorizer ui` / `--ui` starts `vector_api::serve` and opens browser on loopback.
  * Quality & inspection tools: `--render-png`, `--benchmark-self`, `--benchmark-ref`, `--benchmark-suite` (using `resvg` + `tiny-skia`).
