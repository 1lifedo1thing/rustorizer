# Rustorizer (`vector`) Codebase Mind Map

Deterministic raster-to-SVG vectorizer written in Rust. Converts PNG, JPEG, WebP, BMP, and GIF images into clean, editable SVGs with zero AI generation.

## Workspace Layout

```text
vector/
  Cargo.toml              Workspace manifest (`engine`, `services/api`, `services/cli`)
  mind.md                 This overview
  CHANGELOG.md            Recorded changes and bugfixes
  engine/                 Core vectorization library (`vector-core`) -> see engine/mind.md
  services/               HTTP API server (`vector-api`) & CLI (`rustorizer`) -> see services/mind.md
  web/                    Static website, Studio SPA, Docs, SEO/icons -> see web/mind.md
  docs/ARCHITECTURE.md    High-level system architecture summary
  Dockerfile              Multi-stage release build (`rust:1-bookworm` -> `debian:bookworm-slim`)
  docker-compose.yml      Container deployment on port 8080 (`RUSTORIZER_PORT`)
  install.sh / setup.sh   Toolchain bootstrap, build, install, and `--test` / `--ui` helpers
```

## End-to-End Pipeline Data Flow

```text
Input Bytes (PNG/JPEG/WebP/BMP/GIF)
  |  image::load_from_memory() -> RgbaImage
  v
1. Preprocess (`engine/src/pipeline/preprocess.rs::preprocess_image`)
   - Crop (`CropRect`), integer downscale (`step_filter`), EPX/Scale2x (`upscale_2x`/`4x`)
   - Alpha threshold (`alpha_threshold` / `replace_transparency`), `chroma_key`, border flood-fill `remove_background`
   - Optional `drawing_thresholds`, Gaussian blur, bilateral `noise_reduction`
   - Gradient-safe flat-surface noise stabilization (`stabilize_flat_surfaces`)
   - Anti-aliased edge snapping (`snap_antialiased_edges`)
  |  PreprocessedImage
  v
2. Color Classification & Quantization (`engine/src/pipeline/quantize.rs::quantize_image`)
   - 5-bit RGB histogram with Boyer-Moore majority mode (`engine/src/pipeline/color.rs::build_5bit_histogram`)
   - Image type classification (`DetectedImageKind`: `FlatGraphic`, `ScreenshotOrNoisyFlat`, `Illustration`, `SmoothGradient`, `Photo`)
   - Surface-aware Lab peak extraction + compact accent check OR weighted Lab K-means (gradients/photos)
   - MRF edge label disambiguation (`refine_edge_labels_mrf`)
   - Spatial fringe/ringing absorption + interior-mode fill refinement
  |  QuantizedImage
  v
3. Topology & Region Cleanup (`engine/src/geometry/topology.rs::build_region_map`)
   - 4-connected component labeling (Union-Find)
   - Prune islands `< min_area` into longest-border opaque neighbor (CIEDE2000 tie-break)
  |  RegionMap
  v
4. Vector Assembly & SVG Rendering (`engine/src/render/stack.rs::assemble_vector_document_full`)
   - Layer routing by `Algorithm`: `Overlap`, `Merge`, `NoOverlap`, `Single`, `StrokedSingle`, `Border`, `Contour`, `Centerline`
   - Loop / planar arc extraction (`extract_mask_loops`, `extract_planar_arcs`)
   - Potrace corridor smoothing (`smooth.rs::smooth_boundary_chain`)
   - Circle/ellipse fit (`circle.rs`), TLS straight-run & corner recovery, cubic Bezier fitting (`curve_fit.rs`)
   - Optional gradient/mesh fitting (`fit_layer_gradients`, `build_mesh_gradient_layers`), `<circle>` export, PBN labels, X-ray
   - `10x` coordinate SVG serialization (`svg.rs::render_svg_document_with_options`)
   - Target byte budget optimization (`lib.rs::vectorize_rgba` when `target_max_bytes` is set)
  |  VectorizeResult (synchronized active `colors` + `VectorDocument` + stage timings)
```

## Workspace Dependencies

| Crate | Purpose |
| --- | --- |
| `image` | PNG, JPEG, WebP, BMP, GIF decoding |
| `rayon` | Parallel layer/arc vectorization |
| `serde` / `serde_json` | Config, palette, and API JSON serialization |
| `thiserror` | `VectorizeError` typed errors |
| `axum` / `tokio` / `tower-http` | HTTP API server (`services/api`), CORS, 20 MB body cap |
| `clap` | CLI flag and preset parsing (`services/cli`) |
| `resvg` / `tiny-skia` | SVG rasterization for CLI `--render-png` and self/suite benchmarks |

## How to Run Tests & Benchmarks

* Core layered tests (debug): `cargo test --offline -p vector-core`
  * Specific layer: `cargo test --offline -p vector-core --test <layer>` (`unit`, `integration`, `pipeline_e2e`, `regression`, `hardest_cases`, `performance`)
* Stress & scaling SLAs (release): `cargo test --offline --release -p vector-core --test hardest_cases --test performance -- --nocapture`
* Full workspace (core + API + CLI): `cargo test --offline --workspace`
* Strict code-health check: `RUSTFLAGS="-W unused -W dead_code -W unreachable-pub" cargo check --offline --workspace --all-targets`
* Quality benchmark suite (4 synthetic reference cases): `cargo run --offline --release -p vector-cli --bin rustorizer -- --benchmark-suite`
* Single-image self-benchmark: `rustorizer input.png --benchmark-self`
