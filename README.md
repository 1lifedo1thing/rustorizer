# Rustorizer

High-precision Rust raster-to-SVG vectorizer engine, CLI benchmark tool, and local Axum Studio API.

## Workspace Crates

- `crates/vector-core` — color quantization (CIEDE2000, MRF edge denoising, accent recovery, AA halo merging), preprocessing, planar/overlap/centerline topology, corridor smoothing, Potrace + Schneider Bezier curve fitting, primitive shape adaptation (`<circle>` primitives, triangles, squares, rectangles, ellipses), and gradient/mesh SVG rendering (`<linearGradient>`, `<mask>`, `<filter>` with `feGaussianBlur` + `feTurbulence` + `feBlend`).
- `crates/vector-cli` — CLI binary (`vector-cli`) with `resvg`/`tiny-skia` raster self-benchmarking and multi-shape quality suite (`--benchmark-suite`).
- `crates/vector-api` — local HTTP API & browser workbench (`vector-api`) serving the Rustorizer Studio UI.

## Build & Run

```bash
cargo test --workspace
cargo build --release --workspace

# Start local API + Studio workbench
./target/release/vector-api

# Vectorize via CLI
./target/release/vector-cli -i input.png -o output.svg

# Run built-in quality benchmark suite
./target/release/vector-cli --benchmark-suite
```
