# Rustorizer Architecture

Rustorizer follows a clean split between the vectorization engine, runtime services, and static web assets.

## 1. Engine (`engine/`)

`engine/` builds the `vector-core` crate, which has zero network or CLI dependencies. Its modules match the three processing stages:

- `src/pipeline/`: loads config, cleans edges and backgrounds (`preprocess.rs`), and builds clean color regions (`color.rs`, `quantize.rs`).
- `src/geometry/`: traces pixel loops and shared planar edges (`topology.rs`), smooths pixel staircases (`smooth.rs`), detects circles/ellipses/polygons (`circle.rs`, `curve_fit.rs`), and extracts stroke skeletons (`centerline.rs`).
- `src/render/`: orders color layers (`stack.rs`), fits linear and masked gradient meshes, and formats the SVG XML output (`svg.rs`).

## 2. Services (`services/`)

- `services/api/`: lightweight Axum service (`vector-api`) with request/response types in `models.rs` and endpoint handlers in `routes.rs`. It embeds the static files from `web/` at compile time so deployment stays a single binary.
- `services/cli/`: user-facing CLI (`rustorizer` and `vector-cli`) for direct image conversion, presets, quality benchmarks (`--benchmark-suite`), and starting the local web server (`rustorizer ui`).

## 3. Website and Workbench (`web/`)

- `web/index.html`: landing website served at `/` (also works as a standalone static page).
- `web/studio/index.html`: interactive PNG-to-SVG workbench served at `/studio` (and `/studio/` with WASM fallback on static hosts).
