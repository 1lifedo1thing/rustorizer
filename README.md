# Rustorizer

Fast, high-precision Rust image-to-SVG vectorizer, CLI tool, and local web workbench.

## Quick Start (Zero Experience Needed)

### 1. Build or Install Once

From inside `rustorizer/`:

```bash
# Install `rustorizer` so you can run it from any folder
cargo install --path crates/vector-cli
```

Or build without installing globally:

```bash
cargo build --release --workspace
```

### 2. Convert Any Image Directly to SVG

```bash
# Writes logo.svg next to logo.png
rustorizer logo.png

# Choose output file name
rustorizer logo.png clean.svg

# Use presets (clipart, gradient, photo, line)
rustorizer app-icon.png --preset gradient
rustorizer photo.jpg --preset photo
rustorizer sketch.png --preset line
```

*(If running without `cargo install`, replace `rustorizer` with `./target/release/rustorizer`.)*

### 3. Open the Browser Workbench (Drag & Drop UI)

```bash
rustorizer ui
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser to upload images, test presets, inspect SVG code/X-Ray nodes, and download `.svg` files.

Use `--port 9000` if port `8080` is busy (`rustorizer ui --port 9000`).

### 4. Useful Options

- Remove solid outer background: `rustorizer sprite.png --remove-background`
- Inspect SVG anchor/curve nodes: `rustorizer shape.png --debug-xray`
- Crisp zero-overlap paths: `rustorizer icon.png --algorithm no-overlap`
- Run built-in quality benchmark: `rustorizer --benchmark-suite`
- Run all automated tests: `cargo test --workspace`

## Workspace Crates

- `crates/vector-core` — color quantization, preprocessing, planar/overlap/centerline topology, corridor smoothing, curve & primitive shape adaptation (`<circle>`, polygons, ellipses), and gradient/mesh SVG rendering.
- `crates/vector-cli` — installs both `rustorizer` and `vector-cli`.
- `crates/vector-api` — local HTTP server (`POST /api/vectorize`, `POST /api/vectorize/svg`, `POST /api/palettes`) and Studio HTML workbench.
