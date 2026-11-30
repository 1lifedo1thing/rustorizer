# Rustorizer

Open-source (MIT) high-precision Rust raster-to-SVG vectorizer, CLI tool, and self-hostable web workbench + HTTP API.

---

## Quick Setup (1 Step)

Requirements: [Rust / Cargo](https://rustup.rs) (or Docker for self-hosting).

```bash
git clone https://github.com/dqev/rustorizer.git
cd rustorizer
./setup.sh
```

`./setup.sh` compiles optimized release binaries and installs the `rustorizer` CLI into your Cargo bin path (`~/.cargo/bin`).

Optional flags:
- `./setup.sh --test` — also run all tests + the built-in quality benchmark
- `./setup.sh --ui` — build and launch the local browser workbench right away (`http://127.0.0.1:8080`)
- `./setup.sh --no-install` — only compile into `./target/release/`

---

## Simple CLI Commands

```bash
# Convert any PNG/JPEG/WebP/BMP/GIF directly to <name>.svg
rustorizer logo.png

# Choose output file path
rustorizer logo.png clean.svg

# Presets matching the Studio Workbench (clipart, gradient, photo, line)
rustorizer icon.png --preset gradient
rustorizer photo.jpg --preset photo
rustorizer sketch.png --preset line

# Useful extras
rustorizer sprite.png --remove-background
rustorizer icon.png --algorithm no-overlap
rustorizer shape.png --debug-xray

# Launch the web UI workbench locally
rustorizer ui
```

*(If running without `./setup.sh` install, replace `rustorizer` with `./target/release/rustorizer`.)*

---

## Self-Host Your Own Vectorizer Service

Anyone can host Rustorizer as a web workbench + JSON/Multipart SVG API.

### Option 1: Docker / Docker Compose (Recommended)

```bash
docker compose up -d --build
```

Open `http://localhost:8080` (change port via `RUSTORIZER_PORT=3000 docker compose up -d`).

### Option 2: Bare Binary / VPS / Cloud Platform (Fly.io, Render, Railway, systemd)

```bash
cargo build --release --workspace
VECTOR_API_BIND=0.0.0.0:8080 ./target/release/vector-api
```

Or using the unified CLI:

```bash
rustorizer ui --host 0.0.0.0 --port 8080
```

- Automatically reads `VECTOR_API_BIND` (e.g. `0.0.0.0:8080`) or `PORT` (for PaaS providers).
- Example reverse proxy (Caddy):
  ```caddyfile
  vector.yourdomain.com {
      reverse_proxy 127.0.0.1:8080
  }
  ```

---

## HTTP API Reference

Max upload / JSON body size: **20 MB** (CORS enabled).

- `GET /` — Browser Studio UI (`studio.html`)
- `GET /health` — Health check (`{"status":"ok","version":"0.1.0"}`)
- `POST /v1/vectorize` — `multipart/form-data` (`file` + optional `options` JSON field)
- `POST /v1/vectorize/json` — JSON body:
  ```json
  {
    "image_base64": "<base64 or data URI>",
    "options": {
      "algorithm": "overlap",
      "format": "svg"
    }
  }
  ```
- `POST /v1/palettes` — Suggested color palettes (`{"image_base64":"...","counts":[4,8,12]}`)

---

## Workspace Architecture

- `crates/vector-core` — CIEDE2000 quantization, MRF edge denoising, accent recovery, anti-aliasing fringe merging, planar/overlap/centerline topology, corridor smoothing, Potrace + Schneider Bezier curve fitting, primitive adaptation (`<circle>`, triangles, squares, rectangles, ellipses), and `<mask>` + `<filter>` (`feGaussianBlur` + `feTurbulence` + `feBlend`) gradient mesh rendering.
- `crates/vector-cli` — CLI binary (`rustorizer` and `vector-cli`) with `resvg`/`tiny-skia` self-benchmarking and `--benchmark-suite`.
- `crates/vector-api` — Axum HTTP API and embedded web workbench (`studio.html`).

## License

MIT License — see [LICENSE](LICENSE).
