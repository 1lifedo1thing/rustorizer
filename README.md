# Rustorizer

Open-source (MIT) raster-to-SVG vectorizer written in Rust, with a CLI tool, HTTP API service, and browser workbench.

## Project Structure

The repository splits core vector math, runtime services, and static web assets cleanly:

```text
rustorizer/
  engine/               Core Rust library (vector-core)
    src/pipeline/       Color quantization, MRF denoising, preprocessing, config
    src/geometry/       Topology, smoothing, curve fitting, circles, centerlines
    src/render/         Layer stacking, gradient meshes, SVG output
    tests/              Core integration and benchmark tests
  services/
    api/                Axum HTTP service (vector-api)
      src/models.rs     JSON and option request/response types
      src/routes.rs     /, /studio, /health, and /v1/* route handlers
    cli/                CLI & benchmark tool (rustorizer, vector-cli)
  web/                  Static website & workbench UI (zero build step)
    index.html          Project website
    studio.html         Interactive PNG-to-SVG studio
  docs/                 Architecture notes
```

---

## Quick Setup

Requirements: [Rust / Cargo](https://rustup.rs) (or Docker for containerized self-hosting).

```bash
git clone https://github.com/dqev/rustorizer.git
cd rustorizer
./setup.sh
```

`setup.sh` builds release binaries and installs `rustorizer` into Cargo's bin directory (`~/.cargo/bin`).

Optional flags:
- `./setup.sh --test`: run all workspace tests and the benchmark suite
- `./setup.sh --ui`: build, install, and start the web server on `127.0.0.1:8080`
- `./setup.sh --no-install`: compile binaries in `./target/release/` without running `cargo install`

---

## Simple CLI Commands

```bash
# Convert PNG/JPEG/WebP/BMP/GIF directly to <name>.svg
rustorizer logo.png

# Pick an output path
rustorizer logo.png clean.svg

# Studio presets (clipart, gradient, photo, line)
rustorizer icon.png --preset gradient
rustorizer photo.jpg --preset photo
rustorizer sketch.png --preset line

# Extra flags
rustorizer sprite.png --remove-background
rustorizer icon.png --algorithm no-overlap
rustorizer shape.png --debug-xray

# Start website (/) and workbench (/studio)
rustorizer ui
```

If you used `--no-install`, replace `rustorizer` with `./target/release/rustorizer`.

---

## Self-Host Your Own Service

### Option 1: Docker / Docker Compose

```bash
docker compose up -d --build
```

Open `http://localhost:8080` for the website, or `http://localhost:8080/studio` for the interactive workbench. Change the host port with `RUSTORIZER_PORT=3000 docker compose up -d`.

### Option 2: Bare Binary / VPS / Cloud Platform

```bash
cargo build --release --workspace
VECTOR_API_BIND=0.0.0.0:8080 ./target/release/vector-api
```

Or via the CLI:

```bash
rustorizer ui --host 0.0.0.0 --port 8080
```

`vector-api` checks `VECTOR_API_BIND`, then `PORT` (`0.0.0.0:$PORT`), and defaults to `127.0.0.1:8080`.

Reverse proxy example (Caddy):

```caddyfile
vector.yourdomain.com {
    reverse_proxy 127.0.0.1:8080
}
```

---

## HTTP API Reference

Max upload / JSON body size: 20 MB (CORS enabled).

- `GET /`: project website (`web/index.html`)
- `GET /studio`: interactive PNG-to-SVG workbench (`web/studio.html`)
- `GET /health`: health check (`{"status":"ok","version":"0.1.0"}`)
- `POST /v1/vectorize`: `multipart/form-data` (`file` and optional `options` JSON)
- `POST /v1/vectorize/json`: JSON body:
  ```json
  {
    "image_base64": "<base64 or data URI>",
    "options": {
      "algorithm": "overlap",
      "format": "svg"
    }
  }
  ```
- `POST /v1/palettes`: palette suggestions (`{"image_base64":"...","counts":[4,8,12]}`)

---

## License

MIT License. See [LICENSE](LICENSE).
