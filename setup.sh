#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT_DIR"

RUN_TESTS=0
START_UI=0
INSTALL_CLI=1
BIND_ADDR="127.0.0.1:8080"

for arg in "$@"; do
  case "$arg" in
    --test) RUN_TESTS=1 ;;
    --ui|--serve) START_UI=1 ;;
    --public) START_UI=1; BIND_ADDR="0.0.0.0:8080" ;;
    --no-install) INSTALL_CLI=0 ;;
    -h|--help)
      cat <<'EOF'
Rustorizer Setup Script

Usage:
  ./setup.sh             Build release binaries and install `rustorizer` locally
  ./setup.sh --test      Also run the full Rust test suite & quality benchmark
  ./setup.sh --ui        Build, install, and launch the local web workbench (127.0.0.1:8080)
  ./setup.sh --public    Build, install, and host publicly on 0.0.0.0:8080
  ./setup.sh --no-install  Build release binaries in ./target/release without cargo install
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help)"
      exit 1
      ;;
  esac
done

if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
  PATH="$HOME/.cargo/bin:$PATH"
  export PATH
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: Rust/Cargo is required. Install it from https://rustup.rs and re-run ./setup.sh"
  exit 1
fi

echo "==> Building Rustorizer (release)..."
cargo build --release --workspace

if [ "$RUN_TESTS" -eq 1 ]; then
  echo "==> Running workspace tests..."
  cargo test --workspace
  echo "==> Running benchmark suite..."
  ./target/release/rustorizer --benchmark-suite
fi

if [ "$INSTALL_CLI" -eq 1 ]; then
  echo "==> Installing rustorizer CLI to Cargo bin..."
  cargo install --path crates/vector-cli --locked
fi

echo ""
echo "Setup complete!"
echo "  Convert a file:  rustorizer input.png"
echo "  Gradient preset: rustorizer icon.png --preset gradient"
echo "  Start web UI:    rustorizer ui"

if [ "$START_UI" -eq 1 ]; then
  echo ""
  echo "==> Starting Rustorizer workbench on http://$BIND_ADDR ..."
  VECTOR_API_BIND="$BIND_ADDR" exec ./target/release/vector-api
fi
