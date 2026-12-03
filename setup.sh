#!/usr/bin/env sh
set -eu

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$ROOT_DIR"

RUN_TESTS=0
START_UI=0
BUILD_WASM=0
INSTALL_CLI=1
PERSIST_PATH=1
BIND_ADDR="127.0.0.1:8080"

for arg in "$@"; do
  case "$arg" in
    --test) RUN_TESTS=1 ;;
    --wasm) BUILD_WASM=1 ;;
    --ui|--serve) START_UI=1 ;;
    --public) START_UI=1; BIND_ADDR="0.0.0.0:8080" ;;
    --no-install) INSTALL_CLI=0 ;;
    --no-path) PERSIST_PATH=0 ;;
    -h|--help)
      cat <<'EOF'
Rustorizer Setup Script

Usage:
  ./setup.sh             Build release binaries and install `rustorizer` locally
  ./setup.sh --test      Also run the full Rust test suite & quality benchmark
  ./setup.sh --wasm      Also build browser WASM (`web/studio/rustorizer.wasm`)
  ./setup.sh --ui        Build, install, and launch the local web workbench (127.0.0.1:8080)
  ./setup.sh --public    Build, install, and host publicly on 0.0.0.0:8080
  ./setup.sh --no-install  Build release binaries in ./target/release without cargo install
  ./setup.sh --no-path   Do not add ~/.cargo/bin to your shell profile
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

if [ "$BUILD_WASM" -eq 1 ]; then
  echo "==> Building WebAssembly engine into web/studio/rustorizer.wasm..."
  ./wasm/build.sh
fi

if [ "$INSTALL_CLI" -eq 1 ]; then
  echo "==> Installing rustorizer CLI to Cargo bin..."
  cargo install --path services/cli --locked
fi

CARGO_BIN_DIR="${CARGO_HOME:-$HOME/.cargo}/bin"
case ":$PATH:" in
  *":$CARGO_BIN_DIR:"*) ;;
  *) PATH="$CARGO_BIN_DIR:$PATH"; export PATH ;;
esac

PATH_RC_UPDATED=""

persist_path() {
  rc_file=$1
  if [ -e "$rc_file" ]; then
    :
  else
    : >"$rc_file" 2>/dev/null || return 0
  fi
  if grep -q 'rustorizer >>>' "$rc_file" 2>/dev/null ||
    grep -q '\.cargo/env' "$rc_file" 2>/dev/null; then
    return 0
  fi
  cat >>"$rc_file" <<'EOF'

# >>> rustorizer >>>
if [ -f "$HOME/.cargo/env" ]; then
  . "$HOME/.cargo/env"
else
  case ":$PATH:" in
    *":$HOME/.cargo/bin:"*) ;;
    *) PATH="$HOME/.cargo/bin:$PATH"; export PATH ;;
  esac
fi
# <<< rustorizer <<<
EOF
  PATH_RC_UPDATED="$rc_file"
  echo "  Added Cargo to PATH in $rc_file"
}

if [ "$PERSIST_PATH" -eq 1 ]; then
  case "$(basename "${SHELL:-sh}")" in
    zsh)
      persist_path "${ZDOTDIR:-$HOME}/.zshrc"
      ;;
    bash)
      persist_path "$HOME/.bashrc"
      if [ -f "$HOME/.bash_profile" ]; then
        persist_path "$HOME/.bash_profile"
      else
        persist_path "$HOME/.profile"
      fi
      ;;
  esac
fi

echo ""
echo "Setup complete!"
echo "  Convert a file:  rustorizer input.png"
echo "  Gradient preset: rustorizer icon.png --preset gradient"
echo "  Start web UI:    rustorizer ui"

if [ -n "$PATH_RC_UPDATED" ]; then
  echo ""
  echo "  Restart your terminal, or run: source $PATH_RC_UPDATED"
  echo "  so 'rustorizer' is available in every shell."
fi

if ! command -v rustorizer >/dev/null 2>&1; then
  echo ""
  echo "  Note: add $CARGO_BIN_DIR to your PATH to run 'rustorizer'."
fi

if [ "$START_UI" -eq 1 ]; then
  echo ""
  echo "==> Starting Rustorizer workbench on http://$BIND_ADDR ..."
  VECTOR_API_BIND="$BIND_ADDR" exec ./target/release/vector-api
fi
