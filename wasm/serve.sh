#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${PORT:-8080}"
HOST="${HOST:-127.0.0.1}"
BUILD=0

for arg in "$@"; do
  case "$arg" in
    --build|-b) BUILD=1 ;;
    --public) HOST="0.0.0.0" ;;
    --port=*) PORT="${arg#*=}" ;;
    --host=*) HOST="${arg#*=}" ;;
    -h|--help)
      cat <<'EOF'
Serve Rustorizer Website + WASM Studio statically (zero conversion server)

Usage:
  ./wasm/serve.sh               Serve web/ (builds WASM automatically if missing)
  ./wasm/serve.sh --build       Rebuild rustorizer.wasm before serving
  ./wasm/serve.sh --public      Listen on 0.0.0.0 instead of 127.0.0.1
  ./wasm/serve.sh --port=3000   Use a custom port (default 8080)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help)"
      exit 1
      ;;
  esac
done

if [ "$BUILD" -eq 1 ] || [ ! -f "$ROOT_DIR/web/studio/rustorizer.wasm" ]; then
  "$ROOT_DIR/wasm/build.sh"
fi

echo "Serving static site + client-side WASM Studio:"
echo "  Website: http://$HOST:$PORT/"
echo "  Studio:  http://$HOST:$PORT/studio/"

if command -v python3 >/dev/null 2>&1; then
  exec python3 -m http.server "$PORT" --bind "$HOST" --directory "$ROOT_DIR/web"
elif command -v npx >/dev/null 2>&1; then
  exec npx --yes serve "$ROOT_DIR/web" -l "tcp://$HOST:$PORT"
else
  echo "Error: python3 or npx is required to serve static files." >&2
  exit 1
fi
