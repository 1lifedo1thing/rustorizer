#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_OUT="$ROOT_DIR/target/wasm32-wasip1/wasm-release/rustorizer_wasm.wasm"

if ! rustup target list --installed | grep -qx "wasm32-wasip1"; then
  rustup target add wasm32-wasip1
fi

cargo build --manifest-path "$ROOT_DIR/Cargo.toml" \
  --profile wasm-release \
  --target wasm32-wasip1 \
  -p vector-wasm

mkdir -p "$ROOT_DIR/web/studio"
cp "$TARGET_OUT" "$ROOT_DIR/web/studio/rustorizer.wasm"

echo "Built web/studio/rustorizer.wasm"
