# `vector-wasm` (In-Browser WASI Build)

Compiles the local `engine` (`vector-core`) directly to WebAssembly (`wasm32-wasip1`) so vectorization runs completely client-side inside a browser Web Worker with zero conversion server.

## Exports (`rustorizer_wasm.wasm`)

- `alloc(len: usize) -> *mut u8` / `dealloc(ptr: *mut u8, len: usize)`
- `vectorize(img: *const u8, img_len: usize, cfg: *const u8, cfg_len: usize) -> i32`
- `vectorize_json(img: *const u8, img_len: usize, cfg: *const u8, cfg_len: usize) -> i32`
- `suggest_palettes(img: *const u8, img_len: usize, counts: *const u8, counts_len: usize) -> i32`
- `result_ptr() -> *const u8` / `result_len() -> usize`

## Quick Start

```sh
./wasm/build.sh   # builds web/studio/rustorizer.wasm
./wasm/serve.sh   # serves web/ statically at http://127.0.0.1:8080/studio/
```

Deploy `web/` directly to any static host (Cloudflare Pages, Vercel, GitHub Pages, Nginx) with no backend server needed.
