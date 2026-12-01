# Changelog

All notable changes to Rustorizer are documented in this file.

## Unreleased

### Added
- **Smart image-type classification & per-type color reduction (`engine/src/pipeline/quantize.rs`)**:
  - Automatically classifies images into `FlatGraphic`, `ScreenshotOrNoisyFlat`, `Illustration`, `SmoothGradient`, or `Photo` using spatial flatness, directional gradient coherence, and Lab peak density (when `custom_palette` and `max_colors` are unset).
  - Routes flat logos, screenshots, compressed PNGs, and illustrations through surface-aware Lab peak extraction + genuine compact-interior accent recovery instead of fixed 16-24 cluster K-means, while preserving K-means tonal palettes for smooth gradients and photos.
  - Absorbs 1-2 px anti-aliased edge halos and JPEG chroma-ringing fringes into their dominant adjacent surfaces while keeping genuine subtle UI contrast (such as `#f3f4f6` cards on `#ffffff` backgrounds).
- **Gradient-safe flat-surface noise stabilizer (`engine/src/pipeline/preprocess.rs`)**:
  - Added two-pass `stabilize_flat_surfaces` filtering for non-Photo modes when `noise_reduction` is `Off` and `tolerance > 0`, merging low-amplitude compression/dither drift (`<= 10` channel diff) on flat interiors while preserving sharp step edges and coherent monotonic linear gradients.
- **Total Least Squares (TLS) straight-line detection & corner recovery (`engine/src/geometry/curve_fit.rs`, `engine/src/geometry/smooth.rs`)**:
  - Added `simplify_noisy_straight_runs_tls` with a curve-vs-noise sagitta and oscillation guard so noisy/jagged straight edges collapse to clean lines for both closed loops and open `NoOverlap` arcs without flattening smooth curves.
  - Expanded `try_fit_clean_polygon` to recover sharp vertices on triangles (`4 -> 3`) and up to 12-vertex polygons (such as 5-pointed stars `15 -> 10` segments), using arc-length weighted distance validation.
  - Updated `straighten_chain` to check evaluated cubic deviation rather than a fixed `0.09 px` control-point bound, eliminating false long-edge cubics while protecting short curved arc segments.

### Fixed
- **Dominant color accuracy (`engine/src/pipeline/color.rs`, `engine/src/pipeline/quantize.rs`)**:
  - Replaced raster-first representative tracking in `build_5bit_histogram` with a Boyer-Moore majority vote and added interior-mode fill refinement + duplicate-fill group merging so solid surfaces recover exact clean colors (e.g., `#ffffff` instead of `#f7f7f7`).
- **Dead `0.0%` color entries (`engine/src/lib.rs`)**:
  - Synchronized returned `VectorizeResult.colors` pixel counts and percentages with `RegionMap` after `min_area` pruning so eliminated island colors are no longer reported.

- **Pre-trace image & region detection + automatic gradient fitting (`engine/src/pipeline/detect.rs`, `web/studio.html`, `services/cli/src/lib.rs`)**:
  - Replaced post-preprocess classification with fast pre-trace analysis (`analyze_image`, `ImageCategory`, `RegionTileGrid`) across 8 categories (`SimpleShapes`, `Screenshot`, `LineArt`, `Gradient`, `MeshGradient`, `MixedFlatAndGradient`, `Illustration`, `Photo`).
  - Added `GradientFit` (`Auto`, `On`, `Off`) defaulting to `Auto` in engine, API, CLI (`--fit-gradients` / `--no-fit-gradients`), and Studio so uploaded gradients and mixed flat+gradient images fit gradients automatically on first render while keeping flat images strictly flat and preserving manual On/Off control.
  - Added region-hybrid quantization (`extract_mixed_region_palette`), gradient-tile preprocessing guards, flat-step boundary guards in `merge_smooth_gradient_grid`, and reconstruction-scored tie-breaking when detection confidence is uncertain.
- **Modular engine reorganization (`engine/src/`)**:
  - Split monolithic files into focused single-responsibility modules: `pipeline/detect.rs`, `pipeline/surface_reduce.rs`, `geometry/line_trace.rs`, `render/gradient.rs`, `render/mesh.rs`, and `render/extras.rs`.
  - Added `engine/tests/detection.rs` covering classification accuracy across all 8 types, mixed canvases, and default-vs-manual gradient benchmarks.
- **Codebase guides (`mind.md`, `engine/mind.md`, `services/mind.md`, `web/mind.md`)**:
  - Documented workspace architecture, module responsibilities, end-to-end pipeline data flow, key data structures, dependencies, and test/benchmark commands.
- **Layered test architecture (`engine/tests/`)**:
  - Replaced ad-hoc engine test files with structured suites sharing `engine/tests/common/mod.rs`: `unit`, `integration`, `pipeline_e2e`, `regression`, `hardest_cases` (`H1`..`H7`), and `performance` (`512x512`, `1024x1024`, `2048x1536`, `photo-1024x768`, RSS memory tracking).
  - Expanded `services/api/tests/api_endpoints.rs` to verify `/studio` (`"Settings"`), `/docs`, `/robots.txt`, `/sitemap.xml`, `/site.webmanifest`, `POST /v1/vectorize` multipart upload, and `400 BAD_REQUEST` error handling.

### Changed
- **Performance & scaling across large canvases (`engine/src/`)**:
  - Parallelized and added fast uniform-interior short-circuits to `stabilize_flat_surfaces`, `snap_antialiased_edges`, `build_5bit_histogram`, pixel-to-palette assignment, `batch_compact_interior_support`, `refine_edge_labels_mrf`, and boundary-only `Overlap` disk dilation in `stack.rs`, cutting `2048x1536` release latency from ~1.92s to ~0.39s.
  - Optimized `simplify_noisy_straight_runs_tls` inner chord probe order (`eval_tls_straight_span`) from eager quadratic scanning to longest-reach downward search.
- **Mesh gradient boundary accuracy (`engine/src/render/stack.rs`)**:
  - Added cropped local mask tracing (`trace_mask_region_to_paths`) and outward boundary padding (`edge_pad`) for `broad_blobs` in `build_mesh_gradient_layers`, eliminating `feGaussianBlur` border alpha dilution and improving complex gradient accuracy.
- **Multi-pass JPEG ringing cascade absorption (`engine/src/pipeline/quantize.rs`)**:
  - Upgraded `absorb_spatial_fringes_and_refine_fills` to run up to 3 convergence passes and safely absorb thin 1-2 px ringing stripes on heavy JPEG screenshots (`q=55`) without merging genuine subtle UI surfaces.
- **Code health (`services/api/src/models.rs`, `services/api/src/routes.rs`)**:
  - Tightened internal API handler functions and non-re-exported response structs from `pub` to `pub(crate)` so workspace compilation passes cleanly under `-W unused -W dead_code -W unreachable-pub`.
  - Fixed stale `"Pipeline Settings"` assertion in `services/api/tests/api_endpoints.rs`.

## v0.0.1 - 2026-11-30
- Initial public release of Rustorizer CLI, Axum HTTP API, local Studio web app, and deterministic raster-to-SVG engine.
