# `engine/` (`vector-core`) Mind Map

Pure Rust vectorization engine with zero network or CLI dependencies.

## Directory Structure

```text
engine/
  Cargo.toml
  mind.md
  src/
    lib.rs                  Public entrypoints (`vectorize_bytes`, `vectorize_rgba`, `suggest_palette_candidates_bytes`)
    pipeline/
      mod.rs                Pipeline module exports
      config.rs             `VectorizeConfig`, `Model`, `Algorithm`, `GradientFit`, `DeAntialiasing`, `NoiseReduction`, `SortMode`
      detect.rs             Pre-trace image & region analyzer (`ImageCategory`, `ImageMetrics`, `RegionTileGrid`, `analyze_image`, `recommend_config`)
      color.rs              `Rgb8`, `Lab`, sRGB<->Lab, Sharma 2005 `ciede2000`, parallel Boyer-Moore `build_5bit_histogram`
      preprocess.rs         Crop, downscale, EPX `scale2x_epx`, background flood-fill, gradient-aware parallel `stabilize_flat_surfaces` & `snap_antialiased_edges`
      surface_reduce.rs     Surface Lab peak extraction, `batch_compact_interior_support`, multi-pass `absorb_spatial_fringes_and_refine_fills`, fill refinement
      quantize.rs           Region-hybrid palette construction, `weighted_kmeans_lab`, parallel `refine_edge_labels_mrf`, `quantize_image_with_detection`
    geometry/
      mod.rs                Geometry module exports
      topology.rs           `build_region_map`, `prune_small_regions`, `extract_mask_loops`, `extract_planar_arcs`
      smooth.rs             `smooth_boundary_chain`, `compute_straight_corridor`, `adjust_vertex_quadratic`
      circle.rs             Taubin algebraic `detect_circle`, 2nd-moment `detect_ellipse`, 4-cubic Bezier emission
      line_trace.rs         Straight-line TLS simplification (`simplify_noisy_straight_runs_tls`), polygon corner recovery (`try_fit_clean_polygon`), `straighten_chain`
      curve_fit.rs          `FittedChain`, `PathSegment`, `fit_polygon_curves`, Schneider `fit_cubic_subchain`, arc seam fitting
      centerline.rs         Felzenszwalb O(w*h) EDT, `guo_hall_thinning`, `prune_spurs`, `trace_centerline_mask`
    render/
      mod.rs                Render module exports
      stack.rs              Layer assembly (`Overlap`, `Merge`, `NoOverlap`, `Single`, `StrokedSingle`, `Border`, `Contour`, `Centerline`), `trace_mask_region_to_paths`
      gradient.rs           Smooth gradient grid merging with flat-step guard (`merge_smooth_gradient_grid`), `fit_layer_gradients`, `fit_pts_gradient`, `score_assembled_fit`
      mesh.rs               Multi-stop/radial mesh blur layers (`build_mesh_gradient_layers`, `gaussian_blur_rgb_2d`)
      extras.rs             Paint-by-Numbers labels (`compute_paint_by_numbers_labels`), `<circle>` primitive extraction, SVG path polygon helpers
      svg.rs                `chains_to_path_data` (10x relative `M/m/l/c/z`), `render_svg_document_with_options`, XML defs/masks/filters/xray
  tests/
    common/mod.rs           Shared test image generators, stage-by-stage inspector, pixel/visual metrics, RSS probe
    unit.rs                 Unit-level module invariants
    integration.rs          Cross-module stage and algorithm mode tests
    detection.rs            Image-type classification accuracy, mixed flat+gradient region checks, and default vs off comparisons
    pipeline_e2e.rs         End-to-end input->SVG->raster verification across image categories
    regression.rs           Regression suite for color cleanup, TLS line tracing, corners, and ghost colors
    hardest_cases.rs        Stress suite (heavy JPEG, soft edges, tiny details, near-identical colors, gradients, large images)
    performance.rs          Latency and memory checks on medium and large images
```

## Key Data Structures

* `PreprocessedImage`: normalized RGBA buffer + boolean `opaque` mask.
* `QuantizedImage`: per-pixel `Option<usize>` index into brightness/area/hue-sorted `ColorGroup`s.
* `RegionMap`: 4-connected region labels (`u32`) and `region_group` mapping after `min_area` island merging.
* `FittedChain` / `PathSegment`: `Line { to }` and `Cubic { c1, c2, to }` paths in image pixel space, converted to `10x` integer coordinates in `svg.rs`.
* `VectorizeResult`: final `VectorDocument` (SVG XML + structured layers/paths), synchronized `colors`, optional PBN labels, and `PipelineTimings`.
