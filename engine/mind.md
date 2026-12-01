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
      config.rs             `VectorizeConfig`, `Model`, `Algorithm`, `DeAntialiasing`, `NoiseReduction`, `SortMode`
      color.rs              `Rgb8`, `Lab`, sRGB<->Lab, Sharma 2005 `ciede2000`, parallel Boyer-Moore `build_5bit_histogram`
      preprocess.rs         Crop, downscale, EPX `scale2x_epx`, background flood-fill, parallel `stabilize_flat_surfaces` & `snap_antialiased_edges`
      quantize.rs           `classify_image_type`, `extract_surface_palette`, `batch_compact_interior_support`, `weighted_kmeans_lab`, parallel `refine_edge_labels_mrf`, multi-pass `absorb_spatial_fringes_and_refine_fills`
    geometry/
      mod.rs                Geometry module exports
      topology.rs           `build_region_map`, `prune_small_regions`, `extract_mask_loops`, `extract_planar_arcs`
      smooth.rs             `smooth_boundary_chain`, `compute_straight_corridor`, `adjust_vertex_quadratic`
      circle.rs             Taubin algebraic `detect_circle`, 2nd-moment `detect_ellipse`, 4-cubic Bezier emission
      curve_fit.rs          `fit_polygon_curves`, `simplify_noisy_straight_runs_tls`, `try_fit_clean_polygon`, Schneider `fit_cubic_subchain`, `straighten_chain`
      centerline.rs         Felzenszwalb O(w*h) EDT, `guo_hall_thinning`, `prune_spurs`, `trace_centerline_mask`
    render/
      mod.rs                Render module exports
      stack.rs              Layer assembly (`Overlap`, `Merge`, `NoOverlap`, `Single`, `StrokedSingle`, `Border`, `Contour`, `Centerline`), `trace_mask_region_to_paths`, `fit_layer_gradients`, `build_mesh_gradient_layers`, PBN, circle extraction
      svg.rs                `chains_to_path_data` (10x relative `M/m/l/c/z`), `render_svg_document_with_options`, XML defs/masks/filters/xray
  tests/
    common/mod.rs           Shared test image generators, stage-by-stage inspector, pixel/visual metrics, RSS probe
    unit.rs                 Unit-level module invariants
    integration.rs          Cross-module stage and algorithm mode tests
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
