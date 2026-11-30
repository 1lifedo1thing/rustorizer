# Contributing to Rustorizer

Contributions, bug reports, and SVG quality benchmarks are welcome!

## Development Setup

```bash
git clone https://github.com/dqev/rustorizer.git
cd rustorizer
cargo test --workspace
cargo run -p vector-cli --bin rustorizer -- --benchmark-suite
```

## Pull Request Checklist

1. Run `cargo test --workspace` and ensure all tests pass.
2. Run `./target/release/rustorizer --benchmark-suite` (release build) and verify no quality/RMSE regressions across the benchmark suite.
3. Add unit or integration tests in `crates/vector-core/tests/` or `crates/vector-api/tests/` for bug fixes or new vectorization stages.
4. Keep changes focused and formatted cleanly with `cargo fmt`.
