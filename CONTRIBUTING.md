# Contributing to Rustorizer

Contributions, bug reports, and quality benchmarks are welcome.

## Development Setup

```bash
git clone https://github.com/dqev/rustorizer.git
cd rustorizer
cargo test --workspace
cargo run -p vector-cli --bin rustorizer -- --benchmark-suite
```

## Layout

- `engine/`: Core vector library (`vector-core`)
- `services/api/`: HTTP service (`vector-api`)
- `services/cli/`: CLI binary (`rustorizer`, `vector-cli`)
- `web/`: Static landing website and studio workbench

## Pull Request Checklist

1. Run `cargo test --workspace` and make sure all tests pass.
2. Run `./target/release/rustorizer --benchmark-suite` and confirm no quality regressions.
3. Add tests in `engine/tests/` or `services/api/tests/` for fixes and new stages.
4. Keep formatting clean with `cargo fmt`.
