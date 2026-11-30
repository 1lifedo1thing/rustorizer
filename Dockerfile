FROM rust:1-bookworm AS builder
WORKDIR /app

COPY Cargo.toml Cargo.lock ./
COPY engine engine
COPY services services
COPY web web

RUN cargo build --release --workspace --locked

FROM debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/vector-api /usr/local/bin/vector-api
COPY --from=builder /app/target/release/rustorizer /usr/local/bin/rustorizer

ENV VECTOR_API_BIND=0.0.0.0:8080
EXPOSE 8080

CMD ["vector-api"]
