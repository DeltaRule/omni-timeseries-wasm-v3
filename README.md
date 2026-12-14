# omni-timeseries-wasm-v3

Time series analyser in rust wasm

Minimal WASM crate scaffold (`src/lib.rs`, exporting `crate_version`) so the
build pipeline can be verified end-to-end before the time-series API lands.

## Docker

Pinned multi-stage `Dockerfile`: Rust + wasm-pack builder stage, separate
Python verification target (SciPy/statsmodels/scikit-learn), and a minimal
non-root runtime image.

```sh
docker build -t time-series-wasm-v3:0.1.0 .          # runtime image (default)
docker build --target verify -t time-series-wasm-v3-verify:0.1.0 .
docker run --rm time-series-wasm-v3:0.1.0            # list pkg + .wasm checksum
docker run --rm time-series-wasm-v3-verify:0.1.0     # Python stack + artefact smoke check
```

See [DOCKER.md](DOCKER.md) for all build/run/test commands, pinned
versions, and recorded image sizes.

## Native build/test

```sh
cargo test --locked
wasm-pack test --node
wasm-pack build --release --locked --target web
python3 -m pytest verification/test_dockerfile.py -q
```
