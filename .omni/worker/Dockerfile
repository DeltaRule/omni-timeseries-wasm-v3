FROM omni-worker:latest
# Project worker image for a Rust/WebAssembly time-series library that is
# verified against SciPy, statsmodels and scikit-learn on real time-series data.
# System build tools are installed below at image-build time.

# nodejs (>= 18) runs `wasm-pack test --node`, examples/node_placeholder.cjs
# and `node --test demo/demo.test.mjs`; libgomp1 is the OpenMP runtime used
# by the NumPy/SciPy/scikit-learn wheels (as in the project Dockerfile).
USER root
RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev clang libclang-dev cmake binaryen ca-certificates curl git jq ripgrep unzip libgomp1 nodejs python3 python3-pip python3-venv && rm -rf /var/lib/apt/lists/*
USER worker

ENV HOME="/home/worker" PATH="/home/worker/.cargo/bin:/home/worker/.local/bin:$PATH" CARGO_HOME="/home/worker/.cargo" RUSTUP_HOME="/home/worker/.rustup" PYTHONPATH="/home/worker/.local/lib/python3.13/site-packages"

# Python verification stack (SciPy / statsmodels / scikit-learn and friends),
# plus the local-only lint/format tooling pinned in .pre-commit-config.yaml
# (ruff v0.17.7; pre-commit at its minimum supported version 4.0.0), plus
# pip-audit pinned in verification/audit_dependencies.py (2.10.1).
RUN pip install --no-cache-dir --break-system-packages --user numpy==2.5.5 scipy==1.18.1 pandas==3.1.2 scikit-learn==1.10.0 statsmodels==0.15.0 matplotlib==3.11.2 requests==2.34.2 pytest==9.2.0 ruff==0.17.7 pre-commit==4.0.0 pip-audit==2.10.1

# Rust toolchain with the WebAssembly target, plus formatting/lint components.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.100.1 --profile minimal --no-modify-path && /home/worker/.cargo/bin/rustup target add wasm32-unknown-unknown && /home/worker/.cargo/bin/rustup component add clippy rustfmt

# WebAssembly packaging tools for building and testing the crate in a browser/Node,
# plus cargo-audit pinned in verification/audit_dependencies.py (0.23.0) for
# the pre-push dependency-vulnerability audit hook.
RUN cargo install --locked wasm-pack --version 0.15.1 && cargo install --locked wasm-bindgen-cli --version 0.2.130 && cargo install --locked cargo-audit --version 0.23.0

USER worker
