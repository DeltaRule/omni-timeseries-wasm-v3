FROM omni-worker:latest
# Project worker image for a Rust/WebAssembly time-series library that is
# verified against SciPy, statsmodels and scikit-learn on real time-series data.
# System build tools are installed below at image-build time.

USER root
RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev clang libclang-dev cmake binaryen ca-certificates curl git jq ripgrep unzip python3 python3-pip python3-venv && rm -rf /var/lib/apt/lists/*
USER worker

ENV HOME="/home/worker" PATH="/home/worker/.cargo/bin:/home/worker/.local/bin:$PATH" CARGO_HOME="/home/worker/.cargo" RUSTUP_HOME="/home/worker/.rustup" PYTHONPATH="/home/worker/.local/lib/python3.13/site-packages"

# Python verification stack (SciPy / statsmodels / scikit-learn and friends).
RUN pip install --no-cache-dir --break-system-packages --user numpy==2.2.6 scipy==1.15.3 pandas==2.3.1 scikit-learn==1.7.0 statsmodels==0.14.5 matplotlib==3.10.3 requests==2.32.4 pytest==8.4.1

# Rust toolchain with the WebAssembly target, plus formatting/lint components.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.100.1 --profile minimal --no-modify-path && /home/worker/.cargo/bin/rustup target add wasm32-unknown-unknown && /home/worker/.cargo/bin/rustup component add clippy rustfmt

# WebAssembly packaging tools for building and testing the crate in a browser/Node.
RUN cargo install --locked wasm-pack --version 0.15.1 && cargo install --locked wasm-bindgen-cli --version 0.2.130

USER worker
