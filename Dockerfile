# syntax=docker/dockerfile:1.17@sha256:38387523653efa0039f8e1c89bb74a30504e76ee9f565e25c9a09841f9427b05
# Pinned, reproducible multi-stage image for time-series-wasm-v3.
#
# Base images are pinned by exact version tag AND digest (multi-arch index
# digest, verified against Docker Hub on 2026-12-14). To update a pin, change
# the tag and digest together, rebuild every target, and re-record the image
# sizes in DOCKER.md. See DOCKER.md for build/run/test commands.
#
# Stages:
#   wasm-builder   Rust 1.100.1 + wasm-pack 0.15.1: builds the WASM crate
#   python-verify  CPython 3.13.5 + pinned SciPy/statsmodels/scikit-learn
#                  verification stack (separate target, not in the runtime)
#   verify         python-verify + built WASM package + smoke check
#   runtime        (default) minimal Debian, non-root, WASM package only

# --------------------------------------------------------------------------
# Stage 1: build the WebAssembly crate.
# --------------------------------------------------------------------------
FROM rust:1.100.1-slim-bookworm@sha256:e7e97f5b70b6b2ddad4aa07a235d2cf56863618ea254483aebf9e93fbac6f3bc AS wasm-builder

ARG WASM_PACK_VERSION=0.15.1

ENV CARGO_INCREMENTAL=0 \
    CARGO_TERM_COLOR=never

WORKDIR /src

# Build tools needed to compile wasm-pack itself (openssl-sys via its
# dependency tree). wasm-pack fetches its pinned wasm-bindgen CLI (matching
# Cargo.lock) and binaryen/wasm-opt at build time; none of the builder
# toolchain reaches the runtime image.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        libssl-dev \
        pkg-config \
 && rm -rf /var/lib/apt/lists/*

RUN rustup target add wasm32-unknown-unknown \
 && cargo install --locked wasm-pack --version "${WASM_PACK_VERSION}"

# Fetch/resolve dependencies from the manifests as their own layer, using a
# stub lib so this cache survives source-only changes. Cargo.lock is committed
# and every Rust dependency is applied with --locked.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src \
 && : > src/lib.rs \
 && cargo fetch --locked --target wasm32-unknown-unknown

# Copy the crate source, licence files, and the static browser demo
# (demo/). If the crate later gains a build script or other assets outside
# src/, extend these COPYs (and .dockerignore) accordingly.
COPY src ./src
COPY demo ./demo
COPY LICENSE NOTICE ./

# Release artifact. Record its size after building (rust-wasm skill check):
# in the scaffold this is a 65,761-byte .wasm file; see DOCKER.md/README.md.
# The demo page is copied next to the WASM package so /out/pkg (and the
# exported runtime artefact) can be served as-is; LICENSE (crate MIT
# licence) and NOTICE (bundled-dataset attributions) travel with it so
# downstream recipients of the runtime image receive the licence terms;
# see demo/build.sh.
RUN wasm-pack build --release --locked --target web --out-dir /out/pkg \
 && cp demo/index.html demo/styles.css demo/demo.js demo/air_passengers.csv /out/pkg/ \
 && cp LICENSE NOTICE /out/pkg/ \
 && ls -lh /out/pkg \
 && sha256sum /out/pkg/*.wasm

# --------------------------------------------------------------------------
# Stage 2: Python verification environment (separate target).
# For the later SciPy/statsmodels/scikit-learn verification harness. It is
# deliberately NOT part of the default runtime image: build it explicitly
# with `docker build --target verify ...`.
# --------------------------------------------------------------------------
FROM python:3.13.5-slim-bookworm@sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419 AS python-verify

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# libgomp1 is the OpenMP runtime used by the NumPy/SciPy/scikit-learn wheels.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-verification.txt ./requirements-verification.txt

# pip itself is pinned; every direct and transitive Python dependency is
# pinned in requirements-verification.txt.
RUN pip install --no-cache-dir "pip==25.1.1" \
 && pip install --no-cache-dir -r requirements-verification.txt \
 && python -c "import numpy, scipy, pandas, sklearn, statsmodels; print('verification stack OK')"

# Run the harness as a non-root user (uid/gid 10001, same as runtime).
RUN groupadd --system --gid 10001 appuser \
 && useradd --system --uid 10001 --gid appuser --home-dir /app --no-create-home appuser \
 && chown appuser:appuser /app
USER appuser

# --------------------------------------------------------------------------
# Stage 3: verification target = Python stack + built WASM package.
# Default command runs the smoke check (stack imports + artefact presence).
# --------------------------------------------------------------------------
FROM python-verify AS verify

COPY --chown=appuser:appuser verification/smoke_check.py ./verification/smoke_check.py
COPY --from=wasm-builder --chown=appuser:appuser /out/pkg ./pkg

CMD ["python", "verification/smoke_check.py", "--pkg", "/app/pkg"]

# --------------------------------------------------------------------------
# Stage 4 (default): minimal runtime. Debian slim base only, no toolchain,
# no Python; contains just the wasm-pack output, owned by a non-root user.
# --------------------------------------------------------------------------
FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS runtime

LABEL org.opencontainers.image.title="time-series-wasm-v3" \
      org.opencontainers.image.description="Time series analyser in Rust compiled to WebAssembly (wasm-pack output)" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/DeltaRule/omni-timeseries-wasm-v3"

RUN groupadd --system --gid 10001 appuser \
 && useradd --system --uid 10001 --gid appuser --home-dir /app --no-create-home appuser

WORKDIR /app

COPY --from=wasm-builder --chown=appuser:appuser /out/pkg ./pkg

USER appuser

# No server is bundled (this is a library artefact): the default command
# lists the package and prints the .wasm checksum. Export the artefact with
# `docker cp`; see DOCKER.md.
CMD ["sh", "-c", "ls -lh pkg && sha256sum pkg/*.wasm"]
