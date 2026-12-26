FROM omni-worker:latest
# Project worker image for a Rust/WebAssembly time-series library that is
# verified against SciPy, statsmodels and scikit-learn on real time-series data.
# System build tools are installed below at image-build time.

# System build tools and libraries: build-essential/pkg-config/cmake/clang
# for native compilation (openssl-sys, etc.); libssl-dev for TLS;
# binaryen for wasm-opt; libgomp1 for NumPy/SciPy/scikit-learn wheels;
# python3/python3-pip/python3-venv for the verification harness;
# curl/git/jq/ripgrep/unzip/ca-certificates/gnupg for fetching and tooling.
USER root
RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends build-essential pkg-config libssl-dev clang libclang-dev cmake binaryen ca-certificates curl git gnupg jq ripgrep unzip libgomp1 python3 python3-pip python3-venv && rm -rf /var/lib/apt/lists/*

# Node.js >= 22 (node/package.json engines requires >=22) runs
# `wasm-pack test --node`, examples/node_placeholder.cjs,
# `node --test demo/demo.test.mjs`, the node/ package tests/CLI,
# and the JS build checks in site/. npm (bundled with the NodeSource
# nodejs package) runs `npm ci`/`npm test`/`npm run build` for site/
# in site/build.sh and the site-build pre-commit hook.
ARG NODE_MAJOR=22
RUN curl -fsSL https://deb.nodesource.com/setup_${NODE_MAJOR}.x | bash - && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends nodejs && rm -rf /var/lib/apt/lists/*

# Playwright Chromium for browser-based wasm/UI tests. Chromium needs OS
# libraries that are not in the base image (libnss3, libgbm1, libatk-1.0-0,
# libatk-bridge2.0-0, libcups2, libxkbcommon0, libxcomposite1, libxdamage1,
# libxrandr2, libpango-1.0-0, libcairo2, libasound2, ...), so
# `install --with-deps` installs them via apt as root. The browser is baked
# into the image (not downloaded per worker pod) under
# PLAYWRIGHT_BROWSERS_PATH, which the runtime/workspace also sees. The
# version must stay in sync with node/package.json (playwright devDependency).
ARG PLAYWRIGHT_VERSION=1.66.1
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright
RUN npm install -g playwright@${PLAYWRIGHT_VERSION} && DEBIAN_FRONTEND=noninteractive playwright install --with-deps chromium && chmod -R a+rX /opt/ms-playwright && rm -rf /var/lib/apt/lists/* /root/.npm /root/.cache

USER worker

# /usr/bin is placed ahead of the base image's mise shims so `python3`/`pip`
# resolve to Debian trixie's CPython 3.13.5 + pip 25.1.1 -- exactly the
# interpreter and pip the project Dockerfile pins for the verification
# stack (the mise-managed Python is 3.12 and carries none of the pinned
# packages). The --user install below then lands in the 3.13 user site,
# which PYTHONPATH also names explicitly.
ENV HOME="/home/worker" PATH="/home/worker/.cargo/bin:/home/worker/.local/bin:/usr/local/bin:/usr/bin:/home/worker/.rustup/toolchains/1.100.1-x86_64-unknown-linux-gnu/lib/rustlib/x86_64-unknown-linux-gnu/bin:$PATH" CARGO_HOME="/home/worker/.cargo" RUSTUP_HOME="/home/worker/.rustup" PYTHONPATH="/home/worker/.local/lib/python3.13/site-packages" NODE_PATH="/usr/lib/node_modules:/usr/local/lib/node_modules"

# Python verification stack (SciPy / statsmodels / scikit-learn and friends),
# pinned exactly as in requirements-verification.txt (direct and transitive
# dependencies alike, so this image carries the same versions as the
# project verify image -- notably wrapt==2.5.2, not the 2.6.0.dev1
# prerelease formulaic's specifier otherwise resolves to on Python 3.13),
# plus the local-only lint/format tooling pinned in .pre-commit-config.yaml
# (ruff v0.17.7; pre-commit at its minimum supported version 4.0.0), plus
# pip-audit pinned in verification/audit_dependencies.py (2.10.1), plus
# coverage.py pinned in verification/python_coverage_audit.py (7.18.0; the
# dev-only host tool for the manual Python coverage audit, deliberately not
# in requirements-verification.txt or the project verify image), plus
# mypy pinned in .pre-commit-config.yaml (mirrors-mypy rev v1.18.2, i.e.
# mypy==1.18.2, for `python3 -m mypy verification/`; likewise the dev-only
# host type checker, deliberately not in requirements-verification.txt or
# the project verify image).
RUN python3 -m pip install --no-cache-dir --break-system-packages --user arch==9.0.0 certifi==2026.11.20 charset-normalizer==3.5.3 cloudpickle==3.1.3 contourpy==1.4.0 cycler==0.12.1 fonttools==4.69.1 formulaic==1.2.2 idna==3.22 iniconfig==2.3.1 interface_meta==2.0.1 joblib==1.6.0 kiwisolver==1.5.1 matplotlib==3.11.2 narwhals==2.31.0 numpy==2.5.5 packaging==26.4 pandas==3.1.2 patsy==1.0.3 pillow==13.0.0 pip==25.1.1 pluggy==1.7.0 Pygments==2.21.0 pyparsing==3.3.3 pytest==9.2.0 python-dateutil==4.0.0 requests==2.34.2 scikit-learn==1.10.0 scipy==1.18.1 statsmodels==0.15.0 threadpoolctl==3.8.0 typing_extensions==4.16.0 tzdata==2026.6 urllib3==2.8.0 wrapt==2.5.2 ruff==0.17.7 pre-commit==4.0.0 pip-audit==2.10.1 coverage==7.18.0 mypy==1.18.2 && python3 -c "import numpy, scipy, pandas, sklearn, statsmodels; print('verification stack OK')"

# Rust toolchain with the WebAssembly target, plus formatting/lint
# components and llvm-tools-preview (llvm-profdata/llvm-cov for the manual
# Rust coverage audit in verification/coverage_audit.py).
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.100.1 --profile minimal --no-modify-path && /home/worker/.cargo/bin/rustup target add wasm32-unknown-unknown && /home/worker/.cargo/bin/rustup component add clippy rustfmt llvm-tools-preview

# WebAssembly packaging tools for building and testing the crate in a browser/Node,
# plus cargo-audit pinned in verification/audit_dependencies.py (0.23.0) for
# the pre-push dependency-vulnerability audit hook.
RUN cargo install --locked wasm-pack --version 0.15.1 && cargo install --locked wasm-bindgen-cli --version 0.2.130 && cargo install --locked cargo-audit --version 0.23.0

USER worker
