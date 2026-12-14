# omni-timeseries-wasm-v3

Time series analyser in rust wasm

Minimal WASM crate scaffold (`src/lib.rs`, exporting `crate_version`) so the
build pipeline can be verified end-to-end before the time-series API lands.

Agent skills for this project (found via `omni-skill-search`, with the
re-search procedure for future topics) are recorded in
[docs/project-skills.md](docs/project-skills.md).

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

## Pre-commit (local only)

`.pre-commit-config.yaml` runs local git hooks only. This is
explicitly not CI/CD: there is no GitHub Actions workflow (or other
hosted pipeline) in this repository, and nothing runs these checks
anywhere except a developer's own machine.

Install once per clone (requires Python/pip, plus the host Rust
toolchain from `rust-toolchain.toml` for the cargo hooks):

```sh
pip install pre-commit   # or your usual pre-commit installer (pipx, uv, ...)
pre-commit install       # installs the pre-commit and pre-push hook types
pre-commit run --all-files
```

Fast hooks run on every commit (stage `pre-commit`), so a normal
commit stays quick:

| Hook | Check |
| --- | --- |
| `trailing-whitespace`, `end-of-file-fixer` | no trailing whitespace; files end with a newline (plus `check-yaml` / `check-toml` syntax) |
| `cargo-fmt` | `cargo fmt --all --check` |
| `cargo-clippy` | `cargo clippy --all-targets -- -D warnings` |
| `cargo-test` | `cargo test` (native tests) |
| `ruff-check`, `ruff-format` | Python lint (with `--fix`) and format for `verification/`, configured in `pyproject.toml` (`[tool.ruff]`, target `py313`) |

Some hooks fix files in place (`trailing-whitespace`,
`end-of-file-fixer`, `ruff-check --fix`, `ruff-format`); when one
modifies a file it fails that commit — review the change,
`git add` it, and commit again.

Slow hooks run only before a push (stage `pre-push`), never on a
plain commit, so WASM/Python parity work does not slow down `git
commit`. They need `wasm-pack`, Node, and the Python verification
stack installed (see `DOCKER.md`):

```sh
pre-commit run --hook-stage pre-push --all-files
# or a single slow hook (the stage flag is required: a plain
# `pre-commit run wasm-pack-test` looks in the default commit stage):
pre-commit run --hook-stage pre-push wasm-pack-test --all-files
```

| Hook | Check |
| --- | --- |
| `wasm-pack-test` | `wasm-pack test --node` |
| `verification-pytest` | `python3 -m pytest verification/ -q` (the future WASM/Python parity harness extends this hook) |

Remote hook repositories (`pre-commit-hooks`, `ruff-pre-commit`) are
pinned to exact versions in the config; bump them with
`pre-commit autoupdate`, then re-run `pre-commit run --all-files`
(and the pre-push stage) before committing the bump. Ruff is pinned
there, not in `requirements-verification.txt`: it is a local
development tool, not part of the verification runtime stack.
