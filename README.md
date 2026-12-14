# omni-timeseries-wasm-v3

Time series analyser in rust wasm

Rust/WASM crate scaffold (`src/lib.rs`): a small typed `wasm-bindgen`
surface over flat inputs with private internal types and `Result` (never a
panic/abort) at the boundary, so the build/test pipeline is verified
end-to-end (Rust -> WASM -> JS call) before the real time-series API lands
in follow-up tickets. The only runtime dependency is
`wasm-bindgen = "=0.2.130"` — no heavy dependencies are pulled in.

## Exported API (placeholder surface)

`[lib] crate-type = ["cdylib", "rlib"]` in `Cargo.toml`: `wasm-pack` builds
the `cdylib` for WebAssembly while native unit tests keep working through
the `rlib`.

| Export | Rust signature | JS view (`pkg/*.d.ts`) |
| --- | --- | --- |
| `crate_version` | `fn() -> String` | `(): string` |
| `placeholder_summary` | `fn(&[i64], &[f64], &str) -> Result<String, JsValue>` | `(timestamps_ms: BigInt64Array \| bigint[], values: Float64Array \| number[], options: string): string` |
| `placeholder_mean` | `fn(Vec<f64>) -> Result<f64, JsValue>` | `(values: Float64Array \| number[]): number` |
| `placeholder_count_in_window` | `fn(&[i64], i64, i64) -> Result<u32, JsValue>` | `(timestamps_ms: BigInt64Array \| bigint[], start_ms: bigint, end_ms: bigint): number` |

Contract of the placeholder exports:

- Timestamps are UTC epoch milliseconds (`i64`). In JS that is `bigint`
  (`1700000000000n`) or a `BigInt64Array`; plain JS numbers throw before
  entering WASM. Values are `f64` (`number[]` / `Float64Array`).
  `wasm-bindgen` copies slices into WASM linear memory (`Vec<f64>` also
  allocates an owned buffer here).
- `placeholder_summary` options (`&str`, trimmed, case-sensitive): `""` or
  `"summary"` -> `count=..;start_ms=..;end_ms=..;mean=..;min=..;max=..`;
  `"mean"` -> `mean=..` only. Unknown options are an error.
- `placeholder_count_in_window` is half-open `[start_ms, end_ms)`: a
  sample exactly at `end_ms` belongs to the next window.
- Validation (all returned as catchable JS errors, never panics/aborts):
  non-empty input, timestamps/values same length, timestamps strictly
  increasing (duplicates are an error), finite values, `start_ms < end_ms`
  for windows, and a finite (non-overflowed) sum for means/summaries.
- Internal types (`SeriesError`, `SeriesSummary`, option parsing) are
  private and never appear in the generated `.d.ts`; callers only see
  flat inputs and `Result`.

### JS call example (Rust -> WASM -> JS)

```sh
wasm-pack build --release --locked --target nodejs --out-dir pkg
node examples/node_placeholder.cjs
```

`examples/node_placeholder.cjs` calls every export from Node, including a
caught empty-input error after which execution continues — proving
fallible operations return `Result` at the boundary instead of aborting.
(The `--target web` package built for Docker instead needs the ESM
`init()` loader; see generated `pkg/time_series_wasm_v3.d.ts` types.)

### Release artefact size

Measured 2026-12-14 with the pinned toolchain (Rust 1.100.1,
wasm-pack 0.15.1, `wasm-bindgen 0.2.130`):

```sh
wasm-pack build --release --locked --target web   # and --target nodejs
ls -lh pkg/*.wasm && sha256sum pkg/*.wasm
```

`time_series_wasm_v3_bg.wasm` is **53,703 bytes** (SHA-256
`e19a3b1172c07a362bf2b0d00192806ea675da5faf9d3510d9295bbfa18d48b9`; the
wasm binary is identical for the `web` and `nodejs` targets). The
`crate_version`-only scaffold was 13,747 bytes; the increase is the
placeholder string formatting/error messages in `src/lib.rs`, with still
only the single `wasm-bindgen` dependency. Re-record this figure (and
`DOCKER.md`) whenever the exports or pins change.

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

Native (through the `rlib`) and WASM-under-Node pipelines — both must
pass; the native tests cover the private logic directly, the
`wasm-pack test --node` tests (`#[wasm_bindgen_test]`) cover the exported
boundary inside WASM:

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
wasm-pack test --node
wasm-pack build --release --locked --target web
wasm-pack build --release --locked --target nodejs --out-dir pkg
node examples/node_placeholder.cjs   # Rust -> WASM -> JS end-to-end call
python3 -m pytest verification/ -q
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
