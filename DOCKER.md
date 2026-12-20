# Docker image for time-series-wasm-v3

A pinned, reproducible, multi-stage `Dockerfile` (repo root) builds the
Rust/WASM crate with `wasm-pack`, provides a separate Python target for the
later SciPy/statsmodels/scikit-learn verification harness, and ships a
minimal non-root runtime image containing only the built WASM package.
No CI/CD test pipeline is used; all commands below are run
manually/locally. (The sole GitHub Actions workflow,
`.github/workflows/pages.yml`, builds `site/` via `site/build.sh` —
site-test-gated — and deploys it to GitHub Pages.)

## Stages and targets

| Stage | Base | Contents | Use |
| --- | --- | --- | --- |
| `wasm-builder` | `rust:1.100.1-slim-bookworm` | Rust 1.100.1, `wasm32-unknown-unknown` target, wasm-pack 0.15.1; runs `wasm-pack build --release` into `/out/pkg` and copies the static browser demo (`demo/`) plus `LICENSE`/`NOTICE` next to the WASM package | Builds the WASM crate + demo page |
| `python-verify` | `python:3.13.5-slim-bookworm` | CPython 3.13.5, pip 25.1.1, fully pinned stack from `requirements-verification.txt` (NumPy, SciPy, pandas, scikit-learn, statsmodels, arch, …), `libgomp1`, non-root user | Separate target: environment for the later verification harness |
| `verify` | `python-verify` + WASM pkg | `python-verify` plus the `wasm-pack` output and `verification/smoke_check.py` | `docker run` executes the smoke check by default |
| `runtime` (default) | `debian:bookworm-slim` | No toolchain, no Python, no packages installed; the `wasm-pack` output under `/app/pkg`, owned by non-root `appuser` (uid/gid 10001) | The deliverable image |

## Pinned versions

Every base image is pinned by **version tag and digest** (multi-arch index
digest, so `--platform` still works), every Rust dependency by the committed
`Cargo.lock` (`--locked` everywhere; `wasm-bindgen =0.2.130`,
`wasm-bindgen-test =0.3.80` — the test crate's version stream diverged and
0.3.80 depends on `wasm-bindgen =0.2.130` exactly), and every Python
dependency, direct and transitive, in `requirements-verification.txt`.
The Rust toolchain is additionally pinned in `rust-toolchain.toml`
(channel 1.100.1, `wasm32-unknown-unknown` target).

Digests below were verified against Docker Hub on 2026-12-14.

| Image | Pin |
| --- | --- |
| `rust:1.100.1-slim-bookworm` | `sha256:e7e97f5b70b6b2ddad4aa07a235d2cf56863618ea254483aebf9e93fbac6f3bc` |
| `python:3.13.5-slim-bookworm` | `sha256:4c2cf9917bd1cbacc5e9b07320025bdb7cdf2df7b0ceaccb55e9dd7e30987419` |
| `debian:bookworm-slim` | `sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e` |
| wasm-pack | `0.15.1` (`cargo install --locked wasm-pack --version 0.15.1`) |
| pip | `25.1.1` |
| cargo-audit (host tool, not in image) | `0.23.0` (`cargo install --locked cargo-audit --version 0.23.0`) |
| pip-audit (host tool, not in image) | `2.10.1` (`python3 -m pip install pip-audit==2.10.1`) |
| Dockerfile frontend (`# syntax=`) | `docker/dockerfile:1.17@sha256:38387523653efa0039f8e1c89bb74a30504e76ee9f565e25c9a09841f9427b05` |

## Build

Prerequisite: Docker with BuildKit (default in current Docker).

```sh
# Default (runtime) image:
docker build -t time-series-wasm-v3:0.1.0 .

# Individual stages:
docker build --target wasm-builder  -t time-series-wasm-v3-builder:0.1.0 .
docker build --target python-verify -t time-series-wasm-v3-python:0.1.0 .
docker build --target verify        -t time-series-wasm-v3-verify:0.1.0 .

# Fully reproducible rebuild (ignore layer cache):
docker build --no-cache -t time-series-wasm-v3:0.1.0 .
```

The builder stage fetches Rust dependencies from `Cargo.toml`/`Cargo.lock`
as its own layer (stub `src/lib.rs`, `cargo fetch --locked`), then copies
`src/` and runs `wasm-pack build --release --locked --target web`,
printing the artefact sizes and SHA-256 as it goes, then copies
`demo/index.html`, `demo/styles.css`, `demo/demo.js`, and
`demo/air_passengers.csv` into `/out/pkg/` (the same copy
`demo/build.sh` makes locally), plus the repository-root `LICENSE`
(crate MIT licence) and `NOTICE` (bundled-dataset attributions) so the
exported package carries its licence terms with it, so the exported
package is servable as-is at its root. The `runtime` image also
records `org.opencontainers.image.licenses="MIT"` and
`org.opencontainers.image.source` (the canonical repository) labels.
If the crate later gains a `build.rs` or other assets outside `src/`,
extend those `COPY`s (and `.dockerignore`) accordingly.

## Run / export the artefact

The runtime image is a library artefact carrier (no server is bundled).
Its default command lists the package and prints the `.wasm` checksum:

```sh
docker run --rm time-series-wasm-v3:0.1.0
# ls -lh pkg && sha256sum pkg/*.wasm
```

Export the `wasm-pack` output to the host:

```sh
container=$(docker create time-series-wasm-v3:0.1.0)
docker cp "$container:/app/pkg" ./pkg-out
docker rm "$container"
ls -lh pkg-out/
```

The exported package also contains the browser demo at its root
(`index.html`, `demo.js`, `styles.css`, `air_passengers.csv` — see the
README "Browser demo" section) and the `LICENSE`/`NOTICE` files (see
README "Licence and dataset attribution"). Serve it and open the page:

```sh
python3 -m http.server 8000 --directory pkg-out
# then open http://localhost:8000/
```

Use the Python environment interactively (separate target):

```sh
docker run --rm -it time-series-wasm-v3-python:0.1.0 python
```

## Test

```sh
# Rust: native unit test (through the rlib crate type)
cargo test --locked

# Rust: WebAssembly unit test under Node
wasm-pack test --node

# Release artefact + size check (rust-wasm skill)
wasm-pack build --release --locked --target web
ls -lh pkg/*.wasm && sha256sum pkg/*.wasm
# Both release builds + Node example + measured size/SHA-256 vs the
# record below (the local pre-push release-artefact-check hook):
python3 verification/check_release_artefact.py

# Python verification target: built artefact + pinned stack smoke check
docker build --target verify -t time-series-wasm-v3-verify:0.1.0 .
docker run --rm time-series-wasm-v3-verify:0.1.0

# Same checks without Docker (pinned stack must be installed), plus the
# static Dockerfile tests (pinning, stage layout, non-root runtime):
python3 verification/smoke_check.py --pkg pkg
python3 -m pytest verification/test_dockerfile.py -q

# Dependency-vulnerability audit over the exact pins (pinned host
# tools cargo-audit 0.23.0/pip-audit 2.10.1; network for the advisory
# databases; the pre-push cargo-audit/pip-audit hooks):
python3 verification/audit_dependencies.py

# Format / lint (host toolchain):
cargo fmt --check
cargo clippy --locked --all-targets
```

## Image and artefact sizes (recorded 2026-12-15, linux/amd64)

Recorded sizes. "Compressed" is the total size of the image layers you
pull; "uncompressed" is what `docker images` reports as `SIZE`.

| Image | Compressed | Uncompressed |
| --- | --- | --- |
| `runtime` (default, `:0.1.0`) | ≈ 28.26 MB (28,257,151 B) | ≈ 78.0 MB (77,987,840 B) |
| `verify` (`--target verify`) | ≈ 200 MB | ≈ 652 MB |
| `wasm-builder` base alone (`rust:1.100.1-slim-bookworm`, before wasm-pack/artefact layers) | 322.90 MB (322,903,844 B) | not recorded (build-only stage) |

For comparison, the release artefact measured from a native
`wasm-pack build --release --locked --target web` with the same pinned
versions (wasm-pack 0.15.1, re-measured 2026-12-19 for the
§10.17 EGARCH increment; the previous re-measure was for the
§10.9 Phillips-Perron increment; the previous re-measure was for the
§10.9 STL decomposition increment; the previous re-measure was for the
§10.2 feature-selection k/threshold and discrete-MI increment
including its review fixes; the previous re-measure was for the
§10.12 forecast-options increment including its review fix; the
previous re-measure was for the
§10.11 expanded-features increment; the previous re-measure was for the
§10.10 calendar-sine/multi-entry-selection increment; the previous
re-measure was for the
§10.9 ADF autolag/exog, KPSS, and seasonal-options increment; the
previous re-measures were for the §10.8 sample/bias-corrected
statistics and ACF/PACF variants increment, the EWMA-std West
recurrence / count-window plan fix on the §10.7 increment, the §10.7
count-window/EWMA rolling increment, the §10.6
validation-precedence alignment, the missing-data increment,
and for the explicit-import expansion that removed the
non-test lib's wildcard imports — see `README.md` "Exported API"):
`time_series_wasm_v3_bg.wasm` is **894,180 bytes** (SHA-256
`9f220eab423929540ba552da7e57caac993a0a16a3c22248834b9318e81938f9`).
The local pre-push `release-artefact-check` hook
(`python3 verification/check_release_artefact.py`) re-measures this
record on every push: it builds the release `--target nodejs` and
`--target web` packages, runs `node examples/node_placeholder.cjs`
against the nodejs build, copies the demo assets into the scratch web
build and runs the offline browser-glue harness against it
(`node --test demo/demo.web.test.mjs`; Node >= 20 stdlib only, minimal
DOM, no network — see `demo/web-glue-harness.mjs` and the README
"Browser demo" section), and fails if either built `.wasm` differs
from the size/SHA-256 recorded here and in `README.md` — so when the
artefact legitimately changes, re-record the measured values in
both documents in the same change (like the parity report).
The earlier `crate_version`-only scaffold measured 13,747 bytes, the
placeholder-only surface 53,703 bytes, and the data-contract surface
65,761 bytes; the analytics code (descriptive moments, ACF/PACF, ADF
QR solve and the Phillips-Perron correction with the MacKinnon
tables, seasonal decomposition), the
feature code (lag/rolling features, direct DFT + Bluestein FFT,
selection scores including the Kraskov MI estimator, work-budget
checks), the prediction code
(seasonal-naive, exponential-smoothing recursions with the
Nelder-Mead optimiser, OLS AR(p)), the missing-data code
(NaN-as-missing fills and interpolation kinds including the
not-a-knot cubic spline), and the count-window/EWMA rolling code
(observation-count trailing/centred/forward windows and EWMA
mean/std) and the §10.20 VARMAX multivariate Kalman MLE
(`src/varmax.rs`) account for the latest increases.
(The image-size table above predates the prediction exports and the
browser-demo copy into `pkg/`; the shipped `.wasm` itself grows by
~70 KB for the prediction code and the demo adds only its four small
static files (plus the small `LICENSE`/`NOTICE` files) beside it, far
below the table's MB rounding — re-record
on a Docker host per the commands below.)

How these were recorded: the authoring environment for this change has no
Docker daemon (unprivileged sandbox, no container runtime socket), so the
stages were verified natively with the pinned toolchains (Rust 1.100.1,
wasm-pack 0.15.1, CPython 3.13.5 with the exact pinned Python stack), and
image sizes were computed from the Docker Hub registry manifests for the
pinned digests (amd64 layer sizes; base layer tar sizes measured by
streaming the layers) plus the measured `pkg/` layer tar (40,960 B tar /
9,191 B gzipped) and, for `verify`, a measured local install of the pinned
Python stack (531,363,840 B tar / 157,014,598 B gzipped, plus ~1 MB for the
`packaging` package pinned after a clean-venv install check). Small metadata
layers (e.g. creating the `appuser` account, apt's `libgomp1`) are excluded
and may add a few MB.

2026-12-15 re-record (Python stack bump only; base images and the Rust
artefact are unchanged, so the `runtime`/`wasm-builder` rows stand):
clean `pip install --no-compile --target` installs of the old and new
pinned stacks measured 402,964,480 B tar / 113,381,270 B gzipped (old)
vs 398,028,800 B tar / 110,909,258 B gzipped (new) — a delta of
−4,935,680 B tar / −2,472,012 B gzipped was applied to the previously
recorded `verify` row (≈202 MB / ≈657 MB → ≈200 MB / ≈652 MB). The
new stack was verified by installing `requirements-verification.txt`
from scratch into a clean target (34 exact pins) and running the full
verification suite against it natively (see
`docs/verification-harness.md`); confirm the absolute `verify` size on
a Docker host with the commands below when one is available:

```sh
docker build -t time-series-wasm-v3:0.1.0 .
docker images time-series-wasm-v3:0.1.0 --format '{{.Repository}}:{{.Tag}} {{.Size}}'
docker build --target verify -t time-series-wasm-v3-verify:0.1.0 .
docker images time-series-wasm-v3-verify:0.1.0 --format '{{.Repository}}:{{.Tag}} {{.Size}}'
docker run --rm time-series-wasm-v3:0.1.0   # lists pkg + .wasm SHA-256
```

Then update the table above (and the date) with the measured values.

## Updating pins

1. Base images: look up the new tag's digest on Docker Hub, update tag
   **and** digest together in the `Dockerfile`, rebuild every target.
2. Rust: bump versions in `Cargo.toml`, run `cargo update -w`, commit the
   new `Cargo.lock`; keep `rust-toolchain.toml` in sync with the Rust base
   image version and re-check the release artefact size — re-record the
   measured size/SHA-256 in this file and `README.md` in the same change
   (the pre-push `release-artefact-check` hook fails until they match
   the built artefact; its message prints the measured values).
3. Python: install the new direct versions into a CPython 3.13 venv, run
   `pip freeze` into `requirements-verification.txt`, rebuild `--target verify`.
4. Re-record the image-size table above.
5. Audit the new pins before committing the bump:
   `python3 verification/audit_dependencies.py` (pinned host tools;
   remediate by bumping, or record a reasoned allowlist entry in
   `verification/dependency_audit_allowlist.json` — see README.md
   "Dependency vulnerability audit (local only)").
6. Re-run the test commands above, including
   `python3 -m pytest verification/test_dockerfile.py -q`

## Notes

- `.dockerignore` excludes `.git`, `.omni`, `target/`, local `pkg/`
  output, Python caches and local environments from the build context.
  Paths the `Dockerfile` copies must never be added to it.
- The runtime image runs as `appuser` (uid/gid 10001) and installs no
  packages; `verify`/`python-verify` likewise run as `appuser`.
  `docker cp` (above) is the supported way to export the artefact.
- Size figures are for `linux/amd64`; other architectures differ.
- `.omni/worker/Dockerfile` is harness infrastructure for the agent
  worker image and is unrelated to this project image; do not merge the two.
