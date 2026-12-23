# omni-timeseries-wasm-v3

Time series analyser in rust wasm

Rust/WASM crate (`src/lib.rs` re-exporting the `src/ffi.rs` wrappers over
focused internal modules in `src/*.rs`): a small typed `wasm-bindgen`
surface over flat inputs with private internal types and `Result` (never a panic/abort)
at the boundary. The placeholder exports prove the end-to-end pipeline
(Rust -> WASM -> JS call), the core time-series data contract
([`docs/data-contract.md`](docs/data-contract.md)) defines the validated
axis, gap/duplicate policy, and rolling/resampling primitives, the
analytics exports (descriptive statistics, rolling std, ACF/PACF, ADF
(with autolag/exog options), KPSS, Phillips-Perron, ARCH-LM, GARCH(1,1),
GJR-GARCH(1,1) and EGARCH(1,1) volatility, Granger causality, seasonal
decomposition (with one-sided/extrapolation/period-inference options)) build on
that contract, the feature exports
(past-only lag features, rolling feature rows, differencing, dominant
FFT period/power, univariate feature selection, multi-entry feature
selection ranking every other column against a chosen main column,
the calendar-sine candidate series, and the §10.11 expanded
features — non-contiguous lag/lead matrices, zone-local
calendar/time features, fit-on-train scaling/one-hot encoding,
caller-selected rolling columns, and Welch/spectrogram/windowed
spectral exports with pinned PSD scaling, normalised power and
dominant-bin phase) extend it, and the
prediction exports (seasonal-naive, simple exponential smoothing,
Holt linear trend, Holt-Winters additive/multiplicative, OLS
AR(p), the Theta method, and ETS model selection with prediction
intervals), and the VAR exports (multivariate VAR(p) by
equation-wise OLS with intercept/exog, AIC/BIC/HQIC/FPE order
selection, multi-step forecasts, and orthogonalised impulse
responses / forecast-error variance decompositions — contract
§10.15), and the Johansen cointegration rank test with trace /
maximum-eigenvalue statistics and MacKinnon critical values
(`johansen_cointegration_series`; contract §10.18), and the VECM
exports (two-step reduced-rank fitting returning beta/alpha/Gamma/
sigma_u and information criteria, plus level forecasts; contract
§10.19), and the VARMAX exports (multivariate Kalman-filter maximum
likelihood of a stationary VARMAX(p, q) with a trend and exogenous
regressors, returning parameters/standard errors/criteria, and
step-major forecasts with an explicit future-exog path and optional
prediction intervals; contract §10.20), and the
calendar/frequency exports (deterministic frequency
inference with an irregular-axis error, the regular-grid gate, ISO
date-time parsing/formatting in explicit zones with DST rules for
`UTC`/fixed offsets/`America/New_York`/`Europe/London`,
business-day grids, and resampling onto an inferred grid), and the
sorting/deduplication/multi-series exports (stable sort, stated-policy
deduplication, concat, merge/join, and exact-match alignment onto an
explicit or inferred grid — contract §10.5), and the missing-data
exports (opt-in NaN-as-missing forward/back/zero-fill imputation,
dense interpolation, and grid upsampling in linear/nearest/
previous/next/not-a-knot-cubic-spline kinds — contract §10.6), the
count-based/EWMA rolling exports (count-window
trailing/centred/forward mean/std/features and EWMA mean/std —
contract §10.7), and the forecast-options/ARIMA-family exports
(§10.12 damped trend, log/Box-Cox transforms, internal preprocessing
and AIC/BIC order/period searches; §10.13 CSS ARIMA/SARIMA with exog
and prediction intervals, AR-with-exog, direct multi-step AR, and
Ljung-Box residual diagnostics)
complete
the verified surface — all checked against
SciPy/statsmodels/pandas/scikit-learn golden fixtures. The only runtime dependency is
`wasm-bindgen = "=0.2.130"` — no heavy dependencies are pulled in.

## Goals and non-goals

**Goals**

- A small, boundary-validated Rust/WASM (`wasm-bindgen`) time-series
  library for JavaScript callers: flat typed inputs/outputs, catchable
  `Result` errors (never a panic/abort at the boundary), and
  guaranteed-finite outputs or an error.
- One explicit data contract for every export — UTC epoch-ms axis,
  half-open windows, deterministic duplicate/gap policy, no silently
  invented data (see "Core time-series data contract" below and
  [`docs/data-contract.md`](docs/data-contract.md)).
- Verified parity with the Python scientific stack
  (SciPy/statsmodels/scikit-learn, plus pandas/NumPy references) on
  real-data golden fixtures, with a generated parity/tolerance report
  ([`docs/parity-report.md`](docs/parity-report.md)) instead of
  hand-copied numbers.
- Minimal footprint: `wasm-bindgen = "=0.2.130"` is the only runtime
  dependency; dev-dependencies (`wasm-bindgen-test`, `serde_json`)
  never reach the release artefact.

**Non-goals (explicit)**

- **No CI/CD test pipeline, by owner decision.** Checks run only
  locally: pre-commit hooks on the developer's own machine plus the
  manual commands below. Nothing runs them anywhere else. The sole
  exception is hosting, added at the owner's request: the only
  GitHub Actions workflow in this repository is
  `.github/workflows/pages.yml`, which builds `site/dist/` and
  deploys it to GitHub Pages on pushes to `main`. That deploy *is*
  gated by the site tests `site/build.sh` runs (script tests,
  real-WASM smoke, Vitest, type-check — a failure blocks the
  deploy), but it is not a general CI/test pipeline and no other
  hosted pipeline exists.
- Not a DataFrame/library clone: no labelled outputs, no general
  IANA tz database or holiday calendars (the §10.4 supported zone
  set only), no NaN-as-missing or filling inside strict exports
  (only the explicit §10.6 opt-ins), no silent
  sort/dedupe/fill (full unsupported list below and in
  [`docs/api-reference.md`](docs/api-reference.md) §5).
- No automatic model/lag/order selection, damped trend, transforms,
  or scaling inside the legacy forecast/statistic exports (the
  §10.12 forecast-options exports are the pinned opt-in; explicit
  fit-on-train matrix scaling is a §10.11 preprocessing opt-in only),
  no prediction intervals inside the legacy exports (the §10.13
  AR/ARIMA-family exports carry them), no server/CLI/file-I/O,
  streaming, or model persistence — model choices stay explicit at
  the call site.

## Quickstart

Prerequisites: the pinned Rust toolchain (`rust-toolchain.toml`,
channel 1.100.1 including the `wasm32-unknown-unknown` target) and,
for the WASM pipelines, `wasm-pack` 0.15.1 and Node >= 20 (also
required by the fast JavaScript pre-commit hook and the demo tests).
The Python verification stack is pinned in `requirements-verification.txt`
(see "Python verification harness" below); Docker pins everything
again inside the image (see [`DOCKER.md`](DOCKER.md)). The
dependency-vulnerability audit (see "Dependency vulnerability
audit (local only)" below) additionally needs the pinned host tools
`cargo-audit` 0.23.0 and `pip-audit` 2.10.1.

```sh
# Docker — runtime image carrying the built WASM package (default target)
docker build -t time-series-wasm-v3:0.1.0 .
docker run --rm time-series-wasm-v3:0.1.0            # lists pkg + .wasm checksum
docker build --target verify -t time-series-wasm-v3-verify:0.1.0 .
docker run --rm time-series-wasm-v3-verify:0.1.0     # pinned Python stack + artefact smoke check

# Native (Rust -> rlib) — unit + golden-fixture tests (1e-8 vs Python)
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings -D clippy::cast_lossless -D clippy::cast_precision_loss -D clippy::doc_markdown -D clippy::explicit_iter_loop -D clippy::float_cmp -D clippy::manual_midpoint -D clippy::many_single_char_names -D clippy::missing_const_for_fn -D clippy::missing_errors_doc -D clippy::must_use_candidate -D clippy::needless_pass_by_value -D clippy::redundant_clone -D clippy::redundant_closure -D clippy::redundant_closure_for_method_calls -D clippy::similar_names -D clippy::too_many_lines -D clippy::unreadable_literal -D clippy::wildcard_imports
cargo test --locked
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps

# WASM — build for Node and exercise every export end-to-end from JS
wasm-pack build --release --locked --target nodejs --out-dir pkg
node examples/node_placeholder.cjs
wasm-pack test --node                               # same golden cases in WASM at 1e-6

# WASM — browser package + demo (serve pkg/ over HTTP, open /)
./demo/build.sh                                     # wasm-pack --target web into pkg/ + demo files
node --test demo/demo.web.test.mjs                  # offline Node harness: real web pkg + browser glue (no browser/network)
python3 -m http.server 8000 --directory pkg

# GitHub Pages site (Vite + React + shadcn/ui + Recharts; builds site/dist/, deployed by .github/workflows/pages.yml)
./site/build.sh                                     # wasm-pack web + fixture datasets + coverage check + site tests + Vite build -> site/dist/
python3 -m http.server 8000 --directory site/dist   # serve the hostable directory, open http://localhost:8000/

# Node workflow package + CLI (dependency-free; Node >= 22; browser/Node parity tests)
(cd node && npm test)                               # node --test
(cd node && node bin/omni-timeseries-workflow.js nodes list --json)
```

Export the artefact from the runtime image with `docker cp` (see
[`DOCKER.md`](DOCKER.md)); `./demo/build.sh` produces the same
servable `pkg/` locally. The browser demo section below explains
what the page exercises.

## Documentation map

| Document | Contents |
| --- | --- |
| [`docs/api-reference.md`](docs/api-reference.md) | Full exported API reference (shapes/units/window & gap rules per export), per-function Python reference + tolerance table, real-data sources/licences, unsupported features, known deviations |
| [`docs/data-contract.md`](docs/data-contract.md) | Normative data contract: axis, windows, gap/duplicate policy, resampling/rolling rules, per-export semantics (§10), deviations research note (§11) |
| [`docs/workflow-foundation.md`](docs/workflow-foundation.md) | Workflow foundation: schema v1 and migrations, strict port types and compatibility matrix, node manifest/registry (curated + generated raw WASM nodes), multi-series dataset model, columnar codec and transferable buffers, CSV/TSV/JSON adapters |
| [`docs/parity-report.md`](docs/parity-report.md) (+ `.json`) | **Generated** parity report: max abs/rel error per function over the golden fixtures, with regeneration command |
| [`docs/coverage-report.md`](docs/coverage-report.md) (+ `coverage-baseline.json`) | Rust line- and region-coverage audit of the production `src/*.rs` modules: recorded baseline (schema 3), manual command, and triage of every uncovered non-test line and region |
| [`docs/python-coverage-report.md`](docs/python-coverage-report.md) (+ `python-coverage-baseline.json`) | Python line- and branch-coverage audit of the seven verification gate scripts (including the Docker `verify` smoke check, the JavaScript coverage audit script and the audit script itself): recorded baseline (schema 2), manual command, and triage of every uncovered line and partial branch |
| [`docs/javascript-coverage-report.md`](docs/javascript-coverage-report.md) (+ `javascript-coverage-baseline.json`) | JavaScript line- and branch-coverage audit of `demo/demo.js` and `verification/check_javascript.mjs` (Node V8 coverage union across the pure, web-glue and checker suites): recorded baseline (schema 1), manual command, and triage of every uncovered line and branch |
| [`docs/timing-report.md`](docs/timing-report.md) (+ `timing-baseline.json`) | **Generated** manual timing-baseline audit of the work-budgeted exports (median-of-5 native release + Node WASM shapes mirroring `scale_timing_report`, incl. the over-budget rejects): recorded baseline (schema 1), manual `--compare` command with generous factor-plus-floor thresholds, via `verification/timing_audit.py` + `examples/node_timing.cjs` |
| [`docs/verification-harness.md`](docs/verification-harness.md) | Golden-fixture harness: layout, pinned environment, measured prediction results, commands |
| [`docs/project-skills.md`](docs/project-skills.md) | Agent skills recorded for this project |
| [`site/README.md`](site/README.md) | GitHub Pages `site/` (Vite + React + shadcn/ui + Recharts): build into the hostable `site/dist/` directory (deployed by `.github/workflows/pages.yml`), drop-in CSV analysis with auto mode (NaN removal → feature selection → best-model prediction), all-91-function showcase, in-app offline docs/tutorials/example gallery and the site pre-commit gates |
| [`node/README.md`](node/README.md) | `omni-timeseries-workflow` npm package and CLI: shared browser/Node workflow core, `worker_threads` adapter, `run`/`watch`/`validate`/`nodes list`, programmatic API and custom node registration, exit codes and JSON logs |
| [`DOCKER.md`](DOCKER.md) | Docker stages, pins, image/artefact sizes |
| [`LICENSE`](LICENSE) | Crate licence (MIT) for the Rust/WASM code and generated package |
| [`NOTICE`](NOTICE) | Attribution for each bundled dataset (source, citation, and licence copied exactly from its fixture manifest), plus which licence covers what when redistributing `pkg/`/the Docker image |

## Core time-series data contract

Normative contract: [`docs/data-contract.md`](docs/data-contract.md).
In short: timestamps are UTC epoch milliseconds (`i64`; `bigint` in JS);
windows are half-open `[start_ms, end_ms)` (inclusive start, exclusive
end); a valid series is non-empty, strictly increasing (duplicates and
unsorted input are distinct errors; all-equal timestamps are duplicates),
and finite-valued (NaN is an error there, never a missing-sample marker);
missing samples are gaps that are reported (`largest_gap_ms`,
`count_gaps_over_ms`) but never filled by strict exports; downsampling only aggregates
observed samples per bucket (empty bucket = atomic error, never NaN);
upsampling interpolates only when called explicitly
(`upsample_series_linear`, or the §10.6 kinds), never extrapolates, and refuses to bridge a gap larger
than the caller's `max_gap_ms`; every float output is finite-checked and
every division is zero-guarded. Deviations from pandas/statsmodels
conventions (duplicate handling, NaN/empty-bucket semantics,
count-window edge omission, interpolation chaining, frequency
inference) are tabulated in
the contract document's research note.

## Exported API

`[lib] crate-type = ["cdylib", "rlib"]` in `Cargo.toml`: `wasm-pack` builds
the `cdylib` for WebAssembly while native unit tests keep working through
the `rlib`.

| Export | Rust signature | JS view (`pkg/*.d.ts`) |
| --- | --- | --- |
| `crate_version` | `fn() -> String` | `(): string` |
| `placeholder_summary` | `fn(&[i64], &[f64], &str) -> Result<String, JsValue>` | `(timestamps_ms: BigInt64Array \| bigint[], values: Float64Array \| number[], options: string): string` |
| `placeholder_mean` | `fn(Vec<f64>) -> Result<f64, JsValue>` | `(values: Float64Array \| number[]): number` |
| `placeholder_count_in_window` | `fn(&[i64], i64, i64) -> Result<u32, JsValue>` | `(timestamps_ms: BigInt64Array \| bigint[], start_ms: bigint, end_ms: bigint): number` |
| `largest_gap_ms` | `fn(&[i64]) -> Result<i64, JsValue>` | `(timestamps_ms: BigInt64Array \| bigint[]): bigint` |
| `count_gaps_over_ms` | `fn(&[i64], i64) -> Result<u32, JsValue>` | `(timestamps_ms: BigInt64Array \| bigint[], threshold_ms: bigint): number` |
| `rolling_mean_series` | `fn(&[i64], &[f64], i64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, window_ms: bigint): Float64Array` |
| `downsample_series` | `fn(&[i64], &[f64], i64, i64, i64, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, start_ms: bigint, end_ms: bigint, bucket_ms: bigint, aggregation: string): Float64Array` |
| `upsample_series_linear` | `fn(&[i64], &[f64], i64, i64, i64, i64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, grid_start_ms: bigint, grid_end_ms: bigint, grid_step_ms: bigint, max_gap_ms: bigint): Float64Array` |
| `descriptive_stats_series` | `fn(&[i64], &[f64], u32, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, ddof: number, bias_corrected: boolean): Float64Array` — `[count, sum, min, max, mean, std, skew, kurtosis_excess]` (defaults `(0, false)` = population/bias=True) |
| `rolling_std_series` | `fn(&[i64], &[f64], i64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, window_ms: bigint): Float64Array` |
| `autocorrelation_series` | `fn(&[i64], &[f64], u32, bool, bool, f64, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, max_lag: number, adjusted: boolean, fft: boolean, alpha: number, bartlett_confint: boolean): Float64Array` — lags `0..=max_lag`, plus flat `[lower, upper]` bands when `alpha > 0` |
| `partial_autocorrelation_series` | `fn(&[i64], &[f64], u32, &str, f64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, max_lag: number, method: string, alpha: number): Float64Array` — lags `0..=max_lag`, plus flat `[lower, upper]` bands when `alpha > 0` |
| `augmented_dickey_fuller_series` | `fn(&[i64], &[f64], u32, &str, &str, &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, max_lag: number, regression: string, autolag: string, exog: Float64Array \| number[], n_exog: number): Float64Array` — `[statistic, p_value, critical_1pct, critical_5pct, critical_10pct, used_lag]` (defaults `""`/`[]`/`0` = explicit lag, no exog) |
| `kpss_test_series` | `fn(&[i64], &[f64], &str, &str, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, regression: string, nlags_mode: string, nlags: number): Float64Array` — `[statistic, p_value, lags, critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]` |
| `phillips_perron_series` | `fn(&[i64], &[f64], &str, &str, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, regression: string, lags_mode: string, lags: number): Float64Array` — `[statistic, p_value, lags, critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]` |
| `zivot_andrews_test_series` | `fn(&[i64], &[f64], u32, &str, &str, f64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, max_lag: number, regression: string, autolag: string, trim: number): Float64Array` — `[statistic, p_value, critical_1pct, critical_5pct, critical_10pct, used_lag, break_index]` (break surface `"c"`/`"t"`/`"ct"`; `trim` in `[0, 1/3]`, reference default `0.15`; §10.9) |
| `arch_lm_test_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, lags: number): Float64Array` — `[lm_statistic, lm_p_value, f_statistic, f_p_value, lags]` (`lags = 0` = statsmodels default `min(10, n // 5)`; §10.17) |
| `garch_volatility_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, horizon: number): Float64Array` — `[mu, omega, alpha, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` (§10.17) |
| `gjr_garch_volatility_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, horizon: number): Float64Array` — `[mu, omega, alpha, gamma, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` (§10.17) |
| `egarch_volatility_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, horizon: number): Float64Array` — `[mu, omega, alpha, gamma, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` (§10.17) |
| `granger_causality_series` | `fn(&[i64], &[f64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, y: Float64Array \| number[], x: Float64Array \| number[], max_lag: number): Float64Array` — lag-major `9 * max_lag`: per lag `[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p, params_f, params_f_p]` (§10.9) |
| `var_fit_series` | `fn(&[f64], u32, &[f64], u32, u32) -> Result<Vec<f64>, JsValue>` | `(endog: Float64Array \| number[], n_series: number, exog: Float64Array \| number[], n_exog: number, order: number): Float64Array` — flat row-major multi-column matrix; params `(1 + n_exog + n_series * order) x n_series`, residuals, `sigma_u`, then `aic, bic, hqic, fpe` (§10.15) |
| `var_select_order_series` | `fn(&[f64], u32, &[f64], u32, u32) -> Result<Vec<f64>, JsValue>` | `(endog, n_series, exog, n_exog, maxlags: number): Float64Array` — `[aic, bic, hqic, fpe]` per order `1..=maxlags`, then the four selected orders (§10.15) |
| `var_forecast_series` | `fn(&[f64], u32, &[f64], u32, u32, u32, &[f64]) -> Result<Vec<f64>, JsValue>` | `(endog, n_series, exog, n_exog, order: number, steps: number, exog_future: Float64Array \| number[]): Float64Array` — `steps x n_series` forecasts, step-major (§10.15) |
| `var_irf_fevd_series` | `fn(&[f64], u32, &[f64], u32, u32, u32) -> Result<Vec<f64>, JsValue>` | `(endog, n_series, exog, n_exog, order: number, periods: number): Float64Array` — orthogonalised IRFs `(periods+1) x k x k`, then FEVD `k x periods x k` (§10.15) |
| `johansen_cointegration_series` | `fn(&[f64], u32, u32, i32) -> Result<Vec<f64>, JsValue>` | `(endog: Float64Array \| number[], n_series: number, k_ar_diff: number, det_order: number): Float64Array` — flat row-major multi-column matrix; `[eig (k), evec (k*k row-major), trace_stat (k), max_eig_stat (k), trace_crit (k*3), max_eig_crit (k*3)]`, statsmodels `coint_johansen` (§10.18) |
| `vecm_fit_series` | `fn(&[f64], u32, &[f64], u32, u32, u32, &str) -> Result<Vec<f64>, JsValue>` | `(endog: Float64Array \| number[], n_series: number, exog: Float64Array \| number[], n_exog: number, k_ar_diff: number, coint_rank: number, deterministic: string): Float64Array` — flat row-major multi-column matrix; `[beta (k*r), det_coef_coint (d*r), alpha (k*r), gamma (k*k*p), det_coef (k*out), exog_coefs (k*e), sigma_u (k*k), aic, bic, hqic]`, statsmodels `VECM(...).fit()` (§10.19) |
| `vecm_forecast_series` | `fn(&[f64], u32, &[f64], u32, u32, u32, &str, u32, &[f64]) -> Result<Vec<f64>, JsValue>` | `(endog, n_series, exog, n_exog, k_ar_diff: number, coint_rank: number, deterministic: string, steps: number, exog_future: Float64Array \| number[]): Float64Array` — `steps x n_series` level forecasts, step-major, statsmodels `VECM(...).fit().predict()` (§10.19) |
| `varmax_fit_series` | `fn(&[f64], u32, &[f64], u32, u32, u32, &str) -> Result<Vec<f64>, JsValue>` | `(endog: Float64Array \| number[], n_series: number, exog: Float64Array \| number[], n_exog: number, ar_order: number, ma_order: number, trend: string): Float64Array` — flat row-major multi-column matrix; `[params (m), bse (m), log_likelihood, aic, bic, hqic]`, statsmodels `VARMAX(...).fit()` (§10.20) |
| `varmax_forecast_series` | `fn(&[f64], u32, &[f64], u32, u32, u32, &str, u32, &[f64], f64) -> Result<Vec<f64>, JsValue>` | `(endog, n_series, exog, n_exog, ar_order: number, ma_order: number, trend: string, steps: number, exog_future: Float64Array \| number[], alpha: number): Float64Array` — `steps x n_series` forecasts, step-major; `0 < alpha < 1` appends lower/upper intervals (`alpha = 0` means none) (§10.20) |
| `seasonal_decompose_series` | `fn(&[i64], &[f64], u32, &str, bool, &str, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, period: number, model: string, two_sided: boolean, extrapolate_trend: string, zone: string): Float64Array` — `[seasonal (n), trend (m), resid (m)]` (defaults `true`/`"0"`, explicit period) |
| `stl_decompose_series` | `fn(&[i64], &[f64], u32, u32, u32, u32, bool, u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, period: number, seasonal: number, trend: number, low_pass: number, robust: boolean, inner_iter: number, outer_iter: number): Float64Array` — `[seasonal (n), trend (n), resid (n)]` (zero window/iteration sentinels = statsmodels defaults; §10.9) |
| `mstl_decompose_series` | `fn(&[i64], &[f64], &[u32], &[u32], u32, u32, u32, u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, periods: number[], seasonal: number[], trend: number, low_pass: number, iterate: number, inner_iter: number, outer_iter: number): Float64Array` — `[trend (n), seasonal_1 (n), ..., seasonal_k (n), resid (n)]` (zero sentinels = statsmodels MSTL defaults; §10.9) |
| `lag_features_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, max_lag: number): Float64Array` — flat `(n-max_lag) × max_lag` past-only matrix |
| `lag_lead_features_series` | `fn(&[i64], &[f64], &[u32], &[u32]) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, lags: number[], leads: number[]): Float64Array` — non-contiguous lags then explicit leakage-prone leads (§10.11) |
| `differenced_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, lag: number): Float64Array` — `x_t - x_{t-lag}` |
| `rolling_features_series` | `fn(&[i64], &[f64], i64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, window_ms: bigint): Float64Array` — flat `n × 7` `[mean, std, min, max, median, slope, autocorr_lag1]` |
| `rolling_features_selected_series` | `fn(&[i64], &[f64], i64, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, window_ms: bigint, columns: string): Float64Array` — flat `n × k` caller-ordered column subset (§10.11) |
| `rolling_mean_window_series` | `fn(&[i64], &[f64], &str, u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, kind: string, window: number, min_periods: number): Float64Array` — one mean per emitted count-window anchor (§10.7) |
| `rolling_std_window_series` | `fn(&[i64], &[f64], &str, u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, kind: string, window: number, min_periods: number): Float64Array` — population (`ddof=0`) std per emitted anchor (§10.7) |
| `rolling_features_window_series` | `fn(&[i64], &[f64], &str, u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, kind: string, window: number, min_periods: number): Float64Array` — flat `rows × 7` over emitted anchors (§10.7) |
| `rolling_features_window_selected_series` | `fn(&[i64], &[f64], &str, u32, u32, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, kind: string, window: number, min_periods: number, columns: string): Float64Array` — flat `rows × k` selected columns over emitted anchors (§10.11) |
| `ewma_series` | `fn(&[i64], &[f64], &str, f64, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, mode: string, parameter: number, adjust: boolean): Float64Array` — EWMA mean per observation (§10.7) |
| `ewma_std_series` | `fn(&[i64], &[f64], &str, f64, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, mode: string, parameter: number, adjust: boolean): Float64Array` — bias-corrected EWMA std per observation (§10.7) |
| `dominant_fft_series` | `fn(&[i64], &[f64]) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values): Float64Array` — `[period_samples, power, bin_index, frequency]` |
| `dominant_windowed_fft_series` | `fn(&[i64], &[f64], &str, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, window: string, normalised: boolean): Float64Array` — `[period, power, bin, frequency, phase, normalised_power]` (§10.11) |
| `welch_psd_series` | `fn(&[i64], &[f64], f64, &str, u32, u32, &str, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, fs: number, window: string, nperseg: number, noverlap: number, scaling: string, normalised: boolean): Float64Array` — `[frequencies, psd]` (§10.11) |
| `spectrogram_series` | `fn(&[i64], &[f64], f64, &str, u32, u32, &str, bool) -> Result<Vec<f64>, JsValue>` | `(…, fs, window, nperseg, noverlap, scaling, normalised): Float64Array` — `[frequencies, segment_centres, sxx (freq-major)]` (§10.11) |
| `lomb_scargle_series` | `fn(&[i64], &[f64], &[f64], f64, f64, f64, bool, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, frequencies, frequency_start, frequency_end, frequency_step, normalised, include_peak): Float64Array` — `[frequencies, powers]` (+ peak), SciPy `signal.lombscargle` on the irregular axis (§10.11) |
| `scale_matrix_series` | `fn(&[f64], &[f64], u32, &str) -> Result<Vec<f64>, JsValue>` | `(fit_features, features, n_features: number, method: string): Float64Array` — fit-on-train standard/minmax scaling (§10.11) |
| `one_hot_encode_series` | `fn(&[f64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(fit_values, values, n_features: number): Float64Array` — dense one-hot vs fit categories (§10.11) |
| `feature_selection_series` | `fn(&[f64], &[f64], u32, &str, Option<u32>, Option<f64>, Option<String>, Option<String>) -> Result<Vec<f64>, JsValue>` | `(features, target, n_features: number, method: string, k?: number, threshold?: number, threshold_mode?: string, mutual_info_mode?: string): Float64Array` — `[scores, ranking]`, plus a `0/1` support mask when `k`/`threshold` is supplied, over the row-major matrix |
| `multi_series_feature_selection_series` | `fn(&[f64], u32, u32, &str) -> Result<Vec<f64>, JsValue>` | `(values, n_series: number, target_index: number, method: string): Float64Array` — `[scores, ranking]` of every other entry vs the chosen main entry (ranking as original column indices) |
| `rfe_series` | `fn(&[f64], &[f64], u32, Option<u32>) -> Result<Vec<f64>, JsValue>` | `(features, target, n_features: number, k?: number): Float64Array` — recursive feature elimination over OLS: scikit-learn `ranking_` (`[ranking]`, or `[ranking, support]` with `k`) |
| `calendar_sine_series` | `fn(&[i64], &str, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, period: string, zone: string): Float64Array` — one `sin(pi·f)` per timestamp over its zone-local day/week/month/year |
| `calendar_features_series` | `fn(&[i64], &str, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, features: string, zone: string): Float64Array` — flat `n × k` zone-local calendar fields/cyclic encodings (§10.11) |
| `seasonal_naive_forecast_series` | `fn(&[i64], &[f64], u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, period: number, horizon: number): Float64Array` — `[forecasts, mae, rmse, mape]` |
| `simple_exponential_smoothing_forecast_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, horizon: number): Float64Array` — `[forecasts, mae, rmse, mape]` |
| `holt_forecast_series` | `fn(&[i64], &[f64], u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, horizon: number): Float64Array` — `[forecasts, mae, rmse, mape]` |
| `holt_winters_forecast_series` | `fn(&[i64], &[f64], u32, u32, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, period: number, horizon: number, model: string): Float64Array` — `[forecasts, mae, rmse, mape]` |
| `ar_forecast_series` | `fn(&[i64], &[f64], u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, order: number, horizon: number): Float64Array` — `[forecasts, mae, rmse, mape]` |
| `theta_forecast_series` | `fn(&[i64], &[f64], u32, u32, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, period: number, horizon: number, deseasonalize: boolean): Float64Array` — `[forecasts, mae, rmse, mape]` (§10.3) |
| `forecast_backtest_series` | `fn(&[i64], &[f64], &str, u32, &str, u32, u32, u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, model: string, horizon: number, mode: string, initial_train: number, step: number, period: number, order: number): Float64Array` — rolling-origin refits: `[origin, one-step forecast/error, h-step forecast/error] per fold + mae, rmse, mape`; MAPE is `NaN` (unavailable) when a scored actual is zero (§10.14) |
| `ets_forecast_series` | `fn(&[i64], &[f64], u32, u32, &str, f64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, period: number, horizon: number, criterion: string, alpha: number): Float64Array` — `[forecasts, lower, upper, selected_code, aic, bic]` (§10.13) |
| `unobserved_components_forecast_series` | `fn(&[i64], &[f64], &str, u32, bool, u32, u32, f64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, model: string, seasonalPeriod: number, cycle: boolean, arOrder: number, horizon: number, alpha: number): Float64Array` — `[forecasts, lower, upper, loglik, aic, bic, parameters…]` over the structural model menu (§10.16) |
| `seasonal_naive_forecast_options_series` | `fn(&[i64], &[f64], u32, u32, &str, &[u32], &str, f64, &str, bool, bool) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, period: number, horizon: number, criterion: string, periodCandidates: number[], transform: string, boxcoxLambda: number, scale: string, detrend: boolean, deseasonalise: boolean): Float64Array` — `[forecasts, mae, rmse, mape, selected_period]` (§10.12) |
| `simple_exponential_smoothing_forecast_options_series` | `fn(&[i64], &[f64], u32, &str, f64, &str, bool, bool, u32) -> Result<Vec<f64>, JsValue>` | `(…, horizon: number, transform: string, boxcoxLambda: number, scale: string, detrend: boolean, deseasonalise: boolean, seasonalPeriod: number): Float64Array` — `[forecasts, mae, rmse, mape]` (§10.12) |
| `holt_forecast_options_series` | `fn(&[i64], &[f64], u32, bool, &str, f64, &str, bool, bool, u32) -> Result<Vec<f64>, JsValue>` | `(…, horizon: number, dampedTrend: boolean, transform, boxcoxLambda, scale, detrend, deseasonalise, seasonalPeriod): Float64Array` — `[forecasts, mae, rmse, mape]` (§10.12) |
| `holt_winters_forecast_options_series` | `fn(&[i64], &[f64], u32, u32, &str, bool, &str, &[u32], &str, f64, &str, bool, bool) -> Result<Vec<f64>, JsValue>` | `(…, period, horizon, model: string, dampedTrend: boolean, criterion: string, periodCandidates: number[], transform, boxcoxLambda, scale, detrend, deseasonalise): Float64Array` — `[forecasts, mae, rmse, mape, selected_period]` (§10.12) |
| `ar_forecast_options_series` | `fn(&[i64], &[f64], u32, u32, &str, u32, &str, f64, &str, bool, bool, u32) -> Result<Vec<f64>, JsValue>` | `(…, order: number, horizon: number, criterion: string, maxOrder: number, transform, boxcoxLambda, scale, detrend, deseasonalise, seasonalPeriod): Float64Array` — `[forecasts, mae, rmse, mape, selected_order]` (§10.12) |
| `arima_forecast_series` | `fn(&[i64], &[f64], u32, u32, u32, u32, u32, u32, u32, u32, &str, u32, &[f64], &[f64], u32, f64) -> Result<Vec<f64>, JsValue>` | `(…, p, d, q, bigP, bigD, bigQ, seasonalPeriod, horizon: number, criterion: string, maxOrder: number, exog, futureExog: Float64Array \| number[], nExog: number, alpha: number): Float64Array` — ARIMA/SARIMA by CSS with exog, optional prediction intervals, AIC/BIC search; `[forecasts, lower?, upper?, mae, rmse, mape, aic, bic, p, q, P, Q]` (§10.13) |
| `ar_exog_forecast_series` | `fn(&[i64], &[f64], u32, u32, &[f64], u32, &[f64], f64) -> Result<Vec<f64>, JsValue>` | `(…, order, horizon: number, exog, nExog, futureExog, alpha: number): Float64Array` — recursive OLS AR(p) with exog + optional intervals (§10.13) |
| `ar_direct_forecast_series` | `fn(&[i64], &[f64], u32, u32, &[f64], u32, &[f64], f64) -> Result<Vec<f64>, JsValue>` | `(…, order, horizon: number, exog, nExog, futureExog, alpha: number): Float64Array` — direct (non-recursive) multi-step AR (§10.13) |
| `residual_diagnostics_series` | `fn(&[i64], &[f64], u32, u32) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, residuals: Float64Array \| number[], maxLag: number, modelDf: number): Float64Array` — `[acf_1..acf_maxLag, lb_stat, lb_p, df]` (§10.13) |
| `infer_frequency_series` | `fn(&[i64], &str) -> Result<String, JsValue>` | `(timestamps_ms, zone: string): string` — pandas-style label or `IRREGULAR_FREQUENCY` |
| `has_regular_grid_series` | `fn(&[i64], &str) -> Result<bool, JsValue>` | `(timestamps_ms, zone: string): boolean` — the regular-grid gate |
| `iso_timestamp_to_epoch_ms` | `fn(&str) -> Result<i64, JsValue>` | `(text: string): bigint` — ISO text to epoch-ms (leap second `:60` rejected) |
| `zoned_timestamp_to_epoch_ms` | `fn(&str, &str) -> Result<i64, JsValue>` | `(text: string, zone: string): bigint` — local wall time to epoch-ms (DST gap/overlap errors) |
| `epoch_ms_to_iso_timestamp` | `fn(i64, &str) -> Result<String, JsValue>` | `(timestamp_ms: bigint, zone: string): string` |
| `business_day_grid_series` | `fn(i64, i64, &str) -> Result<Vec<i64>, JsValue>` | `(start_ms: bigint, end_ms: bigint, zone: string): BigInt64Array` — Mon-Fri local midnights |
| `resample_onto_inferred_grid_series` | `fn(&[i64], &[f64], &str, &str, &str, i64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, zone, mode, aggregation, max_gap_ms: bigint): Float64Array` |
| `sort_series` | `fn(&[i64], &[f64], &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, direction: string): Float64Array` — values in stable-sorted order |
| `deduplicate_series` | `fn(&[i64], &[f64], &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, policy: string): Float64Array` — one value per sorted unique timestamp |
| `concat_series` | `fn(&[i64], &[f64], &[u32]) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, series_lengths: number[]): Float64Array` — stacked partition values |
| `merge_series` | `fn(&[i64], &[f64], &[u32], &str, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, series_lengths, join_mode: string, missing_policy: string): Float64Array` — flat row-major `rows x series` |
| `align_series` | `fn(&[i64], &[f64], &[u32], &[i64], &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, series_lengths, grid_timestamps_ms, missing_policy: string): Float64Array` |
| `align_series_onto_inferred_grid` | `fn(&[i64], &[f64], &[u32], &str, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, series_lengths, zone: string, missing_policy: string): Float64Array` |
| `impute_series` | `fn(&[i64], &[f64], &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, method: string): Float64Array` — values with NaN missing filled (`"forward_fill"`/`"back_fill"`/`"zero_fill"`) |
| `interpolate_series` | `fn(&[i64], &[f64], &str, i64) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, kind: string, max_gap_ms: bigint): Float64Array` — NaN runs interpolated between observed samples |
| `upsample_series` | `fn(&[i64], &[f64], i64, i64, i64, i64, &str) -> Result<Vec<f64>, JsValue>` | `(timestamps_ms, values, grid_start_ms: bigint, grid_end_ms: bigint, grid_step_ms: bigint, max_gap_ms: bigint, kind: string): Float64Array` — grid values over observed samples (NaN rows dropped) |

Contract of the placeholder exports (the data-contract exports implement
`docs/data-contract.md` directly):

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
  increasing (duplicates and decreases are distinct errors), finite
  values, `start_ms < end_ms` for windows, and a finite
  (non-overflowed) sum for means/summaries. Every fallible export
  throws a string `[CODE] <message>` with a stable machine-readable
  code (see "Error codes" below).
- Data-contract exports: `largest_gap_ms` is `0` for a single point;
  `count_gaps_over_ms` counts gaps *strictly greater* than its threshold;
  `rolling_mean_series` returns one mean per sample over the trailing
  `(t - window_ms, t]` window (time-based, never count-based);
  `downsample_series` aggregates (`"mean"`/`"sum"`/`"min"`/`"max"`/
  `"count"`, explicit — no empty default) per half-open bucket labelled by
  bucket start, erroring atomically on any empty bucket; and
  `upsample_series_linear` interpolates only on explicit
  call (no extrapolation, refuses gaps over `max_gap_ms`). Resampled
  outputs align deterministically with bucket/grid indices derived from
  the arguments; see `docs/data-contract.md` §10.
- Analytics exports (all lags/periods count *observations*, never
  milliseconds — see `docs/data-contract.md` §10.1):
  `descriptive_stats_series` takes explicit SciPy options
  (`ddof` 0/1, `bias_corrected`) whose defaults `(0, false)` are the
  population moments matching SciPy defaults (constant series =
  `zero variance` error, not NaN; `n=1` under `ddof=1` =
  `insufficient samples`);
  `rolling_std_series` is the population std over the same trailing
  window as the rolling mean; `autocorrelation_series` takes
  statsmodels' `adjusted`/`fft`/`alpha`/`bartlett_confint` options
  (defaults reproduce `acf(adjusted=False)` with budget-selected
  sums, bands appended flat when `alpha > 0`) and
  `partial_autocorrelation_series` takes statsmodels'
  `method` (`"ywadjusted"` default/`"ld"`/`"ols"`) and `alpha`
  (lags `0..=max_lag`, lag 0 = 1; contract §10.8);
  `augmented_dickey_fuller_series` takes an explicit lag and regression
  (`"c"`/`"ct"`/`"ctt"`/`"n"`) and returns MacKinnon's statistic,
  p-value, 1%/5%/10% critical values, and the used lag at index 5;
  its `autolag` option (`"AIC"`/`"BIC"`/`"t-stat"`, `max_lag=0` =
  statsmodels' inferred cap) and flat `exog` matrix are explicit
  §10.9 options with the explicit lag as the default, and
  `kpss_test_series` (`"c"`/`"ct"`, auto/legacy/explicit lags)
  tests the reverse (stationarity) null, while `phillips_perron_series`
  (`"c"`/`"ct"`, auto/legacy/explicit Newey-West lags) is the
  unit-root test with a long-run-variance correction, verified against
  arch `PhillipsPerron` (Z-tau; the 1/5/10% MacKinnon critical values
  plus a 2.5% value from the p-value surface);
  `zivot_andrews_test_series` is the structural-break unit-root test
  (statsmodels `zivot_andrews`): one up-front ADF lag selection
  (`max_lag=0` = the inferred-cap sentinel, as in the ADF export), then
  a trimmed break search over the intercept (`"c"`), trend (`"t"`) or
  both (`"ct"`) surfaces, returning the statistic, interpolated
  p-value, critical values, used lag and selected break index;
  `arch_lm_test_series`
  is Engle's ARCH-LM test on the squared series (statsmodels
  `het_arch`), `garch_volatility_series` fits a constant-mean
  GARCH(1,1) by Gaussian QMLE and returns the conditional-variance
  path and variance forecasts, `gjr_garch_volatility_series` does
  the same for the asymmetric GJR-GARCH(1,1) with its leverage
  `gamma`, and `egarch_volatility_series` fits the log-variance
  EGARCH(1,1) (exponential asymmetry, persistence `beta`) with exact
  normal-expectation multi-step forecasts (contract §10.17);
  `granger_causality_series`
  takes a second equal-length candidate-cause column and returns the
  per-lag F, chi-square, likelihood-ratio and parameter-F statistics
  and p-values of statsmodels `grangercausalitytests` (a leading-
  indicator screen before feature selection, contract §10.9); and
  `seasonal_decompose_series` (`"additive"`/`"multiplicative"`,
  >= 2 cycles) returns `[seasonal, trend, resid]` with the trend/resid
  edge indices omitted where statsmodels reports NaN (or filled
  under `extrapolate_trend`), so every output is finite, with
  one-sided filtering and `period=0` frequency inference as
  explicit options; `stl_decompose_series` is the LOESS-based STL
  decomposition (§10.9), returning full-length
  `[seasonal (n), trend (n), resid (n)]` with configurable
  seasonal/trend/low-pass windows, robust fitting, and inner/outer
  iteration counts (zero sentinels = statsmodels defaults);
  `mstl_decompose_series` extends it to multiple seasonal periods
  (MSTL), returning `[trend (n), seasonal_1 (n), ..., seasonal_k (n),
  resid (n)]` for a sorted unique period list under one shared work
  budget (§10.9).
- Feature exports (§10.2 of the contract): `lag_features_series`
  returns the strictly past-only `(n-max_lag) × max_lag` matrix
  aligned to target `x_t` (leakage rules documented there — splits
  must be by time); `rolling_features_series` returns one
  `[mean, std, min, max, median, slope, autocorr_lag1]` row per
  sample over the §7 trailing time window (population std, OLS slope
  on timestamp-ms, window lag-1 autocorrelation, with defined `0.0`
  slope/autocorr for one-sample or constant windows;
  `rolling_features_window_series` evaluates the same columns over
  emitted count windows (`"trailing_count"`/`"centred"`/`"forward"`)
  — contract §10.7, whose `rolling_mean_window_series`/
  `rolling_std_window_series` are the population-`ddof=0` count
  counterparts of the trailing-time rolling mean/std, and whose
  `ewma_series`/`ewma_std_series` give pandas-`ewm` means/stds in
  alpha/span/halflife modes under both adjust rules);
  `differenced_series` returns `x_t - x_{t-lag}`;
  `dominant_fft_series` returns `[period, power, bin, frequency]` for
  the largest raw non-DC periodogram bin (ties to the smallest bin);
  and `feature_selection_series` ranks a flat row-major feature
  matrix against an aligned target by `"pearson"`/`"spearman"`
  (SciPy correlations), `"f_regression"` (scikit-learn F), or
  `"mutual_info"` (scikit-learn MI, neighbours 3, seed 42),
  returning `[scores, ranking]` with criterion-descending order and
  ties broken by the lower feature index. Optional trailing
  arguments add `k` (SelectKBest top-k support; `0` keeps nothing,
  `k > n_features` clamps), an inclusive score `threshold`
  (`"at_least"` default or `"at_most"`) and the MI discreteness mode
  (`"discrete_features"` for `mutual_info_regression(discrete_features=
  True)`, `"discrete_target"`/`"discrete"` for `mutual_info_classif`);
  with `k`/`threshold` the flat output appends the `0/1` support mask
  after the unchanged scores and ranking. Constant columns/targets
  and perfect-correlation F-statistics are errors, never NaN/∞.
  `rfe_series` is the multivariate wrapper: recursive feature
  elimination over an OLS base estimator (intercept, `step = 1`),
  returning scikit-learn's `ranking_` (`[ranking]`, or
  `[ranking, support]` when a feature count `k` is requested) with
  the smallest absolute coefficient eliminated each round, exact
  ties to the lower feature index, and `k` clamped like the selection
  options (`0` eliminates all, `>= n_features` keeps all).
  `multi_series_feature_selection_series` applies the same scoring
  to a flat multi-entry matrix (`rows × n_series` aligned samples,
  as a multi-column CSV cleans to) against a chosen main entry
  (`target_index`): every other entry — the remaining CSV columns
  and/or `calendar_sine_series` columns appended to the matrix —
  is ranked best-first as original column indices, so e.g.
  temperature-as-target shows whether wind, humidity, or the date
  itself correlates best. `calendar_sine_series` (§10.10 of the
  contract) builds those date candidates: one `sin(π·f)` per
  timestamp over its zone-local day/week (Monday-start)/month/year
  (`0` at each period start, `1` mid-period, back toward `0` at the
  end; DST periods at true epoch length).
  The §10.11 expanded features (contract §10.11) add, as explicit
  opt-ins only: `lag_lead_features_series` (caller-chosen
  non-contiguous lags plus clearly labelled, leakage-prone leads —
  never in the default past-only matrix);
  `calendar_features_series` (zone-local
  hour/minute/second/day/month/year/dayofweek/quarter/weekend
  fields and integer-field cyclic sin/cos encodings);
  `scale_matrix_series` / `one_hot_encode_series` (scikit-learn
  standard/min-max scaling and dense one-hot encoding, both fitted
  only on the separate fit/training matrix passed per call — see
  the fit-on-train leakage rule there);
  `rolling_features_selected_series` /
  `rolling_features_window_selected_series` (caller-ordered subsets
  of the seven documented rolling columns over the trailing-time
  and §10.7 count windows); and the spectral exports
  `welch_psd_series` / `spectrogram_series` /
  `dominant_windowed_fft_series` / `lomb_scargle_series`
  (SciPy-reference Welch PSD and spectrogram with six periodic
  windows and the pinned density-vs-spectrum PSD scaling of
  contract §10.11, a normalised power option, dominant-bin phase,
  and the uneven-sampling Lomb-Scargle periodogram over an explicit
  angular-frequency grid or half-open range, with an optional peak).
  The super-linear feature exports are bounded (see "Input-size
  limits and complexity" below): the FFT is a Bluestein `O(n log n)`
  transform above 1,024 samples (`n <= 1,000,000`), rolling
  features budget total window samples, and mutual information
  budgets pair visits — all failing with a catchable `TooMuchWork`
  error before the heavy computation.
- Prediction exports (§10.3 of the contract): every forecast export
  returns `[forecasts (horizon), mae, rmse, mape]` fitted on the
  series as given — seasonal-naive repeats the last cycle; SES/Holt/
  Holt-Winters (additive, and multiplicative seasonal) optimise
  smoothing parameters by deterministic multi-start Nelder-Mead from
  documented heuristic initial states (undamped trend); AR(p) is
  conditional OLS (order selectable) forecast recursively; Theta
  combines an SES level with an OLS linear trend, optionally
  deseasonalising by classical decomposition at an explicit period.
  Training
  metrics cover each model's documented fitted window (MAPE in
  percent; a zero actual is an error). Fit on a training slice only
  — splits by time, never shuffled; no scaling is done inside these
  models (any caller scaler must be fit on the training slice only).
  Optimisation differs from statsmodels' L-BFGS-B/estimated
  initialisation, so smoother parity is asserted by metrics/forecast
  closeness (per-case 6%/15% tolerances, measured ≤3.6% forecast
  deviation) rather than exact equality; AR-OLS matches statsmodels
  `AutoReg` exactly and `ARIMA(p,0,0)` by metrics within 0.2% train
  RMSE on the golden splits, while Theta matches statsmodels
  `ThetaModel` within per-case 1e-4 (deseasonalised) / 1e-3
  (SES-boundary) relative tolerances (see
  `docs/verification-harness.md`).
  Optimisation objectives stream their SSE (no fitted-vector
  allocation per evaluation) and each smoother fit is bounded by a
  worst-case visit budget (`TooMuchWork` before optimising; see
  below). The §10.12 `*_forecast_options_series` exports layer, on
  the training slice only: `AIC`/`BIC` AR-order search (exact vs a
  recomputed statsmodels `AutoReg` search, selected order
  appended) and seasonal-period search for Holt-Winters/
  seasonal-naive (selected period appended), a wider documented
  multi-start smoothing search, damped trend for Holt/
  Holt-Winters (`phi` optimised in `[0.8, 0.995]`), log/Box-Cox
  transforms (caller `lambda`, or NaN-estimated by normal maximum
  likelihood; forecasts inverse-transformed), and internal
  scale/detrend/deseasonalise preprocessing (each off by default,
  inverse-applied to forecasts, metrics on the raw scale).
  Observation order throughout: gaps never error or insert steps
  (resample/impute upstream; §10.12 gap rule).
- Calendar/frequency exports (§10.4 of the contract): the only
  exports that interpret calendar time, always under an explicit
  `zone` (`"UTC"`, fixed offset, `"America/New_York"`, or
  `"Europe/London"`; unknown IANA names error — no tz database is
  embedded, and the arithmetic is hand-rolled Rust so native/WASM
  behaviour cannot drift with a host JS engine). `infer_frequency_series`
  labels only *complete* regular axes (pandas `inferred_freq`
  spellings: AirPassengers/CO2 `MS`, sunspots `YS-JAN`, the
  generated DST business-day fixture `B`); irregular/gappy axes
  error `IRREGULAR_FREQUENCY`, never a guess.
  `has_regular_grid_series` is the explicit gate for the
  regular-grid assumption behind the observation-order exports
  (which keep their signatures and do not check it internally).
  `business_day_grid_series` emits zone-local Monday-Friday
  midnights (23h/25h epoch spacing across DST, no holidays), and
  `resample_onto_inferred_grid_series` reuses the §8 aggregate /
  `max_gap_ms`-gated interpolate gap rules on the inferred lattice.
  `calendar_sine_series` adds the date-as-sine candidate series
  described under the feature exports above. The §10.10
  calendar-sine/multi-entry-selection semantics live in
  `docs/data-contract.md` §10.10.
  Leap seconds (`:60`) are rejected in ISO parsing, never smeared;
  DST gap/overlap wall times are errors, never guessed folds.
- Missing-data exports (§10.6 of the contract; the only NaN-as-missing
  surface — every strict export above still errors on NaN):
  `impute_series` fills NaN runs under `"forward_fill"`/
  `"back_fill"` (unresolved edge runs and all-missing are errors)
  or `"zero_fill"` (defined at the edges and all-missing);
  `interpolate_series` fills interior NaN runs on the dense axis
  and `upsample_series` evaluates a half-open grid — both in kinds
  `"linear"` (time-weighted), `"nearest"` (ties to the earlier
  sample), `"previous"`/`"next"` (steps) and `"cubic_spline"`
  (SciPy not-a-knot default), each refusing extrapolation
  (leading/trailing runs error) and bracketing gaps over
  `max_gap_ms`. Duplicates beside NaN still error; `±∞` always
  errors; no polynomial kind (no defensible stability bound).
- Internal types (`SeriesError`, `SeriesSummary`, `Aggregation`,
  `ResampledSeries`, `DescriptiveStats`, `AdfRegression`, `AdfResult`,
  `KpssResult`, `SeasonalModel`, `SeasonalDecomposition`, `SelectionMethod`,
  `FeatureSelection`, `MultiFeatureSelection`, `CalendarPeriod`,
  `CalendarFeature`, `RollingFeatureColumn`, `ScalerMethod`,
  `SpectralWindow`, `SpectralScaling`, `DominantFft`, `ForecastResult`,
  `HoltWintersInitialState`, `Mt19937`, `Zone`, `GridPattern`, option parsing) are private
  and never appear in the generated `.d.ts`; callers only see flat
  inputs and `Result`.

### Error codes (stable, machine-readable)

Every fallible export throws a catchable JS string of the form
`[<CODE>] <message>`, e.g. `[TOO_MUCH_WORK] too much work for
rolling_mean_series: …` or `[EMPTY_INPUT] empty input: at least one
sample is required`. `<CODE>` has one stable value per internal error
variant (single source: `SeriesError::code()` in `src/error.rs`; codes
are never changed or reused), and `<message>` is the pre-existing
human text **verbatim** after the prefix, so existing substring/`RegExp`
matching keeps working. Branch on the code, not the prose:

```js
function errorCodeOf(thrown) {
  const match = String(thrown).match(/^\[([A-Z_]+)\] /);
  return match ? match[1] : null;
}
try {
  rolling_mean_series(ts, values, windowMs);
} catch (error) {
  if (errorCodeOf(error) === "TOO_MUCH_WORK") {
    // Budget exceeded: split/downsample upstream, then retry.
  } else {
    // Input/data error: fix the input; retrying unchanged will fail again.
  }
}
```

Budget/limit codes (`TOO_MUCH_WORK`, `TOO_MANY_POINTS`,
`TOO_MANY_FEATURES`, `TOO_MANY_FORECASTS`, `DESIGN_TOO_LARGE`,
`COUNT_OUT_OF_RANGE`) mean "reduce the input and retry"; the other
codes mean the input or parameters must be corrected (or the statistic
is undefined for constant/singular data). A documented string prefix
was chosen over a `js_sys::Error` with a `code` property so the thrown
value stays a plain string and `wasm-bindgen` remains the only runtime
dependency. The full variant → code → meaning/remediation table is in
[`docs/api-reference.md`](docs/api-reference.md) §1.1;
`examples/node_placeholder.cjs` and the demo's invalid-input table
surface the codes alongside the messages.

### JS call example (Rust -> WASM -> JS)

```sh
wasm-pack build --release --locked --target nodejs --out-dir pkg
node examples/node_placeholder.cjs
```

`examples/node_placeholder.cjs` calls every export from Node, including
caught empty-input, duplicate-timestamp, empty-bucket, and
gap/extrapolation errors after which execution continues — proving
fallible operations return `Result` at the boundary instead of aborting.
(The `--target web` package built for Docker instead needs the ESM
`init()` loader; see generated `pkg/time_series_wasm_v3.d.ts` types.)

### Release artefact size

Measured 2026-12-22 with the pinned toolchain (Rust 1.100.1,
wasm-pack 0.15.1, `wasm-bindgen 0.2.130`):

```sh
wasm-pack build --release --locked --target web   # and --target nodejs
ls -lh pkg/*.wasm && sha256sum pkg/*.wasm
```

`time_series_wasm_v3_bg.wasm` is **897,526 bytes** (SHA-256
`3a24c60643b01e4e47ef23abf5138b6b5b2f015e331462c8039c2264022bfb0a`; the
wasm binary is identical for the `web` and `nodejs` targets). The
`crate_version`-only scaffold was 13,747 bytes, the placeholder-only
surface was 53,703 bytes, and the data-contract surface was 65,761
bytes; the increase to the current figure is the analytics code
(descriptive moments, ACF/PACF, the ADF QR solve and the
Phillips-Perron correction with the MacKinnon tables, seasonal
decomposition), the feature code (lag/rolling
matrices, direct DFT + Bluestein FFT, Pearson/Spearman/F scores, the
Kraskov MI estimator with its MT19937 jitter replication, the
discrete MI modes, and recursive feature elimination), the
work-budget checks, the prediction
code (seasonal-naive, the exponential-smoothing recursions with the
Nelder-Mead optimiser, and the OLS AR(p) recursions),
the calendar/frequency code (`src/calendar.rs`: civil-date
arithmetic, the supported-set DST rules, frequency inference, and
inferred-grid resampling — hand-rolled, no new dependency),
the multi-series code (`src/multiseries.rs`: stable sort,
stated-policy deduplication, concat/merge/alignment),
the missing-data code (`src/missing.rs`: NaN-as-missing fills,
dense interpolation, and the not-a-knot cubic spline),
the count-window/EWMA rolling code (`src/rolling.rs`: observation-count
trailing/centred/forward windows and EWMA mean/std),
the §10.8 statistics variants (sample/bias-corrected moments, ACF/PACF
options with confidence bands incl. the normal quantile and the OLS
PACF regressions),
the §10.9 options (ADF autolag search with the full inverse-diagonal
QR, exogenous regressors, the KPSS/Phillips-Perron tests, the one-sided /
extrapolated / period-inferred seasonal decomposition, and the STL
LOESS decomposition with robust fitting),
the §10.11 expanded features (lag/lead and calendar features,
fit-on-train scaling/one-hot encoding, selected rolling columns,
Welch/spectrogram/windowed spectral code),
the §10.12 forecast-options code (automatic AR-order/period
selection, damped trend, log/Box-Cox transforms, and internal
detrend/deseasonalise/scale preprocessing in `src/forecast.rs`),
the §10.13 ARIMA-family code (`src/arima.rs`: CSS ARIMA/SARIMA
with exog and AIC/BIC search, AR-with-exog, direct multi-step AR,
psi-weight prediction intervals, and Ljung-Box residual
diagnostics, plus the general incomplete-gamma in
`src/special_functions.rs`), the §10.17 volatility code
(`src/garch.rs`: the ARCH-LM squared-lag auxiliary regression and the
GARCH(1,1)/GJR-GARCH(1,1)/EGARCH(1,1) Gaussian likelihood recursions
over the shared bounded optimiser), the state-space core
(`src/statespace.rs`: diffuse Kalman filter with steady-state
handling, the multivariate-observation filter and Lyapunov/linear
solvers, plus the bounded multi-start optimiser ETS selection and
GARCH fit with), the §10.20 VARMAX code (`src/varmax.rs`:
stationary VARMA maximum likelihood over the multivariate Kalman
core, the stationarity retraction, standard errors and interval
forecasts) and ETS selection
(`src/ets.rs`: the error/trend/seasonal grid, innovations
likelihood, AIC/AICc/BIC and prediction intervals),
its error messages, the stable `[CODE]` error-code prefixes
(now in `src/error.rs`), the mechanical split of the former
single-file layout into focused modules (`src/error.rs`,
`src/validation.rs`, `src/resampling.rs`, `src/stats.rs`,
`src/special_functions.rs`, `src/features.rs`, `src/forecast.rs`,
`src/calendar.rs`, `src/rolling.rs`, `src/ffi.rs`) — code motion only in that earlier
step, generated `.d.ts` unchanged then,
and the pedantic/nursery lint-subset cleanups
(overflow-safe midpoints, redundant-closure removal, lossless casts)
and the explicit-import expansion that removed the non-test lib's
wildcard imports (generated JS/`.d.ts` unchanged; only
panic-location line numbers moved, hence the hash),
with still only the single `wasm-bindgen`
dependency. Re-record this figure (and `DOCKER.md`) whenever the
exports or pins change — the slow pre-push `release-artefact-check`
hook (`python3 verification/check_release_artefact.py`; see
"Pre-commit (local only)" below) enforces it: it builds both release
packages (`--target nodejs` into `pkg/`, then `--target web`),
executing `node examples/node_placeholder.cjs` against the nodejs
build in between and the offline demo web-glue harness
(`node --test demo/demo.web.test.mjs`, Node >= 20 stdlib only) against
the web build, and fails if either measured `.wasm` size/SHA-256
differs from the values recorded here and in `DOCKER.md`. Update
both documents with the measured values in the same change — the
same update-in-the-same-change workflow as the generated parity
report — and re-run the check; its failure message prints the
measured size and SHA-256 to copy.

## Input-size limits and complexity

WASM calls are synchronous and uncancellable, so super-linear
exports carry deterministic work budgets checked from shape/window
counts *before* the heavy computation (full table, constants, and
measured timings: [`docs/api-reference.md`](docs/api-reference.md)
§2.6; normative rules: [`docs/data-contract.md`](docs/data-contract.md)
§9). Over-budget calls throw a catchable `TooMuchWork` error naming
the export — split or downsample the series upstream and retry.

| Export | Complexity | Limit |
| --- | --- | --- |
| `dominant_fft_series` / `dominant_windowed_fft_series` | `O(n log n)` Bluestein FFT above 1,024 samples (direct DFT at/below) | `n <= 1,000,000` (`MAX_FFT_POINTS`) |
| `welch_psd_series` / `spectrogram_series` | direct segment DFTs `O(segments · nperseg · bins)` | visits `<= 40,000,000` (`MAX_SPECTRAL_VISITS`); spectrogram total entries (frequencies + centres + `sxx`) `<= 1,000,000` (`MAX_FEATURE_ENTRIES`) |
| `lomb_scargle_series` | `O(observations · frequencies)` direct tau-rotated least squares (no FFT for uneven sampling) | point-frequency visits `<= 40,000,000` (`MAX_LOMB_SCARGLE_VISITS`); flat output `<= 1,000,000` entries (`MAX_FEATURE_ENTRIES`) |
| `rolling_mean_series` / `rolling_std_series` / `rolling_features_series` / `rolling_*_window_series` | `O(sum of window sizes)` | total (emitted, for count windows) window samples `<= 16,000,000` (`MAX_ROLLING_WINDOW_SAMPLES`, shared) |
| `ewma_std_series` | `O(n)` West incremental recurrence | `n * (n + 1) <= 16,000,000` (`MAX_EWMA_STD_VISITS`, retained admission ceiling) |
| `autocorrelation_series` / `partial_autocorrelation_series` | `O(n * lag)` direct autocovariances, `O(n log n)` FFT above the visit budget; PACF adds Levinson-Durbin `O(lag^2)` (`"ywadjusted"`/`"ld"`) or per-lag QR regressions (`"ols"`, §10.8) | direct pair visits `<= 40,000,000` (`MAX_AUTOCORRELATION_PAIR_VISITS`, FFT path for `n <= 1,000,000`); Levinson visits `<= 40,000,000` (`MAX_PACF_LEVINSON_VISITS`); OLS total QR work `<= 40,000,000` (`MAX_QR_WORK`) |
| `seasonal_decompose_series` | `O(trend_count * filter_len)` centred filter | filter visits `<= 40,000,000` (`MAX_SEASONAL_FILTER_VISITS`) |
| `stl_decompose_series` (§10.9) | `O((outer_iter + 1) * inner_iter * n * (seasonal + trend + low_pass + period))` LOESS + moving-average visits | visits `<= 400,000,000` (`MAX_STL_VISITS`) |
| `mstl_decompose_series` (§10.9) | the sum over every per-period STL fit (periods × iterate) of the STL visit formula above | the summed visits `<= 400,000,000` (`MAX_STL_VISITS`, shared) |
| `augmented_dickey_fuller_series` / `ar_forecast_series` | Householder QR `O(rows * params^2)` (+ AR prediction `O((rows + horizon) * order)`; ADF autolag sums the QR product over search candidates plus the final fit) | work `<= 40,000,000` (`MAX_QR_WORK`), on top of the design-entry cap |
| `kpss_test_series` | `O(n * (covlags + lags))` autocovariance pair visits (each scan charged separately) | visits `<= 40,000,000` per scan (`MAX_KPSS_PAIR_VISITS`) |
| `phillips_perron_series` | `O(n * (n_init + lags))` autocovariance pair visits over the `n - 1` regression residuals (each scan charged separately) | visits `<= 40,000,000` per scan (`MAX_PP_PAIR_VISITS`) |
| `zivot_andrews_test_series` (§10.9) | Householder QR `O(candidates * rows * params^2)` over the trimmed break candidates (one ADF-sized fit each; the up-front ADF search charges its own budget) | work `<= 200,000,000` (`MAX_ZA_WORK`) and design entries `<= 1,000,000` (`MAX_DESIGN_ENTRIES`), checked before any break design is allocated |
| `arch_lm_test_series` (§10.17) | Householder QR `O(rows * parameters^2)` with `rows = n - lags`, `parameters = lags + 1` | work `<= 40,000,000` (`MAX_QR_WORK`) and design entries `<= 1,000,000` (`MAX_DESIGN_ENTRIES`) |
| `garch_volatility_series` (§10.17) | `O((starts * evaluations + 16 + 1) * n)` likelihood sample visits (optimiser, starting grid and final path) plus `horizon` forecast steps | visits `<= 40,000,000` (`MAX_GARCH_FIT_VISITS`); `starts = 5`, evaluations per start `100..=2,000` (derived from the budget; below 100 errors) |
| `gjr_garch_volatility_series` (§10.17) | `O((starts * evaluations + 64 + 1) * n)` likelihood sample visits (optimiser, GJR starting grid and final path) plus `horizon` forecast steps | visits `<= 40,000,000` (`MAX_GARCH_FIT_VISITS`, shared); `starts = 5`, evaluations per start `100..=2,000` (derived from the budget; below 100 errors) |
| `egarch_volatility_series` (§10.17) | `O((starts * evaluations + 48 + 1) * n)` likelihood sample visits (optimiser, EGARCH starting grid and final path) plus `horizon` forecast steps | visits `<= 40,000,000` (`MAX_GARCH_FIT_VISITS`, shared); `starts = 5`, evaluations per start `100..=2,000` (derived from the budget; below 100 errors) |
| `granger_causality_series` (§10.9) | Householder QR `O(sum_L (n-L) * ((2L+1)^2 + (L+1)^2))` over the joint + restricted design of every lag | work `<= 40,000,000` (`MAX_QR_WORK`), on top of the design-entry cap; checked before allocating |
| `var_*_series` (§10.15) | Householder QR `O(n_series * nobs * params^2)` per fit (order selection sums over `p = 1..=maxlags`); MA/orthogonalisation `O((periods * order + periods) * n_series^3)`; recursive forecasts `O(steps * n_series * (1 + n_exog + order * n_series))` | QR work `<= 40,000,000` (`MAX_QR_WORK`), MA/prediction work `<= 40,000,000` (`MAX_VAR_VISITS`), designs `<= 1,000,000` entries, outputs `<= 1,000,000` entries; all checked before the heavy computation |
| `johansen_cointegration_series` (§10.18) | `2 * n_series` auxiliary QR factorisations `O(n_series * T * (k_ar_diff * n_series + d + 1)^2)` plus detrending, moment products and `O(n_series^3)` eigen/normalisation | work `<= 40,000,000` (`MAX_JOHANSEN_VISITS`), aggregate QR term also `<= 40,000,000` (`MAX_QR_WORK`), design `<= 1,000,000` entries, output `<= 1,000,000` entries; checked before allocating |
| `vecm_fit_series` / `vecm_forecast_series` (§10.19) | `(3*K + d)` augmented QR factorisations `O(T * (k_ar_diff * K + out + n_exog + 1)^2)` plus layout, moment products, `O((K+d)^3)` eigen/normalisation and the forecast recursion | fit work `<= 40,000,000` (`MAX_VECM_VISITS`), aggregate QR term also `<= 40,000,000` (`MAX_QR_WORK`), design `<= 1,000,000` entries, output `<= 1,000,000` entries, forecast points `<= 1,000,000` and prediction work `<= 40,000,000` (`MAX_VAR_VISITS`); checked before allocating |
| `varmax_fit_series` / `varmax_forecast_series` (§10.20) | `O(evaluations * (n * (m^3 + k*m^2 + k^3) + 256 * m^3))` multivariate Kalman work (one filter pass plus the Lyapunov doubling solve per evaluation) plus the stationarity retraction `O((1 + 12) * (24 * ((p*k)^3 + (q*k)^3) + 26 * ((p*k)^2 + (q*k)^2)))` (certified Gelfand upper bounds by companion squaring), the two-step OLS start with its rank-deficient ridge retry `O(k * (rows * regressors^2 + regressors^3))`, the `O(parameters^2)` inverse-Hessian workspace and `O(parameters^2)` likelihood evaluations for the observed-information Hessian | visits `<= 400,000,000` (`MAX_VARMAX_FIT_VISITS`); one evaluation pool `200..=4,000` (derived from the budget; below 200 errors); the two-step start runs first and the fallbacks only with the remaining `>= 100` evaluations; the multivariate filter core caps each pass at `n * (m^3 + k*m^2 + k^3) <= 400,000,000` (`MAX_STATESPACE_VISITS`) |
| `feature_selection_series` (`mutual_info`) | `O(n_features * rows^2)` brute force | pair visits `<= 40,000,000` (`MAX_MUTUAL_INFO_PAIR_VISITS`) |
| `rfe_series` (§10.2) | Householder QR `O(rows * Σ_m (m + 1)^2)` over every fitted size `m = k+1..=n_features` (one refit per elimination round) | QR work `<= 40,000,000` (`MAX_QR_WORK`) and matrix entries `<= 1,000,000` (`MAX_FEATURE_ENTRIES`) |
| SES/Holt/Holt-Winters/Theta fits | `O(starts * evaluations * n)` worst case, streaming SSE | visits `<= 40,000,000` (`MAX_FORECAST_FIT_SAMPLE_VISITS`); implied `n` ceilings 26,666 / 10,000 / 5,000 (Theta 26,666; options path: 11,428 / 5,000 / 3,333 per candidate, plus 301·n Box-Cox estimate visits when estimating `lambda`) |
| ETS selection | `O(candidates * starts * evaluations * n)` smoothing visits plus `2 * horizon * d^3` interval propagation (two dense `d x d` matrix products per step) | visits `<= 400,000,000` (`MAX_ETS_FIT_VISITS`); the general Kalman core is capped at `observations * state_dim^3 <= 400,000,000` (`MAX_STATESPACE_VISITS`) plus `observations * state_dim <= 4,000,000` stored state entries (`MAX_STATESPACE_STATE_ENTRIES`) |
| Unobserved components (§10.16) | `O(starts * evaluations * n * state_dim^3)` dense Kalman covariance work plus `2 * horizon * state_dim^3` forecast propagation | visits `<= 400,000,000` (`MAX_UC_FIT_VISITS`); `starts = clamp(params + 1, 4, 6)`, evaluations per start `100..=600` (derived from the budget; below 100 errors); the general Kalman core caps each pass separately |
| Forecast-options period searches / AR options (§10.12) | seasonal-naive `candidates * n + horizon` visits and Holt-Winters `candidates * starts * evals * n + horizon` visits (horizon charged once, for the winner's deferred forecasts — losing candidates generate none); AR QR + prediction work per candidate (or the single explicit-order fit; the search retains the winner's fit and generates its forecasts once, never refitting) | both `<= 40,000,000` (`MAX_FORECAST_FIT_SAMPLE_VISITS` / `MAX_QR_WORK`), plus 301·n Box-Cox estimate visits when estimating `lambda` on either AR path |
| resampled/design/feature/forecast outputs | linear in output | 1,000,000 entries each (`MAX_RESAMPLED_POINTS`, `MAX_DESIGN_ENTRIES`, `MAX_FEATURE_ENTRIES`, `MAX_FORECAST_POINTS`) |
| `merge_series` / `align_series` / `align_series_onto_inferred_grid` | linearithmic in total input | output entries `rows x series <= 1,000,000` (`MAX_MULTISERIES_ENTRIES`), checked before allocating |

Measured on the development machine at release (2026-12-15,
indicative): `dominant_fft_series` 2.1 ms native @8,000 (784 ms
before the FFT) and 80 ms @262,144; `rolling_features_series`
168 ms native / 334 ms Node WASM @4,000 full-length window (384 ms
native before), 302 ms Node WASM @100,000 with ~100-sample windows;
mutual information 27/184 ms native @1,600/4,000 rows × 2 columns;
rolling mean/std 5.8/41.7 ms native @4,000 full window;
autocorrelation (FFT path) 14.5 ms native @100,000 lag 1,000;
seasonal decomposition 50.6 ms native @20,000 period 1,000.
Reproduce locally (ignored by default — no CI bench service, by
owner decision):

```sh
cargo test --release --locked scale_timing_report -- --ignored --nocapture
```

Those shapes also have the reproducible, machine-readable form of
the coverage audits below — a manual timing-baseline audit (never
in the fast/pre-push hooks, no bench service) recording the median
of 5 release runs per shape (native, plus the Node WASM subset
tabulated in `docs/api-reference.md` §2.6 via the committed
`examples/node_timing.cjs` script) in
[`docs/timing-baseline.json`](docs/timing-baseline.json), with the
generated report in [`docs/timing-report.md`](docs/timing-report.md)
and generous factor-plus-absolute-floor `--compare` thresholds
(2.0× *and* +25 ms) so a constant-factor regression is a signal on
the recording machine, not a flaky gate:

```sh
wasm-pack build --release --locked --target nodejs --out-dir pkg
python3 verification/timing_audit.py --compare docs/timing-baseline.json
node examples/node_timing.cjs   # the Node WASM subset on its own
```

Rust line and region coverage is likewise a manual, local-only audit
(no percentage gate in the fast hooks — see
[`docs/coverage-report.md`](docs/coverage-report.md) for the recorded
baseline and the triage of every uncovered non-test line and region
in the production `src/*.rs` modules):

```sh
rustup component add llvm-tools-preview   # once per machine
python3 verification/coverage_audit.py --compare docs/coverage-baseline.json
```

The Python verification gate scripts that act as the trust anchor
(`verification/generate_fixtures.py` with its `EXPECTED_CSV_SHA256`
abort path, `verification/check_release_artefact.py`,
`verification/audit_dependencies.py`, `verification/coverage_audit.py`,
`verification/smoke_check.py` (the Docker `verify` CMD),
`verification/javascript_coverage_audit.py` (the JavaScript
audit's measuring tool), and
`verification/python_coverage_audit.py` itself) have the
mirror-image manual audit — likewise no percentage
gate in the hooks, no CI/CD (see
[`docs/python-coverage-report.md`](docs/python-coverage-report.md)
for the recorded baseline in `docs/python-coverage-baseline.json`
(schema 2: statement and branch counts plus uncovered branch arcs)
and the triage of every uncovered line and partial branch). The
measurement tool is
the pinned, dev-only host tool coverage.py (the ruff precedent: it
is **not** in `requirements-verification.txt` and **not** in the
Docker `verify` image):

```sh
python3 -m pip install coverage==7.18.0   # once per machine, dev-only
python3 verification/python_coverage_audit.py --compare docs/python-coverage-baseline.json
```

The two production JavaScript sources (`demo/demo.js` and
`verification/check_javascript.mjs`) have the mirror-image manual
audit — likewise no percentage gate in the hooks and no CI/CD
(see [`docs/javascript-coverage-report.md`](docs/javascript-coverage-report.md)
for the recorded baseline in
`docs/javascript-coverage-baseline.json` (schema 1: line counts
plus uncovered line ranges and UTF-16 code-unit-offset branch arcs) and the
triage of every uncovered line and branch). It needs only Node
>= 20 (standard library `NODE_V8_COVERAGE` merging across the
pure, web-glue and checker suites — no npm, no `package.json`, no
network) and a built web package whose `demo.js` copy it verifies
is byte-identical:

```sh
./demo/build.sh   # once, and after any demo.js change
python3 verification/javascript_coverage_audit.py --compare docs/javascript-coverage-baseline.json
```

## Browser demo

A minimal, dependency-free static page (`demo/`: plain HTML/CSS/JS, no
framework and no chart library) exercises the exported API end-to-end in a
real browser, served from the WASM build output itself. Build it and serve
the package over HTTP (WASM cannot be fetched from `file://` pages):

```sh
./demo/build.sh
python3 -m http.server 8000 --directory pkg
# then open http://localhost:8000/
```

`demo/build.sh` runs `wasm-pack build --release --locked --target web`
into `pkg/` and copies `demo/index.html`, `demo/styles.css`,
`demo/demo.js`, and `demo/air_passengers.csv` next to the generated
`time_series_wasm_v3.js` / `time_series_wasm_v3_bg.wasm`, plus the
repository-root `LICENSE` and `NOTICE` files (crate MIT licence and the
bundled-dataset attributions; see "Licence and dataset attribution"
below), so `pkg/` is servable as-is and carries its licence terms with
it (the Docker image's `pkg/` carries the same files; see
`DOCKER.md`). The page loads one bundled real dataset —
`demo/air_passengers.csv`, byte-identical to the canonical
`verification/fixtures/air_passengers.csv` (AirPassengers monthly totals,
1949–1960; provenance/licence in the fixture JSON) — and then runs, all
locally in WASM:

- **Analysis**: `descriptive_stats_series` (population moments) and
  `augmented_dickey_fuller_series` (lag 4, regression `"c"`), rendered as
  tables. Checkable anchors from the golden fixture: count 144, mean
  280.30, ADF statistic −0.986.
- **Feature selection**: `lag_features_series` (past-only lags 1–12) +
  `feature_selection_series` with a method selector
  (`pearson`/`spearman`/`f_regression`/`mutual_info`), ranked best-first
  in a table (Pearson puts lag 12 first, score 0.991, as in the golden
  fixture).
- **Prediction**: a forecast export (selector: Holt-Winters
  additive/multiplicative, seasonal-naive, AR(3), SES, Holt, Theta,
  ETS, SARIMA airline, AR with exog support, direct multi-step AR and
  unobserved components — the golden parameters) fitted on the first
  120 months only, mirroring the golden train/test split. The chart is
  inline SVG drawn by `demo.js` (solid = observed, dashed = forecast
  over the held-out 1959–1960 months, dotted = train/test split,
  dash-dot = the page-side SES one-step fitted re-fit over the training
  slice when SES is selected; never colour alone), and the metrics
  table shows the
  WASM training metrics from the flat `[forecasts, mae, rmse, mape]`
  output alongside held-out metrics scored in the page, which never
  entered the fit.
- **Error handling**: a *Run invalid-input checks* button (also run on
  load) makes deliberately invalid calls — empty input, duplicate
  timestamps, a NaN value, selection method `"kendall"`, horizon 0 — and
  displays each caught error's stable machine-readable code (parsed
  from the `[CODE]` prefix) plus its message verbatim; the page
  demonstrably keeps running afterwards because the boundary returns
  `Result`, never aborts.
- **Artefact size**: the page fetches the `.wasm` bytes itself, passes
  them to the loader, and displays the measured size and SHA-256 (via
  SubtleCrypto where the origin allows it, with a fallback label) next
  to `crate_version()` — compare the recorded release figure above
  (`time_series_wasm_v3_bg.wasm` is **897,526 bytes**).

With JavaScript disabled the page still explains the demo and points at
this README/`examples/node_placeholder.cjs`. Timestamps cross the
boundary as `BigInt64Array` exactly as in the Node example.
`demo/demo.js` keeps its pure logic (CSV parsing, time split, metrics,
export wrappers, SVG builder) DOM-free behind an injected WASM module,
so it is tested without a browser by `node --test demo/demo.test.mjs`
(stub WASM, deterministic) and statically by
`python3 -m pytest verification/test_browser_demo.py -q` (file/ID/export
wiring, dataset-vs-fixture identity, build-script and Docker packaging,
README commands). The fast pre-commit `node-check-demo-test` hook runs
the same pure-logic suite (after syntax-checking the changed JS files)
whenever JS files change; see "Pre-commit (local only)" below.

The browser glue at the bottom of `demo.js` (`fetchChecked`,
`initBrowser`, wasm init from fetched bytes, SubtleCrypto SHA-256 with
fallback, DOM rendering, submit/click handlers, error display) is
exercised — against the real `--target web` package, offline and with
no browser download — by `node --test demo/demo.web.test.mjs`. The
tooling is pinned explicitly: **Node >= 20 standard library only**
(no npm packages, no CDN, no network at test time) driving
`demo/web-glue-harness.mjs`, which installs a minimal DOM parsed from
the package's own `index.html`, stubs `fetch` to serve only the
bundled CSV and `.wasm` from the package directory, imports the
package's `demo.js` copy so its dynamic import and
`wasm.default({ module_or_path: wasmBytes })` init take the browser
path, and asserts the rendered tables (count 144, mean 280.30, ADF
statistic −0.986, Pearson lag 12 first at 0.991), the displayed
artefact size/SHA-256 recomputed from the fetched bytes, the chart,
the caught invalid-input rows from the real WASM boundary, the
submit/click handlers (including a caught failing run and recovery),
the SubtleCrypto-unavailable fallback, and the startup error when the
`.wasm` fetch fails. Run it after `./demo/build.sh`; the pre-push
`release-artefact-check` hook
(`python3 verification/check_release_artefact.py`) also builds a
scratch web package, copies the demo assets into it, and runs the
same harness against that build, so web-loader/glue regressions fail
the local gate. This replaces the manual real-browser check for
artefact loading and rendered-table/handler behaviour; the Node DOM
is not a browser engine, so layout/painting remain out of scope for
the automated check (open the served page above to eyeball those).

Agent skills for this project (found via `omni-skill-search`, with the
re-search procedure for future topics) are recorded in
[docs/project-skills.md](docs/project-skills.md).

## GitHub Pages site (`site/`), hosted by `pages.yml`

A Vite + React + TypeScript showcase of the same exports lives in
`site/`, built from shadcn/ui building blocks (`site/components.json`;
`site/src/components/ui/`: Button, Card, Tabs, Select, Table, Chart,
…) and Recharts graphs. It is the full showcase; the dependency-free
`demo/` page above remains the minimal no-framework example.

**Hosted on GitHub Pages.** The repository's sole GitHub Actions
workflow, `.github/workflows/pages.yml` (added at the owner's
request; it is a hosting deploy, not a general CI/test pipeline —
its build is gated by the site tests `site/build.sh` runs, so a
failing site test blocks the deploy; see "Goals and non-goals"),
installs the pinned Rust toolchain and `wasm-pack` plus Node 20,
runs `./site/build.sh`, and deploys the
result to GitHub Pages on every push to `main` (or manually via
`workflow_dispatch`). One-time setup: repository **Settings →
Pages → Source: GitHub Actions**. `./site/build.sh` produces the
self-contained hostable directory **`site/dist/`** — Vite bundle with
a relative base (`base: "./"`, so repository sub-paths work), the
`wasm-pack --target web` package under `wasm/`, a `.nojekyll` marker,
and the existing fixture datasets under `data/` — which the workflow
publishes with `upload-pages-artifact`/`deploy-pages` (any static
host can serve the same directory):

```sh
./site/build.sh                                     # WASM web pkg + datasets + coverage check + tests + type-check + Vite build -> site/dist/
python3 -m http.server 8000 --directory site/dist   # then open http://localhost:8000/
```

**Drop in a CSV and it just works**: any CSV with a timestamp column
(`timestamp_ms`, `date`, `time`, … — epoch-ms, epoch-seconds with a
`_s` header including fractional seconds converted to the nearest
millisecond, or ISO text parsed through `iso_timestamp_to_epoch_ms`)
plus numeric value columns(s) is sorted/de-duplicated explicitly
through WASM (`sort_series`/`deduplicate_series`), missing samples
are filled through `interpolate_series`/`impute_series`, and the
page then shows descriptive statistics + ADF, rolling mean/std,
ACF/PACF, seasonal decomposition and resampling charts, lag-feature
selection with a method selector and scores, and a forecast (every
forecast model variant, 80/20 time split) with held-out MAE/RMSE/MAPE next
to the WASM training metrics. **Auto mode (the default)** removes
even those choices: upload one CSV and it runs, in order — NaN
removal & cleaning first, then analysis, feature selection across
every auto method with a consensus (mean-rank) winner, then
prediction with every forecast model fitted and scored on the held-out
tail and the best auto-selected (lowest held-out RMSE among models
that have one — training RMSEs are never ranked against held-out
ones; a training-only pick is labelled as such) — shown as a
five-step stepper above the results (`site/src/lib/auto-pipeline.ts`;
the crate exports themselves still do no automatic selection, this
is site-level orchestration of the same explicit calls). Manual
mode re-enables the method/model selectors. The selector's bundled datasets are
the existing verified fixtures (AirPassengers, Mauna Loa CO₂,
sunspots, the seeded synthetic series, the generated DST
business-day series), copied from `verification/fixtures/` at build
time by `site/scripts/prepare-data.mjs` (never duplicated by hand;
licences in `NOTICE`), plus a multi-column hourly weather example from
the site's own test fixture so the exogenous/multivariate path is
reachable in-app. The **All WASM functions** tab runs one live
runner per export against the current dataset
(`site/src/lib/showcase.ts`), error cards included. Forecast-model
cards graph the training history and the forecast trajectory (with
prediction-interval bounds when the export returns them), so a flat
model is visible as such instead of only summarised in text. Every card
reports how long its function took, and every export that takes
arguments exposes them as editable inputs on its card: change a
value and that function re-runs immediately with the merged values
(defaults for everything untouched), with a per-card and a global
reset.

**In-app documentation and guided learning (offline).** The page carries
its own help centre: a searchable docs browser covering every UI option,
glossary concept, formula, citation and WASM export
(`site/src/lib/docs.ts`; per-export entries are generated from the live
showcase registry, so an export cannot ship undocumented), an example
dataset gallery with one-click load (`site/src/lib/examples.ts`), four
guided tutorials for Auto, Manual/exog, the custom chain builder and
configuration/sharing (`site/src/lib/tutorials.ts`), accessible tooltips on
every major control linking to their doc entries, and a "what ran" run trace
recording inputs, pipeline steps, analysis exports, worker status and
errors (`site/src/lib/run-trace.ts`). Everything is bundled in the JS
build, so docs search and navigation work offline on GitHub Pages; advanced
settings are progressively disclosed.

**Pre-commit gates** (in `.pre-commit-config.yaml`, stage
`pre-commit`, `files:`-filtered to site/WASM changes): the fast,
stdlib-only `site-wasm-coverage` hook
(`node site/scripts/check-wasm-coverage.mjs`) parses the exports from
`src/ffi.rs` and fails the commit if any export loses its showcase
entry or an actual call site under `site/src/`; the fast
`site-manual-forecast-models` hook
(`node site/scripts/check-manual-forecast-models.mjs`) fails the
commit if any applicable forecast/model export (js_name honoured) is
not selectable in manual pick mode in both the site and demo pickers,
or if a model key's own `runForecastModel` case does not dispatch the
export its manifest entry names (only documented non-model exports are
allowlisted); the `site-build`
hook (`sh site/build.sh`) auto-builds `site/dist/` — and runs the
site's Vitest suite and type-check — whenever the site or the WASM
surface changes (every build reinstalls the pinned dependencies with
`npm ci` from `site/package-lock.json`, so a stale `site/node_modules/`
can never satisfy a build after the lockfile changes;
`site/node_modules/`,
`site/dist/` and the copied datasets are gitignored). Manual
equivalents: `npm --prefix site test`,
`node --test site/scripts/check-wasm-coverage.test.mjs`,
`node --test site/scripts/check-manual-forecast-models.test.mjs`,
`python3 -m pytest verification/test_github_pages_site.py -q`. Site
internals, dataset/CSV rules and the exact hosting steps are in
[`site/README.md`](site/README.md); nothing in `demo/` changed
semantics (no npm/`package.json` there or at the repository root —
the site's manifest is `site/package.json`).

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
boundary inside WASM. Both pipelines also run the deterministic
boundary sweep (`src/boundary_sweep_tests.rs`): a fixed-seed
(xorshift64*, test code only — no new dependency) property-style
sweep of adversarial shapes and parameters (lengths 0/1/2 and
boundaries, duplicate/unsorted timestamps, NaN/±inf/`-0.0`/`±1e308`/
constant values, lag/period/order/horizon at `0`/`1`/`n-1`/`n`/
`u32::MAX`, window/step/bounds at `i64::MIN`/`i64::MAX`) through
all 91 exports — over 20,000 calls asserting `Ok` with
documented-shape finite outputs or a catchable `Err`, never a
panic — plus a coverage ledger requiring both outcomes per
fallible export:

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings -D clippy::cast_lossless -D clippy::cast_precision_loss -D clippy::doc_markdown -D clippy::explicit_iter_loop -D clippy::float_cmp -D clippy::manual_midpoint -D clippy::many_single_char_names -D clippy::missing_const_for_fn -D clippy::missing_errors_doc -D clippy::must_use_candidate -D clippy::needless_pass_by_value -D clippy::redundant_clone -D clippy::redundant_closure -D clippy::redundant_closure_for_method_calls -D clippy::similar_names -D clippy::too_many_lines -D clippy::unreadable_literal -D clippy::wildcard_imports
cargo test --locked
cargo test --locked generate_parity_report -- --ignored --nocapture   # regenerate docs/parity-report.{json,md}
cargo test --release --locked scale_timing_report -- --ignored --nocapture   # local scale timings for the work-budgeted exports (median-of-5 + timing_audit_json lines)
python3 verification/timing_audit.py --compare docs/timing-baseline.json   # manual timing-baseline audit, native + Node WASM (never a hook)
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps               # rustdoc, warnings denied (see src/lib.rs crate docs)
wasm-pack test --node
wasm-pack build --release --locked --target web
wasm-pack build --release --locked --target nodejs --out-dir pkg
node examples/node_placeholder.cjs   # Rust -> WASM -> JS end-to-end call
python3 verification/check_release_artefact.py   # both release builds + Node example + measured .wasm size/SHA-256 vs README/DOCKER.md (the pre-push release-artefact-check hook)
node --test demo/demo.test.mjs       # browser demo pure-logic tests (stub WASM)
node --test demo/demo.web.test.mjs   # browser demo glue against the real web package in pkg/ (after ./demo/build.sh; Node >= 20, offline, <1 s)
python3 -m pytest verification/test_browser_demo.py -q   # browser demo static checks
python3 -m pytest verification/ -q
python3 verification/audit_dependencies.py               # cargo-audit + pip-audit over the exact pins (network; the pre-push cargo-audit/pip-audit hooks)
```

## Python verification harness & golden fixtures

Normative description: [`docs/verification-harness.md`](docs/verification-harness.md).
Local scripts only (no CI/CD, no network at test time) verify every
export against Python library computations on real data:
`verification/generate_fixtures.py` builds committed fixtures under
`verification/fixtures/` — AirPassengers (monthly, 1949–1960), Mauna
Loa monthly CO2 in ppm (1959–1997, NOAA GML), yearly sunspots
(1700–2008, via statsmodels), plus a seeded (`seed=42`) synthetic
irregular series for the gap paths — each JSON recording provenance,
licence, CSV SHA-256, and golden cases computed with NumPy plus
SciPy/statsmodels/scikit-learn references for the analytics and
feature exports (descriptive moments and Pearson/Spearman
correlations vs `scipy.stats`, ACF/PACF/ADF/seasonal decomposition vs
`statsmodels.tsa`, rolling std vs pandas `rolling(std, ddof=0)`,
dominant FFT vs `numpy.fft.rfft`, F/MI selection scores vs
`sklearn.feature_selection`, RFE `ranking_`/`support_` vs
`sklearn.feature_selection.RFE(LinearRegression(), step=1)`, and —
on AirPassengers/CO2 strict
train/test splits — forecasts vs statsmodels `ExponentialSmoothing`
(heuristic initialisation; AR vs NumPy OLS/`AutoReg`, with loose
comparisons against estimated-init smoothers and `ARIMA(p,0,0)`,
since the Rust optimiser is not statsmodels' optimiser: per-case
6%/15% relative tolerances for the smoothers, exact for
seasonal-naive, 1e-6 for AR).
`src/golden_tests.rs` embeds the fixtures (`include_str!`) and compares
the Rust implementations within **1e-8** natively and **1e-6** under
WASM (forecast cases per their per-case tolerances above);
`verification/test_golden_fixtures.py` independently recomputes
every case with pandas/SciPy/statsmodels/scikit-learn (including
`scipy.fft.rfft`, `polyfit` slopes, and per-window statsmodels ACF for
the feature cases) and checks fixture integrity. The pinned
harness environment (NumPy/SciPy/statsmodels/scikit-learn/pandas,
exact versions) is `requirements-verification.txt` — harness only,
never a crate dependency (`serde_json` is a test-only dev-dependency
used to parse the fixture JSON; the release WASM artefact is
unaffected). Regenerate locally with
`python3 verification/generate_fixtures.py` (network needed only
there) and review the diff; regeneration first checks every
generated CSV against the pinned `EXPECTED_CSV_SHA256` hashes in
that script and aborts with nothing written on a silent upstream
revision — genuinely new upstream data is accepted only via the
explicit `--accept-new-upstream-data` opt-in, with the pin update
committed alongside the fixtures, parity report, and `NOTICE`
(see `docs/verification-harness.md`).

## Parity / tolerance report (generated)

[`docs/parity-report.md`](docs/parity-report.md) (machine-readable
twin: `docs/parity-report.json`) is **generated, never hand-edited**:
it summarises, per golden operation/exported function, the maximum
absolute error (and maximum relative error) between the native Rust
actuals and the Python-computed fixture `expected` values, with
success/error case counts and float-comparison counts. Regenerate
(deterministic, no timestamps) and review the diff with:

```sh
cargo test --locked generate_parity_report -- --ignored --nocapture
git diff docs/parity-report.json docs/parity-report.md
```

The normal `cargo test --locked` suite (and therefore the local
`cargo-test` pre-commit hook) fails while the committed report is
stale. Reading it: native comparisons use `1e-8` absolute+relative
(WASM re-runs the same cases at `1e-6`); integer-valued results are
exact (`max_abs_error = 0` by construction); the optimised smoothers
(SES/Holt/Holt-Winters) are the documented exception — per-case 6%
(forecasts) / 15% (metrics) relative tolerances against statsmodels'
heuristic-init fits, because the Rust optimiser is deterministic
multi-start Nelder-Mead over smoothing parameters only, not
statsmodels' L-BFGS-B (measured Holt-Winters forecasts within 3.6%;
AR-OLS is exact against `AutoReg` at 1e-6 relative). Per-function
Python references and the full tolerance table are in
[`docs/api-reference.md`](docs/api-reference.md) §3; the measured
prediction train/test table is in `docs/verification-harness.md`.

Real-data sources and licences (copied from the fixture manifests;
normative copies in `verification/fixtures/*.json`):

| Fixture | Data | Source | Licence |
| --- | --- | --- | --- |
| `air_passengers` | 144 monthly totals (thousands of passengers), 1949–1960 | R `datasets::AirPassengers` via Rdatasets (statsmodels `get_rdataset`); Box, Jenkins & Reinsel (1976) G | Rdatasets redistribution of the R data (repository licence GPL-3; underlying R data believed free to redistribute) |
| `mauna_loa_co2` | 468 monthly mean CO₂ (ppm) at Mauna Loa, 1959–1997 | NOAA GML `co2_mm_mlo.txt` (early data via C. D. Keeling, Scripps) | Free public use with attribution/citation per the NOAA GML notice in the source header |
| `sunspots` | 309 yearly sunspot numbers, 1700–2008 | National Geophysical Data Center via statsmodels (bundled, offline) | Public domain per the statsmodels dataset metadata |
| `synthetic_seeded` | 23 irregular seeded points (not observed data; gap paths) | Generated by `verification/generate_fixtures.py` (`default_rng(42)`) | Generated for this project; no external data |
| `calendar_dst_business_day` | 8 generated America/New_York business-day midnights across spring-forward, 2024-03-07…2024-03-18 | Generated by `verification/generate_fixtures.py` (`pandas.bdate_range`, offline) | Generated for this project; no external data |

The browser site additionally bundles its multi-column hourly weather
example (`weather_hourly`, January 2024, 744 rows) from
`site/src/lib/fixtures/weather.csv`: Open-Meteo historical weather API
(ERA5 reanalysis, retrieved 2026-12-20), licensed CC BY 4.0. It is not a
verification fixture, but it is attributed in `NOTICE` like the others.

## Licence and dataset attribution

- **Crate licence (MIT).** The Rust crate and the generated
  WebAssembly/JS package are licensed under the MIT License — see
  [`LICENSE`](LICENSE) (matching `license = "MIT"` in
  `Cargo.toml`). The canonical repository is
  <https://github.com/DeltaRule/omni-timeseries-wasm-v3> (matching the
  `repository` field in `Cargo.toml`).
- **Bundled datasets keep their own terms.** The five verification
  fixtures above plus the site's weather example are **not** covered by
  the crate MIT licence. [`NOTICE`](NOTICE)
  attributes each one — `air_passengers`, `mauna_loa_co2`,
  `sunspots`, `synthetic_seeded`, `calendar_dst_business_day` and
  `weather_hourly` (Open-Meteo, CC BY 4.0) — with its source name, source
  URL, citation, retrieval method, and licence copied exactly from
  the normative manifest in `verification/fixtures/<id>.json`
  (the table above is a summary of those manifests; the weather example's
  attribution comes from `site/src/lib/fixtures/README.md`); the CSV
  SHA-256 in `NOTICE` ties each attribution to the exact bundled CSV.
- **Redistribution.** The Docker runtime image and the `pkg/` demo
  package redistribute the artefact (and, for AirPassengers, a
  dataset copy), so `demo/build.sh` and the `Dockerfile` copy both
  `LICENSE` and `NOTICE` into `pkg/` next to the `.wasm`. Retain
  both files when redistributing `pkg/` or the exported Docker
  contents so downstream recipients get the crate licence and the
  dataset attributions together. Guarded by
  `verification/test_licence_metadata.py`.

## Unsupported features (explicit)

Each entry states its scope: either no export offers it, or it exists
only in the named explicit opt-in export (never in a default) —
"unsupported" elsewhere does not mean the capability is disabled
entirely. Full scoped list, including the researched follow-ons kept
for future work: `docs/api-reference.md` §5.

- **No CI/CD test pipeline by owner decision** — no hosted general
  test pipeline exists in this repository and the full checks are
  local; the sole GitHub Actions workflow
  (`.github/workflows/pages.yml`) builds `site/` (gated by the site
  tests its build script runs) and deploys it to GitHub Pages.
- No server/CLI/file, CSV or JSON I/O inside the crate, no
  streaming/incremental updates, no model persistence or returned
  fitted coefficients/smoothing parameters (reported AIC/BIC,
  selected orders and the §10.13 prediction intervals are the
  documented exceptions).
- No general IANA timezone database, historical DST rules outside
  the stated eras, holiday calendars, or leap-second representation
  (the §10.4 supported zone set only; `:60` errors); the
  pre-existing epoch-ms exports still do no calendar or frequency
  inference internally; no centred/forward *time-based* rolling
  windows (count-based trailing/centred/forward and EWMA rolling
  exist only as the explicit §10.7 opt-ins); no interpolation kinds
  beyond the explicit §10.6 set (linear/nearest/previous/next/
  not-a-knot cubic spline; no polynomial kind), no interpolating call
  extrapolates, and no missing-sample filling exists outside the
  explicit interpolating calls (the §10.6 exports and the §10.4
  `upsample_series_linear` / `resample_onto_inferred_grid_series`
  `"interpolate"` mode; the §10.9 `extrapolate_trend` edge-line fill
  is a decomposition option inside the observed range, not new
  samples). Sorting, deduplication, and
  multi-series merge/concat/alignment exist only as the explicit
  opt-in §10.5 exports — every strict export still rejects
  unsorted/duplicated input and takes one series per call, and
  merge/alignment never fill a missing sample.
- Phillips-Perron ships as `phillips_perron_series` with only arch's
  default Z-tau and `"c"`/`"ct"` trends exposed (no Z-alpha, no
  `"n"`); the other library options are fixed
  to documented values except where exposed explicitly (§§10.8–
  10.9: moments/ACF/PACF variants, ADF autolag/exog, Zivot-Andrews,
  KPSS, PP lag modes, one-sided/extrapolated/inferred-period seasonal
  decomposition; §10.11: spectral windows/scaling, rolling-column
  subsets).
  Spectrally there is no `nfft` padding/detrend menu and no window
  beyond the six documented periodic windows.
- No univariate methods beyond
  pearson/spearman/f_regression/mutual_info, and no multivariate
  selection beyond the explicit `rfe_series` (recursive elimination
  over an OLS base estimator) and the `feature_selection_series`
  `k`/threshold plumbing; no forward/backward stepwise or
  exhaustive-subset search. Discrete-data MI exists only as that
  export's explicit `mutual_info_mode` option, never as the default.
  (Lead/calendar/scaled features and custom rolling-statistic sets
  exist only as the explicit §10.11 opt-ins, never in the defaults.)
- No automatic period/order/model selection in the default
  forecast exports (the ADF `autolag` search, §10.9, and the §10.12
  `*_forecast_options_series` `AIC`/`BIC` searches are the explicit,
  selection-returning exceptions), and no damped trend, Box-Cox or
  other transforms, or scaling, inside the legacy forecast exports
  (damped trend and log/Box-Cox transforms exist only as the §10.12
  options-export opt-ins; the §10.11 matrix scaler is caller
  preprocessing),
  ETSModel selection exists only as the explicit
  `ets_forecast_series` §10.13 export (auto error/trend/seasonal over
  the documented grid, AIC/AICc/BIC, prediction intervals), and
  VAR(p) ships as the explicit §10.15 exports (`var_fit_series`,
  `var_select_order_series`, `var_forecast_series`,
  `var_irf_fevd_series`; no structural VAR, no reordering), the
  Johansen cointegration rank test ships as the explicit §10.18
  `johansen_cointegration_series`, VECM fitting/forecasting as the
  explicit §10.19 `vecm_fit_series`/`vecm_forecast_series`
  (documented deterministic subset, reduced-rank estimator),
  unobserved-components fitting ships as the explicit
  §10.16 `unobserved_components_forecast_series` (structural menu,
  exact diffuse Kalman MLE, prediction intervals), VARMAX(p, q)
  fitting/forecasting ships as the explicit §10.20
  `varmax_fit_series`/`varmax_forecast_series` (multivariate
  Kalman MLE, stationarity transform, Cholesky covariance,
  optional exog path and prediction intervals; no structural VAR),
  while MA/ARMA/ARIMA/SARIMA, exogenous regressors,
  prediction intervals, direct multi-step AR, and residual
  diagnostics exist only as the explicit §10.13 exports (the
  legacy AR export stays conditional-OLS AR(p)).

## Known deviations from SciPy / statsmodels / scikit-learn

Values match the libraries wherever both are defined; deviations are
deliberate and tabulated row-by-row in
`docs/data-contract.md` §11 (summary: `docs/api-reference.md` §6).
The load-bearing ones:

- **NaN/constant/empty inputs error** instead of returning NaN
  (SciPy/statsmodels/pandas) or force-finite caps (scikit-learn F) —
  with the sole explicit exception of the §10.6 NaN-as-missing
  exports (time-weighted linear where pandas `interpolate` is
  positional; edge runs error where pandas leaves NaN or
  `limit_direction="both"` extrapolates);
  duplicates/unsorted input error in the strict exports instead of
  pandas-style aggregate/sort (the opt-in §10.5 stable
  `sort_series`/`deduplicate_series` and error-or-drop
  merge/alignment are the explicit alternatives); empty buckets
  error atomically instead of emitting NaN rows.
- **Rolling is time-based** `(t-window_ms, t]` with population std —
  not pandas count-based windows or sample `ddof=1` std.
- **ACF/PACF/ADF domains are explicit**: oversized lags error instead
  of statsmodels truncation/coercion; the explicit ADF lag stays
  the default (`autolag` search and flat `exog` are explicit
  options, MacKinnon surfaces regression-only/nominal with exog),
  singular/perfect fits error instead of pseudo-inverse fallbacks;
  seasonal-decomposition NaN edges are omitted (finite outputs)
  unless `extrapolate_trend` is requested, and period inference
  happens only via the explicit `period=0` + `zone` option (the
  §10.4 inference). Phillips-Perron errors instead of arch's
  InfeasibleTestException/NaN on degenerate input, exposes only the
  default Z-tau surface, and resolves its Newey-West lag by this
  contract's auto/legacy/explicit modes (arch defaults to Schwert).
- **Feature prefixes omit incomplete rows** rather than NaN padding;
  feature-selection ranking ties break deterministically by lower
  index (scikit-learn `SelectKBest` ties are unspecified), constant
  columns/targets error for every method, and perfect-correlation F
  errors instead of scikit-learn's `f64::MAX` cap. MI reproduces
  scikit-learn's `random_state=42` jitter exactly (strict-`<`
  neighbour counts; the KD-tree radius-0 edge is the one documented
  implementation-defined difference), and its optional discrete modes
  follow scikit-learn's `discrete_mask`/Ross/contingency estimators.
  The optional `k`/threshold support mask is deterministic and
  ranking-consistent (`k > n_features` clamps like `SelectKBest`,
  `k = 0` is empty); threshold has no `SelectKBest` counterpart and is
  applied before the `k` prefix.
- **Prediction**: optimised smoothers use fixed heuristic initial
  states + multi-start Nelder-Mead (statsmodels defaults to
  L-BFGS-B over parameters *and* estimated initial states), so
  parity is asserted by 6%/15% closeness, not equality; AR is
  conditional OLS matching `AutoReg` exactly, while `ARIMA(p,0,0)`
  MLE agrees only at metric level (train RMSE within 0.2% on the
  golden splits, forecasts up to 7.8% apart at horizon 24). ETS
  selection uses the same heuristic initial states and a deterministic
  multi-start Nelder-Mead over statsmodels' bounded smoother
  coordinates (the selected model is asserted exactly; forecasts,
  AIC/BIC and interval half-widths are tolerance-checked), and its
  intervals are the exact statsmodels closed form for additive-error
  models but the documented delta-method approximation where
  statsmodels simulates. Metric
  windows are per-model documented constants, and a zero actual in
  the window errors MAPE instead of producing inf/NaN.
- **VAR** is equation-wise OLS with an always-present intercept
  (statsmodels SVD least squares; here Householder QR), order
  selection starting at `p = 1` (statsmodels also considers `p = 0`
  with a trend/exog), singular designs/covariances error instead of
  pseudo-inverse/NaN criteria, forecasts require the caller's future
  exog path, and orthogonalised IRFs/FEVDs use the lower Cholesky
  factor in the given variable order (no reordering). Everything else
  matches statsmodels at the global golden tolerance.

- **Calendar/frequency**: inference labels only complete patterns
  and errors `IRREGULAR_FREQUENCY` otherwise (pandas returns
  `None`); zones are the embedded supported set with era bounds
  (pandas/zoneinfo resolve any IANA name from tzdata);
  business-day grids use a Monday-Friday mask with no holidays
  (pandas `CustomBusinessDay` accepts holiday calendars); leap
  seconds are rejected (pandas' parser agrees).

## Pre-commit (local only)

`.pre-commit-config.yaml` runs local git hooks only. This is
explicitly not CI/CD: the sole GitHub Actions workflow
(`.github/workflows/pages.yml`) builds `site/` via `site/build.sh`
(whose site tests/type-check gate the Pages deploy) and deploys it;
it never runs this hook suite, and nothing runs the hooks anywhere
except a developer's own machine.

Install once per clone (requires Python/pip, plus the host Rust
toolchain from `rust-toolchain.toml` for the cargo hooks, plus
Node >= 20 for the JavaScript hook):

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
| `cargo-clippy` | `cargo clippy --locked --all-targets -- -D warnings -D clippy::cast_lossless -D clippy::cast_precision_loss -D clippy::doc_markdown -D clippy::explicit_iter_loop -D clippy::float_cmp -D clippy::manual_midpoint -D clippy::many_single_char_names -D clippy::missing_const_for_fn -D clippy::missing_errors_doc -D clippy::must_use_candidate -D clippy::needless_pass_by_value -D clippy::redundant_clone -D clippy::redundant_closure -D clippy::redundant_closure_for_method_calls -D clippy::similar_names -D clippy::too_many_lines -D clippy::unreadable_literal -D clippy::wildcard_imports` (the `-D clippy::...` flags are the named pedantic/nursery subset denied on the non-test lib only; test code allows them under `cfg(test)` — see the paragraph below) |
| `cargo-test` | `cargo test --locked` (native tests) |
| `cargo-doc` | `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps` (rustdoc, warnings denied) |
| `node-check-demo-test` | `node verification/check_javascript.mjs` — runs `node --check` on each changed JS/CJS/MJS file, then `node --test demo/demo.test.mjs` (Node >= 20 standard library only; no npm, no `package.json`. The web-glue harness `demo/demo.web.test.mjs` is syntax-checked here but executed only in the pre-push release gate below, which builds the web package it needs) |
| `site-wasm-coverage` | `node site/scripts/check-wasm-coverage.mjs` — Node >= 20 stdlib only (no npm install); parses the `#[wasm_bindgen]` exports from `src/ffi.rs` and fails the commit if any export is missing from the site showcase registry (`site/src/lib/showcase.ts`) or has no actual `.<export>(` call site in non-test `site/src` sources |
| `site-manual-forecast-models` | `node site/scripts/check-manual-forecast-models.mjs` — Node >= 20 stdlib only (no npm install); parses the forecast/model exports from `src/ffi.rs` (honouring `js_name`) and fails the commit if any applicable one is not selectable in manual pick mode in both pickers: `FORECAST_MODEL_KEYS` + `FORECAST_MODEL_EXPORTS` + the `runForecastModel` dispatch in `site/src/lib/pipeline.ts` (rendered by `App.tsx`), and `FORECAST_MODELS` runners in `demo/demo.js` + `#prediction-model` options in `demo/index.html`; each key's own switch case must dispatch the export its manifest entry maps it to (local helper calls resolved), and each demo `FORECAST_MODELS` entry must call the export its key maps to, not merely call it somewhere in the file. Only genuinely non-model exports are allowlisted, each with a documented reason (backtest helper, `*_forecast_options_series` variants, multivariate VAR); its Node tests prove a newly added un-wired export fails and a mis-wired key/case or swapped demo runner mismatch fails |
| `site-build` | `sh site/build.sh` — auto-builds the GitHub Pages-ready `site/dist/` (wasm-pack web package into `site/public/wasm/`, fixture-dataset preparation, the coverage check above, `npm ci` on every build from the pinned `site/package-lock.json` — never a stale `node_modules/` — the site Vitest suite, `tsc --noEmit`, and the Vite production build). `files:`-filtered to `site/`/`src/`/Cargo changes, so unrelated commits never trigger it |
| `ruff-check`, `ruff-format` | Python lint (with `--fix`; `E4`/`E7`/`E9`/`F` plus bugbear `B`, pyupgrade `UP`, import-order `I` and security `S` — style families such as `PLR`/`SIM`/`RET` deliberately excluded; see `pyproject.toml`) and format for `verification/`, configured in `pyproject.toml` (`[tool.ruff]`, target `py313`) |
| `mypy` | Python static type check for `verification/` (`python3 -m mypy verification/`), configured in `pyproject.toml` (`[tool.mypy]`, target `py313`, `ignore_missing_imports` for the stub-less scientific stack, `check_untyped_defs` so test-helper bodies are checked too). Pinned by the `mirrors-mypy` hook rev `v1.18.2` (`mypy==1.18.2`) in `.pre-commit-config.yaml` (the Ruff precedent; the hook installs its own pinned environment, so no host install is needed for the hook — for the manual command install `mypy==1.18.2` into the verification interpreter). Dev-only: not in `requirements-verification.txt`, not in the Docker `verify` image, and no CI/CD |

Some hooks fix files in place (`trailing-whitespace`,
`end-of-file-fixer`, `ruff-check --fix`, `ruff-format`); when one
modifies a file it fails that commit — review the change,
`git add` it, and commit again.

The `cargo-clippy` hook's `-D clippy::...` flags are the named subset
triaged from a full `-W clippy::pedantic -W clippy::nursery` probe of the
non-test library (190 warnings before the original triage, on the
pre-split single-file layout; re-probed after the split below; every
group in the subset is fixed or explicitly allowed, see below):
it applies to the non-test lib only — test code is allowed these lints
crate-wide under `cfg(test)` in `src/lib.rs`, so the `--all-targets` run
stays green without churning test code. Correctness/perf items were fixed
in the library (overflow-safe `f64::midpoint`, redundant
closures/clones, lossless casts); deliberate exceptions inside the subset
carry `#[allow(..., reason = "...")]` (exact float equality for
constant-series/tie detection, cohesive long functions, the Numerical
Recipes gamma transcription, the `map_err`/`wasm-bindgen` pass-by-value
signatures, and cast precision losses at counts far below 2^53). Two
pedantic/nursery groups are deliberately **not** enforced. The first is
`clippy::suboptimal_flops` (mul_add/FMA suggestions): a fused
multiply-add changes rounding versus the separate multiply/add the
Python golden references compute, and `wasm32-unknown-unknown` has no
hardware FMA, so `f64::mul_add` would be a slower software fallback
there. The second is `clippy::redundant_pub_crate`: after the module
split internal items carry explicit `pub(crate)` inside private
modules, which the nursery lint calls redundant next to `pub`;
retaining `pub(crate)` records the crate-internal intent independently
of module privacy. Re-probed after the split, a full
`cargo clippy --locked --lib -- -W clippy::pedantic -W clippy::nursery`
run reported 213 warnings (71 `suboptimal_flops`, 128
`redundant_pub_crate` — 92 functions, 15 constants, 14 structs,
7 enums — and 14 `wildcard_imports` in `features`/`ffi`/`forecast`/
`resampling`/`stats`). The non-test library now
uses explicit imports throughout — also expanding the
`pub use ffi::*` glob (not counted by the lint) to the explicit
`pub use ffi::{...}` re-export in `src/lib.rs` — and
`wildcard_imports` is in the gated subset above, so that probe now
reports 199 warnings in the two deliberately unenforced groups and no
wildcard imports. The
fast `cargo-doc` hook runs the documented rustdoc command with
`-D warnings`, so broken doc links fail locally at commit time. All of
this is local only, like every hook here — no CI/CD (owner non-goal).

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
| `release-artefact-check` | `python3 verification/check_release_artefact.py` — builds the release `--target nodejs` package and runs `node examples/node_placeholder.cjs` against it, builds the release `--target web` package, copies the demo assets into that scratch web build and runs the offline browser-glue harness (`node --test demo/demo.web.test.mjs`, Node >= 20 stdlib only, minimal DOM, no network) against it, and verifies the measured `.wasm` size/SHA-256 of both against the values recorded above and in `DOCKER.md` (re-record both documents in the same change when the artefact moves, like the parity report; the failure message prints the measured values) |
| `verification-pytest` | `python3 -m pytest verification/ -q` (the WASM/Python parity/verification harness extends this hook as exports are added) |
| `cargo-audit` | `python3 verification/audit_dependencies.py --cargo-only` — pinned `cargo-audit` over `Cargo.lock` (warnings also fail); see "Dependency vulnerability audit (local only)" below |
| `pip-audit` | `python3 verification/audit_dependencies.py --pip-only` — pinned `pip-audit` over `requirements-verification.txt`; see below |

Remote hook repositories (`pre-commit-hooks`, `ruff-pre-commit`,
`mirrors-mypy`) are
pinned to exact versions in the config; bump them with
`pre-commit autoupdate`, then re-run `pre-commit run --all-files`
(and the pre-push stage) before committing the bump. Ruff and mypy
are pinned there, not in `requirements-verification.txt`: they are
local development tools, not part of the verification runtime stack.

## Dependency vulnerability audit (local only)

Every dependency is pinned exactly (`wasm-bindgen =0.2.130` plus the
dev-dependencies in `Cargo.toml`/`Cargo.lock`; the full Python stack
in `requirements-verification.txt`), which gives reproducibility —
but pins age silently between deliberate stack bumps. The local
pre-push `cargo-audit`/`pip-audit` hooks (above) check the pins
against the advisory databases on every push, with no hosted CI
involved. The tools are host-installed and pinned exactly in
`verification/audit_dependencies.py` (the wrapper fails on a missing
or differently-versioned tool, with the install command):

```sh
cargo install --locked cargo-audit --version 0.23.0
python3 -m pip install pip-audit==2.10.1

python3 verification/audit_dependencies.py              # both stacks
python3 verification/audit_dependencies.py --cargo-only # the cargo-audit hook
python3 verification/audit_dependencies.py --pip-only   # the pip-audit hook
# raw equivalents (the wrapper additionally checks the tool versions):
cargo audit --file Cargo.lock
pip-audit -r requirements-verification.txt
```

Unlike the offline test suites the audit needs the network:
cargo-audit clones/fetches the RustSec advisory database under
`~/.cargo/advisory-db`, and pip-audit queries the PyPI
vulnerability service for the 33 pinned verification packages. It
never fixes anything itself (`pip-audit --fix` and unpinned upgrades
are deliberately not used): pins change only in reviewed changes.

**Remediation.** When the audit finds an advisory, bump the affected
pin deliberately in the same change — Rust: `Cargo.toml` exact pin
plus `cargo update -p <crate>` for the new `Cargo.lock`; Python:
`requirements-verification.txt` (re-freeze on CPython 3.13.5, rebuild
the `verify` target, regenerate fixtures/parity report as the stack
bump workflow requires) — then re-run the audit until clean. When
no fixed release exists yet, record the advisory in
`verification/dependency_audit_allowlist.json` (one entry per id,
with a non-empty reason: why the pinned version stays and what
removes it); the wrapper passes entries to the tools
(`--ignore`/`--ignore-vuln`), prints them with their reasons on
every run, and rejects malformed entries (`verification/
test_dependency_audit.py` guards the schema with stub tools, so the
fast suite stays offline). Remove an entry as soon as the pin is
bumped past it.

**Record (2026-12-15, first run against the then-current pins).**
cargo-audit reported three `serde_json` 1.0.149 advisories —
RUSTSEC-2026-0649, RUSTSEC-2026-0650, and RUSTSEC-2026-0659
(patched in >= 1.0.157/>= 1.0.156). Remediated, not allowlisted, by
bumping the exact dev-dependency pin to `serde_json = "=1.0.157"`
(`Cargo.lock` updated; `serde_json` is test-only and never reaches
the release WASM artefact, so the recorded artefact size is
unchanged). pip-audit over the 33 pinned verification packages
found no known vulnerabilities. The committed allowlist is
therefore empty, and both audits pass clean as run above.
