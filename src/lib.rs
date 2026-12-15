//! `time-series-wasm-v3`: time series analyser in Rust/WebAssembly.
//!
//! A small, typed `#[wasm_bindgen]` surface over flat, JS-friendly inputs,
//! with private internal types and `Result` (never a panic/abort) at the
//! boundary for every fallible operation.
//!
//! # Core data contract
//!
//! The full contract is documented in `docs/data-contract.md`; in short:
//!
//! * The time axis is UTC epoch milliseconds (`i64`). There is no timezone,
//!   calendar, leap-second, or inferred-frequency arithmetic anywhere:
//!   durations are plain millisecond differences.
//! * Windows partition time as half-open intervals `[start_ms, end_ms)`:
//!   inclusive start, exclusive end. A sample exactly at `end_ms` belongs
//!   to the next window. The one documented exception is a trailing
//!   rolling window anchored at a sample, `(t - window_ms, t]`, which
//!   must include its anchor sample (see `compute_rolling_mean`).
//! * A valid series is non-empty, has equally many timestamps/values,
//!   strictly increasing timestamps (duplicates and unsorted input are
//!   distinct errors), and finite (`f64`) values. Missing samples are
//!   gaps between observed timestamps, never NaN sentinels and never
//!   filled in silently.
//! * Downsampling aggregates observed samples per bucket; upsampling
//!   interpolates linearly only when `upsample_series_linear` is called
//!   explicitly, never extrapolates, and refuses to bridge a gap larger
//!   than the caller's `max_gap_ms`. No operation silently invents data.
//! * Every floating-point output is checked finite before it is returned
//!   and every division is guarded against a zero divisor.
//! * The analytics exports (descriptive statistics, rolling standard
//!   deviation, autocorrelation/partial autocorrelation, the
//!   Augmented Dickey-Fuller test, and seasonal decomposition) treat
//!   lags and seasonal periods as *observation counts* (the
//!   statsmodels convention), never as millisecond durations: the
//!   validated timestamp axis still establishes order/uniqueness/
//!   finiteness, but no cadence is inferred from millisecond spacing
//!   (see `docs/data-contract.md`).
//! * The feature exports (past-only lag features, time-windowed
//!   rolling feature rows, differencing, dominant FFT period/power,
//!   and univariate feature selection over a flat feature matrix)
//!   follow the same validated contract; lag/difference/FFT/selection
//!   counts are observations, rolling feature rows reuse the §7
//!   trailing time window, and every leakage/alignment rule is
//!   documented in `docs/data-contract.md` §10.2.
//! * The prediction exports (seasonal-naive, simple exponential
//!   smoothing, Holt linear trend, Holt-Winters additive/
//!   multiplicative, and OLS AR(p)) fit on the validated series as
//!   given (observation order; no cadence inferred, no scaling) and
//!   return a flat `[forecasts (horizon), mae, rmse, mape]` array:
//!   point forecasts plus training metrics over a documented fitted
//!   window (see `docs/data-contract.md` §10.3).
//! * Super-linear exports carry deterministic work budgets checked
//!   before the heavy computation (`TooMuchWork`): dominant FFT input
//!   capped at `MAX_FFT_POINTS` samples (Bluestein `O(n log n)`
//!   transform above 1,024 samples, direct DFT at/below), every
//!   trailing rolling export (`rolling_mean_series`,
//!   `rolling_std_series`, `rolling_features_series`) capped at
//!   `MAX_ROLLING_WINDOW_SAMPLES` total window samples computed by
//!   an `O(n)` two-pointer pre-scan, ACF/PACF autocovariances direct
//!   up to `MAX_AUTOCORRELATION_PAIR_VISITS` pair visits and
//!   FFT-based (`O(n log n)`, `n <= MAX_FFT_POINTS`) above it, PACF
//!   Levinson-Durbin at `MAX_PACF_LEVINSON_VISITS` coefficient
//!   visits, seasonal trend filtering at
//!   `MAX_SEASONAL_FILTER_VISITS` weighted visits, ADF/AR
//!   least-squares QR (plus AR fitted/forecast prediction) at
//!   `MAX_QR_WORK`, mutual information at
//!   `MAX_MUTUAL_INFO_PAIR_VISITS` pair visits, and optimised
//!   smoother fits at `MAX_FORECAST_FIT_SAMPLE_VISITS` worst-case
//!   objective visits (streaming SSE, no per-evaluation fitted
//!   allocation). Measured scale timings live in
//!   `docs/api-reference.md` §2.6, reproducible via the ignored
//!   `scale_timing_report` test.
//! * Deterministic validation order: series structure (length, emptiness,
//!   timestamp order, finite values), then scalar parameters, then
//!   per-window/range computation.
//! * Stable machine-readable error codes: every fallible export throws
//!   a JS string of the form `[CODE] <message>`, where `CODE` is the
//!   single-source `SeriesError::code()` for the variant (one unique,
//!   never-reused code per variant; see `docs/api-reference.md` §1.1
//!   for the variant → code → remediation table) and `<message>` is the
//!   human `Display` text verbatim. JS callers branch on the code
//!   (e.g. retryable budget codes vs fixable input codes) instead of
//!   substring-matching prose; the prose remains a substring after the
//!   prefix so existing substring matching keeps working. A prefix was
//!   chosen over a `js_sys::Error` with a `code` property so the thrown
//!   value stays a plain string and `wasm-bindgen` remains the only
//!   runtime dependency.
//!
//! Boundary shapes (see README.md "Exported API" for the JS view):
//! timestamps are `&[i64]` UTC epoch milliseconds (`bigint[]` /
//! `BigInt64Array` in JS), values are `&[f64]` or `Vec<f64>`
//! (`Float64Array` / `number[]` in JS), options are `&str`, and window
//! bounds are scalar `i64` epoch-ms (`bigint` in JS). Passing plain JS
//! numbers for an `i64` input throws in JS before entering WASM, which
//! is the correct typed behaviour for epoch-ms values.
//!
//! Allocations: `wasm-bindgen` copies flat slices into WASM linear
//! memory; `Vec<f64>` also allocates an owned buffer here. Resampling
//! allocates one output element per bucket/grid point, capped at
//! `MAX_RESAMPLED_POINTS` points checked *before* allocating so an
//! absurd grid fails with a catchable error instead of aborting. The
//! work-budgeted exports above are likewise checked before their
//! heavy computation, because a WASM call runs synchronously to
//! completion and cannot be cancelled mid-flight.
//! Parsing `&str` options allocates only on the error path (the
//! offending option is copied into the error message).
//!
//! # Goals and non-goals
//!
//! Goals: one boundary-validated, contract-first surface for JS
//! callers (flat arrays, catchable errors, finite outputs), verified
//! against the Python scientific stack (`SciPy` / statsmodels /
//! scikit-learn, with pandas/NumPy references) on real-data golden
//! fixtures, with `wasm-bindgen` as the only runtime dependency.
//!
//! Non-goals — explicitly unsupported (full list in
//! `docs/api-reference.md` §5 and `README.md`): **no CI/CD by owner
//! decision** (no hosted pipeline or GitHub Actions workflow exists
//! in this repository; checks are local pre-commit hooks and manual
//! commands only); no server/CLI/file I/O, streaming, or model
//! persistence; no timezone/calendar/frequency inference; no
//! NaN-as-missing, filling, deduplication, sorting, or multi-series
//! alignment; no count-based rolling windows; no interpolation
//! besides the explicit [`upsample_series_linear`] and no
//! extrapolation; no automatic lag/period/order/model selection
//! (no ADF `autolag`); no damped trend, transforms, internal
//! scaling, exogenous regressors, prediction intervals, or
//! SARIMA/state-space/VAR/ETS fitting. Library options are fixed to
//! the documented values in `docs/data-contract.md` (§§10–11), not
//! exposed as menus; known deviations from SciPy/statsmodels/
//! scikit-learn/pandas are tabulated there (summary in
//! `docs/api-reference.md` §6).
//!
//! # Quickstart
//!
//! Docker (pinned multi-stage image, see `DOCKER.md`):
//! `docker build -t time-series-wasm-v3:0.1.0 .` then
//! `docker run --rm time-series-wasm-v3:0.1.0` (the `--target verify`
//! image instead carries the pinned Python stack).
//!
//! Native: `cargo test --locked` (unit + golden tests through the
//! `rlib` at 1e-8), `cargo clippy --locked --all-targets -- -D warnings`
//! plus the named non-test-lib lint subset the `cargo-clippy` pre-commit
//! hook denies (see `.pre-commit-config.yaml`),
//! `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps`, and
//! `cargo fmt --all --check`.
//!
//! WASM: `wasm-pack build --release --locked --target nodejs` +
//! `node examples/node_placeholder.cjs` exercises every export from
//! JS; `wasm-pack test --node` re-runs the golden cases inside WASM
//! at 1e-6; `--target web` plus `./demo/build.sh` builds the browser
//! demo package. The full per-export reference (input shapes, units,
//! window/gap rules, Python reference and tolerance per function) is
//! `docs/api-reference.md`; `README.md` §"Exported API" is the quick
//! table.
//!
//! # Verification and parity report
//!
//! Every export is checked against Python-computed golden fixtures
//! (`verification/fixtures/`, generated by
//! `verification/generate_fixtures.py`; see
//! `docs/verification-harness.md`). The generated parity report —
//! maximum absolute/relative error per function over those fixtures —
//! lives in `docs/parity-report.md` / `docs/parity-report.json` and
//! is regenerated with
//! `cargo test --locked generate_parity_report -- --ignored --nocapture`;
//! the normal native test suite fails while the committed report is
//! stale. Tolerances: 1e-8 native / 1e-6 WASM globally, exact for
//! integer-valued results, with per-case forecast exceptions
//! (seasonal-naive global; AR 1e-6 pure relative vs
//! `AutoReg`/conditional OLS; optimised smoothers 6% forecasts /
//! 15% metrics relative vs statsmodels heuristic-init fits — the
//! Rust optimiser is deterministic multi-start Nelder-Mead, not
//! statsmodels' L-BFGS-B, so smoother parity is closeness, not
//! equality; see `docs/data-contract.md` §10.3).
//!
//! Line coverage of the non-test code is audited manually (like
//! `scale_timing_report`, never in the fast hooks) with
//! `python3 verification/coverage_audit.py`; the recorded baseline
//! and per-line triage live in `docs/coverage-report.md` /
//! `docs/coverage-baseline.json`.
//!
//! # Real-data sources and licences
//!
//! Golden fixtures use `AirPassengers` (R `datasets::AirPassengers` via
//! Rdatasets; GPL-3 redistribution terms recorded in the manifest),
//! Mauna Loa monthly CO2 in ppm (NOAA GML; free public use with
//! attribution/citation), yearly sunspots 1700–2008 (National
//! Geophysical Data Center via statsmodels; public domain), and a
//! seeded (`seed=42`) synthetic irregular series generated for this
//! project (no external data). The crate itself is MIT-licensed
//! (see `LICENSE`); bundled datasets keep their own terms (`NOTICE`).
//! Per-fixture source/citation/licence/SHA-256: each
//! `verification/fixtures/*.json` manifest; summary in `docs/api-reference.md` §4.

// Lint-subset scope: the fast local `cargo-clippy` pre-commit hook denies a
// named clippy subset (see `.pre-commit-config.yaml`) on the non-test library.
// `clippy::suboptimal_flops` (mul_add/FMA suggestions) is deliberately not in
// that subset: a fused multiply-add changes rounding versus the separate
// multiply/add operations the Python golden references compute, and
// `wasm32-unknown-unknown` has no hardware FMA, so `f64::mul_add` would fall
// back to a slower software implementation there.
// Test code — the `cfg(test)` modules in this file and the golden /
// boundary-sweep modules — is deliberately out of scope for that subset, so
// it is allowed crate-wide under `cfg(test)` only; the non-test library
// compilation (the `--lib` target inside `--all-targets`) is unaffected.
#![cfg_attr(
    test,
    allow(
        clippy::cast_lossless,
        clippy::cast_precision_loss,
        clippy::doc_markdown,
        clippy::explicit_iter_loop,
        clippy::float_cmp,
        clippy::manual_midpoint,
        clippy::many_single_char_names,
        clippy::missing_const_for_fn,
        clippy::missing_errors_doc,
        clippy::must_use_candidate,
        clippy::needless_pass_by_value,
        clippy::redundant_clone,
        clippy::redundant_closure,
        clippy::redundant_closure_for_method_calls,
        clippy::similar_names,
        clippy::too_many_lines,
        clippy::unreadable_literal,
        reason = "test code is out of scope for the non-test lib lint subset enforced by the cargo-clippy hook"
    )
)]

use std::fmt;

use wasm_bindgen::prelude::*;

/// Upper bound on resampled (downsampled bucket / upsampled grid) points
/// produced by one call. Checked before allocating so a hostile or buggy
/// range fails with `TooManyPoints` instead of exhausting WASM memory.
const MAX_RESAMPLED_POINTS: usize = 1_000_000;

/// Upper bound on ADF design-matrix entries (`observations x parameters`)
/// built by one call. Checked before allocating so a hostile lag/series
/// combination fails with `DesignTooLarge` instead of exhausting WASM
/// memory; the QR solve is also quadratic in the parameter count.
const MAX_DESIGN_ENTRIES: usize = 1_000_000;

/// Upper bound on feature-matrix entries (lag/rolling feature rows)
/// produced by one call. Checked before allocating so an absurd
/// lag/series combination fails with `TooManyFeatures` instead of
/// exhausting WASM memory.
const MAX_FEATURE_ENTRIES: usize = 1_000_000;

/// Upper bound on forecast horizon points produced by one call. Checked
/// before allocating (and before recursive AR forecasting) so an absurd
/// horizon fails with `TooManyForecasts` instead of exhausting memory.
const MAX_FORECAST_POINTS: usize = 1_000_000;

/// Upper bound on samples accepted by `dominant_fft_series` in one call.
/// The transform itself is `O(n log n)` (Bluestein convolution for
/// arbitrary `n`; see `fft_power_spectrum`), but the bounded input keeps
/// the `2^ceil(log2(2n-1))`-point convolution buffers — and therefore
/// the synchronous WASM call time — finite and documented. Checked
/// before allocating the centred copy.
const MAX_FFT_POINTS: usize = 1_000_000;

/// At or below this many samples the dominant-FFT bin search uses the
/// direct `O(n^2)` DFT (bit-identical to the historical implementation,
/// so exact-tie behaviour on small series cannot drift); above it the
/// Bluestein FFT path takes over.
const FFT_DIRECT_MAX_POINTS: usize = 1_024;

/// Upper bound on total trailing-rolling window samples visited by
/// one `rolling_mean_series`, `rolling_std_series`, or
/// `rolling_features_series` call, i.e. the sum over anchors of the
/// trailing-window sizes (`sum_i window_size_i`). The per-window
/// statistics are recomputed from each window's own samples (no
/// sliding subtraction), so this sum is the call's dominant work
/// term; it is computed with an `O(n)` two-pointer scan and checked
/// (`TooMuchWork`) *before* any window statistic is evaluated.
const MAX_ROLLING_WINDOW_SAMPLES: usize = 16_000_000;

/// Upper bound on pairwise point visits by one `mutual_info`
/// feature-selection call, i.e. `n_features * rows * rows`. The Kraskov
/// estimator is brute-force `O(n_features * rows^2)` (no KD-tree), so
/// this product is checked (`TooMuchWork`) before any column is scored.
const MAX_MUTUAL_INFO_PAIR_VISITS: usize = 40_000_000;

/// Upper bound on worst-case objective sample visits by one optimised
/// smoother fit (SES/Holt/Holt-Winters), i.e.
/// `starts * evaluations_per_start * n` for the fixed multi-start
/// Nelder-Mead budgets of each model. Actual fits usually converge far
/// below the evaluation caps; the budget bounds the *worst* case a
/// synchronous WASM call can be asked to run, and is checked
/// (`TooMuchWork`) before optimisation starts.
const MAX_FORECAST_FIT_SAMPLE_VISITS: usize = 40_000_000;

/// Upper bound on direct autocovariance pair visits by one
/// `autocorrelation_series` call (the numerator sums plus the
/// lag-0 denominator pass: `sum_{k=0..max_lag} (n-k)`) or
/// adjusted-autocovariance gamma computation by one
/// `partial_autocorrelation_series` call (the same sum). Above
/// the bound the same sums are
/// computed by an `O(n log n)` FFT convolution (zero-padded
/// power-spectrum inversion, reusing `fft_pow2`) when
/// `n <= MAX_FFT_POINTS`; a larger series whose direct sum exceeds
/// the bound is rejected (`TooMuchWork`) before the centred copy is
/// allocated. At or below the bound the historical direct summation
/// order is kept bit-for-bit.
const MAX_AUTOCORRELATION_PAIR_VISITS: usize = 40_000_000;

/// Upper bound on Levinson-Durbin coefficient visits by one
/// `partial_autocorrelation_series` call, i.e. `max_lag * (max_lag - 1)`
/// (the numerator and coefficient-update loops together visit
/// `2 * sum_{k=2..max_lag} (k-1)` coefficients). The recursion is
/// inherently quadratic in the lag count, so this shapes the call
/// even when the autocovariances come from the FFT path. Checked
/// (`TooMuchWork`) before any autocovariance is computed.
const MAX_PACF_LEVINSON_VISITS: usize = 40_000_000;

/// Upper bound on centred-filter weighted visits by one
/// `seasonal_decompose_series` call, i.e.
/// `trend_count * filter_len` with `filter_len = period + 1` for
/// even periods and `period` for odd ones. The trend filter is
/// recomputed from each window's own samples (a prefix/sliding sum
/// would change overflow behaviour for extreme values), so this
/// product is the call's dominant work term when the period is a
/// large fraction of `n`. Checked (`TooMuchWork`) before the trend
/// loop, after the period/positivity validation.
const MAX_SEASONAL_FILTER_VISITS: usize = 40_000_000;

/// Upper bound on least-squares work units (`rows * params^2`, the
/// Householder QR dominant term) for one ADF or AR fit. The
/// `MAX_DESIGN_ENTRIES` cap bounds only the design size
/// (`rows * params`): a 1,000 x 1,000 design fits under it yet
/// needs ~1e9 QR operations, so the quadratic product is checked
/// (`TooMuchWork`) before the design is allocated. For AR the
/// counted work also includes the fitted-window and recursive
/// forecast prediction loops, `(observations + horizon) * order`.
const MAX_QR_WORK: usize = 40_000_000;

/// Fixed neighbour count for the mutual-information estimator
/// (scikit-learn `mutual_info_regression`'s default `n_neighbors`).
const MI_N_NEIGHBORS: usize = 3;

/// Fixed legacy-MT19937 seed for the mutual-information tie-breaking
/// jitter (the harness calls scikit-learn with `random_state=42`).
const MI_RANDOM_STATE_SEED: u32 = 42;

/// Error type for the series operations.
///
/// Deliberately private: JS and native callers only ever see the
/// `Result` at the boundary (`Err(JsValue)` carrying this message), so
/// the internal representation can change without breaking the API.
#[derive(Debug, PartialEq)]
enum SeriesError {
    /// Input slice/vector was empty.
    EmptyInput,
    /// Timestamps and values had different lengths.
    LengthMismatch { timestamps: usize, values: usize },
    /// A value was NaN or infinite.
    NonFiniteValue { index: usize },
    /// A computed result overflowed to a non-finite value.
    NonFiniteResult,
    /// A timestamp repeated its predecessor (also covers the all-equal
    /// case: the second sample is the first duplicate).
    DuplicateTimestamp { index: usize, timestamp_ms: i64 },
    /// A timestamp was earlier than its predecessor.
    UnsortedTimestamp {
        index: usize,
        previous_ms: i64,
        current_ms: i64,
    },
    /// Placeholder-summary `&str` option was not recognised.
    UnknownOption(String),
    /// Downsample aggregation `&str` was not recognised.
    UnknownAggregation(String),
    /// Window bound start was not before the (exclusive) end.
    InvalidWindow { start_ms: i64, end_ms: i64 },
    /// Downsample bucket width was zero or negative.
    InvalidBucketWidth { bucket_ms: i64 },
    /// Upsample grid step was zero or negative.
    InvalidStep { step_ms: i64 },
    /// Upsample `max_gap_ms` was negative.
    InvalidMaxGap { max_gap_ms: i64 },
    /// Rolling window length was zero or negative.
    InvalidRollingWindow { window_ms: i64 },
    /// Gap-count threshold was negative.
    InvalidGapThreshold { threshold_ms: i64 },
    /// A half-open window/bucket contained no samples, so a mean/min/max
    /// style aggregate over it is undefined (never reported as NaN).
    EmptyWindow { start_ms: i64, end_ms: i64 },
    /// Downsample bucket `index` contained no samples.
    EmptyBucket {
        index: usize,
        start_ms: i64,
        end_ms: i64,
    },
    /// An upsample grid point lay outside `[first_ms, last_ms]`; the
    /// contract is no extrapolation, so this is an error, not a guess.
    GridPointOutOfRange {
        timestamp_ms: i64,
        first_ms: i64,
        last_ms: i64,
    },
    /// Interpolation would have to bridge the gap before sample `index`,
    /// which is larger than the caller explicitly allowed.
    GapTooLarge {
        index: usize,
        gap_ms: i128,
        max_gap_ms: i64,
    },
    /// A mean-like divisor was zero (guarded; division never happens).
    ZeroDivisor,
    /// Two bracketing timestamps were equal (defensive; validated series
    /// have strictly increasing timestamps, so this cannot be reached
    /// through the public boundary today).
    ZeroDuration,
    /// Checked `i64` arithmetic overflowed (e.g. a gap wider than the
    /// `i64` return type can represent). Never silently wrapped.
    ArithmeticOverflow,
    /// A resampling grid/bucket count exceeded the safety cap.
    TooManyPoints { count: u128, limit: usize },
    /// A count did not fit in the `u32` returned to JS (checked, never
    /// silently truncated).
    CountOutOfRange { count: usize },
    /// ADF regression `&str` was not recognised.
    UnknownRegression(String),
    /// Seasonal-decomposition model `&str` was not recognised.
    UnknownSeasonalModel(String),
    /// The series is constant, so a variance-normalised statistic
    /// (skew/kurtosis, ACF/PACF, ADF) is undefined. SciPy/statsmodels
    /// return NaN here; this contract errors instead (see
    /// `docs/data-contract.md`).
    ZeroVariance,
    /// A lag exceeded the largest lag defined for this series/operation.
    LagTooLarge { max_lag: u32, max_allowed: i64 },
    /// Seasonal period was < 2 or the series holds fewer than two whole
    /// cycles (`observations < 2 * period`).
    InvalidPeriod { period: u32, observations: usize },
    /// Too few regression observations for the parameter count
    /// (non-positive residual degrees of freedom).
    InsufficientObservations {
        observations: usize,
        parameters: usize,
    },
    /// A least-squares/Levinson system was exactly singular (zero pivot).
    /// statsmodels falls back to a pseudo-inverse; this contract errors.
    SingularDesign,
    /// The ADF regression fit perfectly (zero residual variance), so the
    /// t-statistic would be a division by a zero standard error.
    ZeroResidualVariance,
    /// A multiplicative decomposition met a zero/negative value.
    NonPositiveValue { index: usize },
    /// An ADF design matrix exceeded the safety cap on entries.
    DesignTooLarge { entries: u128, limit: usize },
    /// A feature/differencing lag was zero.
    InvalidLag { lag: u32 },
    /// Feature-selection method `&str` was not recognised.
    UnknownSelectionMethod(String),
    /// Flat feature matrix shape did not match rows x features.
    InvalidFeatureShape {
        entries: usize,
        rows: usize,
        n_features: u32,
    },
    /// Too few samples for the requested statistic.
    InsufficientSamples { required: usize, actual: usize },
    /// A feature matrix exceeded the safety cap on entries.
    TooManyFeatures { count: u128, limit: usize },
    /// Forecast horizon was zero.
    InvalidHorizon { horizon: u32 },
    /// Forecast horizon exceeded the safety cap on forecast points.
    TooManyForecasts { horizon: u32, limit: usize },
    /// AR order was zero (an AR(p) forecast here has p >= 1).
    InvalidOrder { order: u32 },
    /// Seasonal-naive period was zero or left no fitted observation
    /// (period must be at least 1 and less than the observation count).
    InvalidForecastPeriod { period: u32, observations: usize },
    /// A training actual value in the metric window was zero, so MAPE
    /// (a mean of |error / actual| terms) is undefined at that index.
    ZeroActualValue { index: usize },
    /// A deterministic work budget for a super-linear export was
    /// exceeded (FFT input size, rolling window samples,
    /// autocorrelation pair visits / PACF Levinson visits, seasonal
    /// filter visits, ADF/AR QR work, mutual-information pair
    /// visits, or smoother-fit objective visits). Checked before
    /// the heavy computation so an oversized call fails fast with
    /// a catchable error instead of freezing the synchronous WASM
    /// call; `work` is in the operation's documented work units
    /// (see `docs/api-reference.md`).
    TooMuchWork {
        operation: &'static str,
        work: u128,
        limit: usize,
    },
}

impl fmt::Display for SeriesError {
    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive match rendering every SeriesError variant; splitting it would scatter the variant-to-message mapping without adding reuse"
    )]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "empty input: at least one sample is required"),
            Self::LengthMismatch { timestamps, values } => write!(
                f,
                "length mismatch: {timestamps} timestamps for {values} values"
            ),
            Self::NonFiniteValue { index } => {
                write!(f, "non-finite value at index {index}")
            }
            Self::NonFiniteResult => write!(f, "non-finite result: sum overflowed"),
            Self::DuplicateTimestamp {
                index,
                timestamp_ms,
            } => write!(
                f,
                "duplicate timestamp {timestamp_ms} at index {index}: timestamps must be \
                 unique; deduplicate explicitly before calling"
            ),
            Self::UnsortedTimestamp {
                index,
                previous_ms,
                current_ms,
            } => write!(
                f,
                "timestamps must be strictly increasing (decrease at index {index}: \
                 {previous_ms} -> {current_ms}); sort explicitly before calling"
            ),
            Self::UnknownOption(option) => write!(
                f,
                "unknown option {option:?}: expected \"\", \"summary\" or \"mean\""
            ),
            Self::UnknownAggregation(option) => write!(
                f,
                "unknown aggregation {option:?}: expected \"mean\", \"sum\", \"min\", \
                 \"max\" or \"count\""
            ),
            Self::InvalidWindow { start_ms, end_ms } => write!(
                f,
                "invalid window [{start_ms}, {end_ms}): start must be before end"
            ),
            Self::InvalidBucketWidth { bucket_ms } => write!(
                f,
                "invalid bucket width {bucket_ms}: bucket_ms must be positive"
            ),
            Self::InvalidStep { step_ms } => {
                write!(f, "invalid grid step {step_ms}: step_ms must be positive")
            }
            Self::InvalidMaxGap { max_gap_ms } => write!(
                f,
                "invalid max_gap_ms {max_gap_ms}: max_gap_ms must not be negative"
            ),
            Self::InvalidRollingWindow { window_ms } => write!(
                f,
                "invalid rolling window {window_ms}: window_ms must be positive"
            ),
            Self::InvalidGapThreshold { threshold_ms } => write!(
                f,
                "invalid gap threshold {threshold_ms}: threshold_ms must not be negative"
            ),
            Self::EmptyWindow { start_ms, end_ms } => write!(
                f,
                "empty window [{start_ms}, {end_ms}): no samples, aggregate is undefined"
            ),
            Self::EmptyBucket {
                index,
                start_ms,
                end_ms,
            } => write!(
                f,
                "empty bucket {index} [{start_ms}, {end_ms}): no samples in bucket"
            ),
            Self::GridPointOutOfRange {
                timestamp_ms,
                first_ms,
                last_ms,
            } => write!(
                f,
                "grid point {timestamp_ms} is outside the observed range \
                 [{first_ms}, {last_ms}]: extrapolation is not supported"
            ),
            Self::GapTooLarge {
                index,
                gap_ms,
                max_gap_ms,
            } => write!(
                f,
                "gap of {gap_ms} ms before index {index} exceeds max_gap_ms \
                 {max_gap_ms}: refusing to interpolate across a large gap"
            ),
            Self::ZeroDivisor => {
                write!(
                    f,
                    "division by zero: aggregate over zero samples is undefined"
                )
            }
            Self::ZeroDuration => {
                write!(f, "zero duration: bracketing timestamps are equal")
            }
            Self::ArithmeticOverflow => {
                write!(f, "arithmetic overflow: result does not fit in i64")
            }
            Self::TooManyPoints { count, limit } => write!(
                f,
                "too many resampled points: {count} requested, limit is {limit}"
            ),
            Self::CountOutOfRange { count } => {
                write!(f, "count {count} does not fit in u32")
            }
            Self::UnknownRegression(option) => write!(
                f,
                "unknown regression {option:?}: expected \"c\", \"ct\", \"ctt\" or \"n\""
            ),
            Self::UnknownSeasonalModel(option) => write!(
                f,
                "unknown seasonal model {option:?}: expected \"additive\" or \
                 \"multiplicative\""
            ),
            Self::ZeroVariance => write!(
                f,
                "zero variance: series is constant, so the statistic is undefined \
                 (libraries return NaN here; this contract errors instead)"
            ),
            Self::LagTooLarge {
                max_lag,
                max_allowed,
            } => write!(
                f,
                "lag {max_lag} exceeds the maximum allowed lag {max_allowed} \
                 for this series"
            ),
            Self::InvalidPeriod {
                period,
                observations,
            } => write!(
                f,
                "invalid period {period} for {observations} observations: \
                 period must be at least 2 and the series must hold at least \
                 two complete cycles"
            ),
            Self::InsufficientObservations {
                observations,
                parameters,
            } => write!(
                f,
                "insufficient observations: {observations} regression \
                 observations for {parameters} parameters"
            ),
            Self::SingularDesign => write!(
                f,
                "singular design: regression system has a zero pivot \
                 (collinear regressors)"
            ),
            Self::ZeroResidualVariance => write!(
                f,
                "zero residual variance: regression fits perfectly, so the \
                 test statistic is undefined"
            ),
            Self::NonPositiveValue { index } => write!(
                f,
                "non-positive value at index {index}: multiplicative \
                 seasonality requires strictly positive values"
            ),
            Self::DesignTooLarge { entries, limit } => write!(
                f,
                "design too large: {entries} entries requested, limit is {limit}"
            ),
            Self::InvalidLag { lag } => {
                write!(f, "invalid lag {lag}: lag must be at least 1 observation")
            }
            Self::UnknownSelectionMethod(method) => write!(
                f,
                "unknown selection method {method:?}: expected \"pearson\", \
                 \"spearman\", \"f_regression\" or \"mutual_info\""
            ),
            Self::InvalidFeatureShape {
                entries,
                rows,
                n_features,
            } => write!(
                f,
                "invalid feature matrix shape: {entries} entries for {rows} \
                 rows x {n_features} features (row-major)"
            ),
            Self::InsufficientSamples { required, actual } => write!(
                f,
                "insufficient samples: {actual} provided, at least {required} required"
            ),
            Self::TooManyFeatures { count, limit } => write!(
                f,
                "too many feature entries: {count} requested, limit is {limit}"
            ),
            Self::InvalidHorizon { horizon } => write!(
                f,
                "invalid horizon {horizon}: horizon must be at least 1 forecast step"
            ),
            Self::TooManyForecasts { horizon, limit } => write!(
                f,
                "too many forecast points: {horizon} requested, limit is {limit}"
            ),
            Self::InvalidOrder { order } => {
                write!(f, "invalid AR order {order}: order must be at least 1 lag")
            }
            Self::InvalidForecastPeriod {
                period,
                observations,
            } => write!(
                f,
                "invalid seasonal-naive period {period} for {observations} \
                 observations: period must be at least 1 and less than the \
                 observation count"
            ),
            Self::ZeroActualValue { index } => write!(
                f,
                "zero actual value at index {index}: MAPE is undefined for a \
                 zero actual (training metrics are an error, never NaN)"
            ),
            Self::TooMuchWork {
                operation,
                work,
                limit,
            } => write!(
                f,
                "too much work for {operation}: {work} work units requested, \
                 limit is {limit}; reduce the input size (split or \
                 downsample the series) before calling"
            ),
        }
    }
}

impl SeriesError {
    /// Stable, machine-readable code for this error variant.
    ///
    /// One code per variant, defined here as the single source of truth
    /// and never changed or reused for a different meaning (a new
    /// variant gets a new code). JS callers branch on this code —
    /// e.g. `TOO_MUCH_WORK` (reduce/split the input and retry) versus
    /// the fixable-input codes (do not retry unchanged) — instead of
    /// substring-matching the human message. The full
    /// variant → code → meaning/remediation table is in
    /// `docs/api-reference.md` §1.1.
    const fn code(&self) -> &'static str {
        match self {
            Self::EmptyInput => "EMPTY_INPUT",
            Self::LengthMismatch { .. } => "LENGTH_MISMATCH",
            Self::NonFiniteValue { .. } => "NON_FINITE_VALUE",
            Self::NonFiniteResult => "NON_FINITE_RESULT",
            Self::DuplicateTimestamp { .. } => "DUPLICATE_TIMESTAMP",
            Self::UnsortedTimestamp { .. } => "UNSORTED_TIMESTAMP",
            Self::UnknownOption(_) => "UNKNOWN_OPTION",
            Self::UnknownAggregation(_) => "UNKNOWN_AGGREGATION",
            Self::InvalidWindow { .. } => "INVALID_WINDOW",
            Self::InvalidBucketWidth { .. } => "INVALID_BUCKET_WIDTH",
            Self::InvalidStep { .. } => "INVALID_STEP",
            Self::InvalidMaxGap { .. } => "INVALID_MAX_GAP",
            Self::InvalidRollingWindow { .. } => "INVALID_ROLLING_WINDOW",
            Self::InvalidGapThreshold { .. } => "INVALID_GAP_THRESHOLD",
            Self::EmptyWindow { .. } => "EMPTY_WINDOW",
            Self::EmptyBucket { .. } => "EMPTY_BUCKET",
            Self::GridPointOutOfRange { .. } => "GRID_POINT_OUT_OF_RANGE",
            Self::GapTooLarge { .. } => "GAP_TOO_LARGE",
            Self::ZeroDivisor => "ZERO_DIVISOR",
            Self::ZeroDuration => "ZERO_DURATION",
            Self::ArithmeticOverflow => "ARITHMETIC_OVERFLOW",
            Self::TooManyPoints { .. } => "TOO_MANY_POINTS",
            Self::CountOutOfRange { .. } => "COUNT_OUT_OF_RANGE",
            Self::UnknownRegression(_) => "UNKNOWN_REGRESSION",
            Self::UnknownSeasonalModel(_) => "UNKNOWN_SEASONAL_MODEL",
            Self::ZeroVariance => "ZERO_VARIANCE",
            Self::LagTooLarge { .. } => "LAG_TOO_LARGE",
            Self::InvalidPeriod { .. } => "INVALID_PERIOD",
            Self::InsufficientObservations { .. } => "INSUFFICIENT_OBSERVATIONS",
            Self::SingularDesign => "SINGULAR_DESIGN",
            Self::ZeroResidualVariance => "ZERO_RESIDUAL_VARIANCE",
            Self::NonPositiveValue { .. } => "NON_POSITIVE_VALUE",
            Self::DesignTooLarge { .. } => "DESIGN_TOO_LARGE",
            Self::InvalidLag { .. } => "INVALID_LAG",
            Self::UnknownSelectionMethod(_) => "UNKNOWN_SELECTION_METHOD",
            Self::InvalidFeatureShape { .. } => "INVALID_FEATURE_SHAPE",
            Self::InsufficientSamples { .. } => "INSUFFICIENT_SAMPLES",
            Self::TooManyFeatures { .. } => "TOO_MANY_FEATURES",
            Self::InvalidHorizon { .. } => "INVALID_HORIZON",
            Self::TooManyForecasts { .. } => "TOO_MANY_FORECASTS",
            Self::InvalidOrder { .. } => "INVALID_ORDER",
            Self::InvalidForecastPeriod { .. } => "INVALID_FORECAST_PERIOD",
            Self::ZeroActualValue { .. } => "ZERO_ACTUAL_VALUE",
            Self::TooMuchWork { .. } => "TOO_MUCH_WORK",
        }
    }

    /// The message thrown to JS: `[CODE] ` followed by the `Display`
    /// message verbatim.
    ///
    /// The human message is preserved exactly as a substring (after
    /// the prefix), so existing substring/`RegExp` matching on the
    /// message keeps working; only the leading `[CODE] ` is new. JS
    /// parses the code from the prefix (`/^\[([A-Z_]+)\] /`) and
    /// branches on it without touching the prose. A documented prefix
    /// was chosen over a `js_sys::Error` carrying a `code` property
    /// because it keeps the thrown value a plain string (the shape
    /// every existing JS caller already catches and stringifies) and
    /// adds no `js-sys` runtime dependency — `wasm-bindgen` remains
    /// the only runtime dependency.
    fn boundary_message(&self) -> String {
        format!("[{}] {}", self.code(), self)
    }
}

impl std::error::Error for SeriesError {}

/// Map an internal error to the JS value thrown at the boundary.
///
/// This is the single place where internal errors cross into JS, so no
/// boundary function needs to format (or panic on) its own errors.
#[allow(
    clippy::needless_pass_by_value,
    reason = "the owned error is consumed by map_err at every boundary call site; taking a reference would force a closure at each site and save no clone"
)]
fn to_js_value(error: SeriesError) -> JsValue {
    JsValue::from_str(&error.boundary_message())
}

/// Placeholder summary modes selectable through the `&str` options input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SummaryMode {
    /// Full `count=..;start_ms=..;end_ms=..;mean=..;min=..;max=..` text.
    Summary,
    /// Only `mean=..` text.
    Mean,
}

/// Parse the `&str` options input.
///
/// Surrounding whitespace is trimmed and matching is case-sensitive:
/// `""` and `"summary"` select the full summary, `"mean"` selects the
/// mean only, anything else is an error.
fn parse_summary_mode(options: &str) -> Result<SummaryMode, SeriesError> {
    match options.trim() {
        "" | "summary" => Ok(SummaryMode::Summary),
        "mean" => Ok(SummaryMode::Mean),
        other => Err(SeriesError::UnknownOption(other.to_owned())),
    }
}

/// Aggregation selectable through the downsample `&str` argument.
///
/// Unlike the placeholder summary options there is no empty-string
/// default: downsampling must state its aggregation explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Aggregation {
    Mean,
    Sum,
    Min,
    Max,
    Count,
}

/// Parse the downsample aggregation argument (trimmed, case-sensitive).
fn parse_aggregation(aggregation: &str) -> Result<Aggregation, SeriesError> {
    match aggregation.trim() {
        "mean" => Ok(Aggregation::Mean),
        "sum" => Ok(Aggregation::Sum),
        "min" => Ok(Aggregation::Min),
        "max" => Ok(Aggregation::Max),
        "count" => Ok(Aggregation::Count),
        other => Err(SeriesError::UnknownAggregation(other.to_owned())),
    }
}

/// Summary computed internally; never exposed across the boundary.
///
/// Note the legacy naming trap: `end_ms` here is the *last observed
/// sample* (inclusive), not an exclusive window bound. See
/// `docs/data-contract.md`.
#[derive(Debug, PartialEq)]
struct SeriesSummary {
    count: usize,
    start_ms: i64,
    end_ms: i64,
    mean: f64,
    min: f64,
    max: f64,
}

/// A resampled series computed internally; never exposed as a struct.
///
/// The WASM wrappers return only `values`: bucket/grid timestamps are
/// deterministic (bucket `k` starts at `start_ms + k * bucket_ms`,
/// truncated at `end_ms`; grid point `k` is `grid_start_ms + k * step`),
/// so JS callers reconstruct them exactly from the arguments.
#[derive(Debug, PartialEq)]
struct ResampledSeries {
    timestamps_ms: Vec<i64>,
    values: Vec<f64>,
}

/// Descriptive statistics computed internally; never exposed as a struct.
///
/// `std`, `skew`, and `kurtosis_excess` are the *population* (biased,
/// `ddof=0`) moments matching `SciPy`'s defaults (`scipy.stats.skew` /
/// `kurtosis` with `bias=True`, Fisher excess kurtosis).
#[derive(Debug, PartialEq)]
struct DescriptiveStats {
    count: usize,
    sum: f64,
    min: f64,
    max: f64,
    mean: f64,
    std: f64,
    skew: f64,
    kurtosis_excess: f64,
}

/// Population moments of a slice, before any zero-variance rejection.
///
/// `zero_variance` is true exactly when every value is equal; in that
/// case `std` is `0.0` and `skew`/`kurtosis_excess` carry the placeholder
/// `0.0` (callers that need them must reject `zero_variance`, never emit
/// the placeholders). Rolling std uses only `std`, which is defined.
#[derive(Debug, PartialEq)]
struct PopulationMoments {
    std: f64,
    skew: f64,
    kurtosis_excess: f64,
    zero_variance: bool,
}

/// ADF deterministic-regressor specification (`&str` at the boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdfRegression {
    /// `"n"`: no constant, no trend.
    None,
    /// `"c"`: constant only (the statsmodels default).
    Constant,
    /// `"ct"`: constant and linear trend.
    ConstantTrend,
    /// `"ctt"`: constant, linear and quadratic trend.
    ConstantTrendQuadratic,
}

impl AdfRegression {
    /// Number of deterministic regressors appended after the lagged
    /// level and lagged differences (statsmodels' `ntrend`).
    const fn deterministic_count(self) -> usize {
        match self {
            Self::None => 0,
            Self::Constant => 1,
            Self::ConstantTrend => 2,
            Self::ConstantTrendQuadratic => 3,
        }
    }
}

/// Parse the ADF regression argument (trimmed, case-sensitive).
fn parse_adf_regression(regression: &str) -> Result<AdfRegression, SeriesError> {
    match regression.trim() {
        "n" => Ok(AdfRegression::None),
        "c" => Ok(AdfRegression::Constant),
        "ct" => Ok(AdfRegression::ConstantTrend),
        "ctt" => Ok(AdfRegression::ConstantTrendQuadratic),
        other => Err(SeriesError::UnknownRegression(other.to_owned())),
    }
}

/// Seasonal-decomposition model selectable through the `&str` argument.
/// Like the downsample aggregation there is no empty-string default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeasonalModel {
    Additive,
    Multiplicative,
}

/// Parse the seasonal model argument (trimmed, case-sensitive).
fn parse_seasonal_model(model: &str) -> Result<SeasonalModel, SeriesError> {
    match model.trim() {
        "additive" => Ok(SeasonalModel::Additive),
        "multiplicative" => Ok(SeasonalModel::Multiplicative),
        other => Err(SeriesError::UnknownSeasonalModel(other.to_owned())),
    }
}

/// Univariate feature-selection method (`&str` at the boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SelectionMethod {
    /// `"pearson"`: `SciPy` `pearsonr` correlation coefficient.
    Pearson,
    /// `"spearman"`: `SciPy` `spearmanr` rank correlation coefficient.
    Spearman,
    /// `"f_regression"`: scikit-learn univariate F-statistic.
    FRegression,
    /// `"mutual_info"`: scikit-learn `mutual_info_regression`.
    MutualInfo,
}

/// Parse the feature-selection method argument (trimmed, case-sensitive).
fn parse_selection_method(method: &str) -> Result<SelectionMethod, SeriesError> {
    match method.trim() {
        "pearson" => Ok(SelectionMethod::Pearson),
        "spearman" => Ok(SelectionMethod::Spearman),
        "f_regression" => Ok(SelectionMethod::FRegression),
        "mutual_info" => Ok(SelectionMethod::MutualInfo),
        other => Err(SeriesError::UnknownSelectionMethod(other.to_owned())),
    }
}

/// ADF result computed internally; never exposed as a struct.
///
/// `observations` is the regression sample size (`n - maxlag - 1`) that
/// statsmodels feeds to `MacKinnon`'s critical-value surface; it is kept
/// for native tests even though the flat export omits it.
#[derive(Debug, PartialEq)]
struct AdfResult {
    statistic: f64,
    p_value: f64,
    critical_1pct: f64,
    critical_5pct: f64,
    critical_10pct: f64,
    observations: usize,
}

/// Seasonal decomposition computed internally; never exposed as a struct.
///
/// `trend`/`resid` hold only the indices where the centred moving
/// average is defined (`trend_start_index..trend_start_index+trend.len()`);
/// statsmodels reports NaN at the edges, which this contract omits
/// instead of emitting non-finite values. `seasonal` has one value per
/// input sample. The flat export concatenates
/// `[seasonal, trend, resid]` in that order.
#[derive(Debug, PartialEq)]
struct SeasonalDecomposition {
    seasonal: Vec<f64>,
    trend: Vec<f64>,
    resid: Vec<f64>,
    trend_start_index: usize,
}

/// Dominant FFT result computed internally; never exposed as a struct.
#[derive(Debug, PartialEq)]
struct DominantFft {
    /// Dominant period in observations (`n / bin`).
    period_samples: f64,
    /// Raw (unnormalised) periodogram power at the dominant bin.
    power: f64,
    /// Dominant non-DC DFT bin index (1-based frequency bin).
    bin_index: usize,
    /// Dominant frequency in cycles per observation (`bin / n`).
    frequency: f64,
}

/// Feature-selection result computed internally; never exposed as a struct.
///
/// `scores` are the per-feature method scores in feature order
/// (signed correlations for Pearson/Spearman), and `ranking` lists
/// feature indices best-first (criterion descending, ties by lower
/// index). The flat export concatenates `[scores, ranking(as f64)]`.
#[derive(Debug, PartialEq)]
struct FeatureSelection {
    scores: Vec<f64>,
    ranking: Vec<usize>,
}

/// Point-forecast result computed internally; never exposed as a struct.
///
/// `forecasts` has exactly `horizon` entries (steps 1..=horizon after
/// the last training observation). `fitted` holds the one-step training
/// predictions over the model's documented metric window
/// (`values[fitted_start_index..]`), and `mae`/`rmse`/`mape` summarize
/// `values - fitted` over that window (`mape` in percent). The flat
/// export is `[forecasts, mae, rmse, mape]`. `parameters` is internal
/// only and model-specific: seasonal-naive `[]`, SES `[alpha]`, Holt
/// `[alpha, beta]`, Holt-Winters `[alpha, beta, gamma]`, AR(p)
/// `[intercept, phi_1, .., phi_p]`.
#[derive(Debug, PartialEq)]
struct ForecastResult {
    forecasts: Vec<f64>,
    fitted: Vec<f64>,
    fitted_start_index: usize,
    mae: f64,
    rmse: f64,
    mape: f64,
    parameters: Vec<f64>,
}

impl ForecastResult {
    /// Flatten to the boundary layout `[forecasts, mae, rmse, mape]`.
    fn into_flat(self) -> Vec<f64> {
        let mut output = self.forecasts;
        output.push(self.mae);
        output.push(self.rmse);
        output.push(self.mape);
        output
    }
}

/// Require a non-empty, strictly increasing timestamp axis.
///
/// Duplicates and decreases are distinct errors so callers can tell a
/// double-written sample from merely unsorted input. An all-equal axis
/// of length >= 2 therefore fails as a duplicate at index 1. A single
/// timestamp is valid.
fn validate_timestamps(timestamps_ms: &[i64]) -> Result<(), SeriesError> {
    if timestamps_ms.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    for (index, pair) in timestamps_ms.windows(2).enumerate() {
        // `windows(2)` on a non-empty slice only yields full pairs.
        if let [previous, current] = pair {
            let at = index + 1;
            if current == previous {
                return Err(SeriesError::DuplicateTimestamp {
                    index: at,
                    timestamp_ms: *current,
                });
            }
            if current < previous {
                return Err(SeriesError::UnsortedTimestamp {
                    index: at,
                    previous_ms: *previous,
                    current_ms: *current,
                });
            }
        }
    }
    Ok(())
}

/// Require every value to be finite (no NaN / infinities).
///
/// NaN is rejected rather than treated as "missing": missing samples are
/// represented by gaps between timestamps, so a NaN can never silently
/// poison (or be skipped by) an aggregate.
fn validate_values(values: &[f64]) -> Result<(), SeriesError> {
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(())
}

/// Canonical series validation, in deterministic order: equal lengths,
/// non-empty, strictly increasing timestamps, finite values.
fn validate_series(timestamps_ms: &[i64], values: &[f64]) -> Result<(), SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    validate_timestamps(timestamps_ms)?;
    validate_values(values)
}

/// Require a half-open window `[start_ms, end_ms)` to be non-empty:
/// `start_ms < end_ms`. An empty (`start == end`) or reversed window is
/// an error everywhere in this contract, never a zero-length result.
const fn validate_window(start_ms: i64, end_ms: i64) -> Result<(), SeriesError> {
    if start_ms >= end_ms {
        return Err(SeriesError::InvalidWindow { start_ms, end_ms });
    }
    Ok(())
}

/// Validate then sum `values`, rejecting a non-finite (overflowed) sum.
fn finite_sum(values: &[f64]) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    validate_values(values)?;
    let sum: f64 = values.iter().sum();
    if !sum.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(sum)
}

/// Divide `sum` by `count`, guarding the divisor explicitly: a zero
/// count is an error (never a division), and a non-finite quotient
/// (possible only from a non-finite sum, which callers reject first)
/// is an error too.
fn mean_from_sum(sum: f64, count: usize) -> Result<f64, SeriesError> {
    if count == 0 {
        return Err(SeriesError::ZeroDivisor);
    }
    if !sum.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let divisor = count as f64;
    let mean = sum / divisor;
    if !mean.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(mean)
}

/// Mean of a non-empty slice of finite values.
fn compute_mean(values: &[f64]) -> Result<f64, SeriesError> {
    let sum = finite_sum(values)?;
    mean_from_sum(sum, values.len())
}

/// Smallest value of a non-empty slice (callers guarantee non-empty and
/// finite; the result is still checked finite before returning).
fn min_value(values: &[f64]) -> Result<f64, SeriesError> {
    let mut iter = values.iter();
    let mut min = *iter.next().ok_or(SeriesError::EmptyInput)?;
    for &value in iter {
        if value < min {
            min = value;
        }
    }
    if !min.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(min)
}

/// Largest value of a non-empty slice (see `min_value`).
fn max_value(values: &[f64]) -> Result<f64, SeriesError> {
    let mut iter = values.iter();
    let mut max = *iter.next().ok_or(SeriesError::EmptyInput)?;
    for &value in iter {
        if value > max {
            max = value;
        }
    }
    if !max.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(max)
}

/// Return `value` if finite, else a `NonFiniteResult` error. The single
/// finite-check used by the analytics below.
const fn finite_checked(value: f64) -> Result<f64, SeriesError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SeriesError::NonFiniteResult)
    }
}

/// Shift-and-scale a non-empty finite slice to `u_i = (x_i - x_0) / M`
/// with `M = max |x_i - x_0|`, returned with `M`.
///
/// Shift/scale invariance is what makes the population moments and the
/// centred series for ACF/PACF overflow-safe for ordinary extremes:
/// every `u_i` lies in `[-1, 1]` and at least one attains `+-1`, so all
/// downstream sums are bounded by the sample size. `M == 0` exactly
/// when the slice is constant. A difference overflowing to infinity
/// (opposite-sign extremes around the shift) is a `NonFiniteResult`.
fn shifted_scaled_values(values: &[f64]) -> Result<(Vec<f64>, f64), SeriesError> {
    let shift = *values.first().ok_or(SeriesError::EmptyInput)?;
    let mut scale = 0.0_f64;
    for &value in values {
        let diff = value - shift;
        if !diff.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if diff.abs() > scale {
            scale = diff.abs();
        }
    }
    if scale == 0.0 {
        return Ok((vec![0.0; values.len()], scale));
    }
    let scaled = values
        .iter()
        .map(|&value| (value - shift) / scale)
        .collect();
    Ok((scaled, scale))
}

/// Population (biased, `ddof=0`) standard deviation, skewness, and
/// Fisher excess kurtosis of a non-empty finite slice — `SciPy`'s
/// `scipy.stats.skew` / `kurtosis` defaults (`bias=True`).
///
/// Moments are taken of the shifted/scaled slice, which leaves
/// skewness/kurtosis unchanged and rescales the standard deviation by
/// `M`. A constant slice reports `zero_variance` (see
/// [`PopulationMoments`]); its standard deviation is `0.0`.
fn compute_population_moments(values: &[f64]) -> Result<PopulationMoments, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let (scaled, scale) = shifted_scaled_values(values)?;
    if scale == 0.0 {
        return Ok(PopulationMoments {
            std: 0.0,
            skew: 0.0,
            kurtosis_excess: 0.0,
            zero_variance: true,
        });
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = values.len() as f64;
    let mean_scaled = finite_checked(scaled.iter().sum::<f64>() / count)?;
    let (mut m2_raw, mut m3_raw, mut m4_raw) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &u in &scaled {
        let v = u - mean_scaled;
        let v2 = v * v;
        m2_raw += v2;
        m3_raw += v2 * v;
        m4_raw += v2 * v2;
    }
    let m2 = finite_checked(m2_raw / count)?;
    let m3 = finite_checked(m3_raw / count)?;
    let m4 = finite_checked(m4_raw / count)?;
    if m2 == 0.0 {
        // Defensive: a positive scale means some |u| attains 1, so the
        // centred slice cannot be identically zero.
        return Ok(PopulationMoments {
            std: 0.0,
            skew: 0.0,
            kurtosis_excess: 0.0,
            zero_variance: true,
        });
    }
    if !m2.is_finite() || m2 < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    let std = finite_checked(scale * m2.sqrt())?;
    // m2 * sqrt(m2) == m2^(3/2); m2 > 0 here, so the divisors are safe.
    let skew = finite_checked(m3 / (m2 * m2.sqrt()))?;
    let kurtosis_excess = finite_checked(m4 / (m2 * m2) - 3.0)?;
    Ok(PopulationMoments {
        std,
        skew,
        kurtosis_excess,
        zero_variance: false,
    })
}

/// Centred, scaled copy of a validated series for ACF/PACF.
///
/// Returns `x_i - mean(x)` rescaled by a positive constant (shift/scale
/// invariance of every autocorrelation), so all entries are bounded.
/// A constant series is a `ZeroVariance` error.
fn centred_scaled_values(values: &[f64]) -> Result<Vec<f64>, SeriesError> {
    Ok(centred_scaled_with_scale(values)?.0)
}

/// [`centred_scaled_values`] plus its positive scale `M`, where the
/// returned entries are `(x_i - mean(x)) / M`. Callers that need raw
/// magnitudes back (FFT power) multiply by `M` again.
fn centred_scaled_with_scale(values: &[f64]) -> Result<(Vec<f64>, f64), SeriesError> {
    let (scaled, scale) = shifted_scaled_values(values)?;
    if scale == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = values.len() as f64;
    let mean_scaled = finite_checked(scaled.iter().sum::<f64>() / count)?;
    let centred = scaled
        .iter()
        .map(|&u| finite_checked(u - mean_scaled))
        .collect::<Result<Vec<f64>, SeriesError>>()?;
    Ok((centred, scale))
}

/// Aggregate a non-empty slice of a validated series over the half-open
/// window `[start_ms, end_ms)` (the bounds are only used for the
/// empty-window error). Pure per window: the result depends only on the
/// samples inside this slice, never on neighbours outside it.
///
/// Only the requested aggregate is computed: `"min"` over
/// `[1e308, 1e308]` succeeds even though the sum would overflow.
fn aggregate_slice(
    values: &[f64],
    aggregation: Aggregation,
    start_ms: i64,
    end_ms: i64,
) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyWindow { start_ms, end_ms });
    }
    match aggregation {
        Aggregation::Mean => mean_from_sum(finite_sum(values)?, values.len()),
        Aggregation::Sum => finite_sum(values),
        Aggregation::Min => min_value(values),
        Aggregation::Max => max_value(values),
        Aggregation::Count => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
            )]
            let count = values.len() as f64;
            if !count.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            Ok(count)
        }
    }
}

/// Indices `[lo, hi)` of samples inside `[start_ms, end_ms)`.
///
/// Requires a validated strictly-increasing axis, so binary search is
/// exact: a sample exactly at `end_ms` falls outside (next window), a
/// sample exactly at `start_ms` falls inside.
fn indices_in_window(timestamps_ms: &[i64], start_ms: i64, end_ms: i64) -> (usize, usize) {
    let lo = timestamps_ms.partition_point(|&timestamp| timestamp < start_ms);
    let hi = timestamps_ms.partition_point(|&timestamp| timestamp < end_ms);
    (lo, hi)
}

/// Number of buckets/grid points partitioning `[start_ms, end_ms)` into
/// steps of `step_ms > 0` (last step may be partial). Computed in
/// `i128` so full-range `i64` bounds cannot overflow; checked against
/// `MAX_RESAMPLED_POINTS` before any allocation.
fn checked_point_count(start_ms: i64, end_ms: i64, step_ms: i64) -> Result<usize, SeriesError> {
    let duration = i128::from(end_ms) - i128::from(start_ms);
    let step = i128::from(step_ms);
    // Callers guarantee start < end and step > 0, so duration > 0 and
    // the `+ step - 1` ceil adjustment cannot overflow i128 for an
    // i64-bounded duration.
    let count = (duration + step - 1) / step;
    if count > MAX_RESAMPLED_POINTS as i128 {
        let reported = u128::try_from(count).map_err(|_| SeriesError::ArithmeticOverflow)?;
        return Err(SeriesError::TooManyPoints {
            count: reported,
            limit: MAX_RESAMPLED_POINTS,
        });
    }
    usize::try_from(count).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Convert an `i128` epoch-ms value that must lie inside an `i64` range.
fn i64_from_i128(value: i128) -> Result<i64, SeriesError> {
    i64::try_from(value).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Ratio of two `i128` millisecond differences as `f64`, for the
/// interpolation weight. Values are bounded by the `i64` timestamp
/// range; the quotient is a fraction in `[0, 1]` whenever it is used
/// for interpolation, and the weighted result is checked finite.
#[allow(
    clippy::cast_precision_loss,
    reason = "epoch-ms differences beyond 2^53 lose integer precision but the resulting weight is only used between two finite endpoints and the output is checked finite"
)]
fn ratio_i128(numerator: i128, denominator: i128) -> f64 {
    numerator as f64 / denominator as f64
}

/// Internal placeholder summary over a validated series.
fn compute_summary(timestamps_ms: &[i64], values: &[f64]) -> Result<SeriesSummary, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let mean = compute_mean(values)?;
    let min = min_value(values)?;
    let max = max_value(values)?;
    // Both bounds come from validated non-empty input via `first`/`last`,
    // so these are error returns, never indexing panics.
    let start_ms = *timestamps_ms.first().ok_or(SeriesError::EmptyInput)?;
    let end_ms = *timestamps_ms.last().ok_or(SeriesError::EmptyInput)?;
    Ok(SeriesSummary {
        count: values.len(),
        start_ms,
        end_ms,
        mean,
        min,
        max,
    })
}

/// Count timestamps in the half-open window `[start_ms, end_ms)`.
///
/// A timestamp exactly at `end_ms` belongs to the next window, not this
/// one. The axis must be non-empty and strictly increasing. Counting is
/// the one aggregate defined over an empty window (result `0`): the
/// series itself may not be empty, but a valid window inside it may
/// contain no samples (e.g. across a large gap).
fn count_in_window(
    timestamps_ms: &[i64],
    start_ms: i64,
    end_ms: i64,
) -> Result<usize, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    validate_window(start_ms, end_ms)?;
    let (lo, hi) = indices_in_window(timestamps_ms, start_ms, end_ms);
    Ok(hi - lo)
}

/// Largest gap between consecutive samples, in milliseconds.
///
/// Empty axis is an error. A single point has no inter-sample interval;
/// by documented convention this returns `0` ("no gap exists"), which
/// callers can distinguish via the sample count. A gap wider than
/// `i64::MAX` is an `ArithmeticOverflow` error, never a wrap.
fn compute_largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    let mut largest: i64 = 0;
    for pair in timestamps_ms.windows(2) {
        if let [previous, current] = pair {
            let gap = current
                .checked_sub(*previous)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            if gap > largest {
                largest = gap;
            }
        }
    }
    Ok(largest)
}

/// Count inter-sample gaps strictly greater than `threshold_ms`.
///
/// A gap exactly equal to the threshold is *not* counted. Single point:
/// `0`. The count itself is not the gap policy for aggregation —
/// gaps never invalidate a series, they only change which samples fall
/// in a window; this diagnostic lets callers quantify them.
fn compute_gap_count_over(timestamps_ms: &[i64], threshold_ms: i64) -> Result<usize, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    if threshold_ms < 0 {
        return Err(SeriesError::InvalidGapThreshold { threshold_ms });
    }
    let threshold = i128::from(threshold_ms);
    let mut count: usize = 0;
    for pair in timestamps_ms.windows(2) {
        if let [previous, current] = pair {
            let gap = i128::from(*current) - i128::from(*previous);
            if gap > threshold {
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Total trailing-window samples over all anchors, `sum_i w_i` for
/// the `(t_i - window_ms, t_i]` windows, computed with an `O(n)`
/// two-pointer scan in `u128` (the lower bound only moves forward
/// on the validated strictly-increasing axis; samples exactly
/// `window_ms` before an anchor are excluded). This is the dominant
/// work term of every trailing rolling export, whose per-window
/// statistics are recomputed from each window's own samples (no
/// sliding subtraction), and the quantity the shared
/// `MAX_ROLLING_WINDOW_SAMPLES` budget bounds.
fn trailing_window_total_samples(timestamps_ms: &[i64], window_ms: i64) -> u128 {
    let window = i128::from(window_ms);
    let mut lo = 0_usize;
    let mut total: u128 = 0;
    for (index, &anchor) in timestamps_ms.iter().enumerate() {
        let lower_bound = i128::from(anchor) - window;
        while lo < index && i128::from(timestamps_ms[lo]) <= lower_bound {
            lo += 1;
        }
        total += (index + 1 - lo) as u128;
    }
    total
}

/// Trailing rolling mean per sample: output `i` is the mean of samples
/// in `(t_i - window_ms, t_i]` — lower bound exclusive, anchor sample
/// inclusive (the one window shape that is not `[start, end)`; see the
/// crate docs). The window is time-based, never count-based, so a
/// large gap simply yields a window containing only its anchor.
///
/// Each window is aggregated purely from its own samples (no sliding
/// subtraction), so overflow in any window is an error for the whole
/// call rather than a silently infinite or drifted output. Atomic:
/// either every output is finite or the call errors. Work budget:
/// the total window samples are pre-scanned in `O(n)` and rejected
/// with `TooMuchWork` above `MAX_ROLLING_WINDOW_SAMPLES` before any
/// window is summed (the scan replaces the per-anchor binary search
/// in the computation loop as well, without changing any window).
fn compute_rolling_mean(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    checked_work(
        "rolling_mean_series",
        trailing_window_total_samples(timestamps_ms, window_ms),
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let window = i128::from(window_ms);
    let mut lo = 0_usize;
    let mut output = Vec::with_capacity(values.len());
    for (index, &anchor) in timestamps_ms.iter().enumerate() {
        let lower_bound = i128::from(anchor) - window;
        while lo < index && i128::from(timestamps_ms[lo]) <= lower_bound {
            lo += 1;
        }
        let window_values = values
            .get(lo..index + 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        // Values were finite-validated once for the whole series
        // above, so the per-window sum needs no re-validation pass
        // (`finite_sum` would repeat it per window); the sequential
        // summation order and the finite-sum error are unchanged
        // (`mean_from_sum` checks the sum).
        let sum: f64 = window_values.iter().sum();
        let mean = mean_from_sum(sum, window_values.len())?;
        output.push(mean);
    }
    Ok(output)
}

/// Trailing rolling population standard deviation per sample: output
/// `i` is the population (`ddof=0`) standard deviation of the samples
/// in `(t_i - window_ms, t_i]`, mirroring `compute_rolling_mean`'s
/// window. A window holding only its anchor (e.g. after a large gap)
/// has standard deviation `0.0` — defined, unlike the sample (`ddof=1`)
/// standard deviation pandas uses by default. Atomic: either every
/// output is finite or the whole call errors. Work budget: the same
/// shared `MAX_ROLLING_WINDOW_SAMPLES` pre-scan as the rolling mean,
/// checked before any window statistic is evaluated.
fn compute_rolling_std(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    checked_work(
        "rolling_std_series",
        trailing_window_total_samples(timestamps_ms, window_ms),
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let window = i128::from(window_ms);
    let mut lo = 0_usize;
    let mut output = Vec::with_capacity(values.len());
    for (index, &anchor) in timestamps_ms.iter().enumerate() {
        let lower_bound = i128::from(anchor) - window;
        while lo < index && i128::from(timestamps_ms[lo]) <= lower_bound {
            lo += 1;
        }
        let window_values = values
            .get(lo..index + 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        // Allocation-free population std via the shared window
        // params (identical shifted/scaled arithmetic to
        // `compute_population_moments`' std, without materialising
        // scaled copies or the unused skew/kurtosis terms).
        let params = window_centred_params(window_values)?;
        let (std, _) = rolling_window_std_and_autocorrelation(window_values, &params)?;
        output.push(std);
    }
    Ok(output)
}

/// Downsample by aggregating observed samples per half-open bucket.
///
/// Buckets partition `[start_ms, end_ms)` into `[start + k*bucket_ms,
/// start + (k+1)*bucket_ms)` (the last bucket truncated at `end_ms`),
/// each labelled by its start. The bucket origin is the explicit
/// `start_ms` argument — no implicit epoch/first-sample anchoring and
/// no inferred frequency. A sample exactly on a bucket boundary belongs
/// to the bucket starting there.
///
/// Downsampling *only aggregates*: output values are `mean`/`sum`/
/// `min`/`max`/`count` of observed samples, never interpolated. If any
/// bucket in range is empty (across a large gap, or outside the data
/// span) the whole call errors with `EmptyBucket` instead of emitting
/// a NaN or an invented value: output is all-or-nothing.
fn compute_downsample(
    timestamps_ms: &[i64],
    values: &[f64],
    start_ms: i64,
    end_ms: i64,
    bucket_ms: i64,
    aggregation: &str,
) -> Result<ResampledSeries, SeriesError> {
    // Deterministic order: series structure, then scalar parameters
    // (window, bucket width, aggregation string), then computation.
    validate_series(timestamps_ms, values)?;
    validate_window(start_ms, end_ms)?;
    if bucket_ms <= 0 {
        return Err(SeriesError::InvalidBucketWidth { bucket_ms });
    }
    let aggregation = parse_aggregation(aggregation)?;
    let bucket_count = checked_point_count(start_ms, end_ms, bucket_ms)?;
    let mut bucket_starts = Vec::with_capacity(bucket_count);
    let mut bucket_values = Vec::with_capacity(bucket_count);
    for index in 0..bucket_count {
        let offset = i128::try_from(index).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let bucket_start_128 = i128::from(start_ms) + offset * i128::from(bucket_ms);
        let bucket_end_128 = (bucket_start_128 + i128::from(bucket_ms)).min(i128::from(end_ms));
        let bucket_start = i64_from_i128(bucket_start_128)?;
        let bucket_end = i64_from_i128(bucket_end_128)?;
        let (lo, hi) = indices_in_window(timestamps_ms, bucket_start, bucket_end);
        if lo == hi {
            return Err(SeriesError::EmptyBucket {
                index,
                start_ms: bucket_start,
                end_ms: bucket_end,
            });
        }
        let bucket_values_slice = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        let value = aggregate_slice(bucket_values_slice, aggregation, bucket_start, bucket_end)?;
        bucket_starts.push(bucket_start);
        bucket_values.push(value);
    }
    Ok(ResampledSeries {
        timestamps_ms: bucket_starts,
        values: bucket_values,
    })
}

/// Upsample by explicit linear interpolation onto a half-open grid.
///
/// This is the *only* interpolating operation in the crate, and calling
/// it is the explicit request: no other function invents samples.
/// Grid points are `grid_start_ms + k * grid_step_ms < grid_end_ms`.
///
/// Rules (all-or-nothing, no partial output on error):
///
/// * No extrapolation: any grid point outside `[first, last]` errors.
/// * A grid point exactly on a sample returns the observed value.
/// * Between samples, linear interpolation with weight
///   `(t - t0) / (t1 - t0)`; the zero-duration case is guarded even
///   though validated timestamps make it unreachable. The weighted form
///   `v0*(1-w) + v1*w` is used so opposite-sign extremes such as
///   `[-1e308, 1e308]` interpolate to a finite midpoint instead of
///   overflowing an intermediate difference.
/// * A bracketing gap larger than `max_gap_ms` errors instead of
///   bridging a large gap the caller did not explicitly allow
///   (`max_gap_ms = 0` therefore only permits grid points that land
///   exactly on samples).
/// * A single-point series can only serve a grid containing exactly
///   that point (see the half-open grid rule above).
fn compute_upsample_linear(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
) -> Result<ResampledSeries, SeriesError> {
    validate_series(timestamps_ms, values)?;
    validate_window(grid_start_ms, grid_end_ms)?;
    if grid_step_ms <= 0 {
        return Err(SeriesError::InvalidStep {
            step_ms: grid_step_ms,
        });
    }
    if max_gap_ms < 0 {
        return Err(SeriesError::InvalidMaxGap { max_gap_ms });
    }
    let point_count = checked_point_count(grid_start_ms, grid_end_ms, grid_step_ms)?;
    let first_ms = *timestamps_ms.first().ok_or(SeriesError::EmptyInput)?;
    let last_ms = *timestamps_ms.last().ok_or(SeriesError::EmptyInput)?;
    let mut grid = Vec::with_capacity(point_count);
    let mut interpolated = Vec::with_capacity(point_count);
    for index in 0..point_count {
        let offset = i128::try_from(index).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let point_128 = i128::from(grid_start_ms) + offset * i128::from(grid_step_ms);
        let point_ms = i64_from_i128(point_128)?;
        if point_ms < first_ms || point_ms > last_ms {
            return Err(SeriesError::GridPointOutOfRange {
                timestamp_ms: point_ms,
                first_ms,
                last_ms,
            });
        }
        // First sample at or after the grid point.
        let pos = timestamps_ms.partition_point(|&timestamp| timestamp < point_ms);
        let value = match timestamps_ms.get(pos) {
            Some(&sample_ms) if sample_ms == point_ms => {
                *values.get(pos).ok_or(SeriesError::ArithmeticOverflow)?
            }
            _ => {
                let prev_index = pos.checked_sub(1).ok_or(SeriesError::ArithmeticOverflow)?;
                let t0 = *timestamps_ms
                    .get(prev_index)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let t1 = *timestamps_ms
                    .get(pos)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let v0 = *values
                    .get(prev_index)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let v1 = *values.get(pos).ok_or(SeriesError::ArithmeticOverflow)?;
                let gap = i128::from(t1) - i128::from(t0);
                if gap == 0 {
                    return Err(SeriesError::ZeroDuration);
                }
                if gap > i128::from(max_gap_ms) {
                    return Err(SeriesError::GapTooLarge {
                        index: pos,
                        gap_ms: gap,
                        max_gap_ms,
                    });
                }
                #[allow(
                    clippy::float_cmp,
                    reason = "exact equality is the flat-segment shortcut: identical bracketing values interpolate to that value at any weight"
                )]
                if v0 == v1 {
                    v0
                } else {
                    let weight = ratio_i128(i128::from(point_ms) - i128::from(t0), gap);
                    let midpoint = v0 * (1.0 - weight) + v1 * weight;
                    if !midpoint.is_finite() {
                        return Err(SeriesError::NonFiniteResult);
                    }
                    midpoint
                }
            }
        };
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        grid.push(point_ms);
        interpolated.push(value);
    }
    Ok(ResampledSeries {
        timestamps_ms: grid,
        values: interpolated,
    })
}

/// Descriptive statistics over a validated series: count, sum, min,
/// max, mean, population standard deviation, skewness, and Fisher
/// excess kurtosis (`SciPy` `bias=True` defaults for the last three).
///
/// A constant series (including a single point) has no defined
/// skewness/kurtosis — `SciPy` returns NaN — so the whole call errors
/// with `ZeroVariance` instead of emitting non-finite values. The sum
/// follows the crate rule: an overflowing sum is an error, never an
/// infinite result.
fn compute_descriptive_stats(
    timestamps_ms: &[i64],
    values: &[f64],
) -> Result<DescriptiveStats, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let moments = compute_population_moments(values)?;
    if moments.zero_variance {
        return Err(SeriesError::ZeroVariance);
    }
    let sum = finite_sum(values)?;
    Ok(DescriptiveStats {
        count: values.len(),
        sum,
        min: min_value(values)?,
        max: max_value(values)?,
        mean: mean_from_sum(sum, values.len())?,
        std: moments.std,
        skew: moments.skew,
        kurtosis_excess: moments.kurtosis_excess,
    })
}

/// Direct autocovariance sums `r_k = sum_t c_t c_{t+k}` for
/// `k = 0..=max_lag` of the centred series, in the historical
/// sequential summation order. Callers guarantee `max_lag < n`.
/// This is the bit-identical path used whenever the pair-visit
/// count fits `MAX_AUTOCORRELATION_PAIR_VISITS`.
fn autocovariance_sums_direct(centred: &[f64], max_lag: usize) -> Result<Vec<f64>, SeriesError> {
    let n = centred.len();
    let mut sums = Vec::with_capacity(max_lag + 1);
    for k in 0..=max_lag {
        let mut sum = 0.0_f64;
        for index in 0..(n - k) {
            // Both indices are in range by the loop bound.
            sum += centred[index] * centred[index + k];
        }
        sums.push(finite_checked(sum)?);
    }
    Ok(sums)
}

/// FFT autocovariance sums `r_k = sum_t c_t c_{t+k}` for
/// `k = 0..=max_lag`, computed in `O(n log n)`: zero-pad the centred
/// series to the next power of two `>= 2n`, invert the DFT of its
/// power spectrum (`|FFT(c)|^2` via `fft_pow2`), and read the real
/// parts at lags `0..=max_lag` — the circular autocorrelation of the
/// padded series, which no wrap-around term contaminates because
/// the padding is at least `n` long and `max_lag < n`. The same
/// mathematical sums as [`autocovariance_sums_direct`] (which the
/// unit tests cross-check), at FFT rounding level rather than
/// bit-identical. Callers guarantee `max_lag < n` and bound `n` by
/// `MAX_FFT_POINTS` before choosing this path.
fn autocovariance_sums_fft(centred: &[f64], max_lag: usize) -> Result<Vec<f64>, SeriesError> {
    let n = centred.len();
    if n == 0 || max_lag >= n {
        return Err(SeriesError::ArithmeticOverflow);
    }
    let needed = 2_usize
        .checked_mul(n)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut size = 1_usize;
    while size < needed {
        size = size.checked_shl(1).ok_or(SeriesError::ArithmeticOverflow)?;
    }
    let mut spectrum = vec![Complex::ZERO; size];
    for (slot, &value) in spectrum.iter_mut().zip(centred.iter()) {
        *slot = Complex { re: value, im: 0.0 };
    }
    fft_pow2(&mut spectrum, false)?;
    for entry in &mut spectrum {
        let power = finite_checked(entry.re * entry.re + entry.im * entry.im)?;
        *entry = Complex { re: power, im: 0.0 };
    }
    fft_pow2(&mut spectrum, true)?;
    let mut sums = Vec::with_capacity(max_lag + 1);
    for entry in spectrum.iter().take(max_lag + 1) {
        // The inverse transform of a real power spectrum is real up
        // to rounding; both parts are finite-checked regardless.
        finite_checked(entry.im)?;
        sums.push(finite_checked(entry.re)?);
    }
    Ok(sums)
}

/// Pair visits of the direct autocovariance sums for lags
/// `0..=max_lag` (`include_lag_zero`) or `1..=max_lag`:
/// `sum_k (n - k)` in `u128`, so the budget check itself cannot
/// overflow on any target. Both ACF and PACF pass
/// `include_lag_zero = true`: the ACF lag-0 sum is its denominator
/// pass and is real work the budget must count.
fn autocovariance_direct_work(n: usize, max_lag: usize, include_lag_zero: bool) -> u128 {
    let n128 = n as u128;
    let lag = max_lag as u128;
    let terms = lag + u128::from(include_lag_zero);
    terms * n128 - lag * (lag + 1) / 2
}

/// Which autocovariance algorithm a call may use, decided from
/// shape counts alone *before* the centred copy is allocated: the
/// direct sums when their pair visits fit
/// `MAX_AUTOCORRELATION_PAIR_VISITS` (bit-identical historical
/// arithmetic), the FFT sums when they do not but
/// `n <= MAX_FFT_POINTS` (the same input cap as the dominant-FFT
/// convolution buffers), and otherwise `TooMuchWork` naming the
/// export with the direct pair-visit count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutocovariancePath {
    Direct,
    Fft,
}

const fn autocovariance_path(
    operation: &'static str,
    n: usize,
    direct_work: u128,
) -> Result<AutocovariancePath, SeriesError> {
    if direct_work <= MAX_AUTOCORRELATION_PAIR_VISITS as u128 {
        Ok(AutocovariancePath::Direct)
    } else if n <= MAX_FFT_POINTS {
        Ok(AutocovariancePath::Fft)
    } else {
        Err(SeriesError::TooMuchWork {
            operation,
            work: direct_work,
            limit: MAX_AUTOCORRELATION_PAIR_VISITS,
        })
    }
}

/// Autocovariance sums `r_0..=r_max_lag` of `centred` by the chosen
/// path (see [`autocovariance_path`]).
fn autocovariance_sums(
    centred: &[f64],
    max_lag: usize,
    path: AutocovariancePath,
) -> Result<Vec<f64>, SeriesError> {
    match path {
        AutocovariancePath::Direct => autocovariance_sums_direct(centred, max_lag),
        AutocovariancePath::Fft => autocovariance_sums_fft(centred, max_lag),
    }
}

/// Sample autocorrelation function (ACF) at observation lags
/// `0..=max_lag`, statsmodels `acf(x, nlags=max_lag, adjusted=False)`
/// semantics: `rho_k = sum_t c_t c_{t+k} / sum_t c_t^2` over centred
/// observations (the `fft=True` default computes the same quantity).
///
/// Lags count observations, not milliseconds (see the crate docs).
/// `max_lag = 0` returns `[1.0]` for any valid series, even a constant
/// one; `max_lag >= 1` requires `max_lag < n` and a non-constant series
/// (statsmodels silently truncates oversized `nlags` and returns NaN
/// for constant input — both are errors here).
///
/// Work: the direct sums cost `sum_{k=0..max_lag} (n-k)` pair visits
/// (lag-0 denominator pass included); once that exceeds
/// `MAX_AUTOCORRELATION_PAIR_VISITS` the sums come
/// from the `O(n log n)` FFT path (`n <= MAX_FFT_POINTS`), and a
/// longer series is rejected with `TooMuchWork` before the centred
/// copy is allocated. Lag 0 is always reported as exactly `1.0`.
fn compute_autocorrelation(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if lag == 0 {
        return Ok(vec![1.0]);
    }
    let n = values.len();
    if lag >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    let path = autocovariance_path(
        "autocorrelation_series",
        n,
        autocovariance_direct_work(n, lag, true),
    )?;
    let centred = centred_scaled_values(values)?;
    let sums = autocovariance_sums(&centred, lag, path)?;
    let denominator = *sums.first().ok_or(SeriesError::ArithmeticOverflow)?;
    if denominator == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if !denominator.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let mut output = Vec::with_capacity(lag + 1);
    output.push(1.0);
    for &numerator in sums.iter().skip(1) {
        output.push(finite_checked(numerator / denominator)?);
    }
    Ok(output)
}

/// Partial autocorrelation function (PACF) at observation lags
/// `0..=max_lag`, statsmodels' default `pacf(x, nlags=max_lag)`
/// (`method="ywadjusted"`) semantics: the diagonal of the
/// Levinson-Durbin recursion run on the *adjusted* (per-lag `n - k`
/// denominator) autocovariances. Values match statsmodels'
/// Yule-Walker solver, which solves the same Toeplitz systems.
///
/// `max_lag = 0` returns `[1.0]`; otherwise statsmodels' domain
/// `max_lag <= n / 2` applies and is an error here when exceeded
/// (statsmodels also coerces `nlags=0` to 1 lag — this contract does
/// not). A constant series is a `ZeroVariance` error for `max_lag >= 1`.
///
/// Work: the adjusted autocovariances follow the ACF path selection
/// (direct up to `MAX_AUTOCORRELATION_PAIR_VISITS` pair visits, FFT
/// `O(n log n)` above it for `n <= MAX_FFT_POINTS`, `TooMuchWork`
/// otherwise), and the Levinson-Durbin recursion itself is budgeted
/// at `MAX_PACF_LEVINSON_VISITS` (`max_lag * (max_lag - 1)` visits)
/// before any autocovariance is computed — the recursion is
/// inherently quadratic in `max_lag` even with FFT autocovariances.
fn compute_partial_autocorrelation(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if lag == 0 {
        return Ok(vec![1.0]);
    }
    let n = values.len();
    if lag > n / 2 {
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: i64::try_from(n / 2).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    // Levinson-Durbin coefficient visits: the numerator and update
    // loops together visit `2 * sum_{k=2..lag} (k-1) = lag * (lag - 1)`
    // coefficients (computed in `u128` so the product cannot wrap).
    let lag128 = lag as u128;
    checked_work(
        "partial_autocorrelation_series",
        lag128 * (lag128 - 1),
        MAX_PACF_LEVINSON_VISITS,
    )?;
    let path = autocovariance_path(
        "partial_autocorrelation_series",
        n,
        autocovariance_direct_work(n, lag, true),
    )?;
    let centred = centred_scaled_values(values)?;
    let sums = autocovariance_sums(&centred, lag, path)?;
    // Adjusted autocovariances gamma_k (any common scale cancels in the
    // recursion, so the centred-scaled series is safe to use directly).
    let mut gamma = Vec::with_capacity(lag + 1);
    for (k, &sum) in sums.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "n - k is a slice-derived count far below 2^53"
        )]
        let divisor = (n - k) as f64;
        gamma.push(finite_checked(sum / divisor)?);
    }
    let gamma0 = *gamma.first().ok_or(SeriesError::ArithmeticOverflow)?;
    if gamma0 == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if !gamma0.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let mut pacf = Vec::with_capacity(lag + 1);
    pacf.push(1.0);
    // AR coefficients of the current order, a_1..a_{k-1} for order k-1.
    let gamma1 = *gamma.get(1).ok_or(SeriesError::ArithmeticOverflow)?;
    let mut coefficients = vec![finite_checked(gamma1 / gamma0)?];
    pacf.push(coefficients[0]);
    let mut sigma = gamma0 - coefficients[0] * gamma1;
    for k in 2..=lag {
        if sigma == 0.0 || !sigma.is_finite() {
            return Err(SeriesError::SingularDesign);
        }
        let gamma_k = *gamma.get(k).ok_or(SeriesError::ArithmeticOverflow)?;
        let mut numerator = gamma_k;
        for j in 1..k {
            let coefficient = *coefficients
                .get(j - 1)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            let gamma_term = *gamma.get(k - j).ok_or(SeriesError::ArithmeticOverflow)?;
            numerator -= coefficient * gamma_term;
        }
        let phi_kk = finite_checked(numerator / sigma)?;
        let mut next = Vec::with_capacity(k);
        for j in 1..k {
            let forward = *coefficients
                .get(j - 1)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            let mirrored = *coefficients
                .get(k - j - 1)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            next.push(finite_checked(forward - phi_kk * mirrored)?);
        }
        next.push(phi_kk);
        coefficients = next;
        sigma = finite_checked(sigma * (1.0 - phi_kk * phi_kk))?;
        pacf.push(phi_kk);
    }
    Ok(pacf)
}

/// Regularised upper incomplete gamma `Q(1/2, x) = erfc(sqrt(x))`, for
/// `x >= 0` (series / continued-fraction expansions in the style of
/// Numerical Recipes, specialised to `a = 1/2` so `ln Gamma(1/2)` is
/// the constant `ln(sqrt(pi))`). Accurate to near machine precision.
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter names follow the Numerical Recipes continued-fraction transcription (modified Lentz: x, b, c, d, h); renaming would obscure parity with the published algorithm"
)]
fn gamma_q_half(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return 0.0;
    }
    let exponent = -x + 0.5 * x.ln() - 0.5 * core::f64::consts::PI.ln();
    if x < 1.5 {
        // Series for the lower regularised gamma P(1/2, x); Q = 1 - P.
        let mut ap = 0.5_f64;
        let mut sum = 2.0_f64;
        let mut delta = sum;
        for _ in 0..10_000 {
            ap += 1.0;
            delta *= x / ap;
            sum += delta;
            if delta.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let p_value = sum * exponent.exp();
        (1.0 - p_value).clamp(0.0, 1.0)
    } else {
        // Continued fraction (modified Lentz) for Q(1/2, x) directly.
        let tiny = 1e-300_f64;
        let mut b = x + 0.5;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=10_000 {
            let index = f64::from(i);
            let an = -index * (index - 0.5);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        (exponent.exp() * h).clamp(0.0, 1.0)
    }
}

/// Standard normal CDF `Phi(z) = 0.5 * erfc(-z / sqrt(2))`, evaluated
/// through [`gamma_q_half`] so both tails keep full precision.
fn normal_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    let q = gamma_q_half(0.5 * z * z);
    if z < 0.0 {
        0.5 * q
    } else {
        1.0 - 0.5 * q
    }
}

/// `MacKinnon` response-surface tables for one ADF regression type
/// (`MacKinnon` 1994 p-value surfaces; `MacKinnon` 2010 critical-value
/// surfaces), as published in statsmodels `tsa/adfvalues.py` for the
/// single-series case (`N = 1`). Coefficients are ordered by ascending
/// power: critical values are polynomials in `1 / nobs`, p-value
/// surfaces are polynomials in the test statistic.
struct MackinnonTables {
    critical_coefficients: [[f64; 4]; 3],
    upper_bound: f64,
    lower_bound: f64,
    star: f64,
    small_p: [f64; 3],
    large_p: [f64; 4],
}

const fn mackinnon_tables(regression: AdfRegression) -> MackinnonTables {
    match regression {
        AdfRegression::Constant => MackinnonTables {
            critical_coefficients: [
                [-3.430_35, -6.539_3, -16.786, -79.433],
                [-2.861_54, -2.890_3, -4.234, -40.04],
                [-2.566_77, -1.538_4, -2.809, 0.0],
            ],
            upper_bound: 2.74,
            lower_bound: -18.83,
            star: -1.61,
            small_p: [2.165_9, 1.441_2, 0.038_269],
            large_p: [1.733_9, 0.932_02, -0.127_45, -0.010_368],
        },
        AdfRegression::ConstantTrend => MackinnonTables {
            critical_coefficients: [
                [-3.958_77, -9.053_1, -28.428, -134.155],
                [-3.410_49, -4.390_4, -9.036, -45.374],
                [-3.127_05, -2.585_6, -3.925, -22.38],
            ],
            upper_bound: 0.7,
            lower_bound: -16.18,
            star: -2.89,
            small_p: [3.251_2, 1.604_7, 0.049_588],
            large_p: [2.526_1, 0.616_54, -0.379_56, -0.060_285],
        },
        AdfRegression::ConstantTrendQuadratic => MackinnonTables {
            critical_coefficients: [
                [-4.371_13, -11.588_2, -35.819, -334.047],
                [-3.832_39, -5.905_7, -12.49, -118.284],
                [-3.553_26, -3.659_6, -5.293, -63.559],
            ],
            upper_bound: 0.54,
            lower_bound: -17.17,
            star: -3.21,
            small_p: [4.000_3, 1.658, 0.048_288],
            large_p: [3.077_8, 0.495_29, -0.414_77, -0.059_359],
        },
        AdfRegression::None => MackinnonTables {
            critical_coefficients: [
                [-2.565_74, -2.235_8, -3.627, 0.0],
                [-1.941, -0.268_6, -3.365, 31.223],
                [-1.616_82, 0.265_6, -2.714, 25.364],
            ],
            upper_bound: f64::INFINITY,
            lower_bound: -19.04,
            star: -1.04,
            small_p: [0.634_4, 1.237_8, 0.032_496],
            large_p: [0.479_7, 0.935_57, -0.069_99, 0.033_066],
        },
    }
}

/// `MacKinnon` approximate p-value for an ADF t-statistic, mirroring
/// statsmodels `mackinnonp` exactly (bounds, star split, normal CDF of
/// the response-surface polynomial).
fn mackinnon_p_value(statistic: f64, tables: &MackinnonTables) -> f64 {
    if statistic > tables.upper_bound {
        return 1.0;
    }
    if statistic < tables.lower_bound {
        return 0.0;
    }
    let argument = if statistic <= tables.star {
        let [c0, c1, c2] = tables.small_p;
        (c2 * statistic + c1) * statistic + c0
    } else {
        let [c0, c1, c2, c3] = tables.large_p;
        ((c3 * statistic + c2) * statistic + c1) * statistic + c0
    };
    normal_cdf(argument)
}

/// `MacKinnon` finite-sample critical values at 1%, 5%, 10%
/// (`mackinnoncrit` with the ADF regression sample size as `nobs`).
fn mackinnon_critical_values(
    tables: &MackinnonTables,
    observations: usize,
) -> Result<[f64; 3], SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "regression sample size is far below 2^53"
    )]
    let inverse = 1.0 / observations as f64;
    let mut values = [0.0_f64; 3];
    for (slot, coefficients) in values.iter_mut().zip(&tables.critical_coefficients) {
        let [c0, c1, c2, c3] = *coefficients;
        *slot = finite_checked(((c3 * inverse + c2) * inverse + c1) * inverse + c0)?;
    }
    Ok(values)
}

/// Least squares via Householder QR on an `rows x (params + 1)`
/// row-major augmented matrix `[X | y]`, destroyed in place.
///
/// Returns `(beta, ssr, xtx_inv_00)`: the coefficients, the residual
/// sum of squares (squared tail of the transformed response), and the
/// `(0, 0)` entry of `(X^T X)^-1` recovered from the R factor as the
/// squared norm of the first row of `R^-1`. A zero pivot is a
/// `SingularDesign` error (statsmodels would pseudo-invert instead).
/// The Householder sweep costs `O(rows * params^2)`; both callers
/// (ADF, AR) check that product against `MAX_QR_WORK` before
/// allocating the design, so this helper never runs unbounded.
/// A mathematically perfect fit is a `ZeroResidualVariance` error only
/// when `reject_perfect_fit` is set (the ADF t-statistic needs a
/// positive residual variance; an AR forecast does not).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive QR sweep (column norms, Householder elimination, back-substitution over the shared augmented matrix); splitting it would thread that state through helpers for no reuse"
)]
fn least_squares_qr(
    augmented: &mut [f64],
    rows: usize,
    params: usize,
    reject_perfect_fit: bool,
) -> Result<(Vec<f64>, f64, f64), SeriesError> {
    let stride = params + 1;
    // Original column norms and response energy, for rank/perfect-fit
    // detection relative to each column's own scale (the analogue of
    // the pseudo-inverse cut-off statsmodels applies, as an error).
    let mut column_norms = Vec::with_capacity(params);
    for col in 0..params {
        let mut norm_sq = 0.0_f64;
        for row in 0..rows {
            let entry = augmented[row * stride + col];
            norm_sq += entry * entry;
            if !norm_sq.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
        column_norms.push(norm_sq.sqrt());
    }
    let response_energy: f64 = (0..rows)
        .map(|row| augmented[row * stride + params].powi(2))
        .sum();
    if !response_energy.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    for col in 0..params {
        let mut norm_sq = 0.0_f64;
        for row in col..rows {
            let entry = augmented[row * stride + col];
            norm_sq += entry * entry;
            if !norm_sq.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 || norm <= 1e-12 * column_norms[col] {
            return Err(SeriesError::SingularDesign);
        }
        let mut reflector = vec![0.0_f64; rows - col];
        for (offset, row) in (col..rows).enumerate() {
            reflector[offset] = augmented[row * stride + col];
        }
        reflector[0] += if augmented[col * stride + col] >= 0.0 {
            norm
        } else {
            -norm
        };
        let reflector_sq: f64 = reflector.iter().map(|&v| v * v).sum();
        if reflector_sq == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        if !reflector_sq.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        for target_col in col..stride {
            let mut dot = 0.0_f64;
            for (offset, row) in (col..rows).enumerate() {
                dot += reflector[offset] * augmented[row * stride + target_col];
            }
            let factor = 2.0 * dot / reflector_sq;
            for (offset, row) in (col..rows).enumerate() {
                augmented[row * stride + target_col] -= factor * reflector[offset];
            }
        }
    }
    for diag in 0..params {
        let pivot = augmented[diag * stride + diag];
        if !pivot.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if pivot == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
    }
    // Back substitution R * beta = (Q^T y)[0..params].
    let mut beta = vec![0.0_f64; params];
    for i in (0..params).rev() {
        let mut sum = augmented[i * stride + params];
        for j in (i + 1)..params {
            sum -= augmented[i * stride + j] * beta[j];
        }
        beta[i] = finite_checked(sum / augmented[i * stride + i])?;
    }
    // First row of R^-1 via the forward solve R^T v = e_0.
    let mut inv_row = vec![0.0_f64; params];
    for i in 0..params {
        let mut sum = 0.0_f64;
        for j in 0..i {
            sum += augmented[j * stride + i] * inv_row[j];
        }
        let rhs = if i == 0 { 1.0 } else { 0.0 };
        inv_row[i] = finite_checked((rhs - sum) / augmented[i * stride + i])?;
    }
    let xtx_inv_00 = finite_checked(inv_row.iter().map(|&v| v * v).sum())?;
    if xtx_inv_00 <= 0.0 {
        return Err(SeriesError::SingularDesign);
    }
    let mut ssr = 0.0_f64;
    for row in params..rows {
        let entry = augmented[row * stride + params];
        ssr += entry * entry;
        if !ssr.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    // A mathematically perfect fit leaves only rounding-level residuals
    // after the orthogonal transformations; treat that as zero residual
    // variance rather than emitting an enormous, meaningless t-statistic.
    if reject_perfect_fit && response_energy > 0.0 && ssr <= 1e-24 * response_energy {
        return Err(SeriesError::ZeroResidualVariance);
    }
    Ok((beta, ssr, xtx_inv_00))
}

/// Augmented Dickey-Fuller test with an *explicit* lag length and
/// regression type (statsmodels `adfuller(x, maxlag, regression,
/// autolag=None)`): OLS of `Delta y_t` on the lagged level
/// `y_{t-1}`, `max_lag` lagged differences, and the deterministic
/// regressors, with the t-statistic on the level plus `MacKinnon`'s
/// approximate p-value and finite-sample critical values.
///
/// Deviations from statsmodels defaults, per this contract: the lag
/// is always caller-supplied (no `autolag` search, no inferred
/// `maxlag`), the domain matches statsmodels
/// (`max_lag <= n/2 - ntrend - 1`, more observations than parameters,
/// non-constant series), and singular/perfect-fit regressions error
/// instead of falling back to a pseudo-inverse. Lags count
/// observations, not milliseconds.
///
/// Work: besides the `MAX_DESIGN_ENTRIES` design-size cap, the QR
/// cost `observations * parameters^2` is checked against
/// `MAX_QR_WORK` (`TooMuchWork`) before the design is allocated —
/// entry count alone would admit a ~1,000 x 1,000 design needing
/// ~1e9 QR operations.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive ADF pipeline (validation, design-matrix build, QR solve, MacKinnon surface) over shared locals; the steps are not reused separately"
)]
fn compute_augmented_dickey_fuller(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
) -> Result<AdfResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let regression = parse_adf_regression(regression)?;
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    let ntrend = regression.deterministic_count();
    // statsmodels domain: maxlag <= nobs // 2 - ntrend - 1 (signed).
    let max_allowed_signed = (n as i128) / 2 - ntrend as i128 - 1;
    if (lag as i128) > max_allowed_signed {
        let reported =
            i64::try_from(max_allowed_signed).map_err(|_| SeriesError::ArithmeticOverflow)?;
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: reported,
        });
    }
    #[allow(
        clippy::float_cmp,
        reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
    )]
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    let observations = n
        .checked_sub(lag + 1)
        .ok_or(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: ntrend + lag + 1,
        })?;
    let parameters = (lag + 1) + ntrend;
    if observations <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations,
            parameters,
        });
    }
    let entries = (observations as u128) * (parameters as u128);
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    checked_work(
        "augmented_dickey_fuller_series",
        observations as u128 * parameters as u128 * parameters as u128,
        MAX_QR_WORK,
    )?;
    // Augmented design [X | y]: rows are t = lag+1..n (0-based series
    // indices); trend regressors use the 1-based regression row index,
    // matching statsmodels' add_trend.
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; observations * stride];
    for (row_index, t) in (lag + 1..n).enumerate() {
        let base = row_index * stride;
        let mut check_entry = |slot: usize, value: f64| -> Result<(), SeriesError> {
            augmented[base + slot] = finite_checked(value)?;
            Ok(())
        };
        check_entry(0, values[t - 1])?;
        for j in 1..=lag {
            let difference = values[t - j] - values[t - j - 1];
            check_entry(j, difference)?;
        }
        // Deterministic regressors follow the lagged level/differences.
        #[allow(
            clippy::cast_precision_loss,
            reason = "regression row index is far below 2^53"
        )]
        let trend = (row_index + 1) as f64;
        let mut column = lag + 1;
        if regression != AdfRegression::None {
            check_entry(column, 1.0)?;
            column += 1;
        }
        if matches!(
            regression,
            AdfRegression::ConstantTrend | AdfRegression::ConstantTrendQuadratic
        ) {
            check_entry(column, trend)?;
            column += 1;
        }
        if regression == AdfRegression::ConstantTrendQuadratic {
            check_entry(column, finite_checked(trend * trend)?)?;
        }
        check_entry(parameters, values[t] - values[t - 1])?;
    }
    let (beta, ssr, xtx_inv_00) = least_squares_qr(&mut augmented, observations, parameters, true)?;
    let degrees_of_freedom = observations - parameters;
    #[allow(
        clippy::cast_precision_loss,
        reason = "degrees of freedom is a slice-derived count far below 2^53"
    )]
    let sigma_sq = ssr / degrees_of_freedom as f64;
    if sigma_sq == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    let standard_error = (sigma_sq * xtx_inv_00).sqrt();
    if standard_error == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    if !standard_error.is_finite() || !sigma_sq.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let beta0 = *beta.first().ok_or(SeriesError::ArithmeticOverflow)?;
    let statistic = finite_checked(beta0 / standard_error)?;
    let tables = mackinnon_tables(regression);
    let p_value = finite_checked(mackinnon_p_value(statistic, &tables))?;
    let [critical_one_pct, critical_five_pct, critical_ten_pct] =
        mackinnon_critical_values(&tables, observations)?;
    Ok(AdfResult {
        statistic,
        p_value,
        critical_1pct: critical_one_pct,
        critical_5pct: critical_five_pct,
        critical_10pct: critical_ten_pct,
        observations,
    })
}

/// Classical seasonal decomposition (statsmodels `seasonal_decompose`
/// defaults: centred two-sided moving-average trend), additive or
/// multiplicative.
///
/// Only the indices where the centred filter is defined are returned
/// for trend/resid (statsmodels puts NaN at the edges; this contract
/// omits them — see [`SeasonalDecomposition`]). The seasonal component
/// is the per-phase mean of the detrended series over those indices,
/// centred (additive: subtract the phase mean; multiplicative: divide
/// by it), tiled to full length. `period` counts observations and at
/// least two full cycles must be present. Multiplicative
/// decomposition requires strictly positive values.
///
/// Work: the centred trend filter costs `trend_count * filter_len`
/// weighted visits (`filter_len = period + 1` for even periods,
/// `period` for odd); above `MAX_SEASONAL_FILTER_VISITS` the call is
/// rejected with `TooMuchWork` before the trend loop (a period near
/// `n / 2` would otherwise make the filter quadratic in `n`).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive decomposition (trend filter, seasonal tiling, residuals) over the shared trend window; the steps are not reused separately"
)]
fn compute_seasonal_decomposition(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    model: &str,
) -> Result<SeasonalDecomposition, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let model = parse_seasonal_model(model)?;
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if period < 2 || (n as u128) < 2 * u128::from(period) {
        return Err(SeriesError::InvalidPeriod {
            period,
            observations: n,
        });
    }
    if model == SeasonalModel::Multiplicative {
        for (index, &value) in values.iter().enumerate() {
            if value <= 0.0 {
                return Err(SeriesError::NonPositiveValue { index });
            }
        }
    }
    // Centred moving-average filter: period+1 weights with halved ends
    // for even periods, period unit weights for odd periods.
    let even = period_usize % 2 == 0;
    let filter_len = if even { period_usize + 1 } else { period_usize };
    checked_work(
        "seasonal_decompose_series",
        (n - filter_len + 1) as u128 * filter_len as u128,
        MAX_SEASONAL_FILTER_VISITS,
    )?;
    #[allow(clippy::cast_precision_loss, reason = "period is far below 2^53")]
    let period_f = period_usize as f64;
    let weights: Vec<f64> = (0..filter_len)
        .map(|index| {
            if even && (index == 0 || index == filter_len - 1) {
                0.5 / period_f
            } else {
                1.0 / period_f
            }
        })
        .collect();
    let trend_start = filter_len / 2;
    let trend_count = n - filter_len + 1;
    let mut trend = Vec::with_capacity(trend_count);
    for start in trend_start..(trend_start + trend_count) {
        let window_start = start - trend_start;
        let mut sum = 0.0_f64;
        for (offset, &weight) in weights.iter().enumerate() {
            sum += weight * values[window_start + offset];
        }
        trend.push(finite_checked(sum)?);
    }
    // Per-phase means of the detrended series over trend-valid indices.
    let mut phase_sums = vec![0.0_f64; period_usize];
    let mut phase_counts = vec![0_usize; period_usize];
    for (offset, &trend_value) in trend.iter().enumerate() {
        let index = trend_start + offset;
        let detrended = if model == SeasonalModel::Multiplicative {
            if trend_value == 0.0 {
                return Err(SeriesError::ZeroDivisor);
            }
            finite_checked(values[index] / trend_value)?
        } else {
            finite_checked(values[index] - trend_value)?
        };
        phase_sums[index % period_usize] += detrended;
        phase_counts[index % period_usize] += 1;
    }
    let mut phases = Vec::with_capacity(period_usize);
    for phase in 0..period_usize {
        let count = phase_counts[phase];
        if count == 0 {
            return Err(SeriesError::ZeroDivisor);
        }
        #[allow(clippy::cast_precision_loss, reason = "phase count is far below 2^53")]
        let mean = finite_checked(phase_sums[phase] / count as f64)?;
        phases.push(mean);
    }
    #[allow(clippy::cast_precision_loss, reason = "period is far below 2^53")]
    let phase_mean = finite_checked(phases.iter().sum::<f64>() / period_usize as f64)?;
    if model == SeasonalModel::Multiplicative && phase_mean == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    for phase in &mut phases {
        *phase = finite_checked(if model == SeasonalModel::Multiplicative {
            *phase / phase_mean
        } else {
            *phase - phase_mean
        })?;
    }
    let seasonal: Vec<f64> = (0..n).map(|index| phases[index % period_usize]).collect();
    let mut resid = Vec::with_capacity(trend_count);
    for (offset, &trend_value) in trend.iter().enumerate() {
        let index = trend_start + offset;
        let seasonal_value = seasonal[index];
        let value = if model == SeasonalModel::Multiplicative {
            if trend_value == 0.0 || seasonal_value == 0.0 {
                return Err(SeriesError::ZeroDivisor);
            }
            finite_checked(values[index] / seasonal_value / trend_value)?
        } else {
            finite_checked(values[index] - trend_value - seasonal_value)?
        };
        resid.push(value);
    }
    Ok(SeasonalDecomposition {
        seasonal,
        trend,
        resid,
        trend_start_index: trend_start,
    })
}

/// Reject a deterministic work estimate above its budget.
///
/// `work` is computed in `u128` from already-validated shape counts
/// (input sizes, window sizes, fixed optimiser budgets), so the check
/// itself is `O(1)` or `O(n)` pointer scans only — never the heavy
/// computation it guards. `operation` is the exported function name
/// carried into the JS error message.
const fn checked_work(
    operation: &'static str,
    work: u128,
    limit: usize,
) -> Result<(), SeriesError> {
    if work > limit as u128 {
        return Err(SeriesError::TooMuchWork {
            operation,
            work,
            limit,
        });
    }
    Ok(())
}

/// Checked feature-matrix entry count (`rows * cols`), rejected
/// before allocating when it exceeds `MAX_FEATURE_ENTRIES`.
fn checked_feature_entries(rows: usize, cols: usize) -> Result<usize, SeriesError> {
    let count = rows as u128 * cols as u128;
    if count > MAX_FEATURE_ENTRIES as u128 {
        return Err(SeriesError::TooManyFeatures {
            count,
            limit: MAX_FEATURE_ENTRIES,
        });
    }
    usize::try_from(count).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Median of a non-empty finite slice: the middle value, or the mean
/// of the two middle values for an even count (the NumPy/pandas
/// convention). Callers guarantee non-empty. Selection
/// (`select_nth_unstable`) replaces the historical full sort, so the
/// cost is linear (expected) in the window size instead of
/// `O(m log m)`; the returned values are exactly the sorted-order
/// middle value(s).
fn median_value(values: &[f64]) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let mut scratch: Vec<f64> = values.to_vec();
    let middle = scratch.len() / 2;
    if scratch.len() % 2 == 1 {
        let (_, value, _) = scratch.select_nth_unstable_by(middle, f64::total_cmp);
        finite_checked(*value)
    } else {
        // Partition at `middle`: scratch[middle] is the upper middle
        // value, and the lower middle value is the maximum of the
        // left partition `scratch[..middle]`.
        let (_, upper, _) = scratch.select_nth_unstable_by(middle, f64::total_cmp);
        let upper = *upper;
        let lower = scratch[..middle]
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        finite_checked(lower / 2.0 + upper / 2.0)
    }
}

/// Shift/scale/mean parameters of one rolling window, shared by the
/// std/slope/autocorrelation statistics so each is evaluated without
/// materialising centred copies: the centred value of `x` is
/// `(x - shift) / scale - mean_scaled`, exactly the
/// `centred_scaled_with_scale` formulation (and with the same
/// sequential summation order), just recomputed on the fly.
/// `scale == 0.0` exactly when the window is constant. The same
/// first pass also accumulates the raw `sum` (for the mean column,
/// in `finite_sum`'s sequential order — the window's values were
/// already finite-validated once for the whole series) and the
/// window `(min, max)`, so those columns need no extra pass.
#[derive(Debug, Clone, Copy)]
struct WindowCentredParams {
    shift: f64,
    scale: f64,
    mean_scaled: f64,
    sum: f64,
    min: f64,
    max: f64,
}

fn window_centred_params(values: &[f64]) -> Result<WindowCentredParams, SeriesError> {
    let shift = *values.first().ok_or(SeriesError::EmptyInput)?;
    let (mut scale, mut sum) = (0.0_f64, 0.0_f64);
    let (mut min, mut max) = (shift, shift);
    for &value in values {
        sum += value;
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
        let diff = value - shift;
        if !diff.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if diff.abs() > scale {
            scale = diff.abs();
        }
    }
    if scale == 0.0 {
        return Ok(WindowCentredParams {
            shift,
            scale,
            mean_scaled: 0.0,
            sum,
            min,
            max,
        });
    }
    let mut scaled_sum = 0.0_f64;
    for &value in values {
        scaled_sum += (value - shift) / scale;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let mean_scaled = finite_checked(scaled_sum / values.len() as f64)?;
    Ok(WindowCentredParams {
        shift,
        scale,
        mean_scaled,
        sum,
        min,
        max,
    })
}

/// Centred/scaled value under `params` (callers guarantee
/// `params.scale > 0.0`).
#[inline]
fn window_centred_at(params: &WindowCentredParams, value: f64) -> f64 {
    (value - params.shift) / params.scale - params.mean_scaled
}

/// Population (`ddof=0`) standard deviation and lag-1 autocorrelation
/// of one rolling window in a single pass: the autocorrelation
/// denominator `sum c^2` is exactly the std's raw second moment, and
/// the numerator accumulates adjacent centred products in the same
/// order as the separate helpers did. Arithmetic matches
/// `compute_population_moments`' std and the window-restricted
/// `adjusted=False` ACF exactly (only the second moment is evaluated,
/// not the skew/kurtosis terms feature rows do not need); a constant
/// window yields `(0.0, 0.0)`, and a one-sample window likewise.
fn rolling_window_std_and_autocorrelation(
    window_values: &[f64],
    params: &WindowCentredParams,
) -> Result<(f64, f64), SeriesError> {
    if params.scale == 0.0 || window_values.len() < 2 {
        return Ok((0.0, 0.0));
    }
    let mut denominator = 0.0_f64;
    let mut numerator = 0.0_f64;
    let mut previous: Option<f64> = None;
    for &value in window_values {
        let centred = window_centred_at(params, value);
        if !centred.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        denominator += centred * centred;
        if let Some(previous) = previous {
            numerator += previous * centred;
        }
        previous = Some(centred);
    }
    if denominator == 0.0 {
        // Defensive mirror of `compute_population_moments`: a positive
        // scale means some centred value is non-zero.
        return Ok((0.0, 0.0));
    }
    if !denominator.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = window_values.len() as f64;
    let m2 = finite_checked(denominator / count)?;
    if !m2.is_finite() || m2 < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    let std = finite_checked(params.scale * m2.sqrt())?;
    let autocorrelation = finite_checked(numerator / denominator)?;
    Ok((std, autocorrelation))
}

/// OLS slope of value on timestamp-ms inside one trailing window:
/// `sum((t-tbar)(x-xbar)) / sum((t-tbar)^2)` with times shifted to
/// the window anchor (slope is shift-invariant). A one-sample or
/// constant window has slope `0.0` by the feature definition.
#[allow(
    clippy::cast_precision_loss,
    reason = "millisecond offsets inside a window are converted from exact i128 differences; sub-2^53 offsets are exact and larger ones only feed a finite-checked ratio"
)]
fn rolling_window_slope(
    window_timestamps_ms: &[i64],
    window_values: &[f64],
    params: &WindowCentredParams,
) -> Result<f64, SeriesError> {
    if window_values.len() < 2 || params.scale == 0.0 {
        return Ok(0.0);
    }
    let anchor = *window_timestamps_ms
        .last()
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let count = window_values.len() as f64;
    let mut offset_sum = 0.0_f64;
    for &timestamp in window_timestamps_ms {
        offset_sum += (i128::from(timestamp) - i128::from(anchor)) as f64;
    }
    let mean_offset = finite_checked(offset_sum / count)?;
    let (mut numerator, mut denominator) = (0.0_f64, 0.0_f64);
    for (&timestamp, &value) in window_timestamps_ms.iter().zip(window_values) {
        let offset = (i128::from(timestamp) - i128::from(anchor)) as f64;
        let centred_offset = offset - mean_offset;
        let centred_value = window_centred_at(params, value);
        if !centred_value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        numerator += centred_offset * centred_value;
        denominator += centred_offset * centred_offset;
    }
    if denominator == 0.0 {
        // Defensive: >= 2 distinct timestamps (validated axis) always
        // give a positive denominator.
        return Ok(0.0);
    }
    let slope_scaled = finite_checked(numerator / denominator)?;
    finite_checked(slope_scaled * params.scale)
}

/// Past-only lag feature matrix, flattened row-major: rows are
/// target indices `t = max_lag..n-1`, columns are lags `1..=max_lag`,
/// so row `t - max_lag` is `[x_{t-1}, ..., x_{t-max_lag}]`. No entry
/// reads `x_t` or later (strictly past-only; see the leakage rules in
/// `docs/data-contract.md` §10.2). Lags count observations.
fn compute_lag_features(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if max_lag == 0 {
        return Err(SeriesError::InvalidLag { lag: max_lag });
    }
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if lag >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    let entries = checked_feature_entries(n - lag, lag)?;
    let mut output = Vec::with_capacity(entries);
    for t in lag..n {
        for k in 1..=lag {
            output.push(values[t - k]);
        }
    }
    Ok(output)
}

/// Lagged first difference `x_t - x_{t-lag}` for `t = lag..n-1`
/// (observation lag; `lag = 1` is the ordinary first difference).
/// Each term uses the current sample, so as a feature it targets a
/// strictly later sample (see §10.2 leakage rules).
fn compute_differenced(
    timestamps_ms: &[i64],
    values: &[f64],
    lag: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if lag == 0 {
        return Err(SeriesError::InvalidLag { lag });
    }
    let lag_usize = usize::try_from(lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if lag_usize >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag: lag,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    let mut output = Vec::with_capacity(n - lag_usize);
    for t in lag_usize..n {
        output.push(finite_checked(values[t] - values[t - lag_usize])?);
    }
    Ok(output)
}

/// Rolling feature rows over the trailing time window
/// `(t_i - window_ms, t_i]` (the §7 window), flattened row-major
/// with `n` rows and seven columns per row:
/// `[mean, std, min, max, median, slope, autocorr_lag1]`. `std` is
/// the population (`ddof=0`) standard deviation; `slope` and
/// `autocorr_lag1` are the custom helpers above. Atomic like the
/// rolling mean: an overflowing window sum errors the whole call.
///
/// Work budget: each window is aggregated from its own samples, so
/// the dominant cost is the sum of window sizes. That sum is computed
/// first with an `O(n)` two-pointer scan (`trailing_window_total_samples`,
/// shared with the rolling mean/std) and rejected with `TooMuchWork`
/// when it exceeds `MAX_ROLLING_WINDOW_SAMPLES` — before any window
/// statistic runs. The same two-pointer scan drives the computation
/// loop below.
fn compute_rolling_features(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    let entries = checked_feature_entries(values.len(), 7)?;
    checked_work(
        "rolling_features_series",
        trailing_window_total_samples(timestamps_ms, window_ms),
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let window = i128::from(window_ms);
    let mut lo = 0_usize;
    let mut output = Vec::with_capacity(entries);
    for (index, &anchor) in timestamps_ms.iter().enumerate() {
        let lower_bound = i128::from(anchor) - window;
        while lo < index && i128::from(timestamps_ms[lo]) <= lower_bound {
            lo += 1;
        }
        let hi = index + 1;
        let window_timestamps = timestamps_ms
            .get(lo..hi)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let window_values = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        // `params` carries this window's raw sum/min/max from its
        // first pass; `mean_from_sum` finite-checks the sum exactly
        // as the rolling-mean overflow path always has.
        let params = window_centred_params(window_values)?;
        let mean = mean_from_sum(params.sum, window_values.len())?;
        let (std, autocorrelation) =
            rolling_window_std_and_autocorrelation(window_values, &params)?;
        output.push(mean);
        output.push(std);
        output.push(params.min);
        output.push(params.max);
        output.push(median_value(window_values)?);
        output.push(rolling_window_slope(
            window_timestamps,
            window_values,
            &params,
        )?);
        output.push(autocorrelation);
    }
    Ok(output)
}

/// Minimal complex number for the Bluestein FFT below (private; the
/// public surface stays flat `f64` arrays).
#[derive(Debug, Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

/// Iterative radix-2 FFT for power-of-two lengths (forward sign
/// `exp(-2 pi i ...)`; `invert` uses the conjugate sign and divides
/// by `n`). Internal invariant errors are `ArithmeticOverflow`, never
/// panics; callers only pass power-of-two sizes they construct.
fn fft_pow2(data: &mut [Complex], invert: bool) -> Result<(), SeriesError> {
    let n = data.len();
    if n == 0 || (n & (n - 1)) != 0 {
        return Err(SeriesError::ArithmeticOverflow);
    }
    // Bit-reversal permutation.
    let mut reversed = 0_usize;
    for index in 1..n {
        let mut bit = n >> 1;
        while bit != 0 && (reversed & bit) != 0 {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed ^= bit;
        if index < reversed {
            data.swap(index, reversed);
        }
    }
    let sign = if invert { 1.0 } else { -1.0 };
    let mut len = 2_usize;
    while len <= n {
        #[allow(
            clippy::cast_precision_loss,
            reason = "FFT length is a power of two bounded by the input cap, far below 2^53"
        )]
        let angle = sign * 2.0 * core::f64::consts::PI / len as f64;
        let wlen = Complex {
            re: angle.cos(),
            im: angle.sin(),
        };
        let half = len / 2;
        let mut base = 0_usize;
        while base < n {
            let mut w = Complex::ONE;
            for offset in 0..half {
                let u = data[base + offset];
                let v = data[base + offset + half].mul(w);
                data[base + offset] = Complex {
                    re: u.re + v.re,
                    im: u.im + v.im,
                };
                data[base + offset + half] = Complex {
                    re: u.re - v.re,
                    im: u.im - v.im,
                };
                w = w.mul(wlen);
            }
            base += len;
        }
        len = len.checked_shl(1).ok_or(SeriesError::ArithmeticOverflow)?;
    }
    if invert {
        #[allow(
            clippy::cast_precision_loss,
            reason = "FFT length is a power of two bounded by the input cap, far below 2^53"
        )]
        let divisor = n as f64;
        for entry in data.iter_mut() {
            entry.re /= divisor;
            entry.im /= divisor;
        }
    }
    Ok(())
}

/// Bluestein chirp factor `exp(sign * pi * i * index^2 / n)` with the
/// exponent reduced modulo `2n` (exact integer arithmetic) so the
/// trig argument stays in `(-2 pi, 2 pi]`.
fn bluestein_chirp(index: usize, n: usize, sign: f64) -> Complex {
    let steps = (index as u128 * index as u128) % (2_u128 * n as u128);
    #[allow(
        clippy::cast_precision_loss,
        reason = "reduced chirp steps and n are far below 2^53 for inputs under the FFT cap"
    )]
    let angle = sign * core::f64::consts::PI * steps as f64 / n as f64;
    let (sine, cosine) = angle.sin_cos();
    Complex {
        re: cosine,
        im: sine,
    }
}

/// Full DFT `X_k = sum_t c_t exp(-2 pi i k t / n)` for arbitrary `n`
/// via Bluestein's convolution reduction: with
/// `k t = (k^2 + t^2 - (k-t)^2) / 2` the DFT becomes the chirp
/// `exp(-pi i k^2 / n)` times a convolution of
/// `c_t exp(-pi i t^2 / n)` with the symmetric chirp
/// `exp(pi i j^2 / n)`, evaluated as one power-of-two circular
/// convolution of size `>= 2n - 1`. Mathematically the same DFT the
/// direct path computes — same raw (unnormalised) scaling — at
/// `O(n log n)` instead of `O(n^2)`.
fn fft_power_spectrum(centred: &[f64]) -> Result<Vec<Complex>, SeriesError> {
    let n = centred.len();
    if n == 0 {
        return Err(SeriesError::EmptyInput);
    }
    let needed = 2_usize
        .checked_mul(n)
        .and_then(|double| double.checked_sub(1))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut size = 1_usize;
    while size < needed {
        size = size.checked_shl(1).ok_or(SeriesError::ArithmeticOverflow)?;
    }
    let mut fa = vec![Complex::ZERO; size];
    for (t, &value) in centred.iter().enumerate() {
        fa[t] = Complex { re: value, im: 0.0 }.mul(bluestein_chirp(t, n, -1.0));
    }
    // Wrapped symmetric chirp: fb[j] = fb[size-j] = exp(+pi i j^2/n).
    let mut fb = vec![Complex::ZERO; size];
    fb[0] = Complex::ONE;
    for j in 1..n {
        let chirp = bluestein_chirp(j, n, 1.0);
        fb[j] = chirp;
        fb[size - j] = chirp;
    }
    fft_pow2(&mut fa, false)?;
    fft_pow2(&mut fb, false)?;
    for (a, b) in fa.iter_mut().zip(&fb) {
        *a = a.mul(*b);
    }
    fft_pow2(&mut fa, true)?;
    let mut spectrum = Vec::with_capacity(n);
    for (k, entry) in fa.iter().take(n).enumerate() {
        spectrum.push(entry.mul(bluestein_chirp(k, n, -1.0)));
    }
    Ok(spectrum)
}

/// Dominant non-DC bin by the direct `O(n^2)` DFT — the historical
/// computation, kept verbatim for `n <= FFT_DIRECT_MAX_POINTS` so
/// small-series results (including exact ties) are bit-identical.
/// Returns `(bin, scaled power)` with the same strict-`>` smallest
/// bin tie-break as the FFT path.
fn dominant_bin_direct(centred: &[f64]) -> Result<(usize, f64), SeriesError> {
    let n = centred.len();
    #[allow(
        clippy::cast_precision_loss,
        reason = "slice-derived counts are far below 2^53 for any series that fits in memory here"
    )]
    let count = n as f64;
    let mut best_bin = 1_usize;
    let mut best_power_scaled: Option<f64> = None;
    for bin in 1..=(n / 2) {
        // Exact integer phase steps keep the trig arguments small.
        let mut real = 0.0_f64;
        let mut imag = 0.0_f64;
        for (t, &centred_value) in centred.iter().enumerate() {
            let steps = (bin as u128 * t as u128) % n as u128;
            #[allow(
                clippy::cast_precision_loss,
                reason = "exact integer phase steps below n are far below 2^53"
            )]
            let angle = 2.0 * core::f64::consts::PI * steps as f64 / count;
            let (sin, cos) = angle.sin_cos();
            real += centred_value * cos;
            imag -= centred_value * sin;
        }
        let power_scaled = finite_checked(real * real + imag * imag)?;
        // Strict `>` keeps the smallest bin on ties (deterministic).
        if best_power_scaled.is_none_or(|best| power_scaled > best) {
            best_power_scaled = Some(power_scaled);
            best_bin = bin;
        }
    }
    let power_scaled = best_power_scaled.ok_or(SeriesError::ArithmeticOverflow)?;
    Ok((best_bin, power_scaled))
}

/// Dominant non-DC periodogram bin of the centred series:
/// `P_k = |sum_t c_t exp(-2 pi i k t / n)|^2` for
/// `k = 1..=floor(n/2)` on the centred series `c` (raw power, no
/// normalisation — the NumPy/SciPy `rfft` scaling). The dominant bin
/// maximises `P_k` with ties to the smallest `k`; the period is
/// `n / k` observations and the frequency `k / n` cycles/observation
/// (observation-order semantics, §10.1; no cadence is inferred).
/// Small inputs use the direct DFT; larger ones use the Bluestein
/// FFT (`fft_power_spectrum`) computing the same DFT in
/// `O(n log n)` (powers within 1e-9 relative count as ties there,
/// guarding exact mathematical ties against rounding noise).
/// Powers are computed on the centred/scaled series
/// and rescaled by the squared scale factor. Inputs beyond
/// `MAX_FFT_POINTS` samples are rejected (`TooMuchWork`) before the
/// centred copy is allocated.
fn compute_dominant_fft(timestamps_ms: &[i64], values: &[f64]) -> Result<DominantFft, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    checked_work("dominant_fft_series", n as u128, MAX_FFT_POINTS)?;
    let (centred, scale) = centred_scaled_with_scale(values)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "slice-derived counts are far below 2^53 for any series that fits in memory here"
    )]
    let count = n as f64;
    let (best_bin, power_scaled) = if n <= FFT_DIRECT_MAX_POINTS {
        dominant_bin_direct(&centred)?
    } else {
        let spectrum = fft_power_spectrum(&centred)?;
        let mut best_bin = 1_usize;
        let mut best_power_scaled: Option<f64> = None;
        for (bin, entry) in spectrum.iter().enumerate().skip(1).take(n / 2) {
            let power_scaled = finite_checked(entry.re * entry.re + entry.im * entry.im)?;
            // Tie-break: strict `>` keeps the smallest bin on ties.
            // On the FFT path, powers within 1e-9 relative of the
            // incumbent also count as ties — that is the Bluestein
            // path's rounding-noise level, so an exact mathematical
            // tie (two equal-amplitude components) still resolves
            // to the smallest bin instead of whichever bin rounding
            // happened to inflate. The direct path above needs no
            // such tolerance and uses strict `>` verbatim.
            let is_better = best_power_scaled.is_none_or(|best| power_scaled > best + best * 1e-9);
            if is_better {
                best_power_scaled = Some(power_scaled);
                best_bin = bin;
            }
        }
        let power_scaled = best_power_scaled.ok_or(SeriesError::ArithmeticOverflow)?;
        (best_bin, power_scaled)
    };
    let magnitude = finite_checked(power_scaled.sqrt() * scale)?;
    let power = finite_checked(magnitude * magnitude)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "slice-derived counts are far below 2^53 for any series that fits in memory here"
    )]
    let bin = best_bin as f64;
    Ok(DominantFft {
        period_samples: finite_checked(count / bin)?,
        power,
        bin_index: best_bin,
        frequency: finite_checked(bin / count)?,
    })
}

/// Pearson correlation of two equal-length finite slices (`SciPy`
/// `pearsonr`'s coefficient), computed on centred/scaled copies and
/// clamped to `[-1, 1]` against rounding. A constant slice is a
/// `ZeroVariance` error (`SciPy` returns NaN there).
fn pearson_correlation(x: &[f64], y: &[f64]) -> Result<f64, SeriesError> {
    let centred_x = centred_scaled_values(x)?;
    let centred_y = centred_scaled_values(y)?;
    let sxx: f64 = centred_x.iter().map(|&c| c * c).sum();
    let syy: f64 = centred_y.iter().map(|&c| c * c).sum();
    let mut sxy = 0.0_f64;
    for (&a, &b) in centred_x.iter().zip(&centred_y) {
        sxy += a * b;
    }
    if sxx == 0.0 || syy == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if !sxx.is_finite() || !syy.is_finite() || !sxy.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let correlation = finite_checked(sxy / (sxx.sqrt() * syy.sqrt()))?;
    Ok(correlation.clamp(-1.0, 1.0))
}

/// Average ranks (1-based) with ties sharing their mean rank —
// SciPy `rankdata`'s default `method="average"`, as used by
/// `spearmanr`.
fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0_f64; values.len()];
    let mut start = 0_usize;
    while start < order.len() {
        let mut end = start + 1;
        #[allow(
            clippy::float_cmp,
            reason = "exact equality defines rank ties: SciPy rankdata groups exactly-equal values, and an epsilon margin would merge distinct values"
        )]
        while end < order.len() && values[order[end]] == values[order[start]] {
            end += 1;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "rank positions in an in-memory slice are far below 2^53"
        )]
        let average_rank = (start + 1 + end) as f64 / 2.0;
        for &index in &order[start..end] {
            ranks[index] = average_rank;
        }
        start = end;
    }
    ranks
}

/// Legacy MT19937 with `NumPy` `RandomState`'s polar Gaussian — the
/// exact generator scikit-learn's `check_random_state(42)` draws its
/// mutual-information jitter from. Reproduced so the Rust estimator
/// matches scikit-learn bit-for-bit on the jittered counts (the
/// jitter only matters where boundary distances tie, which is common
/// on quantised real data). Seeded once per selection call.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
    has_gauss: bool,
    gauss: f64,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut state = [0_u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let previous = state[i - 1];
            #[allow(
                clippy::cast_possible_truncation,
                reason = "loop counter fits u32 by construction (i < 624)"
            )]
            let offset = i as u32;
            state[i] = 1_812_433_253_u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(offset);
        }
        Self {
            state,
            index: 624,
            has_gauss: false,
            gauss: 0.0,
        }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
            let mut value = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 == 1 {
                value ^= 0x9908_b0df;
            }
            self.state[i] = value;
        }
        self.index = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    fn next_double(&mut self) -> f64 {
        let high = f64::from(self.next_u32() >> 5);
        let low = f64::from(self.next_u32() >> 6);
        (high * 67_108_864.0 + low) / 9_007_199_254_740_992.0
    }

    /// Next standard normal, `NumPy` legacy polar method: the pair is
    /// generated together, `f*x2` returned first, `f*x1` cached.
    fn next_standard_normal(&mut self) -> f64 {
        if self.has_gauss {
            self.has_gauss = false;
            return self.gauss;
        }
        let (x1, x2) = loop {
            let candidate1 = 2.0 * self.next_double() - 1.0;
            let candidate2 = 2.0 * self.next_double() - 1.0;
            let radius_sq = candidate1 * candidate1 + candidate2 * candidate2;
            if radius_sq < 1.0 && radius_sq != 0.0 {
                break (candidate1, candidate2);
            }
        };
        let radius_sq = x1 * x1 + x2 * x2;
        let factor = (-2.0 * radius_sq.ln() / radius_sq).sqrt();
        self.gauss = factor * x1;
        self.has_gauss = true;
        factor * x2
    }
}

/// Kraskov mutual-information scores exactly as scikit-learn
/// `mutual_info_regression(n_neighbors=3, random_state=42)` computes
/// them for dense continuous data: per-column population-std scaling
/// (`scale(with_mean=False)`), `1e-10` MT19937 jitter in row-major
/// then target order, Chebyshev joint-space radii to the 3rd nearest
/// other point, marginal counts strictly inside the radius, and
/// `MI = psi(n) + psi(3) - mean psi(nx+1) - mean psi(ny+1)` clamped
/// at 0. For positive-integer arguments `psi(m) = H_{m-1} - gamma`,
/// and the Euler constant cancels, leaving
/// `H_{n-1} + 3/2 - mean H_{nx} - mean H_{ny}` (harmonic numbers).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive Kraskov estimator (scaling and jitter, neighbour counts, digamma identity) reproducing scikit-learn bit-for-bit; splitting it would thread the jittered columns and target through helpers"
)]
fn mutual_info_scores(columns: &[Vec<f64>], target: &[f64]) -> Result<Vec<f64>, SeriesError> {
    let rows = target.len();
    #[allow(
        clippy::float_cmp,
        reason = "exact equality: the target is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant data"
    )]
    if min_value(target)? == max_value(target)? {
        return Err(SeriesError::ZeroVariance);
    }
    // Scale by population std (sklearn `scale(with_mean=False)`),
    // rejecting constant columns like every other method here.
    let mut jittered_columns: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    let mut amplitudes = Vec::with_capacity(columns.len());
    for column in columns {
        #[allow(
            clippy::float_cmp,
            reason = "exact equality: a column is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant data"
        )]
        if min_value(column)? == max_value(column)? {
            return Err(SeriesError::ZeroVariance);
        }
        let std = compute_population_moments(column)?.std;
        let scaled: Vec<f64> = column
            .iter()
            .map(|&value| finite_checked(value / std))
            .collect::<Result<Vec<f64>, SeriesError>>()?;
        #[allow(
            clippy::cast_precision_loss,
            reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
        )]
        let count = rows as f64;
        let mean_abs = finite_checked(scaled.iter().map(|value| value.abs()).sum::<f64>() / count)?;
        amplitudes.push(1e-10 * mean_abs.max(1.0));
        jittered_columns.push(scaled);
    }
    let target_std = compute_population_moments(target)?.std;
    let mut jittered_target: Vec<f64> = target
        .iter()
        .map(|&value| finite_checked(value / target_std))
        .collect::<Result<Vec<f64>, SeriesError>>()?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let target_count = rows as f64;
    let target_mean_abs = finite_checked(
        jittered_target.iter().map(|value| value.abs()).sum::<f64>() / target_count,
    )?;
    let target_amplitude = 1e-10 * target_mean_abs.max(1.0);
    // Jitter draws: feature matrix row-major, then the target
    // (scikit-learn's draw order on its single RandomState).
    let mut rng = Mt19937::new(MI_RANDOM_STATE_SEED);
    for row in 0..rows {
        for (column_index, column) in jittered_columns.iter_mut().enumerate() {
            let noise = rng.next_standard_normal();
            let entry = *column.get(row).ok_or(SeriesError::ArithmeticOverflow)?
                + amplitudes[column_index] * noise;
            *column.get_mut(row).ok_or(SeriesError::ArithmeticOverflow)? = finite_checked(entry)?;
        }
    }
    for entry in &mut jittered_target {
        let noise = rng.next_standard_normal();
        *entry = finite_checked(*entry + target_amplitude * noise)?;
    }
    // Harmonic numbers H_0..H_{n-1} for the digamma identity above.
    let mut harmonics = Vec::with_capacity(rows);
    let mut harmonic = 0.0_f64;
    harmonics.push(0.0);
    for k in 1..rows {
        #[allow(
            clippy::cast_precision_loss,
            reason = "harmonic index is far below 2^53"
        )]
        let divisor = k as f64;
        harmonic = finite_checked(harmonic + 1.0 / divisor)?;
        harmonics.push(harmonic);
    }
    let mut scores = Vec::with_capacity(columns.len());
    // Reused per-point scratch: the marginal differences `(dx, dy)`
    // are computed once, the Chebyshev radius is selected from their
    // maxima, and the strict-`< radius` counts read the stored pairs
    // back — identical differences/counts to recomputing them, without
    // the second subtraction pass over every pair.
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(rows - 1);
    let mut distances: Vec<f64> = Vec::with_capacity(rows - 1);
    for column in &jittered_columns {
        let mut feature_harmonic_sum = 0.0_f64;
        let mut target_harmonic_sum = 0.0_f64;
        for i in 0..rows {
            pairs.clear();
            distances.clear();
            for j in 0..rows {
                if j == i {
                    continue;
                }
                let dx = finite_checked(column[j] - column[i])?.abs();
                let dy = finite_checked(jittered_target[j] - jittered_target[i])?.abs();
                pairs.push((dx, dy));
                distances.push(dx.max(dy));
            }
            // Radius: distance to the 3rd nearest *other* point
            // (scikit-learn's `kneighbors` excludes the point itself).
            let (_, kth, _) = distances.select_nth_unstable_by(MI_N_NEIGHBORS - 1, f64::total_cmp);
            let radius = *kth;
            let mut nx = 0_usize;
            let mut ny = 0_usize;
            for &(dx, dy) in &pairs {
                if dx < radius {
                    nx += 1;
                }
                if dy < radius {
                    ny += 1;
                }
            }
            feature_harmonic_sum += harmonics[nx];
            target_harmonic_sum += harmonics[ny];
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
        )]
        let count = rows as f64;
        let last_harmonic = *harmonics
            .get(rows - 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let raw = finite_checked(
            last_harmonic + 1.5 - feature_harmonic_sum / count - target_harmonic_sum / count,
        )?;
        scores.push(if raw > 0.0 { raw } else { 0.0 });
    }
    Ok(scores)
}

/// Univariate feature selection over a flat row-major feature matrix
/// (`rows x n_features`, one row per sample) against an aligned
/// target. Scores follow the named library statistic (see
/// `SelectionMethod`); the ranking is criterion-descending with
/// ties broken by the lower feature index (absolute correlation is
/// the criterion for Pearson/Spearman, the score itself for
/// F/MI). Validation order: matrix shape, finiteness, method string,
/// sample-count domain (`>= 3` rows, `>= 4` for MI), the mutual-info
/// work budget (`n_features * rows^2` pair visits, `TooMuchWork`),
/// then per-column computation (constant columns/targets are
/// `ZeroVariance`). The other methods are linear in the entry count
/// and carry no work budget beyond the input itself.
fn compute_feature_selection(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    method: &str,
) -> Result<FeatureSelection, SeriesError> {
    if n_features == 0 {
        return Err(SeriesError::InvalidFeatureShape {
            entries: features.len(),
            rows: target.len(),
            n_features,
        });
    }
    if target.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let rows = target.len();
    let ncols = usize::try_from(n_features).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if features.len() as u128 != rows as u128 * ncols as u128 {
        return Err(SeriesError::InvalidFeatureShape {
            entries: features.len(),
            rows,
            n_features,
        });
    }
    validate_values(features)?;
    validate_values(target)?;
    let method = parse_selection_method(method)?;
    let required = if method == SelectionMethod::MutualInfo {
        MI_N_NEIGHBORS + 1
    } else {
        3
    };
    if rows < required {
        return Err(SeriesError::InsufficientSamples {
            required,
            actual: rows,
        });
    }
    if method == SelectionMethod::MutualInfo {
        // Brute-force Kraskov estimation visits every ordered pair
        // per column; bound that product before copying any column.
        checked_work(
            "feature_selection_series (mutual_info)",
            rows as u128 * rows as u128 * ncols as u128,
            MAX_MUTUAL_INFO_PAIR_VISITS,
        )?;
    }
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(ncols);
    for column_index in 0..ncols {
        let mut column = Vec::with_capacity(rows);
        for row in 0..rows {
            column.push(features[row * ncols + column_index]);
        }
        columns.push(column);
    }
    let scores = match method {
        SelectionMethod::Pearson => columns
            .iter()
            .map(|column| pearson_correlation(column, target))
            .collect::<Result<Vec<f64>, SeriesError>>()?,
        SelectionMethod::Spearman => {
            let target_ranks = average_ranks(target);
            columns
                .iter()
                .map(|column| pearson_correlation(&average_ranks(column), &target_ranks))
                .collect::<Result<Vec<f64>, SeriesError>>()?
        }
        SelectionMethod::FRegression => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
            )]
            let degrees_of_freedom = (rows - 2) as f64;
            let mut f_scores = Vec::with_capacity(ncols);
            for column in &columns {
                let correlation = pearson_correlation(column, target)?;
                let squared = correlation * correlation;
                if squared >= 1.0 {
                    // Perfect (anti-)correlation: the F-statistic
                    // diverges (scikit-learn caps it at f64::MAX with
                    // force_finite; this contract errors instead).
                    return Err(SeriesError::NonFiniteResult);
                }
                f_scores.push(finite_checked(
                    squared / (1.0 - squared) * degrees_of_freedom,
                )?);
            }
            f_scores
        }
        SelectionMethod::MutualInfo => mutual_info_scores(&columns, target)?,
    };
    let criterion: Vec<f64> = match method {
        SelectionMethod::Pearson | SelectionMethod::Spearman => {
            scores.iter().map(|score| score.abs()).collect()
        }
        SelectionMethod::FRegression | SelectionMethod::MutualInfo => scores.clone(),
    };
    let mut ranking: Vec<usize> = (0..ncols).collect();
    ranking.sort_by(|&a, &b| {
        criterion[b]
            .total_cmp(&criterion[a])
            .then_with(|| a.cmp(&b))
    });
    Ok(FeatureSelection { scores, ranking })
}

/// Validate a forecast horizon: at least one step, at most
/// `MAX_FORECAST_POINTS` steps (checked before allocating).
fn validate_forecast_horizon(horizon: u32) -> Result<usize, SeriesError> {
    if horizon == 0 {
        return Err(SeriesError::InvalidHorizon { horizon });
    }
    // One conversion, checked against the cap: on a 32-bit target a
    // horizon above `usize::MAX` also lands in the cap error, exactly
    // as the previous two-step check reported it.
    match usize::try_from(horizon) {
        Ok(value) if value <= MAX_FORECAST_POINTS => Ok(value),
        _ => Err(SeriesError::TooManyForecasts {
            horizon,
            limit: MAX_FORECAST_POINTS,
        }),
    }
}

/// Training metrics over one fitted window: MAE, RMSE, and MAPE
/// (percent, `100 * mean |error / actual|`) of `actual - fitted`.
///
/// `window_start_index` is the original series index of
/// `actual[0]` (used only for the zero-actual error). A zero actual
/// makes its MAPE term undefined: the whole call errors
/// (`ZeroActualValue`) instead of emitting NaN/infinity. Sums are
/// finite-checked per term.
fn compute_training_metrics(
    actual: &[f64],
    fitted: &[f64],
    window_start_index: usize,
) -> Result<(f64, f64, f64), SeriesError> {
    if actual.len() != fitted.len() {
        return Err(SeriesError::ArithmeticOverflow);
    }
    if actual.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let (mut abs_sum, mut sq_sum, mut mape_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (offset, (&actual_value, &fitted_value)) in actual.iter().zip(fitted).enumerate() {
        if actual_value == 0.0 {
            return Err(SeriesError::ZeroActualValue {
                index: window_start_index + offset,
            });
        }
        let error = finite_checked(actual_value - fitted_value)?;
        let abs_error = error.abs();
        abs_sum = finite_checked(abs_sum + abs_error)?;
        sq_sum = finite_checked(sq_sum + error * error)?;
        mape_sum = finite_checked(mape_sum + finite_checked(abs_error / actual_value.abs())?)?;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = actual.len() as f64;
    let mae = finite_checked(abs_sum / count)?;
    let rmse = finite_checked((sq_sum / count).sqrt())?;
    let mean_abs_pct_error = finite_checked(100.0 * (mape_sum / count))?;
    Ok((mae, rmse, mean_abs_pct_error))
}

/// Logistic map `1 / (1 + exp(-x))`, evaluated stably in both tails.
/// Maps the unconstrained Nelder-Mead coordinates onto smoothing
/// parameters in `[0, 1]` (exactly `0`/`1` only after saturation).
fn smoothing_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Inverse logistic for the fixed interior multi-start values in
/// `(0, 1)` used by the optimiser drivers below.
fn smoothing_logit(parameter: f64) -> f64 {
    (parameter / (1.0 - parameter)).ln()
}

/// Deterministic Nelder-Mead simplex minimisation (standard
/// reflect/expand/contract/shrink coefficients 1/2/0.5/0.5), with a
/// fixed starting simplex (`start` plus `step` on each coordinate),
/// no randomness, and termination when the simplex values agree to
/// `1e-12` relative or `max_evals` objective evaluations are spent.
/// The objective must never return NaN (callers map invalid states to
/// `f64::INFINITY`, which the simplex simply avoids or shrinks away
/// from); this is not a global optimiser, so drivers run it from
/// several fixed starts and keep the best result.
#[allow(
    clippy::too_many_lines,
    reason = "single simplex state machine (ordering, reflect/expand/contract/shrink); splitting the iteration would obscure the loop without adding reuse"
)]
fn nelder_mead<F>(objective: &F, start: &[f64], step: f64, max_evals: usize) -> (Vec<f64>, f64)
where
    F: Fn(&[f64]) -> f64,
{
    let n = start.len();
    if n == 0 {
        return (Vec::new(), objective(start));
    }
    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    simplex.push(start.to_vec());
    for dim in 0..n {
        let mut point = start.to_vec();
        point[dim] += step;
        simplex.push(point);
    }
    let mut values: Vec<f64> = simplex.iter().map(|point| objective(point)).collect();
    let mut evals = n + 1;
    while evals < max_evals {
        let mut order: Vec<usize> = (0..=n).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        simplex = order.iter().map(|&index| simplex[index].clone()).collect();
        values = order.iter().map(|&index| values[index]).collect();
        let best_value = values[0];
        let converged = (1..=n)
            .all(|index| (values[index] - best_value).abs() <= 1e-12 * (1.0 + best_value.abs()));
        if converged {
            break;
        }
        let worst = simplex[n].clone();
        let mut centroid = vec![0.0_f64; n];
        for point in &simplex[..n] {
            for (slot, &coordinate) in centroid.iter_mut().zip(point) {
                *slot += coordinate;
            }
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "simplex dimension is a tiny fixed count far below 2^53"
        )]
        let divisor = n as f64;
        for slot in &mut centroid {
            *slot /= divisor;
        }
        let reflected: Vec<f64> = centroid
            .iter()
            .zip(&worst)
            .map(|(&centre, &endpoint)| centre + (centre - endpoint))
            .collect();
        let reflected_value = objective(&reflected);
        evals += 1;
        if reflected_value < values[0] {
            let expanded: Vec<f64> = centroid
                .iter()
                .zip(&worst)
                .map(|(&centre, &endpoint)| centre + 2.0 * (centre - endpoint))
                .collect();
            let expanded_value = objective(&expanded);
            evals += 1;
            if expanded_value < reflected_value {
                simplex[n] = expanded;
                values[n] = expanded_value;
            } else {
                simplex[n] = reflected;
                values[n] = reflected_value;
            }
        } else if reflected_value < values[n - 1] {
            simplex[n] = reflected;
            values[n] = reflected_value;
        } else {
            let outside = reflected_value < values[n];
            let contracted: Vec<f64> = if outside {
                centroid
                    .iter()
                    .zip(&reflected)
                    .map(|(&centre, &candidate)| centre + 0.5 * (candidate - centre))
                    .collect()
            } else {
                centroid
                    .iter()
                    .zip(&worst)
                    .map(|(&centre, &endpoint)| centre + 0.5 * (endpoint - centre))
                    .collect()
            };
            let contracted_value = objective(&contracted);
            evals += 1;
            let accept = if outside {
                contracted_value <= reflected_value
            } else {
                contracted_value < values[n]
            };
            if accept {
                simplex[n] = contracted;
                values[n] = contracted_value;
            } else {
                let best_point = simplex[0].clone();
                for index in 1..=n {
                    let shrunk: Vec<f64> = best_point
                        .iter()
                        .zip(&simplex[index])
                        .map(|(&best, &point)| best + 0.5 * (point - best))
                        .collect();
                    simplex[index] = shrunk;
                    values[index] = objective(&simplex[index]);
                    evals += 1;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..=n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let best_index = order[0];
    (simplex[best_index].clone(), values[best_index])
}

/// Worst-case fit-work budget for one optimised smoother:
/// `starts * evaluations_per_start * observations` objective sample
/// visits. Checked against `MAX_FORECAST_FIT_SAMPLE_VISITS` before
/// any optimisation (actual Nelder-Mead runs usually converge far
/// below the per-start evaluation caps).
const fn checked_forecast_fit_work(
    operation: &'static str,
    starts: &[&[f64]],
    max_evals_per_start: usize,
    observations: usize,
) -> Result<(), SeriesError> {
    checked_work(
        operation,
        starts.len() as u128 * max_evals_per_start as u128 * observations as u128,
        MAX_FORECAST_FIT_SAMPLE_VISITS,
    )
}

/// Multi-start smoothing-parameter optimisation: run Nelder-Mead in
/// logit space from each fixed start (parameters in `(0, 1)`), keep
/// the lowest SSE (first start wins exact ties). Returns the fitted
/// parameters in `[0, 1]`; a non-finite best SSE is an error.
fn optimise_smoothing_parameters<F>(
    starts: &[&[f64]],
    max_evals_per_start: usize,
    objective: F,
) -> Result<(Vec<f64>, f64), SeriesError>
where
    F: Fn(&[f64]) -> f64,
{
    let mut best: Option<(Vec<f64>, f64)> = None;
    for start in starts {
        let x0: Vec<f64> = start
            .iter()
            .map(|&parameter| smoothing_logit(parameter))
            .collect();
        let transformed = |x: &[f64]| {
            let parameters: Vec<f64> = x.iter().map(|&value| smoothing_sigmoid(value)).collect();
            objective(&parameters)
        };
        let (x, fx) = nelder_mead(&transformed, &x0, 0.5, max_evals_per_start);
        let parameters: Vec<f64> = x.iter().map(|&value| smoothing_sigmoid(value)).collect();
        if best.as_ref().is_none_or(|(_, best_fx)| fx < *best_fx) {
            best = Some((parameters, fx));
        }
    }
    match best {
        Some((parameters, fx)) if fx.is_finite() => Ok((parameters, fx)),
        _ => Err(SeriesError::NonFiniteResult),
    }
}

/// Seasonal-naive forecast: step `h` repeats the last observed cycle,
/// `y_{n-m+((h-1) mod m)}`. Fitted values are `y_{t-m}` for
/// `t = m..n-1`, so the metric window starts at index `period`.
/// Requires `1 <= period < n` (at least one fitted observation).
fn compute_seasonal_naive_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if period == 0 || period_usize >= n {
        return Err(SeriesError::InvalidForecastPeriod {
            period,
            observations: n,
        });
    }
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 0..horizon_usize {
        forecasts.push(values[n - period_usize + (step % period_usize)]);
    }
    // Both indices are in range: t - period < n - period + 1 <= n.
    let fitted: Vec<f64> = (period_usize..n)
        .map(|t| values[t - period_usize])
        .collect();
    let actual_window = &values[period_usize..];
    let (mae, rmse, mean_abs_pct_error) =
        compute_training_metrics(actual_window, &fitted, period_usize)?;
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: period_usize,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters: Vec::new(),
    })
}

/// SES recursion shared by the collecting runner and the streaming
/// SSE objective: `on_fitted(index, value, prediction)` observes
/// each one-step fitted value (the level before `index`) without
/// necessarily storing it. Returns the final level.
fn ses_core<F: FnMut(usize, f64, f64)>(
    values: &[f64],
    alpha: f64,
    mut on_fitted: F,
) -> Result<f64, SeriesError> {
    let mut level = *values.first().ok_or(SeriesError::EmptyInput)?;
    for (index, &value) in values.iter().enumerate() {
        on_fitted(index, value, level);
        let error = finite_checked(value - level)?;
        level = finite_checked(level + alpha * error)?;
    }
    Ok(level)
}

/// Simple exponential smoothing recursion at a fixed `alpha`:
/// the level before the first observation is `y_0`, the one-step
/// fitted value at `t` is the level before `t`, and the level then
/// moves `alpha` of the way to `y_t`. Returns the fitted values and
/// the final level (the constant forecast at every horizon).
fn ses_run(values: &[f64], alpha: f64) -> Result<(Vec<f64>, f64), SeriesError> {
    let mut fitted = Vec::with_capacity(values.len());
    let level = ses_core(values, alpha, |_, _, prediction| {
        fitted.push(prediction);
    })?;
    Ok((fitted, level))
}

/// Streaming SES training SSE over `t = 1..n` (the `t = 0` fitted
/// value is the initial level itself): the same terms, in the same
/// order, as `sse_of_fitted(&values[1..], &fitted[1..])` on `ses_run`,
/// but with no fitted-vector allocation per objective evaluation.
/// Any invalid state/term maps to `f64::INFINITY`, as before.
fn ses_sse(values: &[f64], alpha: f64) -> f64 {
    let mut total = 0.0_f64;
    let mut invalid = false;
    let result = ses_core(values, alpha, |index, value, prediction| {
        if index == 0 || invalid {
            return;
        }
        let error = value - prediction;
        if !error.is_finite() {
            invalid = true;
            return;
        }
        total += error * error;
        if !total.is_finite() {
            invalid = true;
        }
    });
    match result {
        Ok(_) if !invalid => total,
        _ => f64::INFINITY,
    }
}

/// SES fit with `alpha` optimised for training SSE (deterministic
/// multi-start Nelder-Mead; level initialised at `y_0`). Metrics
/// start at `t = 1`: the fitted value at `t = 0` is the initial level
/// `y_0` itself, a trivially zero first error. Requires `n >= 2`.
fn compute_simple_exponential_smoothing_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    if values.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: values.len(),
        });
    }
    let starts: &[&[f64]] = &[&[0.1], &[0.5], &[0.9]];
    let max_evals_per_start = 500_usize;
    checked_forecast_fit_work(
        "simple_exponential_smoothing_forecast_series",
        starts,
        max_evals_per_start,
        values.len(),
    )?;
    let objective = |parameters: &[f64]| ses_sse(values, parameters[0]);
    let (parameters, _) = optimise_smoothing_parameters(starts, max_evals_per_start, objective)?;
    let alpha = parameters[0];
    let (fitted_all, level) = ses_run(values, alpha)?;
    let fitted = fitted_all[1..].to_vec();
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[1..], &fitted, 1)?;
    Ok(ForecastResult {
        forecasts: vec![level; horizon_usize],
        fitted,
        fitted_start_index: 1,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters,
    })
}

/// Holt initial level/trend (the state before the first observation):
/// the OLS line of value on `u = 1..=k` over the first
/// `k = min(n, 10)` observations, intercept and slope respectively —
/// the Hyndman-style heuristic statsmodels uses for
/// `initialization_method="heuristic"`. Requires `n >= 2`.
fn holt_initial_state(values: &[f64]) -> Result<(f64, f64), SeriesError> {
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    let k = n.min(10);
    let window = values.get(..k).ok_or(SeriesError::ArithmeticOverflow)?;
    let mean_y = compute_mean(window)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "the first-10 window count is far below 2^53, so f64 is exact here"
    )]
    let count = k as f64;
    let mean_u = f64::midpoint(count, 1.0);
    let (mut numerator, mut denominator) = (0.0_f64, 0.0_f64);
    for (index, &value) in window.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "regressor positions in a window of at most 10 are far below 2^53"
        )]
        let u = (index + 1) as f64;
        let centred_u = u - mean_u;
        let centred_y = finite_checked(value - mean_y)?;
        numerator = finite_checked(numerator + centred_u * centred_y)?;
        denominator = finite_checked(denominator + centred_u * centred_u)?;
    }
    if denominator == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    let slope = finite_checked(numerator / denominator)?;
    let intercept = finite_checked(mean_y - slope * mean_u)?;
    Ok((intercept, slope))
}

/// Holt recursion shared by the collecting runner and the streaming
/// SSE objective (see `ses_core`): `on_fitted` observes each
/// prediction `l + b`; returns the final level/trend state.
fn holt_core<F: FnMut(usize, f64, f64)>(
    values: &[f64],
    alpha: f64,
    beta: f64,
    initial_level: f64,
    initial_trend: f64,
    mut on_fitted: F,
) -> Result<(f64, f64), SeriesError> {
    let (mut level, mut trend) = (initial_level, initial_trend);
    for (index, &value) in values.iter().enumerate() {
        let prediction = finite_checked(level + trend)?;
        on_fitted(index, value, prediction);
        let new_level = finite_checked(alpha * value + (1.0 - alpha) * prediction)?;
        let new_trend = finite_checked(beta * (new_level - level) + (1.0 - beta) * trend)?;
        level = new_level;
        trend = new_trend;
    }
    Ok((level, trend))
}

/// Holt linear-trend recursion at fixed `alpha`/`beta` from the given
/// initial level/trend state: fitted `l + b`, level moves `alpha`
/// toward the observation, trend moves `beta` of the level change.
/// Returns fitted values and the final level/trend state.
fn holt_run(
    values: &[f64],
    alpha: f64,
    beta: f64,
    initial_level: f64,
    initial_trend: f64,
) -> Result<(Vec<f64>, f64, f64), SeriesError> {
    let mut fitted = Vec::with_capacity(values.len());
    let (level, trend) = holt_core(
        values,
        alpha,
        beta,
        initial_level,
        initial_trend,
        |_, _, prediction| {
            fitted.push(prediction);
        },
    )?;
    Ok((fitted, level, trend))
}

/// Streaming Holt training SSE over `t = 1..n`: identical terms and
/// order to `sse_of_fitted` on `holt_run`'s fitted slice, without a
/// fitted-vector allocation per objective evaluation.
fn holt_sse(values: &[f64], alpha: f64, beta: f64, initial_level: f64, initial_trend: f64) -> f64 {
    let mut total = 0.0_f64;
    let mut invalid = false;
    let result = holt_core(
        values,
        alpha,
        beta,
        initial_level,
        initial_trend,
        |index, value, prediction| {
            if index == 0 || invalid {
                return;
            }
            let error = value - prediction;
            if !error.is_finite() {
                invalid = true;
                return;
            }
            total += error * error;
            if !total.is_finite() {
                invalid = true;
            }
        },
    );
    match result {
        Ok(_) if !invalid => total,
        _ => f64::INFINITY,
    }
}

/// Holt linear-trend fit with `alpha`/`beta` optimised for training
/// SSE (deterministic multi-start Nelder-Mead; initial state from
/// [`holt_initial_state`]). Forecast step `h` is `level + h * trend`
/// (undamped). Metrics start at `t = 1`, as for SES. Requires `n >= 2`.
fn compute_holt_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    if values.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: values.len(),
        });
    }
    let starts: &[&[f64]] = &[&[0.5, 0.1], &[0.9, 0.5], &[0.1, 0.05], &[0.8, 0.1]];
    let max_evals_per_start = 1_000_usize;
    checked_forecast_fit_work(
        "holt_forecast_series",
        starts,
        max_evals_per_start,
        values.len(),
    )?;
    let (initial_level, initial_trend) = holt_initial_state(values)?;
    let objective = |parameters: &[f64]| {
        holt_sse(
            values,
            parameters[0],
            parameters[1],
            initial_level,
            initial_trend,
        )
    };
    let (parameters, _) = optimise_smoothing_parameters(starts, max_evals_per_start, objective)?;
    let (fitted_all, level, trend) = holt_run(
        values,
        parameters[0],
        parameters[1],
        initial_level,
        initial_trend,
    )?;
    let fitted = fitted_all[1..].to_vec();
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[1..], &fitted, 1)?;
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 1..=horizon_usize {
        #[allow(
            clippy::cast_precision_loss,
            reason = "horizon is capped at 1,000,000, far below 2^53"
        )]
        let step_f = step as f64;
        forecasts.push(finite_checked(level + step_f * trend)?);
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: 1,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters,
    })
}

/// Holt-Winters initial state: level/trend before the first
/// observation plus one seasonal index per phase (private).
#[derive(Debug, PartialEq)]
struct HoltWintersInitialState {
    level: f64,
    trend: f64,
    seasonal: Vec<f64>,
}

/// Holt-Winters initial state (level/trend before the first
/// observation plus one seasonal index per phase), from the first
/// two periods: trend is the per-step difference of the first two
/// period means, the level is placed so the deseasonalised first
/// period is centred on the first period mean, and each seasonal
/// index is the first period's deviation from that trend line,
/// centred (additive: mean 0; multiplicative: mean 1, with the level
/// rescaled so first-period fitted values are unchanged). Requires
/// at least two full periods.
fn holt_winters_initial_state(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
) -> Result<HoltWintersInitialState, SeriesError> {
    let first = values
        .get(..period)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let second = values
        .get(period..2 * period)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let first_mean = compute_mean(first)?;
    let second_mean = compute_mean(second)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "period is far below 2^53 for any series that fits in memory here"
    )]
    let period_f = period as f64;
    let trend = finite_checked((second_mean - first_mean) / period_f)?;
    let mut level = finite_checked(first_mean - trend * f64::midpoint(period_f, 1.0))?;
    let mut seasonal = Vec::with_capacity(period);
    for (index, &index_value) in values.iter().enumerate().take(period) {
        #[allow(
            clippy::cast_precision_loss,
            reason = "phase index is far below 2^53 for any series that fits in memory here"
        )]
        let step = (index + 1) as f64;
        let base = finite_checked(level + trend * step)?;
        let index_value = finite_checked(index_value)?;
        let seasonal_value = match model {
            SeasonalModel::Additive => finite_checked(index_value - base)?,
            SeasonalModel::Multiplicative => {
                if base == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                finite_checked(index_value / base)?
            }
        };
        seasonal.push(seasonal_value);
    }
    let seasonal_mean = compute_mean(&seasonal)?;
    match model {
        SeasonalModel::Additive => {
            for value in &mut seasonal {
                *value = finite_checked(*value - seasonal_mean)?;
            }
            level = finite_checked(level + seasonal_mean)?;
        }
        SeasonalModel::Multiplicative => {
            if seasonal_mean == 0.0 {
                return Err(SeriesError::ZeroDivisor);
            }
            for value in &mut seasonal {
                *value = finite_checked(*value / seasonal_mean)?;
            }
            level = finite_checked(level * seasonal_mean)?;
        }
    }
    Ok(HoltWintersInitialState {
        level,
        trend,
        seasonal,
    })
}

/// Holt-Winters recursion shared by the collecting runner and the
/// streaming SSE objective (see `ses_core`): additive trend always;
/// additive seasonal fitted `l + b + s`, multiplicative fitted
/// `(l + b) * s`, with the corresponding level/trend/seasonal
/// updates. `seasonal` is the caller's mutable seasonal-state buffer
/// (reset to the initial indices by the caller before each run);
/// `on_fitted(index, value, prediction)` observes each fitted value.
/// Multiplicative runs error (`NonFiniteResult`) when a base or
/// seasonal index leaves the positive domain. Returns the final
/// level/trend state.
#[allow(
    clippy::too_many_arguments,
    reason = "the recurrence state is flat scalars by design (mirrors the collecting runner's parameters plus the seasonal buffer/callback)"
)]
fn holt_winters_core<F: FnMut(usize, f64, f64)>(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    initial_level: f64,
    initial_trend: f64,
    seasonal: &mut [f64],
    mut on_fitted: F,
) -> Result<(f64, f64), SeriesError> {
    let (mut level, mut trend) = (initial_level, initial_trend);
    for (index, &value) in values.iter().enumerate() {
        let phase = index % period;
        let seasonal_value = *seasonal.get(phase).ok_or(SeriesError::ArithmeticOverflow)?;
        let base = finite_checked(level + trend)?;
        if model == SeasonalModel::Multiplicative && (base <= 0.0 || seasonal_value <= 0.0) {
            return Err(SeriesError::NonFiniteResult);
        }
        let prediction = match model {
            SeasonalModel::Additive => finite_checked(base + seasonal_value)?,
            SeasonalModel::Multiplicative => finite_checked(base * seasonal_value)?,
        };
        on_fitted(index, value, prediction);
        let new_level = match model {
            SeasonalModel::Additive => {
                finite_checked(alpha * (value - seasonal_value) + (1.0 - alpha) * base)?
            }
            SeasonalModel::Multiplicative => {
                if seasonal_value == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                finite_checked(alpha * (value / seasonal_value) + (1.0 - alpha) * base)?
            }
        };
        let new_trend = finite_checked(beta * (new_level - level) + (1.0 - beta) * trend)?;
        let new_seasonal = match model {
            SeasonalModel::Additive => {
                finite_checked(gamma * (value - base) + (1.0 - gamma) * seasonal_value)?
            }
            SeasonalModel::Multiplicative => {
                if base == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                finite_checked(gamma * (value / base) + (1.0 - gamma) * seasonal_value)?
            }
        };
        if model == SeasonalModel::Multiplicative {
            let new_base = finite_checked(new_level + new_trend)?;
            if new_seasonal <= 0.0 || new_base <= 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
        }
        if let Some(slot) = seasonal.get_mut(phase) {
            *slot = new_seasonal;
        } else {
            return Err(SeriesError::ArithmeticOverflow);
        }
        level = new_level;
        trend = new_trend;
    }
    Ok((level, trend))
}

/// Holt-Winters recursion at fixed smoothing parameters from the
/// given initial state. Returns fitted values and the final state.
fn holt_winters_run(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    initial: &HoltWintersInitialState,
) -> Result<(Vec<f64>, f64, f64, Vec<f64>), SeriesError> {
    let mut seasonal = initial.seasonal.clone();
    let mut fitted = Vec::with_capacity(values.len());
    let (level, trend) = holt_winters_core(
        values,
        period,
        model,
        alpha,
        beta,
        gamma,
        initial.level,
        initial.trend,
        &mut seasonal,
        |_, _, prediction| {
            fitted.push(prediction);
        },
    )?;
    Ok((fitted, level, trend, seasonal))
}

/// Streaming Holt-Winters training SSE over all observations:
/// identical terms and order to `sse_of_fitted` on `holt_winters_run`
/// output, without a fitted-vector allocation per objective
/// evaluation. `seasonal_scratch` is reset from `initial.seasonal`
/// in place (its allocation is reused across evaluations; callers
/// keep it behind a `RefCell` because objectives are `Fn`).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the collecting runner's parameters plus the reused seasonal scratch buffer"
)]
fn holt_winters_sse(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    initial: &HoltWintersInitialState,
    seasonal_scratch: &mut Vec<f64>,
) -> f64 {
    if seasonal_scratch.len() != initial.seasonal.len() {
        seasonal_scratch.resize(initial.seasonal.len(), 0.0);
    }
    seasonal_scratch.copy_from_slice(&initial.seasonal);
    let mut total = 0.0_f64;
    let mut invalid = false;
    let result = holt_winters_core(
        values,
        period,
        model,
        alpha,
        beta,
        gamma,
        initial.level,
        initial.trend,
        seasonal_scratch,
        |_, value, prediction| {
            if invalid {
                return;
            }
            let error = value - prediction;
            if !error.is_finite() {
                invalid = true;
                return;
            }
            total += error * error;
            if !total.is_finite() {
                invalid = true;
            }
        },
    );
    match result {
        Ok(_) if !invalid => total,
        _ => f64::INFINITY,
    }
}

/// Holt-Winters fit (additive trend; additive or multiplicative
/// seasonal per `model`) with `alpha`/`beta`/`gamma` optimised for
/// training SSE (deterministic multi-start Nelder-Mead; initial
/// state from [`holt_winters_initial_state`]). Metrics cover all
/// observations from `t = 0`. Requires `period >= 2`, at least two
/// full periods, and (multiplicative) strictly positive values.
fn compute_holt_winters_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    model: &str,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let model = parse_seasonal_model(model)?;
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if period < 2 || (n as u128) < 2 * u128::from(period) {
        return Err(SeriesError::InvalidPeriod {
            period,
            observations: n,
        });
    }
    if model == SeasonalModel::Multiplicative {
        for (index, &value) in values.iter().enumerate() {
            if value <= 0.0 {
                return Err(SeriesError::NonPositiveValue { index });
            }
        }
    }
    let starts: &[&[f64]] = &[
        &[0.5, 0.1, 0.1],
        &[0.1, 0.1, 0.5],
        &[0.9, 0.3, 0.1],
        &[0.3, 0.05, 0.3],
    ];
    let max_evals_per_start = 2_000_usize;
    checked_forecast_fit_work(
        "holt_winters_forecast_series",
        starts,
        max_evals_per_start,
        values.len(),
    )?;
    let initial = holt_winters_initial_state(values, period_usize, model)?;
    // Reused seasonal scratch for the streaming objective: reset in
    // place per evaluation, so no fitted/seasonal allocation is made
    // per objective call.
    let seasonal_scratch = std::cell::RefCell::new(initial.seasonal.clone());
    let objective = |parameters: &[f64]| {
        let mut seasonal = seasonal_scratch.borrow_mut();
        holt_winters_sse(
            values,
            period_usize,
            model,
            parameters[0],
            parameters[1],
            parameters[2],
            &initial,
            &mut seasonal,
        )
    };
    let (parameters, _) = optimise_smoothing_parameters(starts, max_evals_per_start, objective)?;
    let (fitted, level, trend, seasonal) = holt_winters_run(
        values,
        period_usize,
        model,
        parameters[0],
        parameters[1],
        parameters[2],
        &initial,
    )?;
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(values, &fitted, 0)?;
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 1..=horizon_usize {
        let phase = (n - 1 + step) % period_usize;
        let seasonal_value = *seasonal.get(phase).ok_or(SeriesError::ArithmeticOverflow)?;
        #[allow(
            clippy::cast_precision_loss,
            reason = "horizon is capped at 1,000,000, far below 2^53"
        )]
        let step_f = step as f64;
        let base = finite_checked(level + step_f * trend)?;
        let prediction = match model {
            SeasonalModel::Additive => finite_checked(base + seasonal_value)?,
            SeasonalModel::Multiplicative => finite_checked(base * seasonal_value)?,
        };
        forecasts.push(prediction);
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: 0,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters,
    })
}

/// AR(p) forecast by conditional OLS: regress `y_t` on
/// `[1, y_{t-1}, .., y_{t-p}]` for `t = p..n-1` (Householder QR via
/// [`least_squares_qr`], perfect fits allowed), then forecast
/// recursively, feeding predictions back as lags. Metrics cover the
/// regression window `t = p..n-1`. Requires `p >= 1` and more
/// regression observations than parameters (`n - p > p + 1`).
///
/// Work: `observations * parameters^2` QR units plus the
/// prediction loops `(observations + horizon) * p` are checked
/// together against `MAX_QR_WORK` (`TooMuchWork`) before the design
/// is allocated — the entry cap alone admits ~1,000 x 1,000 designs
/// (~1e9 QR operations), and a 1,000,000-step horizon at large `p`
/// would add another unbounded `horizon * p` term.
fn compute_ar_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    if order == 0 {
        return Err(SeriesError::InvalidOrder { order });
    }
    let n = values.len();
    // Domain-check the order in u64 space before converting to usize:
    // on wasm32 `usize` is 32-bit, so `order = u32::MAX` overflowed
    // `p + 1` into a misleading ArithmeticOverflow instead of the
    // insufficient-observations error every smaller oversized order
    // (and the native 64-bit build) already returned. An order at or
    // beyond the observation count leaves no regression rows at all.
    let order_wide = u64::from(order);
    let n_wide = u64::try_from(n).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if order_wide >= n_wide {
        return Err(SeriesError::InsufficientObservations {
            observations: 0,
            // Saturates at usize::MAX on 32-bit targets, where
            // u32::MAX + 1 parameters cannot be represented.
            parameters: usize::try_from(order_wide + 1).unwrap_or(usize::MAX),
        });
    }
    // Now order < n, so both conversions below are exact on every target.
    let p = usize::try_from(order).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let parameters = p.checked_add(1).ok_or(SeriesError::ArithmeticOverflow)?;
    let observations = n - p;
    if observations <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations,
            parameters,
        });
    }
    let entries = observations as u128 * parameters as u128;
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    let qr_work = observations as u128 * parameters as u128 * parameters as u128;
    let predict_work = (observations as u128 + horizon_usize as u128) * p as u128;
    checked_work("ar_forecast_series", qr_work + predict_work, MAX_QR_WORK)?;
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; observations * stride];
    for (row, t) in (p..n).enumerate() {
        let base = row * stride;
        augmented[base] = 1.0;
        for lag in 1..=p {
            augmented[base + lag] = finite_checked(values[t - lag])?;
        }
        augmented[base + parameters] = finite_checked(values[t])?;
    }
    let (beta, _, _) = least_squares_qr(&mut augmented, observations, parameters, false)?;
    let predict = |history: &[f64]| -> Result<f64, SeriesError> {
        if history.len() < p {
            return Err(SeriesError::ArithmeticOverflow);
        }
        let mut total = *beta.first().ok_or(SeriesError::ArithmeticOverflow)?;
        for lag in 1..=p {
            let coefficient = *beta.get(lag).ok_or(SeriesError::ArithmeticOverflow)?;
            let lagged = *history
                .get(history.len() - lag)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            total = finite_checked(total + finite_checked(coefficient * lagged)?)?;
        }
        Ok(total)
    };
    let mut fitted = Vec::with_capacity(observations);
    for t in p..n {
        // The history slice is the series prefix ending at `t - 1`:
        // lag `k` reads index `t - k`, all inside the prefix.
        let window_end = t;
        let prediction = predict(&values[..window_end])?;
        fitted.push(prediction);
    }
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[p..], &fitted, p)?;
    let mut history = values.to_vec();
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for _ in 0..horizon_usize {
        let prediction = predict(&history)?;
        forecasts.push(prediction);
        history.push(prediction);
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: p,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters: beta,
    })
}

/// Return the crate version (`CARGO_PKG_VERSION`).
///
/// Exported alongside the time-series functions to prove the
/// WebAssembly build pipeline. No Python equivalent (§3 of
/// `docs/api-reference.md`); asserted exactly by the native
/// `crate_version` test.
#[must_use]
#[wasm_bindgen]
pub fn crate_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Placeholder end-to-end summary over a flat `(timestamps, values)` series.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` (UTC epoch-ms),
/// `values: Float64Array | number[]`, and `options: string` (`""` /
/// `"summary"` for the full summary, `"mean"` for the mean only).
///
/// Returns `Err` (thrown in JS) instead of panicking/aborting for:
/// unknown options, empty or length-mismatched inputs, timestamps that
/// are not strictly increasing, and non-finite values/results.
/// Note `end_ms` in the full summary is the last observed sample
/// (inclusive), not an exclusive window bound. Python reference
/// (verification harness): `NumPy` reductions for count/min/max/mean.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or length-mismatched series, non-strictly-increasing
/// timestamps, non-finite values or an overflowing sum, or an unknown
/// `options` value. It never panics.
#[wasm_bindgen]
pub fn placeholder_summary(
    timestamps_ms: &[i64],
    values: &[f64],
    options: &str,
) -> Result<String, JsValue> {
    // Series validation before option parsing (contract order, §3).
    let summary = compute_summary(timestamps_ms, values).map_err(to_js_value)?;
    let mode = parse_summary_mode(options).map_err(to_js_value)?;
    Ok(match mode {
        SummaryMode::Summary => format!(
            "count={};start_ms={};end_ms={};mean={:.6};min={:.6};max={:.6}",
            summary.count, summary.start_ms, summary.end_ms, summary.mean, summary.min, summary.max
        ),
        SummaryMode::Mean => format!("mean={:.6}", summary.mean),
    })
}

/// Placeholder mean of an owned flat `Vec<f64>` (`Float64Array` / `number[]`
/// in JS), demonstrating the owned-input shape at the boundary.
///
/// Returns `Err` for an empty input, a non-finite value, or a sum that
/// overflows to a non-finite result. Python reference (verification
/// harness): `numpy.mean`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty input, a non-finite value, or a sum that overflows to a
/// non-finite result. It never panics.
#[allow(
    clippy::needless_pass_by_value,
    reason = "wasm-bindgen boundary signature: the owned Vec<f64> is the documented JS Float64Array input shape (README Exported API table); &[f64] would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn placeholder_mean(values: Vec<f64>) -> Result<f64, JsValue> {
    compute_mean(&values).map_err(to_js_value)
}

/// Placeholder count of timestamps in the half-open window
/// `[start_ms, end_ms)`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` and scalar
/// `start_ms`/`end_ms: bigint` UTC epoch-ms bounds. A timestamp at
/// exactly `end_ms` is excluded. Returns `Err` for an empty or
/// non-strictly-increasing axis, or when `start_ms >= end_ms`.
/// Python reference (verification harness): `NumPy` count over
/// `[start_ms, end_ms)` (exact integer comparison).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or non-strictly-increasing timestamp axis, `start_ms >=
/// end_ms`, or a count that does not fit in `u32`. It never panics.
#[wasm_bindgen]
pub fn placeholder_count_in_window(
    timestamps_ms: &[i64],
    start_ms: i64,
    end_ms: i64,
) -> Result<u32, JsValue> {
    let count = count_in_window(timestamps_ms, start_ms, end_ms).map_err(to_js_value)?;
    u32::try_from(count).map_err(|_| to_js_value(SeriesError::CountOutOfRange { count }))
}

/// Largest gap between consecutive timestamps, in UTC epoch milliseconds.
///
/// JS input: `timestamps_ms: BigInt64Array | bigint[]`. Returns `0` for
/// a single-point series (no inter-sample interval exists), errors for
/// an empty/duplicate/unsorted axis, and errors if the largest gap
/// does not fit in `i64`. Python reference: `numpy.diff` maximum
/// (exact integer comparison).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or non-strictly-increasing timestamp axis, or a gap wider than
/// `i64` can represent. It never panics.
#[wasm_bindgen]
pub fn largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, JsValue> {
    compute_largest_gap_ms(timestamps_ms).map_err(to_js_value)
}

/// Count inter-sample gaps strictly greater than `threshold_ms`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` and scalar
/// `threshold_ms: bigint` (must be >= 0). Gaps equal to the threshold
/// are not counted. A single-point series has `0` such gaps. Python
/// reference: strict-threshold count over `numpy.diff` (exact).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or non-strictly-increasing timestamp axis, a negative
/// `threshold_ms`, or a count that does not fit in `u32`. It never
/// panics.
#[wasm_bindgen]
pub fn count_gaps_over_ms(timestamps_ms: &[i64], threshold_ms: i64) -> Result<u32, JsValue> {
    let count = compute_gap_count_over(timestamps_ms, threshold_ms).map_err(to_js_value)?;
    u32::try_from(count).map_err(|_| to_js_value(SeriesError::CountOutOfRange { count }))
}

/// Trailing rolling mean aligned with the input timestamps.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`, `window_ms: bigint` (must be
/// > 0). Output `i` is the mean over `(t_i - window_ms, t_i]`; the
/// output array has the same length as the input. Errors for an
/// invalid series, a non-positive window, a window sum that
/// overflows to a non-finite result, or total window samples over
/// 16,000,000 (`TooMuchWork`, checked before any window is summed).
/// Python reference (verification
/// harness): NumPy searchsorted trailing windows (generator) and
/// pandas time-based `rolling(window=Timedelta, min_periods=1)`
/// (independent pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a non-positive window, a non-finite window sum, or
/// total window samples over 16,000,000 (`TooMuchWork`). It never
/// panics.
#[wasm_bindgen]
pub fn rolling_mean_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_mean(timestamps_ms, values, window_ms).map_err(to_js_value)
}

/// Downsample by aggregating per half-open bucket `[start, end)`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`, scalar `start_ms`/`end_ms`/
/// `bucket_ms: bigint` (`bucket_ms > 0`), and `aggregation: string`
/// (trimmed, case-sensitive, no empty default: `"mean"`, `"sum"`,
/// `"min"`, `"max"` or `"count"`). Returns one aggregate per bucket in
/// bucket order; bucket `k` covers `[start_ms + k*bucket_ms,
/// min(start_ms + (k+1)*bucket_ms, end_ms))` and is labelled by its
/// start. Errors if any bucket in range is empty — downsampling never
/// interpolates and never emits NaN or invented values. Python
/// reference: explicit per-bucket `NumPy` aggregation (generator) and
/// pandas `resample(closed="left", label="left", origin=start)`
/// restricted to `[start_ms, end_ms)` (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series or aggregation, an invalid range or non-positive
/// `bucket_ms`, an empty bucket, or too many buckets (`TooManyPoints`).
/// It never panics.
#[wasm_bindgen]
pub fn downsample_series(
    timestamps_ms: &[i64],
    values: &[f64],
    start_ms: i64,
    end_ms: i64,
    bucket_ms: i64,
    aggregation: &str,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_downsample(
        timestamps_ms,
        values,
        start_ms,
        end_ms,
        bucket_ms,
        aggregation,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

/// Upsample by explicit linear interpolation onto a half-open grid.
///
/// Calling this function is the explicit request to interpolate; no
/// other export invents samples. JS inputs: as `downsample_series`,
/// plus `grid_step_ms: bigint` (> 0) and `max_gap_ms: bigint` (>= 0).
/// Grid points are `grid_start_ms + k*grid_step_ms < grid_end_ms`.
/// Errors (with no partial output) for grid points outside the
/// observed range (no extrapolation), for a bracketing gap larger
/// than `max_gap_ms`, or for any invalid series/parameter. Python
/// reference: `numpy.interp` (generator) / `SciPy`
/// `interp1d(kind="linear")` (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series or parameter, a grid point outside the observed
/// range, a bracketing gap over `max_gap_ms`, a non-finite interpolated
/// value, or too many grid points (`TooManyPoints`). It never panics.
#[wasm_bindgen]
pub fn upsample_series_linear(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_upsample_linear(
        timestamps_ms,
        values,
        grid_start_ms,
        grid_end_ms,
        grid_step_ms,
        max_gap_ms,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

/// Descriptive statistics over a validated series.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`. Returns a flat array in the
/// documented order `[count, sum, min, max, mean, std, skew,
/// kurtosis_excess]`, where `std`/`skew`/`kurtosis_excess` are the
/// population moments matching `SciPy`'s `scipy.stats.skew`/`kurtosis`
/// defaults (`bias=True`; kurtosis is Fisher excess, so a uniform
/// distribution gives -1.2, not 1.8). Errors for an invalid series, an
/// overflowing sum, or a constant/single-point series (skewness and
/// kurtosis are undefined there; `SciPy` returns NaN, this contract
/// errors instead of emitting non-finite values).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an overflowing sum, or a constant or single-point
/// series (`ZeroVariance`, where skewness/kurtosis are undefined). It
/// never panics.
#[wasm_bindgen]
pub fn descriptive_stats_series(
    timestamps_ms: &[i64],
    values: &[f64],
) -> Result<Vec<f64>, JsValue> {
    let stats = compute_descriptive_stats(timestamps_ms, values).map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = stats.count as f64;
    Ok(vec![
        count,
        stats.sum,
        stats.min,
        stats.max,
        stats.mean,
        stats.std,
        stats.skew,
        stats.kurtosis_excess,
    ])
}

/// Trailing rolling population standard deviation aligned with the
/// input timestamps.
///
/// JS inputs as `rolling_mean_series`. Output `i` is the population
/// (`ddof=0`) standard deviation over `(t_i - window_ms, t_i]`; a
/// window holding only its anchor yields `0.0`. (pandas' rolling
/// `std` defaults to the sample `ddof=1`, undefined for such windows —
/// a documented deviation, see `docs/data-contract.md`.) Errors for
/// an invalid series, a non-positive window, or total window samples
/// over 16,000,000 (`TooMuchWork`, checked before any window is
/// evaluated).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a non-positive window, a non-finite window
/// statistic, or total window samples over 16,000,000 (`TooMuchWork`).
/// It never panics.
#[wasm_bindgen]
pub fn rolling_std_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_std(timestamps_ms, values, window_ms).map_err(to_js_value)
}

/// Sample autocorrelation at observation lags `0..=max_lag`
/// (statsmodels `acf(..., adjusted=False)` semantics; lag 0 is `1.0`).
///
/// JS inputs: series as above plus `max_lag: number`. Lags count
/// observations, not milliseconds — timestamps are validated but their
/// spacing is never converted into a lag. `max_lag = 0` returns
/// `[1.0]`; otherwise `max_lag` must be `< n` and the series
/// non-constant. Autocovariances are direct up to 40,000,000 pair
/// visits and FFT-based above that (`n <= 1,000,000`); longer
/// series over the visit budget error with `TooMuchWork`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `max_lag` outside its domain, a constant series
/// (`ZeroVariance`), or an over-budget series too large for the FFT
/// path (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn autocorrelation_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_autocorrelation(timestamps_ms, values, max_lag).map_err(to_js_value)
}

/// Partial autocorrelation at observation lags `0..=max_lag`
/// (statsmodels default `pacf`, method `ywadjusted`: Levinson-Durbin
/// on the adjusted autocovariances; lag 0 is `1.0`).
///
/// JS inputs as `autocorrelation_series`. `max_lag = 0` returns
/// `[1.0]`; otherwise `max_lag <= n / 2` (statsmodels' domain) and a
/// non-constant series are required. The Levinson-Durbin recursion
/// is budgeted (`max_lag * (max_lag - 1)` visits `<= 40,000,000`)
/// and the autocovariances follow the ACF direct/FFT selection;
/// over-budget calls error with `TooMuchWork`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `max_lag` over `n / 2`, a constant series, a
/// singular Levinson-Durbin system, or over-budget work
/// (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn partial_autocorrelation_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_partial_autocorrelation(timestamps_ms, values, max_lag).map_err(to_js_value)
}

/// Augmented Dickey-Fuller unit-root test with explicit lag length
/// and regression type (statsmodels `adfuller(..., autolag=None)`).
///
/// JS inputs: series as above, `max_lag: number` (the exact number of
/// lagged differences, no automatic selection), and
/// `regression: string` (trimmed, case-sensitive: `"c"` constant —
/// the statsmodels default, `"ct"` constant+trend, `"ctt"`
/// constant+linear+quadratic trend, `"n"` none). Returns the flat
/// array `[statistic, p_value, critical_1pct, critical_5pct,
/// critical_10pct]`; the p-value and critical values are `MacKinnon`'s
/// response-surface approximations exactly as in statsmodels. The
/// null hypothesis is a unit root: `p_value` above the chosen level
/// means the null cannot be rejected. The QR cost
/// (`observations * parameters^2`) is budgeted at 40,000,000 units
/// (`TooMuchWork`) on top of the 1,000,000 design-entry cap.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an unknown regression, a lag outside its domain, too
/// few observations, a constant series, a singular or perfect-fit
/// regression, an exceeded design/work budget, or a non-finite result.
/// It never panics.
#[wasm_bindgen]
pub fn augmented_dickey_fuller_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_augmented_dickey_fuller(timestamps_ms, values, max_lag, regression)
        .map_err(to_js_value)?;
    Ok(vec![
        result.statistic,
        result.p_value,
        result.critical_1pct,
        result.critical_5pct,
        result.critical_10pct,
    ])
}

/// Classical seasonal decomposition (statsmodels
/// `seasonal_decompose` with its centred two-sided filter), additive
/// or multiplicative.
///
/// JS inputs: series as above, `period: number` (observations per
/// cycle, >= 2, at least two complete cycles required), and
/// `model: string` (trimmed, case-sensitive, no empty default:
/// `"additive"` or `"multiplicative"`; multiplicative requires
/// strictly positive values). Returns the flat concatenation
/// `[seasonal (n), trend (n - filter_len + 1), resid (same length)]`,
/// where `filter_len` is `period + 1` for even periods and `period`
/// for odd ones. Trend/resid start at index `filter_len / 2` of the
/// input — statsmodels reports those edges as NaN; this contract
/// omits them so every returned value is finite. The centred trend
/// filter is budgeted (`trend_count * filter_len` weighted visits
/// `<= 40,000,000`, `TooMuchWork` above). Reconstruction:
/// `observed[i] = trend[i] + seasonal[i] + resid[i]` (additive) or
/// `trend[i] * seasonal[i] * resid[i]` (multiplicative) for
/// `filter_len / 2 <= i < filter_len / 2 + trend.len()`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an unknown model, an invalid period (under two
/// cycles or fewer than two cycles present), a non-positive value under
/// the multiplicative model, over-budget filter work (`TooMuchWork`),
/// or a non-finite component. It never panics.
#[wasm_bindgen]
pub fn seasonal_decompose_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    model: &str,
) -> Result<Vec<f64>, JsValue> {
    let decomposition = compute_seasonal_decomposition(timestamps_ms, values, period, model)
        .map_err(to_js_value)?;
    let mut output =
        Vec::with_capacity(decomposition.seasonal.len() + 2 * decomposition.trend.len());
    output.extend(&decomposition.seasonal);
    output.extend(&decomposition.trend);
    output.extend(&decomposition.resid);
    Ok(output)
}

/// Past-only lag feature matrix, flattened row-major.
///
/// JS inputs: series as above plus `max_lag: number` (>= 1, `< n`).
/// Output has `(n - max_lag) * max_lag` entries: row for target index
/// `t` is `[x_{t-1}, ..., x_{t-max_lag}]` and aligns to target `x_t`.
/// Strictly past-only: no entry reads `x_t` or the future, so the
/// matrix is leak-free for predicting `x_t`; overlapping rows still
/// share samples across rows, so train/test splits must be by time,
/// never shuffled (see `docs/data-contract.md` §10.2). Lags count
/// observations. Python reference: explicit `NumPy` lag walks
/// (generator) / column-sliced shifted frames (pytest).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `max_lag` of zero or at least the observation
/// count, or a feature matrix over the entry cap (`TooManyFeatures`).
/// It never panics.
#[wasm_bindgen]
pub fn lag_features_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_lag_features(timestamps_ms, values, max_lag).map_err(to_js_value)
}

/// Lagged first differences, `x_t - x_{t-lag}` for `t = lag..n-1`.
///
/// JS inputs: series as above plus `lag: number` (>= 1, `< n`).
/// Output length is `n - lag`, in target-index order. Each term uses
/// the current sample `x_t`, so differenced features align to a
/// target strictly after `t` (leakage rules in §10.2). Lags count
/// observations. Python reference: `NumPy` lag subtraction (generator)
/// / pandas `diff` (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `lag` of zero or at least the observation count,
/// or a difference that overflows to a non-finite result. It never
/// panics.
#[wasm_bindgen]
pub fn differenced_series(
    timestamps_ms: &[i64],
    values: &[f64],
    lag: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_differenced(timestamps_ms, values, lag).map_err(to_js_value)
}

/// Rolling feature rows over the trailing `(t-window_ms, t]` window,
/// flattened row-major (one row per sample, seven columns).
///
/// JS inputs as `rolling_mean_series`. Row `i` is
/// `[mean, std, min, max, median, slope, autocorr_lag1]` over the
/// window anchored at sample `i`: population std (`ddof=0`), median
/// (mean of the two middles when even), OLS slope of value on
/// timestamp-ms (0 for one-sample/constant windows), and lag-1
/// `adjusted=False` autocorrelation of the window in observation
/// order (0 for < 2 samples or constant windows). Features use the
/// anchor sample, so they target a strictly later sample (§10.2).
/// Work budget: total window samples over all anchors must be at
/// most 16,000,000, checked before any window is evaluated.
/// Python reference: explicit `NumPy` rolling rows (generator) /
/// pandas rolling aggregates + `numpy.polyfit` slopes + per-window
/// statsmodels ACF (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a non-positive window, a non-finite window
/// statistic, or total window samples over 16,000,000 (`TooMuchWork`).
/// It never panics.
#[wasm_bindgen]
pub fn rolling_features_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_features(timestamps_ms, values, window_ms).map_err(to_js_value)
}

/// Dominant FFT period/power of the centred series.
///
/// JS inputs: series as above (at least two samples, non-constant).
/// Returns `[period_samples, power, bin_index, frequency]`: the
/// largest raw periodogram power over non-DC bins `1..=floor(n/2)`
/// (ties to the smallest bin), its period `n/bin` in observations,
/// and its frequency `bin/n` cycles per observation. Periods count
/// observations; no cadence is inferred from timestamps. Above
/// 1,024 samples the DFT is a Bluestein FFT (same scaling and
/// tie-break); inputs over 1,000,000 samples error before
/// allocating. Python
/// reference: `numpy.fft.rfft` raw power (generator) / `scipy.fft.rfft`
/// (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two samples, a constant series,
/// inputs over the 1,000,000-sample cap, or a non-finite power. It
/// never panics.
#[wasm_bindgen]
pub fn dominant_fft_series(timestamps_ms: &[i64], values: &[f64]) -> Result<Vec<f64>, JsValue> {
    let dominant = compute_dominant_fft(timestamps_ms, values).map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "bin index of an in-memory series is far below 2^53, so f64 is exact here"
    )]
    let bin = dominant.bin_index as f64;
    Ok(vec![
        dominant.period_samples,
        dominant.power,
        bin,
        dominant.frequency,
    ])
}

/// Univariate feature-selection scores and ranking over a flat
/// row-major feature matrix.
///
/// JS inputs: `features: Float64Array | number[]` with
/// `rows * n_features` entries (`n_features: number`, rows =
/// `target.length`), `target: Float64Array | number[]` (aligned
/// samples — the caller built the matrix, e.g. from
/// `lag_features_series`), and `method: string` (trimmed,
/// case-sensitive: `"pearson"`/`"spearman"` `SciPy` correlations,
/// `"f_regression"` scikit-learn F-statistics, `"mutual_info"`
/// scikit-learn Kraskov MI with `n_neighbors=3`, `random_state=42`).
/// Returns `[scores (n_features), ranking (n_features, as numbers)]`:
/// scores in feature order (signed for correlations), ranking
/// best-first by descending criterion (absolute correlation, else
/// the score) with exact ties broken by the lower feature index —
/// `SelectKBest` top-k is the ranking prefix. The `"mutual_info"`
/// method is budgeted at 40,000,000 pair visits
/// (`n_features * rows^2`), checked before scoring.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for a
/// shape-mismatched or too-small feature matrix, non-finite entries, an
/// unknown method, a constant column or target (`ZeroVariance`), a
/// perfect-correlation F statistic, or mutual-information work over
/// budget (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn feature_selection_series(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    method: &str,
) -> Result<Vec<f64>, JsValue> {
    let selection =
        compute_feature_selection(features, target, n_features, method).map_err(to_js_value)?;
    let mut output = selection.scores;
    for index in selection.ranking {
        #[allow(
            clippy::cast_precision_loss,
            reason = "feature index of an in-memory matrix is far below 2^53, so f64 is exact here"
        )]
        let value = index as f64;
        output.push(value);
    }
    Ok(output)
}

/// Seasonal-naive point forecasts plus training metrics.
///
/// JS inputs: series as above, `period: number` (observations per
/// seasonal cycle, at least 1 and less than the observation count)
/// and `horizon: number` (forecast steps, at least 1). Returns the
/// flat array `[forecasts (horizon), mae, rmse, mape]`: step `h`
/// repeats `y_{n-period+((h-1) mod period)}`, and the metrics are
/// over the fitted window `t = period..n-1` against `y_{t-period}`
/// (MAPE in percent; a zero actual in the window is an error).
/// Periods/horizons count observations/steps, never milliseconds;
/// fit the model on the training slice only (see
/// `docs/data-contract.md` §10.3 for the leakage rules). Python
/// reference: explicit last-cycle repeat / shifted series in the
/// verification harness (exact formula, global tolerance).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a period of zero or at least the observation count,
/// a zero or over-cap horizon, or a zero actual in the metric window
/// (MAPE undefined). It never panics.
#[wasm_bindgen]
pub fn seasonal_naive_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_seasonal_naive_forecast(timestamps_ms, values, period, horizon)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Simple exponential smoothing point forecasts plus training
/// metrics, with the smoothing level optimised for training SSE.
///
/// JS inputs: series as above (at least 2 observations) and
/// `horizon: number`. Returns `[forecasts (horizon), mae, rmse,
/// mape]`: the forecast is the final smoothed level at every step,
/// and the metrics cover `t = 1..n-1` (see `seasonal_naive_forecast_series`
/// for the flat layout and leakage rules; §10.3 documents the
/// optimisation/initialisation differences from statsmodels).
/// Fit-work budget: at most 26,666 observations (3 starts × 500
/// evaluations × n <= 40,000,000), checked before optimising.
/// Python reference: statsmodels
/// `ExponentialSmoothing(initialization_method="heuristic").fit(optimized=True)`,
/// compared at per-case 6% (forecasts) / 15% (metrics) relative tolerances.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two observations, a zero or over-cap
/// horizon, a zero actual in the metric window, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn simple_exponential_smoothing_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_simple_exponential_smoothing_forecast(timestamps_ms, values, horizon)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Holt linear-trend point forecasts plus training metrics, with
/// the level/trend smoothing parameters optimised for training SSE.
///
/// JS inputs: series as above (at least 2 observations) and
/// `horizon: number`. Returns `[forecasts (horizon), mae, rmse,
/// mape]`: step `h` is `level + h * trend` (undamped), and the
/// metrics cover `t = 1..n-1` (§10.3 documents the initialisation
/// and optimisation differences from statsmodels). Fit-work budget:
/// at most 10,000 observations (4 starts × 1,000 evaluations × n <=
/// 40,000,000), checked before optimising. Python reference:
/// statsmodels `ExponentialSmoothing` with heuristic initialisation
/// (per-case 6% / 15% relative tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two observations, a zero or over-cap
/// horizon, a zero actual in the metric window, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn holt_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_holt_forecast(timestamps_ms, values, horizon).map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Holt-Winters point forecasts plus training metrics (additive
/// trend; additive or multiplicative seasonal), with level/trend/
/// seasonal smoothing parameters optimised for training SSE.
///
/// JS inputs: series as above, `period: number` (observations per
/// cycle, at least 2, at least two full cycles required), `horizon:
/// number`, and `model: string` (trimmed, case-sensitive:
/// `"additive"` or `"multiplicative"`; multiplicative requires
/// strictly positive values). Returns `[forecasts (horizon), mae,
/// rmse, mape]` with metrics over all training observations
/// (`t = 0..n-1`; §10.3 documents the differences from statsmodels).
/// Fit-work budget: at most 5,000 observations (4 starts × 2,000
/// evaluations × n <= 40,000,000), checked before optimising.
/// Python reference: statsmodels `ExponentialSmoothing` with
/// heuristic initialisation (per-case 6% / 15% relative tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an invalid period, a zero or over-cap horizon, an
/// unknown model, non-positive values under the multiplicative model, a
/// zero actual in the metric window, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn holt_winters_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    model: &str,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_holt_winters_forecast(timestamps_ms, values, period, horizon, model)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Autoregressive AR(p) point forecasts plus training metrics by
/// conditional OLS (`order` selectable), forecast recursively.
///
/// JS inputs: series as above, `order: number` (AR lag order
/// `p >= 1`; more regression observations than the `p + 1`
/// parameters are required) and `horizon: number`. Returns
/// `[forecasts (horizon), mae, rmse, mape]` with metrics over the
/// regression window `t = p..n-1` (§10.3 documents how conditional
/// OLS differs from statsmodels ARIMA(p, 0, 0) maximum likelihood).
/// Total work (`observations * parameters^2` QR units plus
/// `(observations + horizon) * p` prediction visits) is budgeted at
/// 40,000,000 (`TooMuchWork`) on top of the design-entry and
/// forecast-point caps. Python reference: `NumPy` `lstsq` conditional OLS (generator) /
/// statsmodels `AutoReg(trend="c")` (pytest recomputation), at a
/// per-case 1e-6 pure relative tolerance.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an order of zero, too few regression observations, a
/// singular design, a zero or over-cap horizon, a zero actual in the
/// metric window, or design/work over budget. It never panics.
#[wasm_bindgen]
pub fn ar_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_ar_forecast(timestamps_ms, values, order, horizon).map_err(to_js_value)?;
    Ok(result.into_flat())
}

#[cfg(test)]
mod boundary_sweep_tests;

#[cfg(test)]
mod golden_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_version_matches_package_version() {
        assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
        assert!(!crate_version().is_empty());
    }

    #[test]
    fn parse_summary_mode_accepts_documented_options() {
        assert_eq!(parse_summary_mode(""), Ok(SummaryMode::Summary));
        assert_eq!(parse_summary_mode("summary"), Ok(SummaryMode::Summary));
        assert_eq!(parse_summary_mode(" mean "), Ok(SummaryMode::Mean));
    }

    #[test]
    fn parse_summary_mode_rejects_unknown_option_with_context() {
        let error = parse_summary_mode("median").unwrap_err();
        assert_eq!(error, SeriesError::UnknownOption("median".to_owned()));
        assert!(error.to_string().contains("\"median\""));
    }

    #[test]
    fn parse_aggregation_is_explicit_and_case_sensitive() {
        assert_eq!(parse_aggregation(" mean "), Ok(Aggregation::Mean));
        assert_eq!(parse_aggregation("sum"), Ok(Aggregation::Sum));
        assert_eq!(parse_aggregation("min"), Ok(Aggregation::Min));
        assert_eq!(parse_aggregation("max"), Ok(Aggregation::Max));
        assert_eq!(parse_aggregation("count"), Ok(Aggregation::Count));
        // No empty-string default, and no case folding.
        assert_eq!(
            parse_aggregation(""),
            Err(SeriesError::UnknownAggregation(String::new()))
        );
        assert_eq!(
            parse_aggregation("Mean"),
            Err(SeriesError::UnknownAggregation("Mean".to_owned()))
        );
        assert_eq!(
            parse_aggregation("median"),
            Err(SeriesError::UnknownAggregation("median".to_owned()))
        );
    }

    #[test]
    fn compute_summary_happy_path() {
        let summary = compute_summary(&[1_000, 2_000, 3_000], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            summary,
            SeriesSummary {
                count: 3,
                start_ms: 1_000,
                end_ms: 3_000,
                mean: 2.0,
                min: 1.0,
                max: 3.0,
            }
        );
    }

    #[test]
    fn compute_summary_single_point() {
        let summary = compute_summary(&[1_700_000_000_000], &[42.5]).unwrap();
        assert_eq!(summary.count, 1);
        assert_eq!(summary.start_ms, summary.end_ms);
        assert_eq!(summary.mean, 42.5);
        assert_eq!(summary.min, summary.max);
    }

    #[test]
    fn pre_epoch_timestamps_are_valid_epoch_ms() {
        // Negative epoch-ms (before 1970-01-01T00:00:00Z) is still a
        // valid strictly increasing axis.
        let summary = compute_summary(&[-2_000, -1_000], &[2.0, 4.0]).unwrap();
        assert_eq!(summary.start_ms, -2_000);
        assert_eq!(summary.mean, 3.0);
    }

    #[test]
    fn compute_summary_rejects_empty_and_length_mismatch() {
        assert_eq!(compute_summary(&[], &[]), Err(SeriesError::EmptyInput));
        assert_eq!(
            compute_summary(&[1, 2], &[1.0]),
            Err(SeriesError::LengthMismatch {
                timestamps: 2,
                values: 1,
            })
        );
        // Length mismatch wins over emptiness (deterministic order).
        assert_eq!(
            compute_summary(&[], &[1.0]),
            Err(SeriesError::LengthMismatch {
                timestamps: 0,
                values: 1,
            })
        );
    }

    #[test]
    fn duplicate_and_unsorted_timestamps_are_distinct_errors() {
        // Duplicate timestamp.
        assert_eq!(
            compute_summary(&[1_000, 1_000], &[1.0, 2.0]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 1_000,
            })
        );
        // All-equal timestamps are duplicates from index 1 on.
        assert_eq!(
            compute_summary(&[7, 7, 7], &[1.0, 2.0, 3.0]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 7,
            })
        );
        // Going backwards.
        assert_eq!(
            compute_summary(&[2_000, 1_000], &[1.0, 2.0]),
            Err(SeriesError::UnsortedTimestamp {
                index: 1,
                previous_ms: 2_000,
                current_ms: 1_000,
            })
        );
    }

    #[test]
    fn compute_summary_rejects_non_finite_values_and_overflow() {
        assert_eq!(
            compute_summary(&[1, 2], &[1.0, f64::NAN]),
            Err(SeriesError::NonFiniteValue { index: 1 })
        );
        assert_eq!(
            compute_summary(&[1, 2], &[1.0, f64::INFINITY]),
            Err(SeriesError::NonFiniteValue { index: 1 })
        );
        // Finite inputs whose sum overflows must be an error, not inf.
        assert_eq!(
            compute_summary(&[1, 2], &[1.0e308, 1.0e308]),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn compute_mean_happy_and_failure_paths() {
        assert_eq!(compute_mean(&[1.0, 2.0, 3.0, 4.0]), Ok(2.5));
        assert_eq!(compute_mean(&[]), Err(SeriesError::EmptyInput));
        assert_eq!(
            compute_mean(&[f64::NEG_INFINITY]),
            Err(SeriesError::NonFiniteValue { index: 0 })
        );
        assert_eq!(
            compute_mean(&[1.0e308, 1.0e308]),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn mean_from_sum_guards_division_by_zero() {
        assert_eq!(mean_from_sum(10.0, 0), Err(SeriesError::ZeroDivisor));
        assert_eq!(mean_from_sum(10.0, 4), Ok(2.5));
        assert_eq!(
            mean_from_sum(f64::INFINITY, 4),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn count_in_window_is_half_open() {
        let timestamps = [0, 1_000, 2_000, 3_000];
        // [1000, 3000) includes 1000 and 2000, excludes exactly-end 3000.
        assert_eq!(count_in_window(&timestamps, 1_000, 3_000), Ok(2));
        // Window covering everything except the final instant.
        assert_eq!(count_in_window(&timestamps, 0, 3_001), Ok(4));
        // Window after the last sample (but still start < end) is zero:
        // counting over an empty window of a valid series is defined.
        assert_eq!(count_in_window(&timestamps, 4_000, 5_000), Ok(0));
        // Start inclusive: a window starting exactly at a sample counts it.
        assert_eq!(count_in_window(&timestamps, 2_000, 2_001), Ok(1));
    }

    #[test]
    fn count_in_window_rejects_invalid_inputs() {
        assert_eq!(count_in_window(&[], 0, 1), Err(SeriesError::EmptyInput));
        assert_eq!(
            count_in_window(&[1, 1], 0, 2),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 1,
            })
        );
        assert_eq!(
            count_in_window(&[1, 2], 2, 2),
            Err(SeriesError::InvalidWindow {
                start_ms: 2,
                end_ms: 2,
            })
        );
        assert_eq!(
            count_in_window(&[1, 2], 3, 2),
            Err(SeriesError::InvalidWindow {
                start_ms: 3,
                end_ms: 2,
            })
        );
    }

    #[test]
    fn largest_gap_reports_intervals_and_single_point_zero() {
        assert_eq!(compute_largest_gap_ms(&[]), Err(SeriesError::EmptyInput));
        assert_eq!(compute_largest_gap_ms(&[42]), Ok(0));
        assert_eq!(compute_largest_gap_ms(&[0, 1_000, 5_000]), Ok(4_000));
        // Large gaps are reported, not errors and not filled.
        assert_eq!(
            compute_largest_gap_ms(&[0, 1_000, 1_000_000_000]),
            Ok(999_999_000)
        );
        assert_eq!(
            compute_largest_gap_ms(&[1, 1]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 1,
            })
        );
        // A gap wider than i64::MAX cannot be represented: checked error.
        assert_eq!(
            compute_largest_gap_ms(&[i64::MIN, i64::MAX]),
            Err(SeriesError::ArithmeticOverflow)
        );
    }

    #[test]
    fn gap_count_over_threshold_is_strict() {
        assert_eq!(compute_gap_count_over(&[42], 0), Ok(0));
        // Gaps are 1000 and 4000; threshold 1000 counts only the 4000 one
        // (strictly greater), threshold 4000 counts none.
        assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 1_000), Ok(1));
        assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 4_000), Ok(0));
        assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 0), Ok(2));
        assert_eq!(
            compute_gap_count_over(&[0, 1_000], -1),
            Err(SeriesError::InvalidGapThreshold { threshold_ms: -1 })
        );
        assert_eq!(compute_gap_count_over(&[], 0), Err(SeriesError::EmptyInput));
    }

    #[test]
    fn rolling_mean_trailing_window_excludes_exact_lower_bound() {
        let timestamps = [0, 1_000, 2_000, 3_000];
        let values = [1.0, 2.0, 3.0, 4.0];
        // Window (t-2000, t]: at t=2000 the sample at 0 is exactly
        // window_ms away and excluded -> (2+3)/2; at t=1000 both fit.
        assert_eq!(
            compute_rolling_mean(&timestamps, &values, 2_000),
            Ok(vec![1.0, 1.5, 2.5, 3.5])
        );
        // A window covering everything so far.
        assert_eq!(
            compute_rolling_mean(&timestamps, &values, 10_000),
            Ok(vec![1.0, 1.5, 2.0, 2.5])
        );
    }

    #[test]
    fn rolling_mean_single_point_large_gap_and_failures() {
        assert_eq!(compute_rolling_mean(&[5], &[42.0], 1_000), Ok(vec![42.0]));
        // Across a large gap the window holds only its anchor sample:
        // nothing is filled or carried across the gap.
        assert_eq!(
            compute_rolling_mean(&[0, 100_000], &[10.0, 20.0], 1_000),
            Ok(vec![10.0, 20.0])
        );
        assert_eq!(
            compute_rolling_mean(&[0], &[1.0], 0),
            Err(SeriesError::InvalidRollingWindow { window_ms: 0 })
        );
        assert_eq!(
            compute_rolling_mean(&[0], &[1.0], -5),
            Err(SeriesError::InvalidRollingWindow { window_ms: -5 })
        );
        assert_eq!(
            compute_rolling_mean(&[], &[], 1_000),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_rolling_mean(&[0, 1], &[1.0e308, 1.0e308], 10),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            compute_rolling_mean(&[0, 0], &[1.0, 2.0], 10),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
    }

    #[test]
    fn downsample_aggregates_per_half_open_bucket() {
        let timestamps = [0, 500, 1_000, 1_500, 2_000];
        let values = [1.0, 3.0, 10.0, 20.0, 100.0];
        // Buckets [0,1000), [1000,2000), [2000,3000): the boundary sample
        // at 1000 starts the second bucket, not the first.
        let mean = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "mean").unwrap();
        assert_eq!(mean.timestamps_ms, vec![0, 1_000, 2_000]);
        assert_eq!(mean.values, vec![2.0, 15.0, 100.0]);
        let sum = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "sum").unwrap();
        assert_eq!(sum.values, vec![4.0, 30.0, 100.0]);
        let min = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "min").unwrap();
        assert_eq!(min.values, vec![1.0, 10.0, 100.0]);
        let max = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "max").unwrap();
        assert_eq!(max.values, vec![3.0, 20.0, 100.0]);
        let count = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "count").unwrap();
        assert_eq!(count.values, vec![2.0, 2.0, 1.0]);
    }

    #[test]
    fn downsample_partial_last_bucket_and_single_point() {
        // [2000, 2500) is a partial final bucket holding the 2100 sample.
        let result = compute_downsample(
            &[0, 1_500, 2_100],
            &[2.0, 4.0, 8.0],
            0,
            2_500,
            1_000,
            "mean",
        )
        .unwrap();
        assert_eq!(result.timestamps_ms, vec![0, 1_000, 2_000]);
        assert_eq!(result.values, vec![2.0, 4.0, 8.0]);
        // Single point lands in exactly one bucket.
        let single = compute_downsample(&[1_700], &[42.0], 1_000, 2_000, 1_000, "mean").unwrap();
        assert_eq!(single.timestamps_ms, vec![1_000]);
        assert_eq!(single.values, vec![42.0]);
    }

    #[test]
    fn downsample_empty_bucket_is_atomic_error_not_nan() {
        // Bucket [1000, 2000) is empty across the gap: whole call fails,
        // naming the bucket, instead of emitting NaN for it.
        assert_eq!(
            compute_downsample(&[0, 3_000], &[1.0, 4.0], 0, 4_000, 1_000, "mean"),
            Err(SeriesError::EmptyBucket {
                index: 1,
                start_ms: 1_000,
                end_ms: 2_000,
            })
        );
        // A range extending beyond the data hits empty buckets too.
        assert_eq!(
            compute_downsample(&[0], &[1.0], 0, 2_000, 1_000, "count"),
            Err(SeriesError::EmptyBucket {
                index: 1,
                start_ms: 1_000,
                end_ms: 2_000,
            })
        );
    }

    #[test]
    fn downsample_rejects_invalid_parameters() {
        let timestamps = [0, 1_000];
        let values = [1.0, 2.0];
        assert_eq!(
            compute_downsample(&timestamps, &values, 1_000, 1_000, 1_000, "mean"),
            Err(SeriesError::InvalidWindow {
                start_ms: 1_000,
                end_ms: 1_000,
            })
        );
        assert_eq!(
            compute_downsample(&timestamps, &values, 0, 2_000, 0, "mean"),
            Err(SeriesError::InvalidBucketWidth { bucket_ms: 0 })
        );
        assert_eq!(
            compute_downsample(&timestamps, &values, 0, 2_000, -1, "mean"),
            Err(SeriesError::InvalidBucketWidth { bucket_ms: -1 })
        );
        assert_eq!(
            compute_downsample(&[], &[], 0, 1_000, 500, "mean"),
            Err(SeriesError::EmptyInput)
        );
        // Validation order: series structure beats an unknown aggregation.
        assert_eq!(
            compute_downsample(&[], &[], 0, 1_000, 500, "median"),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_downsample(&timestamps, &values, 0, 2_000, 1_000, "median"),
            Err(SeriesError::UnknownAggregation("median".to_owned()))
        );
        // Overflowing sum errors for mean/sum, but "min" only needs the
        // (finite) extremum, so it succeeds on the same bucket.
        assert_eq!(
            compute_downsample(&[0, 1], &[1.0e308, 1.0e308], 0, 2, 2, "sum"),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            compute_downsample(&[0, 1], &[1.0e308, 1.0e308], 0, 2, 2, "min").map(|r| r.values),
            Ok(vec![1.0e308])
        );
        // An absurd bucket count is rejected before any allocation.
        assert_eq!(
            compute_downsample(&[0], &[1.0], 0, 2_000_000, 1, "mean"),
            Err(SeriesError::TooManyPoints {
                count: 2_000_000,
                limit: MAX_RESAMPLED_POINTS,
            })
        );
    }

    #[test]
    fn upsample_interpolates_only_between_samples() {
        let timestamps = [0, 2_000];
        let values = [0.0, 4.0];
        let result = compute_upsample_linear(&timestamps, &values, 0, 2_001, 500, 2_000).unwrap();
        assert_eq!(result.timestamps_ms, vec![0, 500, 1_000, 1_500, 2_000]);
        assert_eq!(result.values, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        // Grid points exactly on samples return observed values.
        let exact = compute_upsample_linear(&timestamps, &values, 0, 2_001, 2_000, 0).unwrap();
        assert_eq!(exact.values, vec![0.0, 4.0]);
    }

    #[test]
    fn upsample_never_extrapolates_and_never_bridges_large_gaps() {
        let timestamps = [1_000, 3_000];
        let values = [1.0, 3.0];
        // Before the first sample.
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 2_000, 500, 5_000),
            Err(SeriesError::GridPointOutOfRange {
                timestamp_ms: 0,
                first_ms: 1_000,
                last_ms: 3_000,
            })
        );
        // After the last sample: grid points above 3000 (3500 here)
        // would be extrapolation. Note 3000 itself is a valid grid
        // point because the grid end is exclusive.
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 1_000, 4_000, 500, 5_000),
            Err(SeriesError::GridPointOutOfRange {
                timestamp_ms: 3_500,
                first_ms: 1_000,
                last_ms: 3_000,
            })
        );
    }

    #[test]
    fn upsample_gap_gate_and_single_point() {
        let timestamps = [0, 10_000];
        let values = [0.0, 10.0];
        // Midpoint would bridge a 10_000 ms gap the caller capped at 9_999.
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 10_001, 5_000, 9_999),
            Err(SeriesError::GapTooLarge {
                index: 1,
                gap_ms: 10_000,
                max_gap_ms: 9_999,
            })
        );
        // Explicitly allowing the full gap interpolates the midpoint.
        let allowed =
            compute_upsample_linear(&timestamps, &values, 0, 10_001, 5_000, 10_000).unwrap();
        assert_eq!(allowed.values, vec![0.0, 5.0, 10.0]);
        // Single point: a grid containing exactly that point works
        // (the next grid point is the exclusive end, so not included).
        let single = compute_upsample_linear(&[1_700], &[42.0], 1_700, 2_700, 1_000, 0).unwrap();
        assert_eq!(single.values, vec![42.0]);
        // Any other grid point would be extrapolation.
        assert!(compute_upsample_linear(&[1_700], &[42.0], 1_700, 2_701, 1_000, 0).is_err());
    }

    #[test]
    fn upsample_opposite_extremes_stay_finite() {
        // Weighted interpolation: midpoint of -1e308 and 1e308 is 0.
        let result =
            compute_upsample_linear(&[0, 2_000], &[-1.0e308, 1.0e308], 0, 2_001, 1_000, 2_000)
                .unwrap();
        assert_eq!(result.values, vec![-1.0e308, 0.0, 1.0e308]);
        assert!(result.values.iter().all(|v| v.is_finite()));
        // Constant interval returns the constant exactly.
        let constant =
            compute_upsample_linear(&[0, 2_000], &[7.5, 7.5], 0, 2_001, 1_000, 2_000).unwrap();
        assert_eq!(constant.values, vec![7.5, 7.5, 7.5]);
    }

    #[test]
    fn upsample_rejects_invalid_parameters() {
        let timestamps = [0, 1_000];
        let values = [1.0, 2.0];
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 1_000, 0, 1_000),
            Err(SeriesError::InvalidStep { step_ms: 0 })
        );
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 1_000, -1, 1_000),
            Err(SeriesError::InvalidStep { step_ms: -1 })
        );
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 1_000, 500, -1),
            Err(SeriesError::InvalidMaxGap { max_gap_ms: -1 })
        );
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 1_000, 1_000, 500, 1_000),
            Err(SeriesError::InvalidWindow {
                start_ms: 1_000,
                end_ms: 1_000,
            })
        );
        assert_eq!(
            compute_upsample_linear(&[], &[], 0, 1_000, 500, 1_000),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_upsample_linear(&[0, 0], &[1.0, 2.0], 0, 1, 1, 1_000),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
        assert_eq!(
            compute_upsample_linear(&[0], &[1.0], 0, 2_000_000, 1, 0),
            Err(SeriesError::TooManyPoints {
                count: 2_000_000,
                limit: MAX_RESAMPLED_POINTS,
            })
        );
    }

    #[test]
    fn errors_carry_actionable_context() {
        assert!(SeriesError::LengthMismatch {
            timestamps: 2,
            values: 1,
        }
        .to_string()
        .contains("length mismatch"));
        assert!(SeriesError::NonFiniteValue { index: 7 }
            .to_string()
            .contains("index 7"));
        assert!(SeriesError::InvalidWindow {
            start_ms: 5,
            end_ms: 5,
        }
        .to_string()
        .contains("[5, 5)"));
        assert!(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 9,
        }
        .to_string()
        .contains("duplicate timestamp 9"));
        assert!(SeriesError::UnsortedTimestamp {
            index: 2,
            previous_ms: 9,
            current_ms: 1,
        }
        .to_string()
        .contains("9 -> 1"));
        assert!(SeriesError::EmptyBucket {
            index: 3,
            start_ms: 10,
            end_ms: 20,
        }
        .to_string()
        .contains("empty bucket 3 [10, 20)"));
        assert!(SeriesError::UnknownAggregation("median".to_owned())
            .to_string()
            .contains("\"median\""));
        // Variants the coverage audit found unreachable through the
        // public boundary (defensive guards): pin their Display text
        // directly so a wording regression is still caught.
        assert!(SeriesError::EmptyWindow {
            start_ms: 10,
            end_ms: 20,
        }
        .to_string()
        .contains("empty window [10, 20)"));
        assert!(SeriesError::ZeroDivisor
            .to_string()
            .contains("division by zero"));
        assert!(SeriesError::ZeroDuration
            .to_string()
            .contains("zero duration"));
        assert!(SeriesError::CountOutOfRange { count: 5 }
            .to_string()
            .contains("count 5 does not fit in u32"));
        assert!(SeriesError::DesignTooLarge {
            entries: 2_000_000,
            limit: MAX_DESIGN_ENTRIES,
        }
        .to_string()
        .contains("design too large: 2000000 entries"));
        assert!(SeriesError::TooManyFeatures {
            count: 11,
            limit: 10,
        }
        .to_string()
        .contains("too many feature entries: 11 requested, limit is 10"));
    }

    #[test]
    fn every_variant_has_a_unique_stable_code_with_verbatim_message() {
        // One representative per SeriesError variant, with its stable
        // code (docs/api-reference.md §1.1). Adding a variant without
        // a code() arm fails to compile; adding one without a row here
        // (and in the docs table) fails this count/uniqueness check
        // together with the static guard in
        // verification/test_wasm_boundary.py.
        let cases: &[(SeriesError, &str)] = &[
            (SeriesError::EmptyInput, "EMPTY_INPUT"),
            (
                SeriesError::LengthMismatch {
                    timestamps: 2,
                    values: 1,
                },
                "LENGTH_MISMATCH",
            ),
            (SeriesError::NonFiniteValue { index: 7 }, "NON_FINITE_VALUE"),
            (SeriesError::NonFiniteResult, "NON_FINITE_RESULT"),
            (
                SeriesError::DuplicateTimestamp {
                    index: 1,
                    timestamp_ms: 9,
                },
                "DUPLICATE_TIMESTAMP",
            ),
            (
                SeriesError::UnsortedTimestamp {
                    index: 2,
                    previous_ms: 9,
                    current_ms: 1,
                },
                "UNSORTED_TIMESTAMP",
            ),
            (
                SeriesError::UnknownOption("median".to_owned()),
                "UNKNOWN_OPTION",
            ),
            (
                SeriesError::UnknownAggregation("median".to_owned()),
                "UNKNOWN_AGGREGATION",
            ),
            (
                SeriesError::InvalidWindow {
                    start_ms: 5,
                    end_ms: 5,
                },
                "INVALID_WINDOW",
            ),
            (
                SeriesError::InvalidBucketWidth { bucket_ms: 0 },
                "INVALID_BUCKET_WIDTH",
            ),
            (SeriesError::InvalidStep { step_ms: 0 }, "INVALID_STEP"),
            (
                SeriesError::InvalidMaxGap { max_gap_ms: -1 },
                "INVALID_MAX_GAP",
            ),
            (
                SeriesError::InvalidRollingWindow { window_ms: 0 },
                "INVALID_ROLLING_WINDOW",
            ),
            (
                SeriesError::InvalidGapThreshold { threshold_ms: -1 },
                "INVALID_GAP_THRESHOLD",
            ),
            (
                SeriesError::EmptyWindow {
                    start_ms: 10,
                    end_ms: 20,
                },
                "EMPTY_WINDOW",
            ),
            (
                SeriesError::EmptyBucket {
                    index: 3,
                    start_ms: 10,
                    end_ms: 20,
                },
                "EMPTY_BUCKET",
            ),
            (
                SeriesError::GridPointOutOfRange {
                    timestamp_ms: 30,
                    first_ms: 10,
                    last_ms: 20,
                },
                "GRID_POINT_OUT_OF_RANGE",
            ),
            (
                SeriesError::GapTooLarge {
                    index: 2,
                    gap_ms: 5_000,
                    max_gap_ms: 1_000,
                },
                "GAP_TOO_LARGE",
            ),
            (SeriesError::ZeroDivisor, "ZERO_DIVISOR"),
            (SeriesError::ZeroDuration, "ZERO_DURATION"),
            (SeriesError::ArithmeticOverflow, "ARITHMETIC_OVERFLOW"),
            (
                SeriesError::TooManyPoints {
                    count: 2_000_000,
                    limit: MAX_RESAMPLED_POINTS,
                },
                "TOO_MANY_POINTS",
            ),
            (
                SeriesError::CountOutOfRange { count: 5 },
                "COUNT_OUT_OF_RANGE",
            ),
            (
                SeriesError::UnknownRegression("C".to_owned()),
                "UNKNOWN_REGRESSION",
            ),
            (
                SeriesError::UnknownSeasonalModel("geometric".to_owned()),
                "UNKNOWN_SEASONAL_MODEL",
            ),
            (SeriesError::ZeroVariance, "ZERO_VARIANCE"),
            (
                SeriesError::LagTooLarge {
                    max_lag: 10,
                    max_allowed: 9,
                },
                "LAG_TOO_LARGE",
            ),
            (
                SeriesError::InvalidPeriod {
                    period: 6,
                    observations: 10,
                },
                "INVALID_PERIOD",
            ),
            (
                SeriesError::InsufficientObservations {
                    observations: 2,
                    parameters: 5,
                },
                "INSUFFICIENT_OBSERVATIONS",
            ),
            (SeriesError::SingularDesign, "SINGULAR_DESIGN"),
            (SeriesError::ZeroResidualVariance, "ZERO_RESIDUAL_VARIANCE"),
            (
                SeriesError::NonPositiveValue { index: 3 },
                "NON_POSITIVE_VALUE",
            ),
            (
                SeriesError::DesignTooLarge {
                    entries: 2_000_000,
                    limit: MAX_DESIGN_ENTRIES,
                },
                "DESIGN_TOO_LARGE",
            ),
            (SeriesError::InvalidLag { lag: 0 }, "INVALID_LAG"),
            (
                SeriesError::UnknownSelectionMethod("kendall".to_owned()),
                "UNKNOWN_SELECTION_METHOD",
            ),
            (
                SeriesError::InvalidFeatureShape {
                    entries: 2,
                    rows: 3,
                    n_features: 2,
                },
                "INVALID_FEATURE_SHAPE",
            ),
            (
                SeriesError::InsufficientSamples {
                    required: 2,
                    actual: 1,
                },
                "INSUFFICIENT_SAMPLES",
            ),
            (
                SeriesError::TooManyFeatures {
                    count: 11,
                    limit: 10,
                },
                "TOO_MANY_FEATURES",
            ),
            (
                SeriesError::InvalidHorizon { horizon: 0 },
                "INVALID_HORIZON",
            ),
            (
                SeriesError::TooManyForecasts {
                    horizon: 2_000_000,
                    limit: MAX_FORECAST_POINTS,
                },
                "TOO_MANY_FORECASTS",
            ),
            (SeriesError::InvalidOrder { order: 0 }, "INVALID_ORDER"),
            (
                SeriesError::InvalidForecastPeriod {
                    period: 0,
                    observations: 10,
                },
                "INVALID_FORECAST_PERIOD",
            ),
            (
                SeriesError::ZeroActualValue { index: 4 },
                "ZERO_ACTUAL_VALUE",
            ),
            (
                SeriesError::TooMuchWork {
                    operation: "rolling_mean_series",
                    work: 18_003_000,
                    limit: MAX_ROLLING_WINDOW_SAMPLES,
                },
                "TOO_MUCH_WORK",
            ),
        ];
        assert_eq!(cases.len(), 44, "one row per SeriesError variant");
        let mut codes: Vec<&str> = cases.iter().map(|(_, code)| *code).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes.len(), cases.len(), "error codes must be unique");
        for (error, expected_code) in cases {
            assert_eq!(error.code(), *expected_code, "{error}");
            // The boundary message is `[CODE] ` + the Display text
            // verbatim, so substring matching on the prose (existing
            // tests, the Node example, golden expect_error cases)
            // keeps working unchanged.
            assert_eq!(
                error.boundary_message(),
                format!("[{expected_code}] {error}"),
                "{error}"
            );
            assert!(
                error.boundary_message().contains(&error.to_string()),
                "{error}"
            );
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str) {
        let allowed = tolerance + tolerance * expected.abs();
        assert!(
            (actual - expected).abs() <= allowed,
            "{context}: actual {actual} differs from expected {expected} \
             by more than {tolerance}"
        );
    }

    fn assert_close_slice(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
        for (index, (actual_value, expected_value)) in actual.iter().zip(expected).enumerate() {
            assert_close(
                *actual_value,
                *expected_value,
                tolerance,
                &format!("{context}[{index}]"),
            );
        }
    }

    /// Reference SSE over a collecting runner's fitted slice (test
    /// only): the streaming objectives must reproduce this exactly.
    fn sse_of_fitted(values: &[f64], fitted: &[f64]) -> f64 {
        if values.len() != fitted.len() {
            return f64::INFINITY;
        }
        let mut total = 0.0_f64;
        for (&actual, &prediction) in values.iter().zip(fitted) {
            let error = actual - prediction;
            if !error.is_finite() {
                return f64::INFINITY;
            }
            total += error * error;
            if !total.is_finite() {
                return f64::INFINITY;
            }
        }
        total
    }

    #[test]
    fn descriptive_stats_match_scipy_population_moments() {
        // scipy.stats.skew([1,2,3,10]) = 1.0182337649086284,
        // kurtosis(fisher=True) = -0.7696, population std = 3.5355339059327378.
        let stats =
            compute_descriptive_stats(&[0, 1_000, 2_000, 3_000], &[1.0, 2.0, 3.0, 10.0]).unwrap();
        assert_eq!(stats.count, 4);
        assert_eq!(stats.sum, 16.0);
        assert_eq!(stats.min, 1.0);
        assert_eq!(stats.max, 10.0);
        assert_eq!(stats.mean, 4.0);
        assert_close(stats.std, 3.535_533_905_932_737_8, 1e-12, "std");
        assert_close(stats.skew, 1.018_233_764_908_628_4, 1e-12, "skew");
        assert_close(
            stats.kurtosis_excess,
            -0.769_600_000_000_000_1,
            1e-12,
            "kurtosis",
        );
        // Symmetric [1,2,3,4]: skew 0, excess kurtosis -1.36 exactly in
        // exact arithmetic (m2 = 1.25, m4 = 2.5625).
        let symmetric = compute_descriptive_stats(&[0, 1, 2, 3], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_close(symmetric.std, 1.118_033_988_749_895, 1e-12, "symmetric std");
        assert_close(symmetric.skew, 0.0, 1e-12, "symmetric skew");
        assert_close(
            symmetric.kurtosis_excess,
            -1.36,
            1e-12,
            "symmetric kurtosis",
        );
    }

    #[test]
    fn descriptive_stats_reject_constant_single_and_invalid() {
        // Constant and single-point series: skew/kurtosis undefined
        // (SciPy returns NaN); the contract errors with ZeroVariance.
        assert_eq!(
            compute_descriptive_stats(&[0, 1, 2], &[7.0, 7.0, 7.0]),
            Err(SeriesError::ZeroVariance)
        );
        assert_eq!(
            compute_descriptive_stats(&[1_700], &[42.0]),
            Err(SeriesError::ZeroVariance)
        );
        assert_eq!(
            compute_descriptive_stats(&[0, 1], &[1.0e308, 1.0e308]),
            Err(SeriesError::ZeroVariance)
        );
        assert_eq!(
            compute_descriptive_stats(&[], &[]),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_descriptive_stats(&[0, 0], &[1.0, 2.0]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
        assert_eq!(
            compute_descriptive_stats(&[0, 1], &[1.0, f64::NAN]),
            Err(SeriesError::NonFiniteValue { index: 1 })
        );
    }

    #[test]
    fn parse_adf_regression_and_seasonal_model_are_explicit() {
        assert_eq!(parse_adf_regression("n"), Ok(AdfRegression::None));
        assert_eq!(parse_adf_regression(" c "), Ok(AdfRegression::Constant));
        assert_eq!(parse_adf_regression("ct"), Ok(AdfRegression::ConstantTrend));
        assert_eq!(
            parse_adf_regression("ctt"),
            Ok(AdfRegression::ConstantTrendQuadratic)
        );
        assert_eq!(
            parse_adf_regression("C"),
            Err(SeriesError::UnknownRegression("C".to_owned()))
        );
        assert_eq!(
            parse_adf_regression(""),
            Err(SeriesError::UnknownRegression(String::new()))
        );
        assert_eq!(
            parse_seasonal_model("additive"),
            Ok(SeasonalModel::Additive)
        );
        assert_eq!(
            parse_seasonal_model(" multiplicative "),
            Ok(SeasonalModel::Multiplicative)
        );
        assert_eq!(
            parse_seasonal_model(""),
            Err(SeriesError::UnknownSeasonalModel(String::new()))
        );
        assert_eq!(
            parse_seasonal_model("Additive"),
            Err(SeriesError::UnknownSeasonalModel("Additive".to_owned()))
        );
    }

    #[test]
    fn rolling_std_is_population_std_over_trailing_window() {
        let timestamps = [0, 1_000, 2_000, 3_000];
        let values = [1.0, 2.0, 3.0, 4.0];
        // (t-2000, t]: [1]->0, [1,2]->0.5, [2,3]->0.5, [3,4]->0.5.
        assert_eq!(
            compute_rolling_std(&timestamps, &values, 2_000),
            Ok(vec![0.0, 0.5, 0.5, 0.5])
        );
        // Across a large gap the window holds only its anchor: std 0.
        assert_eq!(
            compute_rolling_std(&[0, 100_000], &[10.0, 20.0], 1_000),
            Ok(vec![0.0, 0.0])
        );
        assert_eq!(compute_rolling_std(&[5], &[42.0], 1_000), Ok(vec![0.0]));
        // Only the requested aggregate is computed: a constant window
        // of huge values has std 0 even though its sum would overflow.
        assert_eq!(
            compute_rolling_std(&[0, 1], &[1.0e308, 1.0e308], 10),
            Ok(vec![0.0, 0.0])
        );
        assert_eq!(
            compute_rolling_std(&timestamps, &values, 0),
            Err(SeriesError::InvalidRollingWindow { window_ms: 0 })
        );
        assert_eq!(
            compute_rolling_std(&[], &[], 1_000),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_rolling_std(&[0, 0], &[1.0, 2.0], 10),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
    }

    #[test]
    fn autocorrelation_matches_statsmodels_adjusted_false() {
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        let actual = compute_autocorrelation(&timestamps, &values, 5).unwrap();
        assert_close_slice(
            &actual,
            &[
                1.0,
                0.7,
                0.412_121_212_121_212_05,
                0.148_484_848_484_848_47,
                -0.078_787_878_787_878_82,
                -0.257_575_757_575_757_6,
            ],
            1e-12,
            "acf",
        );
    }

    #[test]
    fn autocorrelation_edge_cases_and_lag_domain() {
        // Lag 0 is defined ([1.0]) even for constant/single series.
        assert_eq!(
            compute_autocorrelation(&[0, 1, 2], &[5.0, 5.0, 5.0], 0),
            Ok(vec![1.0])
        );
        assert_eq!(compute_autocorrelation(&[7], &[3.0], 0), Ok(vec![1.0]));
        // Lag >= 1 needs lag < n: error, not statsmodels' silent clamp.
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        assert_eq!(
            compute_autocorrelation(&timestamps, &values, 10),
            Err(SeriesError::LagTooLarge {
                max_lag: 10,
                max_allowed: 9,
            })
        );
        assert_eq!(
            compute_autocorrelation(&[0, 1, 2], &[1.0, 1.0, 1.0], 1),
            Err(SeriesError::ZeroVariance)
        );
        assert_eq!(
            compute_autocorrelation(&[], &[], 0),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_autocorrelation(&[0, 0], &[1.0, 2.0], 1),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
    }

    #[test]
    fn pacf_matches_statsmodels_ywadjusted_default() {
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        let actual = compute_partial_autocorrelation(&timestamps, &values, 5).unwrap();
        assert_close_slice(
            &actual,
            &[
                1.0,
                0.777_777_777_777_777_8,
                -0.227_272_727_272_727_51,
                -0.274_509_803_921_568_6,
                -0.360_706_860_706_860_75,
                -0.547_038_327_526_132_4,
            ],
            1e-12,
            "pacf",
        );
    }

    #[test]
    fn pacf_edge_cases_and_lag_domain() {
        assert_eq!(
            compute_partial_autocorrelation(&[0, 1, 2], &[5.0, 5.0, 5.0], 0),
            Ok(vec![1.0])
        );
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        // statsmodels domain: nlags <= n // 2.
        assert_eq!(
            compute_partial_autocorrelation(&timestamps, &values, 6),
            Err(SeriesError::LagTooLarge {
                max_lag: 6,
                max_allowed: 5,
            })
        );
        assert_eq!(
            compute_partial_autocorrelation(&[0, 1, 2], &[1.0, 1.0, 1.0], 1),
            Err(SeriesError::ZeroVariance)
        );
        assert_eq!(
            compute_partial_autocorrelation(&[7], &[3.0], 1),
            Err(SeriesError::LagTooLarge {
                max_lag: 1,
                max_allowed: 0,
            })
        );
    }

    #[test]
    fn normal_cdf_matches_known_values() {
        for (z, expected) in [
            (0.0, 0.5),
            (1.0, 0.841_344_746_068_542_9),
            (-2.5, 0.006_209_665_325_776_132),
            (4.0, 0.999_968_328_758_166_9),
            (-4.0, 3.167_124_183_311_986e-05),
        ] {
            assert_close(normal_cdf(z), expected, 1e-12, "Phi(z)");
        }
    }

    #[test]
    fn adf_matches_statsmodels_for_each_regression() {
        // Expected values from statsmodels adfuller(..., autolag=None)
        // on this literal series (see verification harness).
        let values: Vec<f64> = vec![
            3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2,
            6.9, 7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
        ];
        let timestamps: Vec<i64> = (0..values.len() as i64).map(|i| i * 1_000).collect();
        // (regression, lag, statistic, p_value, [crit1, crit5, crit10], nobs)
        type AdfCase = (&'static str, u32, f64, f64, [f64; 3], usize);
        let cases: [AdfCase; 4] = [
            (
                "n",
                0,
                2.518_914_660_923_311,
                0.998_253_833_656_815_9,
                [
                    -2.647_149_274_673_008,
                    -1.952_983_049_735_536_5,
                    -1.609_848_512_854_155_5,
                ],
                29,
            ),
            (
                "c",
                2,
                -1.971_481_883_985_314,
                0.299_215_551_062_605,
                [
                    -3.699_607_973_886_094_3,
                    -2.976_430_346_999_949_4,
                    -2.627_601_001_371_742,
                ],
                27,
            ),
            (
                "ct",
                0,
                -7.223_567_155_103_84,
                4.384_706_328_140_125e-09,
                [
                    -4.310_249_113_534_79,
                    -3.574_487_884_292_098_6,
                    -3.221_793_310_508_836,
                ],
                29,
            ),
            (
                "ctt",
                2,
                -3.916_671_135_252_108_6,
                0.039_819_226_012_778_98,
                [
                    -4.866_428_369_151_044,
                    -4.074_262_138_393_538,
                    -3.699_290_503_480_16,
                ],
                27,
            ),
        ];
        for (regression, lag, statistic, p_value, critical, observations) in cases {
            let result = compute_augmented_dickey_fuller(&timestamps, &values, lag, regression)
                .unwrap_or_else(|error| panic!("ADF {regression}/{lag} failed: {error}"));
            let context = format!("adf {regression}/{lag}");
            assert_close(result.statistic, statistic, 1e-8, &context);
            assert_close(result.p_value, p_value, 1e-8, &context);
            assert_close(result.critical_1pct, critical[0], 1e-12, &context);
            assert_close(result.critical_5pct, critical[1], 1e-12, &context);
            assert_close(result.critical_10pct, critical[2], 1e-12, &context);
            assert_eq!(result.observations, observations, "{context}: nobs");
        }
    }

    #[test]
    fn adf_rejects_constant_singular_perfect_and_invalid() {
        let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
        // Constant series: statsmodels raises "x is constant".
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps[..10], &[4.0; 10], 0, "c"),
            Err(SeriesError::ZeroVariance)
        );
        // Perfect fit: Delta y is the constant 1 for a linear series.
        let linear: Vec<f64> = (1..=12).map(f64::from).collect();
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps, &linear, 0, "c"),
            Err(SeriesError::ZeroResidualVariance)
        );
        // Singular: for 2^t the level column is exactly twice the
        // lagged-difference column (regression "n", lag 1).
        let exponential: Vec<f64> = (0..12).map(|i| f64::from(1 << i)).collect();
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps, &exponential, 1, "n"),
            Err(SeriesError::SingularDesign)
        );
        // Unknown / mis-cased regression strings are errors.
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps, &linear, 0, "C"),
            Err(SeriesError::UnknownRegression("C".to_owned()))
        );
        // Lag domain: n=10, "c" (ntrend=1) allows lag <= 5 - 1 - 1 = 3.
        let timestamps10: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values10: Vec<f64> = (1..=10).map(f64::from).collect();
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps10, &values10, 4, "c"),
            Err(SeriesError::LagTooLarge {
                max_lag: 4,
                max_allowed: 3,
            })
        );
        assert_eq!(
            compute_augmented_dickey_fuller(&[], &[], 0, "c"),
            Err(SeriesError::EmptyInput)
        );
    }

    #[test]
    fn seasonal_decomposition_additive_matches_statsmodels() {
        let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let values = [
            12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0,
            17.0, 21.0,
        ];
        let result = compute_seasonal_decomposition(&timestamps, &values, 4, "additive").unwrap();
        assert_eq!(result.trend_start_index, 2);
        assert_eq!(result.seasonal.len(), 16);
        assert_close_slice(
            &result.seasonal[..4],
            &[-2.375, 0.375, -0.875, 2.875],
            1e-12,
            "additive seasonal phases",
        );
        assert_close_slice(
            &result.trend,
            &[
                14.875, 15.125, 15.375, 15.625, 15.875, 16.125, 16.375, 16.625, 16.875, 17.125,
                17.375, 17.625,
            ],
            1e-12,
            "additive trend",
        );
        // This fixture series is exactly trend+seasonal, so resid = 0.
        assert_close_slice(&result.resid, &[0.0; 12], 1e-12, "additive resid");
        // Seasonal component tiles by phase.
        assert_close(result.seasonal[9], 0.375, 1e-12, "seasonal tiling");
    }

    #[test]
    fn seasonal_decomposition_multiplicative_matches_statsmodels() {
        let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let values = [
            12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0,
            17.0, 21.0,
        ];
        let result =
            compute_seasonal_decomposition(&timestamps, &values, 4, "multiplicative").unwrap();
        assert_eq!(result.trend_start_index, 2);
        assert_close_slice(
            &result.seasonal[..4],
            &[
                0.854_450_382_108_913,
                1.022_432_107_015_390_3,
                0.944_570_237_279_682_6,
                1.178_547_273_596_014_7,
            ],
            1e-12,
            "multiplicative seasonal phases",
        );
        assert_close_slice(
            &result.resid,
            &[
                0.996_407_078_523_645_6,
                1.009_787_788_144_371_5,
                0.989_558_285_640_484_5,
                1.001_533_493_494_435,
                1.000_329_941_037_518_2,
                0.999_785_583_524_509,
                1.000_598_571_857_260_3,
                1.000_121_557_178_418_3,
                1.003_787_871_697_895,
                0.990_951_519_590_177_9,
                1.010_368_033_761_313_7,
                0.998_869_840_586_205_2,
            ],
            1e-12,
            "multiplicative resid",
        );
        // Odd period: trend starts at period/2 with period-length filter.
        let odd = compute_seasonal_decomposition(&timestamps[..15], &values[..15], 5, "additive")
            .unwrap();
        assert_eq!(odd.trend_start_index, 2);
        assert_eq!(odd.trend.len(), 11);
        assert_eq!(odd.seasonal.len(), 15);
    }

    #[test]
    fn seasonal_decomposition_rejects_invalid_period_model_and_values() {
        let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=12).map(f64::from).collect();
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &values, 1, "additive"),
            Err(SeriesError::InvalidPeriod {
                period: 1,
                observations: 12,
            })
        );
        // Fewer than two complete cycles (statsmodels requirement).
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &values, 7, "additive"),
            Err(SeriesError::InvalidPeriod {
                period: 7,
                observations: 12,
            })
        );
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &values, 4, "geometric"),
            Err(SeriesError::UnknownSeasonalModel("geometric".to_owned()))
        );
        let mut with_zero = values.clone();
        with_zero[3] = 0.0;
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &with_zero, 4, "multiplicative"),
            Err(SeriesError::NonPositiveValue { index: 3 })
        );
        // The same zero is fine additively.
        assert!(compute_seasonal_decomposition(&timestamps, &with_zero, 4, "additive").is_ok());
        assert_eq!(
            compute_seasonal_decomposition(&[], &[], 4, "additive"),
            Err(SeriesError::EmptyInput)
        );
    }

    #[test]
    fn lag_features_are_strictly_past_only() {
        let timestamps = [0, 1_000, 2_000, 3_000, 4_000];
        let values = [10.0, 20.0, 30.0, 40.0, 50.0];
        // Rows align to targets x_2, x_3, x_4; every entry is from a
        // strictly earlier index than its row's target (x_t never used).
        assert_eq!(
            compute_lag_features(&timestamps, &values, 2),
            Ok(vec![20.0, 10.0, 30.0, 20.0, 40.0, 30.0])
        );
        assert_eq!(
            compute_lag_features(&timestamps, &values, 1),
            Ok(vec![10.0, 20.0, 30.0, 40.0])
        );
        assert_eq!(
            compute_lag_features(&timestamps, &values, 4),
            Ok(vec![40.0, 30.0, 20.0, 10.0])
        );
    }

    #[test]
    fn lag_features_reject_invalid_lag_and_series() {
        let timestamps = [0, 1_000, 2_000];
        let values = [1.0, 2.0, 3.0];
        assert_eq!(
            compute_lag_features(&timestamps, &values, 0),
            Err(SeriesError::InvalidLag { lag: 0 })
        );
        assert_eq!(
            compute_lag_features(&timestamps, &values, 3),
            Err(SeriesError::LagTooLarge {
                max_lag: 3,
                max_allowed: 2,
            })
        );
        assert_eq!(
            compute_lag_features(&[], &[], 1),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_lag_features(&[0, 0], &[1.0, 2.0], 1),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
        // The entry cap is checked before allocating the matrix.
        let big_timestamps: Vec<i64> = (0..3_001).collect();
        let big_values = vec![1.0_f64; 3_001];
        assert_eq!(
            compute_lag_features(&big_timestamps, &big_values, 2_000),
            Err(SeriesError::TooManyFeatures {
                count: 2_002_000,
                limit: MAX_FEATURE_ENTRIES,
            })
        );
    }

    #[test]
    fn differenced_series_matches_definition_and_rejects_overflow() {
        let timestamps = [0, 1_000, 2_000, 3_000];
        let values = [1.0, 4.0, 9.0, 16.0];
        assert_eq!(
            compute_differenced(&timestamps, &values, 1),
            Ok(vec![3.0, 5.0, 7.0])
        );
        assert_eq!(
            compute_differenced(&timestamps, &values, 2),
            Ok(vec![8.0, 12.0])
        );
        assert_eq!(
            compute_differenced(&timestamps, &values, 0),
            Err(SeriesError::InvalidLag { lag: 0 })
        );
        assert_eq!(
            compute_differenced(&timestamps, &values, 4),
            Err(SeriesError::LagTooLarge {
                max_lag: 4,
                max_allowed: 3,
            })
        );
        // Opposite extremes: the difference overflows f64 -> error.
        assert_eq!(
            compute_differenced(&[0, 1_000], &[-1.0e308, 1.0e308], 1),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            compute_differenced(&[0, 0], &[1.0, 2.0], 1),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
    }

    #[test]
    fn rolling_features_match_definition_over_trailing_window() {
        let timestamps = [0, 1_000, 2_000, 3_000];
        let values = [1.0, 2.0, 3.0, 4.0];
        // Window (t-2000, t], columns [mean, std, min, max, median,
        // slope, autocorr_lag1]; two-sample windows have slope
        // 1/1000 per ms and lag-1 autocorrelation -1/2.
        let actual = compute_rolling_features(&timestamps, &values, 2_000).unwrap();
        assert_close_slice(
            &actual,
            &[
                1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.5, 0.5, 1.0, 2.0, 1.5, 0.001, -0.5, 2.5, 0.5,
                2.0, 3.0, 2.5, 0.001, -0.5, 3.5, 0.5, 3.0, 4.0, 3.5, 0.001, -0.5,
            ],
            1e-12,
            "rolling features [1,2,3,4]",
        );
        // Odd-size median/slope/autocorr on a three-sample window.
        let odd = compute_rolling_features(&[0, 1_000, 2_000], &[3.0, 1.0, 2.0], 10_000).unwrap();
        assert_close_slice(
            &odd[14..],
            &[2.0, 0.816_496_580_927_726, 1.0, 3.0, 2.0, -0.000_5, -0.5],
            1e-12,
            "rolling features odd window last row",
        );
    }

    #[test]
    fn rolling_features_fallbacks_and_invalid_inputs() {
        // Constant windows: slope/autocorr fall back to the defined 0.
        assert_eq!(
            compute_rolling_features(&[0, 1_000, 2_000], &[5.0, 5.0, 5.0], 10_000),
            Ok(vec![
                5.0, 0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 5.0, 0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 5.0, 0.0,
                5.0, 5.0, 5.0, 0.0, 0.0,
            ])
        );
        // Across a large gap each window holds only its anchor.
        assert_eq!(
            compute_rolling_features(&[0, 100_000], &[10.0, 20.0], 1_000),
            Ok(vec![
                10.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0, 20.0, 0.0, 20.0, 20.0, 20.0, 0.0, 0.0,
            ])
        );
        assert_eq!(
            compute_rolling_features(&[0], &[1.0], 0),
            Err(SeriesError::InvalidRollingWindow { window_ms: 0 })
        );
        assert_eq!(
            compute_rolling_features(&[], &[], 1_000),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_rolling_features(&[0, 0], &[1.0, 2.0], 1_000),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
        // The mean column inherits rolling-mean overflow atomicity.
        assert_eq!(
            compute_rolling_features(&[0, 1], &[1.0e308, 1.0e308], 10),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn dominant_fft_matches_rfft_reference_cases() {
        // Period-4 cosine sampled 16 times: bin 4, raw power (n/2)^2.
        let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let mut cosine = Vec::with_capacity(16);
        for _ in 0..4 {
            cosine.extend([1.0, 0.0, -1.0, 0.0]);
        }
        let dominant = compute_dominant_fft(&timestamps, &cosine).unwrap();
        assert_eq!(dominant.bin_index, 4);
        assert_close(dominant.period_samples, 4.0, 1e-12, "fft period");
        assert_close(dominant.power, 64.0, 1e-12, "fft power");
        assert_close(dominant.frequency, 0.25, 1e-12, "fft frequency");
        // n = 2: the single non-DC bin is the Nyquist bin.
        let two = compute_dominant_fft(&[0, 1_000], &[0.0, 2.0]).unwrap();
        assert_eq!(two.bin_index, 1);
        assert_close(two.period_samples, 2.0, 1e-12, "fft n=2 period");
        assert_close(two.power, 4.0, 1e-12, "fft n=2 power");
        // Irregular literal series (NumPy rfft reference values).
        let timestamps8: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        let dominant8 =
            compute_dominant_fft(&timestamps8, &[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]).unwrap();
        assert_eq!(dominant8.bin_index, 3);
        assert_close(
            dominant8.period_samples,
            2.666_666_666_666_666_5,
            1e-12,
            "fft period n=8",
        );
        assert_close(
            dominant8.power,
            125.284_271_247_461_87,
            1e-12,
            "fft power n=8",
        );
        assert_close(dominant8.frequency, 0.375, 1e-12, "fft frequency n=8");
    }

    #[test]
    fn dominant_fft_rejects_constant_single_and_invalid() {
        assert_eq!(
            compute_dominant_fft(&[0, 1, 2], &[7.0, 7.0, 7.0]),
            Err(SeriesError::ZeroVariance)
        );
        assert_eq!(
            compute_dominant_fft(&[1_700], &[42.0]),
            Err(SeriesError::InsufficientSamples {
                required: 2,
                actual: 1,
            })
        );
        assert_eq!(compute_dominant_fft(&[], &[]), Err(SeriesError::EmptyInput));
        assert_eq!(
            compute_dominant_fft(&[0, 0], &[1.0, 2.0]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
        assert_eq!(
            compute_dominant_fft(&[0, 1], &[1.0, f64::NAN]),
            Err(SeriesError::NonFiniteValue { index: 1 })
        );
    }

    #[test]
    fn fft_spectrum_matches_direct_dft_for_arbitrary_lengths() {
        // Bluestein path vs the direct DFT definition, across
        // prime/composite/odd lengths (the FFT path is only used
        // above FFT_DIRECT_MAX_POINTS in production, but the
        // spectrum helper itself must be correct for every n).
        for n in [2_usize, 3, 4, 5, 17, 100, 101, 257] {
            let centred: Vec<f64> = (0..n)
                .map(|i| (((i * 37) % 11) as f64) - 5.0 + (i as f64) * 0.001)
                .collect();
            let spectrum = fft_power_spectrum(&centred).unwrap();
            assert_eq!(spectrum.len(), n, "spectrum length n={n}");
            for (bin, entry) in spectrum.iter().enumerate() {
                let count = n as f64;
                let (mut real, mut imag) = (0.0_f64, 0.0_f64);
                for (t, &value) in centred.iter().enumerate() {
                    let steps = (bin as u128 * t as u128) % n as u128;
                    #[allow(clippy::cast_precision_loss)]
                    let angle = 2.0 * core::f64::consts::PI * steps as f64 / count;
                    let (sin, cos) = angle.sin_cos();
                    real += value * cos;
                    imag -= value * sin;
                }
                assert_close(entry.re, real, 1e-9, "fft real part");
                assert_close(entry.im, imag, 1e-9, "fft imag part");
            }
        }
    }

    #[test]
    fn dominant_fft_large_inputs_use_fft_path_with_known_bins() {
        // n = 10,000 (composite, FFT path): period-4 pattern, bin
        // 2500, raw power (n/2)^2 for unit-amplitude cosine.
        let n = 10_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let pattern = [1.0, 0.0, -1.0, 0.0];
        let cosine: Vec<f64> = (0..n).map(|i| pattern[i % 4]).collect();
        let dominant = compute_dominant_fft(&timestamps, &cosine).unwrap();
        assert_eq!(dominant.bin_index, 2_500);
        assert_close(dominant.period_samples, 4.0, 1e-9, "fft period n=10000");
        assert_close(dominant.power, 25_000_000.0, 1e-9, "fft power n=10000");
        // n = 10,007 (prime, FFT path): 137 whole cycles, bin 137.
        let n = 10_007_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        #[allow(clippy::cast_precision_loss)]
        let count = n as f64;
        let wave: Vec<f64> = (0..n)
            .map(|t| (2.0 * core::f64::consts::PI * 137.0 * t as f64 / count).cos())
            .collect();
        let dominant = compute_dominant_fft(&timestamps, &wave).unwrap();
        assert_eq!(dominant.bin_index, 137);
        assert_close(
            dominant.power,
            (count / 2.0) * (count / 2.0),
            1e-6,
            "fft power prime",
        );
    }

    #[test]
    fn dominant_fft_large_tie_breaks_to_smallest_bin() {
        // Two equal-amplitude components (bins 1000 and 2000 at
        // n=10,000) tie mathematically; the FFT path must keep the
        // smallest bin despite convolution rounding noise.
        let n = 10_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        #[allow(clippy::cast_precision_loss)]
        let count = n as f64;
        let wave: Vec<f64> = (0..n)
            .map(|t| {
                #[allow(clippy::cast_precision_loss)]
                let step = t as f64;
                (2.0 * core::f64::consts::PI * 1_000.0 * step / count).cos()
                    + (2.0 * core::f64::consts::PI * 2_000.0 * step / count).cos()
            })
            .collect();
        let dominant = compute_dominant_fft(&timestamps, &wave).unwrap();
        assert_eq!(dominant.bin_index, 1_000);
        assert_close(dominant.period_samples, 10.0, 1e-9, "fft tie period");
        assert_close(dominant.power, 25_000_000.0, 1e-6, "fft tie power");
    }

    #[test]
    fn dominant_fft_rejects_inputs_over_point_cap() {
        let n = MAX_FFT_POINTS + 1;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 2) as f64).collect();
        let error = compute_dominant_fft(&timestamps, &values).unwrap_err();
        assert_eq!(
            error,
            SeriesError::TooMuchWork {
                operation: "dominant_fft_series",
                work: n as u128,
                limit: MAX_FFT_POINTS,
            }
        );
        let message = error.to_string();
        assert!(message.contains("dominant_fft_series"), "{message}");
        assert!(message.contains(&MAX_FFT_POINTS.to_string()), "{message}");
    }

    #[test]
    fn median_value_matches_sorted_definition() {
        for n in 1..=40_usize {
            let values: Vec<f64> = (0..n).map(|i| (((i * 29) % 7) as f64) - 3.0).collect();
            let mut sorted = values.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let middle = n / 2;
            let expected = if n % 2 == 1 {
                sorted[middle]
            } else {
                sorted[middle - 1] / 2.0 + sorted[middle] / 2.0
            };
            assert_eq!(median_value(&values).unwrap(), expected, "median n={n}");
        }
        assert_eq!(median_value(&[]), Err(SeriesError::EmptyInput));
    }

    #[test]
    fn rolling_features_reject_window_samples_over_budget() {
        // Full-length window over n=6000: sum of window sizes is
        // 6000*6001/2 = 18,003,000 > the budget; the pre-scan must
        // reject with the exact total before any statistic runs.
        let n = 6_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
        let error = compute_rolling_features(&timestamps, &values, i64::MAX / 2).unwrap_err();
        assert_eq!(
            error,
            SeriesError::TooMuchWork {
                operation: "rolling_features_series",
                work: 18_003_000,
                limit: MAX_ROLLING_WINDOW_SAMPLES,
            }
        );
        assert!(error.to_string().contains("rolling_features_series"));
    }

    #[test]
    fn mutual_info_rejects_pair_visits_over_budget() {
        // 5000 rows x 2 features = 50,000,000 pair visits > budget.
        let rows = 5_000_usize;
        let mut features = Vec::with_capacity(rows * 2);
        let mut target = Vec::with_capacity(rows);
        for i in 0..rows {
            features.push(((i % 89) as f64) * 0.02);
            features.push(((i % 53) as f64) * 0.03 + 1.0);
            target.push(((i % 97) as f64) * 0.01);
        }
        let error = compute_feature_selection(&features, &target, 2, "mutual_info").unwrap_err();
        assert_eq!(
            error,
            SeriesError::TooMuchWork {
                operation: "feature_selection_series (mutual_info)",
                work: 50_000_000,
                limit: MAX_MUTUAL_INFO_PAIR_VISITS,
            }
        );
    }

    #[test]
    fn optimised_smoothers_reject_fit_work_over_budget() {
        // n chosen from the budget constant so each model's
        // worst-case starts*evals*n product just exceeds it.
        let ses_n = MAX_FORECAST_FIT_SAMPLE_VISITS / (3 * 500) + 1;
        let timestamps: Vec<i64> = (0..ses_n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..ses_n).map(|i| 10.0 + (i % 7) as f64).collect();
        assert_eq!(
            compute_simple_exponential_smoothing_forecast(&timestamps, &values, 2),
            Err(SeriesError::TooMuchWork {
                operation: "simple_exponential_smoothing_forecast_series",
                work: ses_n as u128 * 3 * 500,
                limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
            })
        );
        let holt_n = MAX_FORECAST_FIT_SAMPLE_VISITS / (4 * 1_000) + 1;
        let timestamps: Vec<i64> = (0..holt_n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..holt_n).map(|i| 10.0 + (i % 7) as f64).collect();
        assert_eq!(
            compute_holt_forecast(&timestamps, &values, 2),
            Err(SeriesError::TooMuchWork {
                operation: "holt_forecast_series",
                work: holt_n as u128 * 4 * 1_000,
                limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
            })
        );
        let hw_n = MAX_FORECAST_FIT_SAMPLE_VISITS / (4 * 2_000) + 1;
        let timestamps: Vec<i64> = (0..hw_n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..hw_n).map(|i| 10.0 + (i % 7) as f64).collect();
        assert_eq!(
            compute_holt_winters_forecast(&timestamps, &values, 12, 2, "additive"),
            Err(SeriesError::TooMuchWork {
                operation: "holt_winters_forecast_series",
                work: hw_n as u128 * 4 * 2_000,
                limit: MAX_FORECAST_FIT_SAMPLE_VISITS,
            })
        );
    }

    #[test]
    fn rolling_mean_and_std_reject_window_samples_over_budget() {
        // Full-length window over n=6000: sum of window sizes is
        // 6000*6001/2 = 18,003,000 > the shared rolling budget; the
        // pre-scan must reject before any window is evaluated.
        let n = 6_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_rolling_mean(&timestamps, &values, i64::MAX / 2),
            Err(SeriesError::TooMuchWork {
                operation: "rolling_mean_series",
                work: 18_003_000,
                limit: MAX_ROLLING_WINDOW_SAMPLES,
            })
        );
        assert_eq!(
            compute_rolling_std(&timestamps, &values, i64::MAX / 2),
            Err(SeriesError::TooMuchWork {
                operation: "rolling_std_series",
                work: 18_003_000,
                limit: MAX_ROLLING_WINDOW_SAMPLES,
            })
        );
    }

    #[test]
    fn autocovariance_fft_matches_direct_sums() {
        // The pair-visit formula is `sum_k (n-k)` over the lag range.
        assert_eq!(autocovariance_direct_work(10, 5, false), 35);
        assert_eq!(autocovariance_direct_work(10, 5, true), 45);
        assert_eq!(autocovariance_direct_work(10, 0, true), 10);
        for n in [2_usize, 3, 5, 16, 17, 100, 257, 1_000] {
            let centred: Vec<f64> = (0..n)
                .map(|i| (((i * 37) % 11) as f64) * 0.37 - 1.85 + ((i % 5) as f64) * 0.11)
                .collect();
            for max_lag in [n - 1, n / 2] {
                let direct = autocovariance_sums_direct(&centred, max_lag).unwrap();
                let fft = autocovariance_sums_fft(&centred, max_lag).unwrap();
                assert_close_slice(
                    &fft,
                    &direct,
                    1e-9,
                    &format!("autocovariance fft n={n} lag={max_lag}"),
                );
            }
        }
    }

    #[test]
    fn autocorrelation_fft_path_matches_direct_spot_lags() {
        // n=50,000, lag=1,000: direct visits 49,549,500 > the 40M
        // budget, so the public call must take the FFT path; spot
        // lags are checked against direct sums computed here.
        let n = 50_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f64;
                10.0 + (t * 0.017).sin() + ((i % 97) as f64) * 0.01
            })
            .collect();
        let actual = compute_autocorrelation(&timestamps, &values, 1_000).unwrap();
        assert_eq!(actual.len(), 1_001);
        assert_eq!(actual[0], 1.0);
        let centred = centred_scaled_values(&values).unwrap();
        let denominator: f64 = centred.iter().map(|&c| c * c).sum();
        for &lag in &[1_usize, 2, 17, 100, 999, 1_000] {
            let mut numerator = 0.0_f64;
            for index in 0..(n - lag) {
                numerator += centred[index] * centred[index + lag];
            }
            assert_close(
                actual[lag],
                numerator / denominator,
                1e-8,
                &format!("acf fft-path lag {lag}"),
            );
        }
    }

    #[test]
    fn autocorrelation_rejects_direct_work_over_budget_for_long_series() {
        // n over the FFT cap with a lag whose direct pair visits
        // (~5e11) exceed the budget: TooMuchWork before allocating
        // the centred copy.
        let n = MAX_FFT_POINTS + 1;
        let lag = (n - 1) as u32;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_autocorrelation(&timestamps, &values, lag),
            Err(SeriesError::TooMuchWork {
                operation: "autocorrelation_series",
                work: autocovariance_direct_work(n, n - 1, true),
                limit: MAX_AUTOCORRELATION_PAIR_VISITS,
            })
        );
    }

    #[test]
    fn pacf_rejects_levinson_visits_over_budget() {
        // n=20,000, lag=10,000 (the statsmodels domain edge):
        // Levinson visits 10,000*9,999 = 99,990,000 > the budget.
        let n = 20_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_partial_autocorrelation(&timestamps, &values, 10_000),
            Err(SeriesError::TooMuchWork {
                operation: "partial_autocorrelation_series",
                work: 99_990_000,
                limit: MAX_PACF_LEVINSON_VISITS,
            })
        );
    }

    #[test]
    fn partial_autocorrelation_fft_path_matches_direct_spot_lags() {
        // n=50,000, lag=1,000: Levinson visits fit the budget but
        // the gamma pair visits (49,549,500) exceed it, so the
        // autocovariances come from the FFT path. Lags 1-2 are
        // checked against direct adjusted autocovariances.
        let n = 50_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f64;
                10.0 + (t * 0.017).sin() + ((i % 97) as f64) * 0.01
            })
            .collect();
        let actual = compute_partial_autocorrelation(&timestamps, &values, 1_000).unwrap();
        assert_eq!(actual.len(), 1_001);
        assert_eq!(actual[0], 1.0);
        let centred = centred_scaled_values(&values).unwrap();
        let sums = autocovariance_sums_direct(&centred, 2).unwrap();
        #[allow(clippy::cast_precision_loss)]
        let gamma = |k: usize| sums[k] / (n - k) as f64;
        let phi11 = gamma(1) / gamma(0);
        assert_close(actual[1], phi11, 1e-8, "pacf fft-path lag 1");
        let sigma = gamma(0) - phi11 * gamma(1);
        assert_close(
            actual[2],
            (gamma(2) - phi11 * gamma(1)) / sigma,
            1e-8,
            "pacf fft-path lag 2",
        );
    }

    #[test]
    fn seasonal_rejects_filter_visits_over_budget() {
        // n=20,000, even period 5,000: filter_len 5,001 and
        // trend_count 15,000 give 75,015,000 weighted visits.
        let n = 20_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &values, 5_000, "additive"),
            Err(SeriesError::TooMuchWork {
                operation: "seasonal_decompose_series",
                work: 75_015_000,
                limit: MAX_SEASONAL_FILTER_VISITS,
            })
        );
    }

    #[test]
    fn adf_rejects_qr_work_over_entry_capacity() {
        // Lag 200 over n=1,201: 1,000 observations x 202 parameters
        // is only 202,000 design entries (under the entry cap) but
        // 1,000*202^2 = 40,804,000 QR work units (over budget).
        let n = 1_201_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps, &values, 200, "c"),
            Err(SeriesError::TooMuchWork {
                operation: "augmented_dickey_fuller_series",
                work: 40_804_000,
                limit: MAX_QR_WORK,
            })
        );
        // Entry-cap-dominated: lag 300 over n=4,000 with "ctt" gives
        // 3,699 observations x 304 parameters = 1,124,496 design
        // entries, rejected before allocation (and before the QR
        // work check, which is downstream of the entry cap).
        let n = 4_000_usize;
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps, &values, 300, "ctt"),
            Err(SeriesError::DesignTooLarge {
                entries: 1_124_496,
                limit: MAX_DESIGN_ENTRIES,
            })
        );
    }

    #[test]
    fn ar_rejects_qr_and_horizon_prediction_work() {
        // (a) QR-dominated: p=200 over n=1,200 -> 1,000 x 201 design
        // (201,000 entries) but 1,000*201^2 = 40,401,000 QR units
        // plus (1,000+1)*200 prediction visits.
        let timestamps: Vec<i64> = (0..1_200).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..1_200).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, 200, 1),
            Err(SeriesError::TooMuchWork {
                operation: "ar_forecast_series",
                work: 40_601_200,
                limit: MAX_QR_WORK,
            })
        );
        // (b) Horizon-dominated: p=100 over n=300 fits QR easily,
        // but horizon*p prediction visits alone are 100,000,000.
        let timestamps: Vec<i64> = (0..300).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..300).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, 100, 1_000_000),
            Err(SeriesError::TooMuchWork {
                operation: "ar_forecast_series",
                work: 102_060_200,
                limit: MAX_QR_WORK,
            })
        );
        // Entry-cap-dominated: p=250 over n=5,000 gives 4,750
        // observations x 251 parameters = 1,192,250 design entries,
        // rejected before allocation.
        let timestamps: Vec<i64> = (0..5_000).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..5_000).map(|i| (i % 97) as f64).collect();
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, 250, 1),
            Err(SeriesError::DesignTooLarge {
                entries: 1_192_250,
                limit: MAX_DESIGN_ENTRIES,
            })
        );
    }

    #[test]
    fn streaming_sse_matches_collecting_runners() {
        // The allocation-free objectives must reproduce the
        // collecting runners' SSE (same terms, same order) for every
        // parameter point, including a reused Holt-Winters scratch
        // buffer carrying the previous run's seasonal state.
        let values: Vec<f64> = (0..40)
            .map(|i| 20.0 + (i as f64 * 0.37).sin() * 3.0 + (i % 5) as f64)
            .collect();
        for alpha in [0.0_f64, 0.3, 1.0] {
            let (fitted, _) = ses_run(&values, alpha).unwrap();
            let expected = sse_of_fitted(&values[1..], &fitted[1..]);
            assert_close(
                ses_sse(&values, alpha),
                expected,
                1e-12,
                "ses streaming sse",
            );
        }
        let (initial_level, initial_trend) = holt_initial_state(&values).unwrap();
        for (alpha, beta) in [(0.0_f64, 0.0_f64), (0.4, 0.2), (1.0, 1.0)] {
            let (fitted, _, _) =
                holt_run(&values, alpha, beta, initial_level, initial_trend).unwrap();
            let expected = sse_of_fitted(&values[1..], &fitted[1..]);
            assert_close(
                holt_sse(&values, alpha, beta, initial_level, initial_trend),
                expected,
                1e-12,
                "holt streaming sse",
            );
        }
        for model in [SeasonalModel::Additive, SeasonalModel::Multiplicative] {
            let initial = holt_winters_initial_state(&values, 12, model).unwrap();
            let mut scratch: Vec<f64> = Vec::new();
            for (alpha, beta, gamma) in [
                (0.2_f64, 0.1_f64, 0.3_f64),
                (0.9, 0.05, 0.8),
                (1.0, 1.0, 1.0),
            ] {
                let expected =
                    match holt_winters_run(&values, 12, model, alpha, beta, gamma, &initial) {
                        Ok((fitted, _, _, _)) => sse_of_fitted(&values, &fitted),
                        Err(_) => f64::INFINITY,
                    };
                let actual = holt_winters_sse(
                    &values,
                    12,
                    model,
                    alpha,
                    beta,
                    gamma,
                    &initial,
                    &mut scratch,
                );
                if expected.is_infinite() {
                    assert!(actual.is_infinite(), "hw streaming sse should be infinite");
                } else {
                    assert_close(actual, expected, 1e-12, "hw streaming sse");
                }
            }
        }
    }

    #[test]
    fn mt19937_matches_numpy_random_state42_gauss() {
        // numpy.random.RandomState(42).standard_normal(...) literals:
        // the jitter sequence scikit-learn draws for MI at seed 42.
        let mut rng = Mt19937::new(42);
        let actual: Vec<f64> = (0..6).map(|_| rng.next_standard_normal()).collect();
        assert_close_slice(
            &actual,
            &[
                0.496_714_153_011_232_7,
                -0.138_264_301_171_184_66,
                0.647_688_538_100_692_5,
                1.523_029_856_408_025_4,
                -0.234_153_374_723_335_97,
                -0.234_136_956_949_180_55,
            ],
            1e-15,
            "MT19937 gauss",
        );
    }

    #[test]
    fn feature_selection_matches_scipy_and_sklearn_scores() {
        assert_eq!(
            parse_selection_method(" pearson "),
            Ok(SelectionMethod::Pearson)
        );
        // Row-major 6 rows x 3 features; target 1..6. Expected values
        // are scipy.stats.pearsonr/spearmanr, sklearn f_regression,
        // and sklearn mutual_info_regression(random_state=42) on
        // exactly this matrix (MI column 1 differs from the
        // no-jitter estimator, pinning the jitter replication).
        let features = [
            1.1, 6.2, 2.0, 2.0, 4.9, 5.0, 2.9, 4.1, 1.0, 4.2, 2.8, 6.0, 4.8, 2.1, 3.0, 6.1, 0.9,
            4.0,
        ];
        let target = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let pearson = compute_feature_selection(&features, &target, 3, "pearson").unwrap();
        assert_close_slice(
            &pearson.scores,
            &[
                0.996_902_831_533_563_5,
                -0.997_354_935_093_488_4,
                0.257_142_857_142_857_1,
            ],
            1e-12,
            "pearson scores",
        );
        assert_eq!(pearson.ranking, vec![1, 0, 2]);
        let spearman = compute_feature_selection(&features, &target, 3, "spearman").unwrap();
        assert_close_slice(
            &spearman.scores,
            &[1.0, -1.0, 0.257_142_857_142_857_2],
            1e-12,
            "spearman scores",
        );
        // |rho| ties at 1.0: the lower index ranks first.
        assert_eq!(spearman.ranking, vec![0, 1, 2]);
        let f_scores = compute_feature_selection(&features, &target, 3, "f_regression").unwrap();
        assert_close_slice(
            &f_scores.scores,
            &[
                642.752_669_039_326_2,
                753.126_436_781_599_2,
                0.283_216_783_216_783_2,
            ],
            1e-12,
            "f_regression scores",
        );
        assert_eq!(f_scores.ranking, vec![1, 0, 2]);
        let mi = compute_feature_selection(&features, &target, 3, "mutual_info").unwrap();
        assert_close_slice(
            &mi.scores,
            &[0.408_333_333_333_333_44, 0.45, 0.0],
            1e-12,
            "mutual_info scores",
        );
        assert_eq!(mi.ranking, vec![1, 0, 2]);
        // Spearman with tied values uses average ranks (scipy).
        let tied =
            compute_feature_selection(&[1.0, 1.0, 2.0, 3.0, 3.0], &target[..5], 1, "spearman")
                .unwrap();
        assert_close_slice(
            &tied.scores,
            &[0.948_683_298_050_513_7],
            1e-12,
            "spearman ties",
        );
    }

    #[test]
    fn feature_selection_ranking_tie_breaks_by_lower_index() {
        // Identical columns tie exactly: index order wins.
        let identical = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
        let target = [1.0, 2.0, 3.0, 4.0];
        let selection = compute_feature_selection(&identical, &target, 2, "pearson").unwrap();
        assert_eq!(selection.ranking, vec![0, 1]);
        // Perfect negative correlation ranks by |r|, tied with the
        // perfect positive column, so index order still decides.
        let opposed = [1.0, 4.0, 2.0, 3.0, 3.0, 2.0, 4.0, 1.0];
        let selection = compute_feature_selection(&opposed, &target, 2, "pearson").unwrap();
        assert_close_slice(&selection.scores, &[1.0, -1.0], 1e-12, "opposed scores");
        assert_eq!(selection.ranking, vec![0, 1]);
    }

    #[test]
    fn feature_selection_rejects_shape_method_and_constant_inputs() {
        let target = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(
            compute_feature_selection(&[1.0; 5], &target[..2], 2, "pearson"),
            Err(SeriesError::InvalidFeatureShape {
                entries: 5,
                rows: 2,
                n_features: 2,
            })
        );
        assert_eq!(
            compute_feature_selection(&target, &target, 0, "pearson"),
            Err(SeriesError::InvalidFeatureShape {
                entries: 4,
                rows: 4,
                n_features: 0,
            })
        );
        assert_eq!(
            compute_feature_selection(&[], &[], 1, "pearson"),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_feature_selection(&[1.0, f64::NAN, 3.0, 4.0], &target, 1, "pearson"),
            Err(SeriesError::NonFiniteValue { index: 1 })
        );
        assert_eq!(
            compute_feature_selection(&target, &[1.0, 2.0, f64::INFINITY, 4.0], 1, "pearson"),
            Err(SeriesError::NonFiniteValue { index: 2 })
        );
        assert_eq!(
            compute_feature_selection(&target, &target, 1, "Pearson"),
            Err(SeriesError::UnknownSelectionMethod("Pearson".to_owned()))
        );
        assert_eq!(
            compute_feature_selection(&[1.0, 2.0], &target[..2], 1, "pearson"),
            Err(SeriesError::InsufficientSamples {
                required: 3,
                actual: 2,
            })
        );
        // MI needs at least 3 other points for its 3rd-neighbour radius.
        assert_eq!(
            compute_feature_selection(&[1.0, 2.0, 3.0], &target[..3], 1, "mutual_info"),
            Err(SeriesError::InsufficientSamples {
                required: 4,
                actual: 3,
            })
        );
        // Constant target / constant column (scipy NaN and sklearn
        // force_finite 0/MAX conventions are errors in this contract).
        assert_eq!(
            compute_feature_selection(&target, &[7.0, 7.0, 7.0, 7.0], 1, "pearson"),
            Err(SeriesError::ZeroVariance)
        );
        assert_eq!(
            compute_feature_selection(&[3.0, 3.0, 3.0, 3.0], &target, 1, "mutual_info"),
            Err(SeriesError::ZeroVariance)
        );
        // Perfect correlation: pearson is 1.0, but the F-statistic
        // diverges, so f_regression errors instead of emitting inf.
        assert_eq!(
            compute_feature_selection(&target, &target, 1, "f_regression"),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn seasonal_naive_forecast_repeats_last_cycle_and_scores_window() {
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values = [10.0, 20.0, 30.0, 40.0, 11.0, 21.0, 31.0, 41.0, 12.0, 22.0];
        let result = compute_seasonal_naive_forecast(&timestamps, &values, 4, 5).unwrap();
        assert_eq!(result.forecasts, vec![31.0, 41.0, 12.0, 22.0, 31.0]);
        assert_eq!(result.fitted, vec![10.0, 20.0, 30.0, 40.0, 11.0, 21.0]);
        assert_eq!(result.fitted_start_index, 4);
        assert!(result.parameters.is_empty());
        // Every fitted error is exactly 1.
        assert_eq!(result.mae, 1.0);
        assert_eq!(result.rmse, 1.0);
        let expected_mape = 100.0
            * [11.0, 21.0, 31.0, 41.0, 12.0, 22.0]
                .iter()
                .map(|actual| 1.0 / actual)
                .sum::<f64>()
            / 6.0;
        assert_close(result.mape, expected_mape, 1e-12, "seasonal naive mape");
        // Period 1 is the plain naive forecast (last value repeated).
        let naive = compute_seasonal_naive_forecast(&timestamps, &values, 1, 3).unwrap();
        assert_eq!(naive.forecasts, vec![22.0, 22.0, 22.0]);
    }

    #[test]
    fn seasonal_naive_forecast_rejects_invalid_period_and_horizon() {
        let timestamps = [0_i64, 1_000, 2_000];
        let values = [1.0, 2.0, 3.0];
        assert_eq!(
            compute_seasonal_naive_forecast(&timestamps, &values, 0, 2),
            Err(SeriesError::InvalidForecastPeriod {
                period: 0,
                observations: 3
            })
        );
        // Period == n would leave no fitted observation.
        assert_eq!(
            compute_seasonal_naive_forecast(&timestamps, &values, 3, 2),
            Err(SeriesError::InvalidForecastPeriod {
                period: 3,
                observations: 3
            })
        );
        assert_eq!(
            compute_seasonal_naive_forecast(&timestamps, &values, 2, 0),
            Err(SeriesError::InvalidHorizon { horizon: 0 })
        );
        assert_eq!(
            compute_seasonal_naive_forecast(
                &timestamps,
                &values,
                2,
                MAX_FORECAST_POINTS as u32 + 1
            ),
            Err(SeriesError::TooManyForecasts {
                horizon: MAX_FORECAST_POINTS as u32 + 1,
                limit: MAX_FORECAST_POINTS
            })
        );
        // A zero actual inside the metric window makes MAPE undefined.
        assert_eq!(
            compute_seasonal_naive_forecast(&[0, 1, 2, 3], &[1.0, 2.0, 0.0, 4.0], 2, 1),
            Err(SeriesError::ZeroActualValue { index: 2 })
        );
        assert_eq!(
            compute_seasonal_naive_forecast(&[0, 0, 1], &values, 1, 1),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0
            })
        );
    }

    #[test]
    fn forecast_training_metrics_match_definitions_and_reject_zero_actual() {
        // Errors [1, -1, 2] on actuals [4, 2, 8].
        let (mae, rmse, mape) =
            compute_training_metrics(&[4.0, 2.0, 8.0], &[3.0, 3.0, 6.0], 5).unwrap();
        assert_close(mae, 4.0 / 3.0, 1e-12, "mae");
        assert_close(rmse, (2.0_f64).sqrt(), 1e-12, "rmse");
        assert_close(mape, 100.0 * (0.25 + 0.5 + 0.25) / 3.0, 1e-12, "mape");
        assert_eq!(
            compute_training_metrics(&[4.0, 0.0], &[4.0, 1.0], 5),
            Err(SeriesError::ZeroActualValue { index: 6 })
        );
        assert_eq!(
            compute_training_metrics(&[], &[], 0),
            Err(SeriesError::EmptyInput)
        );
    }

    #[test]
    fn nelder_mead_minimises_quadratic_and_sigmoid_logit_roundtrip() {
        for parameter in [0.1, 0.5, 0.9] {
            assert_close(
                smoothing_sigmoid(smoothing_logit(parameter)),
                parameter,
                1e-12,
                "sigmoid(logit(p))",
            );
        }
        let objective = |x: &[f64]| (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2);
        let (point, value) = nelder_mead(&objective, &[0.0, 0.0], 0.5, 1_000);
        assert_close(point[0], 1.0, 1e-6, "nm x");
        assert_close(point[1], -2.0, 1e-6, "nm y");
        assert!(value < 1e-12, "nm objective {value}");
    }

    #[test]
    fn simple_exponential_smoothing_forecasts_constant_and_linear_series() {
        let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        let constant =
            compute_simple_exponential_smoothing_forecast(&timestamps, &[7.0; 8], 3).unwrap();
        assert_eq!(constant.forecasts, vec![7.0, 7.0, 7.0]);
        assert_eq!(
            (constant.mae, constant.rmse, constant.mape),
            (0.0, 0.0, 0.0)
        );
        assert_eq!(constant.parameters.len(), 1);
        assert!(
            (0.0..=1.0).contains(&constant.parameters[0]),
            "alpha in [0, 1]: {}",
            constant.parameters[0]
        );
        // On a perfect ramp the optimiser drives alpha to ~1 (the
        // naive level), so forecasts sit at the last observation.
        let linear: Vec<f64> = (1..=8).map(f64::from).collect();
        let ramp = compute_simple_exponential_smoothing_forecast(&timestamps, &linear, 2).unwrap();
        assert_close_slice(&ramp.forecasts, &[8.0, 8.0], 1e-3, "ses ramp forecasts");
        assert_close(ramp.mae, 1.0, 1e-3, "ses ramp mae");
        assert_eq!(ramp.fitted_start_index, 1);
        assert_eq!(
            compute_simple_exponential_smoothing_forecast(&[0], &[1.0], 1),
            Err(SeriesError::InsufficientSamples {
                required: 2,
                actual: 1
            })
        );
    }

    #[test]
    fn ses_run_matches_recursion_at_fixed_alpha() {
        // alpha = 0.5 from level y0 = 2: fitted [2,2,3], level stays 3.
        let (fitted, level) = ses_run(&[2.0, 4.0, 3.0], 0.5).unwrap();
        assert_eq!(fitted, vec![2.0, 2.0, 3.0]);
        assert_eq!(level, 3.0);
    }

    #[test]
    fn holt_forecast_matches_perfect_linear_series() {
        let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=12).map(f64::from).collect();
        // OLS over the first 10 points of y = u is intercept 0, slope 1.
        assert_eq!(holt_initial_state(&values).unwrap(), (0.0, 1.0));
        let result = compute_holt_forecast(&timestamps, &values, 3).unwrap();
        assert_close_slice(
            &result.forecasts,
            &[13.0, 14.0, 15.0],
            1e-6,
            "holt forecasts",
        );
        assert!(
            result.mae < 1e-9 && result.rmse < 1e-9,
            "holt perfect-fit metrics"
        );
        assert_eq!(result.parameters.len(), 2);
        let flat = result.into_flat();
        assert_eq!(flat.len(), 6);
    }

    #[test]
    fn holt_winters_additive_forecasts_exact_seasonal_pattern() {
        // y_t = (20 + t) + s_{t mod 4}, s = [-3, -1, 1, 3]: the
        // two-period heuristic initialisation is exact, so every
        // parameter leaves the recursion perfect.
        let seasonal = [-3.0, -1.0, 1.0, 3.0];
        let values: Vec<f64> = (0..16).map(|t| 20.0 + t as f64 + seasonal[t % 4]).collect();
        let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let result = compute_holt_winters_forecast(&timestamps, &values, 4, 4, "additive").unwrap();
        assert_close_slice(
            &result.forecasts,
            &[33.0, 36.0, 39.0, 42.0],
            1e-6,
            "hw additive forecasts",
        );
        assert!(
            result.rmse < 1e-9,
            "hw additive perfect fit: {}",
            result.rmse
        );
        assert_eq!(result.fitted_start_index, 0);
        assert_eq!(result.parameters.len(), 3);
    }

    #[test]
    fn holt_winters_multiplicative_forecasts_exact_seasonal_pattern_and_rejects_nonpositive() {
        // Constant level 20 with factors [0.8, 1.0, 1.2, 1.0].
        let pattern = [16.0, 20.0, 24.0, 20.0];
        let values: Vec<f64> = (0..16).map(|t| pattern[t % 4]).collect();
        let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let result =
            compute_holt_winters_forecast(&timestamps, &values, 4, 4, "multiplicative").unwrap();
        assert_close_slice(
            &result.forecasts,
            &[16.0, 20.0, 24.0, 20.0],
            1e-6,
            "hw multiplicative forecasts",
        );
        assert!(
            result.rmse < 1e-9,
            "hw multiplicative perfect fit: {}",
            result.rmse
        );
        // Non-positive values and invalid periods are errors.
        let mut with_zero = values.clone();
        with_zero[3] = 0.0;
        assert_eq!(
            compute_holt_winters_forecast(&timestamps, &with_zero, 4, 1, "multiplicative"),
            Err(SeriesError::NonPositiveValue { index: 3 })
        );
        assert_eq!(
            compute_holt_winters_forecast(&timestamps, &values, 1, 1, "additive"),
            Err(SeriesError::InvalidPeriod {
                period: 1,
                observations: 16
            })
        );
        assert_eq!(
            compute_holt_winters_forecast(&timestamps, &values, 9, 1, "additive"),
            Err(SeriesError::InvalidPeriod {
                period: 9,
                observations: 16
            })
        );
        assert_eq!(
            compute_holt_winters_forecast(&timestamps, &values, 4, 1, "geometric"),
            Err(SeriesError::UnknownSeasonalModel("geometric".to_owned()))
        );
    }

    #[test]
    fn ar_forecast_recovers_perfect_ar2_recurrence() {
        // y_t = 1 + 0.5 y_{t-1} - 0.25 y_{t-2}: OLS must recover the
        // coefficients (a perfect fit is allowed for forecasting).
        let mut values = vec![2.0, 3.0];
        while values.len() < 12 {
            let next = 1.0 + 0.5 * values[values.len() - 1] - 0.25 * values[values.len() - 2];
            values.push(next);
        }
        let timestamps: Vec<i64> = (0..12).map(|i| i * 1_000).collect();
        let result = compute_ar_forecast(&timestamps, &values, 2, 3).unwrap();
        assert_close_slice(
            &result.parameters,
            &[1.0, 0.5, -0.25],
            1e-9,
            "ar2 coefficients",
        );
        assert!(result.rmse < 1e-9, "ar2 perfect fit: {}", result.rmse);
        let mut expected = Vec::new();
        let mut history = values.clone();
        for _ in 0..3 {
            let next = 1.0 + 0.5 * history[history.len() - 1] - 0.25 * history[history.len() - 2];
            expected.push(next);
            history.push(next);
        }
        assert_close_slice(&result.forecasts, &expected, 1e-9, "ar2 forecasts");
        assert_eq!(result.fitted_start_index, 2);
    }

    #[test]
    fn ar_forecast_matches_ols_on_literal_series() {
        // NumPy lstsq reference for AR(2) on [3,5,4,7,6,9,8,11,10,13]:
        // beta = [1.3619..., 0.00952..., 1.0666...] (see harness).
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values = [3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0];
        let result = compute_ar_forecast(&timestamps, &values, 2, 3).unwrap();
        assert_close_slice(
            &result.parameters,
            &[
                1.361_904_761_904_762,
                0.009_523_809_523_809_524,
                1.066_666_666_666_666_7,
            ],
            1e-9,
            "ar ols coefficients",
        );
        assert_close_slice(
            &result.forecasts,
            &[
                12.152_380_952_380_953,
                15.344_308_390_022_683,
                14.470_580_714_825_617,
            ],
            1e-9,
            "ar ols forecasts",
        );
        assert_close(result.mae, 0.209_523_809_523_809_58, 1e-9, "ar mae");
        assert_close(result.rmse, 0.276_026_223_736_941_6, 1e-9, "ar rmse");
        assert_close(result.mape, 3.639_138_639_138_638_4, 1e-9, "ar mape");
    }

    #[test]
    fn forecast_exports_reject_invalid_horizon_order_and_series() {
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        assert_eq!(
            compute_simple_exponential_smoothing_forecast(&timestamps, &values, 0),
            Err(SeriesError::InvalidHorizon { horizon: 0 })
        );
        assert_eq!(
            compute_holt_forecast(&timestamps, &values, 0),
            Err(SeriesError::InvalidHorizon { horizon: 0 })
        );
        assert_eq!(
            compute_holt_winters_forecast(&timestamps, &values, 2, 0, "additive"),
            Err(SeriesError::InvalidHorizon { horizon: 0 })
        );
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, 2, 0),
            Err(SeriesError::InvalidHorizon { horizon: 0 })
        );
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, 0, 1),
            Err(SeriesError::InvalidOrder { order: 0 })
        );
        // n=10, p=5: 5 regression observations for 6 parameters.
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, 5, 1),
            Err(SeriesError::InsufficientObservations {
                observations: 5,
                parameters: 6
            })
        );
        // Orders at/past the series length leave no regression rows.
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, 10, 1),
            Err(SeriesError::InsufficientObservations {
                observations: 0,
                parameters: 11
            })
        );
        // u32::MAX must give the same domain error, never an
        // ArithmeticOverflow from `order + 1` on a 32-bit target
        // (wasm32 `usize`); the reported parameter count saturates
        // there because u32::MAX + 1 does not fit.
        assert_eq!(
            compute_ar_forecast(&timestamps, &values, u32::MAX, 1),
            Err(SeriesError::InsufficientObservations {
                observations: 0,
                parameters: usize::try_from(u64::from(u32::MAX) + 1).unwrap_or(usize::MAX),
            })
        );
        // A constant series has collinear AR regressors.
        let constant_timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        assert_eq!(
            compute_ar_forecast(&constant_timestamps, &[4.0; 8], 1, 1),
            Err(SeriesError::SingularDesign)
        );
        // Series structure wins over horizon (validation order).
        assert_eq!(
            compute_holt_forecast(&[0, 0], &[1.0, 2.0], 0),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0
            })
        );
        assert_eq!(
            compute_seasonal_naive_forecast(&[], &[], 1, 0),
            Err(SeriesError::EmptyInput)
        );
    }

    #[test]
    fn extreme_u32_parameters_are_domain_errors_not_overflows() {
        // Every u32 parameter at its maximum must be rejected by the
        // operation's own domain check (before any allocation sized by
        // it), identically on 64-bit native and 32-bit wasm targets —
        // never an ArithmeticOverflow and never a panic/abort.
        let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=8).map(f64::from).collect();
        assert_eq!(
            compute_autocorrelation(&timestamps, &values, u32::MAX),
            Err(SeriesError::LagTooLarge {
                max_lag: u32::MAX,
                max_allowed: 7
            })
        );
        assert_eq!(
            compute_partial_autocorrelation(&timestamps, &values, u32::MAX),
            Err(SeriesError::LagTooLarge {
                max_lag: u32::MAX,
                max_allowed: 4
            })
        );
        assert_eq!(
            compute_lag_features(&timestamps, &values, u32::MAX),
            Err(SeriesError::LagTooLarge {
                max_lag: u32::MAX,
                max_allowed: 7
            })
        );
        assert_eq!(
            compute_differenced(&timestamps, &values, u32::MAX),
            Err(SeriesError::LagTooLarge {
                max_lag: u32::MAX,
                max_allowed: 7
            })
        );
        assert_eq!(
            compute_augmented_dickey_fuller(&timestamps, &values, u32::MAX, "c"),
            Err(SeriesError::LagTooLarge {
                max_lag: u32::MAX,
                max_allowed: 2
            })
        );
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &values, u32::MAX, "additive"),
            Err(SeriesError::InvalidPeriod {
                period: u32::MAX,
                observations: 8
            })
        );
        assert_eq!(
            compute_seasonal_naive_forecast(&timestamps, &values, u32::MAX, 2),
            Err(SeriesError::InvalidForecastPeriod {
                period: u32::MAX,
                observations: 8
            })
        );
        assert_eq!(
            compute_holt_winters_forecast(&timestamps, &values, u32::MAX, 2, "additive"),
            Err(SeriesError::InvalidPeriod {
                period: u32::MAX,
                observations: 8
            })
        );
        assert_eq!(
            compute_simple_exponential_smoothing_forecast(&timestamps, &values, u32::MAX),
            Err(SeriesError::TooManyForecasts {
                horizon: u32::MAX,
                limit: MAX_FORECAST_POINTS
            })
        );
        assert_eq!(
            compute_holt_forecast(&timestamps, &values, u32::MAX),
            Err(SeriesError::TooManyForecasts {
                horizon: u32::MAX,
                limit: MAX_FORECAST_POINTS
            })
        );
    }

    #[test]
    fn extreme_timestamps_and_values_error_or_stay_finite() {
        // Full-range i64 anchors/windows are handled in i128: draining
        // answers are errors or exact finite results, never wraps.
        let timestamps = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
        let values = [-1e308, 1e308, 0.0, 1.0, -1.0, 1e308, -1e308];
        assert_eq!(
            compute_largest_gap_ms(&[i64::MIN, i64::MAX]),
            Err(SeriesError::ArithmeticOverflow)
        );
        assert_eq!(
            compute_downsample(&timestamps, &values, i64::MIN, i64::MAX, 1, "mean"),
            Err(SeriesError::TooManyPoints {
                count: u128::from(u64::MAX),
                limit: MAX_RESAMPLED_POINTS
            })
        );
        // Interpolating across the full-range span refuses the gap
        // instead of wrapping the millisecond difference (the i128
        // gap 2^64 - 1 is reported exactly).
        assert_eq!(
            compute_upsample_linear(
                &[i64::MIN, i64::MAX],
                &[-1e308, 1e308],
                i64::MIN,
                i64::MAX,
                i64::MAX,
                0
            ),
            Err(SeriesError::GapTooLarge {
                index: 1,
                gap_ms: u128::from(u64::MAX) as i128,
                max_gap_ms: 0
            })
        );
        // A trailing window anchored at i64::MIN with the widest
        // window holds only its anchor (the i128 lower bound cannot
        // underflow); the full extreme series stays finite for the
        // mean but its rolling population moments overflow.
        assert_eq!(
            compute_rolling_mean(&timestamps[..1], &values[..1], i64::MAX),
            Ok(vec![-1e308])
        );
        assert_eq!(
            compute_rolling_std(&[i64::MIN, i64::MAX], &[-1e308, 1e308], i64::MAX),
            Ok(vec![0.0, 0.0])
        );
        let means = compute_rolling_mean(&timestamps, &values, i64::MAX)
            .unwrap_or_else(|err| panic!("rolling mean at extremes failed: {err}"));
        assert_eq!(means.len(), timestamps.len());
        assert!(means.iter().all(|value| value.is_finite()));
        assert_eq!(means[0], -1e308);
        assert_eq!(means[2], 5e307);
        assert_eq!(means[6], 0.0);
        // The population moments over opposite extremes overflow
        // their centred-scaled sums and error atomically.
        assert_eq!(
            compute_rolling_std(&timestamps, &values, i64::MAX),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn exported_wrappers_delegate_on_valid_native_inputs() {
        // The coverage audit (docs/coverage-report.md) found the
        // `#[wasm_bindgen]` wrappers were never called by the native
        // suite: the boundary sweep's native impl mirrors them via
        // `compute_*` because their error paths construct a `JsValue`
        // through a WASM extern and cannot run natively. Valid inputs
        // take only the Ok path, which constructs no `JsValue`, so the
        // wrappers delegate natively; wrapper error paths stay covered
        // by `wasm_tests` under `wasm-pack test --node`.
        let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert_eq!(
            placeholder_summary(&timestamps, &values, "summary"),
            Ok(
                "count=8;start_ms=0;end_ms=7000;mean=4.500000;min=1.000000;max=8.000000"
                    .to_string()
            )
        );
        assert_eq!(
            placeholder_summary(&timestamps, &values, "mean"),
            Ok("mean=4.500000".to_string())
        );
        assert_eq!(placeholder_mean(vec![1.0, 2.0, 3.0, 4.0]), Ok(2.5));
        assert_eq!(
            placeholder_count_in_window(&timestamps, 1_000, 3_000),
            Ok(2)
        );
        assert_eq!(largest_gap_ms(&timestamps), Ok(1_000));
        assert_eq!(count_gaps_over_ms(&timestamps, 999), Ok(7));
        assert_eq!(
            rolling_mean_series(&timestamps, &values, 2_000),
            Ok(vec![1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
        );
        assert_eq!(
            downsample_series(&timestamps, &values, 0, 8_000, 2_000, "mean"),
            Ok(vec![1.5, 3.5, 5.5, 7.5])
        );
        assert_eq!(
            upsample_series_linear(&timestamps, &values, 0, 3_000, 1_000, 1_000),
            Ok(vec![1.0, 2.0, 3.0])
        );
        let stats = descriptive_stats_series(&timestamps, &values).unwrap();
        assert_eq!(stats.len(), 8);
        assert_eq!(stats[0], 8.0);
        assert_eq!(stats[4], 4.5);
        let rolling_std = rolling_std_series(&timestamps, &values, 2_000).unwrap();
        assert_eq!(rolling_std.len(), 8);
        assert_eq!(rolling_std[0], 0.0);
        let autocorrelation = autocorrelation_series(&timestamps, &values, 2).unwrap();
        assert_eq!(autocorrelation.len(), 3);
        assert_eq!(autocorrelation[0], 1.0);
        assert_eq!(
            partial_autocorrelation_series(&timestamps, &values, 2).map(|pacf| pacf.len()),
            Ok(3)
        );
        // ADF needs a non-perfect-fit series (the literal series from
        // `adf_matches_statsmodels_for_each_regression`).
        let adf_values: Vec<f64> = vec![
            3.1, 3.4, 3.2, 3.9, 4.2, 4.0, 4.6, 4.4, 5.1, 5.0, 5.6, 5.4, 6.0, 5.8, 6.1, 6.4, 6.2,
            6.9, 7.1, 6.8, 7.4, 7.2, 7.8, 8.0, 7.7, 8.3, 8.1, 8.6, 8.4, 9.0,
        ];
        let adf_timestamps: Vec<i64> = (0..adf_values.len() as i64).map(|i| i * 1_000).collect();
        let adf = augmented_dickey_fuller_series(&adf_timestamps, &adf_values, 0, "c").unwrap();
        assert_eq!(adf.len(), 5);
        assert!(adf.iter().all(|value| value.is_finite()));
        // Period 2 (even): trend length 8 - 3 + 1 = 6, so the flat
        // output is seasonal (8) + trend (6) + resid (6).
        assert_eq!(
            seasonal_decompose_series(&timestamps, &values, 2, "additive").map(|flat| flat.len()),
            Ok(20)
        );
        assert_eq!(
            lag_features_series(&timestamps, &values, 2),
            Ok(vec![
                2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0, 5.0, 7.0, 6.0
            ])
        );
        assert_eq!(
            differenced_series(&timestamps, &values, 1),
            Ok(vec![1.0; 7])
        );
        assert_eq!(
            rolling_features_series(&timestamps, &values, 2_000).map(|rows| rows.len()),
            Ok(56)
        );
        let fft = dominant_fft_series(&timestamps, &values).unwrap();
        assert_eq!(fft.len(), 4);
        assert_eq!(fft[0], 8.0);
        assert_eq!(fft[2], 1.0);
        let selection = feature_selection_series(
            &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0],
            &[1.0, 2.0, 3.0, 4.0],
            2,
            "pearson",
        )
        .unwrap();
        assert_close_slice(
            &selection,
            &[1.0, 1.0, 0.0, 1.0],
            1e-12,
            "feature selection",
        );
        // Forecast wrappers flatten `[forecasts (2), mae, rmse, mape]`;
        // on the linear series every model continues `[9, 10]` except
        // SES (flat level 8) and seasonal-naive (repeats `[7, 8]`).
        let seasonal_naive = seasonal_naive_forecast_series(&timestamps, &values, 2, 2).unwrap();
        assert_eq!(&seasonal_naive[..2], &[7.0, 8.0]);
        let ses = simple_exponential_smoothing_forecast_series(&timestamps, &values, 2).unwrap();
        assert_eq!(&ses[..2], &[8.0, 8.0]);
        let holt = holt_forecast_series(&timestamps, &values, 2).unwrap();
        assert_eq!(&holt[..2], &[9.0, 10.0]);
        let holt_winters =
            holt_winters_forecast_series(&timestamps, &values, 2, 2, "additive").unwrap();
        assert_eq!(&holt_winters[..2], &[9.0, 10.0]);
        let ar = ar_forecast_series(&timestamps, &values, 1, 2).unwrap();
        assert_eq!(&ar[..2], &[9.0, 10.0]);
        for flat in [&seasonal_naive, &ses, &holt, &holt_winters, &ar] {
            assert_eq!(flat.len(), 5);
            assert!(flat.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn private_helper_guards_reject_invalid_invariants() {
        // Direct invariants the public boundary normally prevents by
        // validation; the helpers still reject them rather than panic
        // or emit non-finite results (coverage-audit triage).
        assert_eq!(
            min_value(&[f64::INFINITY, f64::INFINITY]),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            max_value(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            compute_population_moments(&[]),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            aggregate_slice(&[], Aggregation::Mean, 10, 20),
            Err(SeriesError::EmptyWindow {
                start_ms: 10,
                end_ms: 20
            })
        );
        assert_eq!(
            autocovariance_sums_fft(&[], 0),
            Err(SeriesError::ArithmeticOverflow)
        );
        assert_eq!(
            autocovariance_sums_fft(&[1.0, 2.0], 2),
            Err(SeriesError::ArithmeticOverflow)
        );
        assert_eq!(
            fft_pow2(&mut [], false),
            Err(SeriesError::ArithmeticOverflow)
        );
        assert_eq!(
            fft_pow2(&mut [Complex::ZERO; 3], false),
            Err(SeriesError::ArithmeticOverflow)
        );
        assert!(matches!(
            fft_power_spectrum(&[]),
            Err(SeriesError::EmptyInput)
        ));
        assert_eq!(
            compute_training_metrics(&[1.0], &[1.0, 2.0], 0),
            Err(SeriesError::ArithmeticOverflow)
        );
        assert_eq!(
            holt_initial_state(&[42.0]),
            Err(SeriesError::InsufficientSamples {
                required: 2,
                actual: 1
            })
        );
        let objective = |_: &[f64]| 7.0;
        assert_eq!(nelder_mead(&objective, &[], 1.0, 10), (Vec::new(), 7.0));
        // A collecting runner whose core prediction overflows
        // propagates the core error instead of emitting infinities.
        assert_eq!(
            holt_run(&[1.0, 2.0], 0.5, 0.5, 1e308, 1e308),
            Err(SeriesError::NonFiniteResult)
        );
        // Window helpers reject centred values that overflow when the
        // caller-supplied scale is inconsistent with the window (the
        // production caller derives the scale from the window itself,
        // which keeps every centred value in [-2, 2]).
        let params = WindowCentredParams {
            shift: 0.0,
            scale: f64::from_bits(1),
            mean_scaled: 0.0,
            sum: 0.0,
            min: 0.0,
            max: 0.0,
        };
        assert_eq!(
            rolling_window_std_and_autocorrelation(&[1.0, 2.0], &params),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            rolling_window_slope(&[0, 1_000], &[1.0, 2.0], &params),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn special_functions_handle_extreme_arguments() {
        assert_eq!(gamma_q_half(f64::INFINITY), 0.0);
        assert!(normal_cdf(f64::NAN).is_nan());
        // MacKinnon bounds: beyond the response-surface range the
        // p-value saturates at exactly 1 / 0 (statsmodels behaviour).
        let tables = mackinnon_tables(AdfRegression::Constant);
        assert_eq!(mackinnon_p_value(tables.upper_bound + 1.0, &tables), 1.0);
        assert_eq!(mackinnon_p_value(tables.lower_bound - 1.0, &tables), 0.0);
    }

    #[test]
    fn pacf_rejects_singular_perfectly_alternating_series() {
        // [0, 1, 0, 1, ...] is exactly predictable at lag 1, so the
        // Levinson-Durbin residual variance sigma is exactly zero and
        // the lag-2 recursion would divide by it.
        let timestamps: Vec<i64> = (0..6).map(|i| i * 1_000).collect();
        assert_eq!(
            compute_partial_autocorrelation(&timestamps, &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0], 2),
            Err(SeriesError::SingularDesign)
        );
    }

    #[test]
    fn least_squares_qr_rejects_non_finite_response_energy() {
        // The design column is tame, but the response squares overflow
        // f64: the QR sweep must error before rotating infinities.
        let mut augmented = vec![1.0, 1e200, 1.0, 1e200];
        assert_eq!(
            least_squares_qr(&mut augmented, 2, 1, false),
            Err(SeriesError::NonFiniteResult)
        );
        // Reflector overflow: a single 1.2e154 entry squares to a
        // finite 1.44e308 (passing the column-norm check), but the
        // reflector's first entry doubles to 2.4e154, whose square
        // overflows.
        let mut augmented = vec![1.2e154, 0.0, 0.0, 0.0];
        assert_eq!(
            least_squares_qr(&mut augmented, 2, 1, false),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn seasonal_multiplicative_rejects_underflowed_trend_and_seasonal() {
        let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        // The smallest positive subnormal: every weighted trend term
        // (0.25 / 0.5 * 5e-324) underflows to 0.0, so the trend is a
        // genuine zero divisor for the detrending ratio.
        let tiny = f64::from_bits(1);
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &[tiny; 8], 2, "multiplicative"),
            Err(SeriesError::ZeroDivisor)
        );
        // Alternating subnormal / huge values: the trend stays huge
        // and finite, but the tiny phase's detrended ratios underflow
        // to an exactly zero seasonal index, which the residual
        // division must reject.
        let alternating: Vec<f64> = (0..8)
            .map(|i| if i % 2 == 0 { tiny } else { 1e308 })
            .collect();
        assert_eq!(
            compute_seasonal_decomposition(&timestamps, &alternating, 2, "multiplicative"),
            Err(SeriesError::ZeroDivisor)
        );
    }

    #[test]
    fn holt_winters_initial_state_rejects_zero_base_and_zero_seasonal_mean() {
        // Period 2, means 2 then 10: trend 4, level -4, so the first
        // trend base (level + trend) is exactly 0.
        assert_eq!(
            holt_winters_initial_state(&[2.0, 2.0, 10.0, 10.0], 2, SeasonalModel::Multiplicative),
            Err(SeriesError::ZeroDivisor)
        );
        // Period 2, means 3 then 39: bases -6 and 12 give seasonal
        // indices -1/3 and +1/3, whose mean is exactly 0.
        assert_eq!(
            holt_winters_initial_state(&[2.0, 4.0, 39.0, 39.0], 2, SeasonalModel::Multiplicative),
            Err(SeriesError::ZeroDivisor)
        );
    }

    #[test]
    fn streaming_sse_objectives_return_infinity_for_extreme_states() {
        // Opposite-extreme states make the SSE error / total overflow
        // (or the core prediction itself non-finite); every failure
        // mode maps to +infinity so Nelder-Mead simply avoids the point.
        assert_eq!(
            holt_sse(&[1e308, -1e308, 1e308], 0.5, 0.5, 0.0, 0.0),
            f64::INFINITY
        );
        assert_eq!(
            holt_sse(&[1e308, 1e308], 0.5, 0.5, -1e308, 0.0),
            f64::INFINITY
        );
        // Alpha 0 keeps the level at -1e308 through the first
        // observation, so the second error (-1e308 - 1e308) itself
        // overflows to a non-finite error term.
        assert_eq!(
            holt_sse(&[0.0, 1e308], 0.0, 0.0, -1e308, 0.0),
            f64::INFINITY
        );
        assert_eq!(holt_sse(&[1.0, 2.0], 0.5, 0.5, 1e308, 1e308), f64::INFINITY);
        let initial = HoltWintersInitialState {
            level: -1e308,
            trend: 0.0,
            seasonal: vec![1.0, 1.0],
        };
        let mut scratch = vec![0.0; 2];
        assert_eq!(
            holt_winters_sse(
                &[1e308, 1e308, 1e308, 1e308],
                2,
                SeasonalModel::Additive,
                0.5,
                0.5,
                0.5,
                &initial,
                &mut scratch
            ),
            f64::INFINITY
        );
    }

    #[test]
    fn holt_winters_multiplicative_rejects_nonpositive_base_in_run() {
        // Growing then repeating pattern: the initial trend line
        // crosses zero inside the run, leaving the positive
        // multiplicative domain (`NonFiniteResult`, not a forecast).
        let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        assert_eq!(
            compute_holt_winters_forecast(
                &timestamps,
                &[1.0, 2.0, 10.0, 20.0, 1.0, 2.0, 10.0, 20.0],
                2,
                2,
                "multiplicative"
            ),
            Err(SeriesError::NonFiniteResult)
        );
    }
}

#[cfg(test)]
mod wasm_tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;

    #[wasm_bindgen_test]
    fn crate_version_is_exposed_to_wasm() {
        assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
    }

    #[wasm_bindgen_test]
    fn placeholder_summary_end_to_end() {
        let timestamps = [1_700_000_000_000_i64, 1_700_000_001_000, 1_700_000_002_000];
        let values = [1.0, 2.0, 3.0];
        let summary = placeholder_summary(&timestamps, &values, "summary")
            .unwrap_or_else(|err| panic!("expected Ok summary, got {err:?}"));
        assert_eq!(
            summary,
            "count=3;start_ms=1700000000000;end_ms=1700000002000;\
             mean=2.000000;min=1.000000;max=3.000000"
        );
        let mean = placeholder_summary(&timestamps, &values, "mean")
            .unwrap_or_else(|err| panic!("expected Ok mean, got {err:?}"));
        assert_eq!(mean, "mean=2.000000");
        let default = placeholder_summary(&timestamps, &values, "")
            .unwrap_or_else(|err| panic!("expected Ok default, got {err:?}"));
        assert_eq!(default, summary);
    }

    #[wasm_bindgen_test]
    fn placeholder_summary_errors_are_returned_not_thrown_panics() {
        // Each failure must come back as Err(JsValue), so a JS caller can
        // catch it and keep running (verified in the Node example).
        for (timestamps, values, options) in [
            (&[][..], &[1.0][..], "summary"),
            (&[1_i64, 2][..], &[1.0][..], "summary"),
            (&[1_i64, 1][..], &[1.0, 2.0][..], "summary"),
            (&[1_i64, 2][..], &[1.0, f64::NAN][..], "summary"),
            (&[1_i64, 2][..], &[1.0, 2.0][..], "median"),
        ] {
            let error = placeholder_summary(timestamps, values, options).unwrap_err();
            assert!(error.as_string().is_some(), "error should be a message");
        }
    }

    #[wasm_bindgen_test]
    fn boundary_errors_carry_stable_codes() {
        // The thrown JS value is `[CODE] <message>`: the code is the
        // stable branchable prefix, the prose follows verbatim.
        let empty = placeholder_summary(&[], &[], "summary")
            .unwrap_err()
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
        assert_eq!(
            empty,
            "[EMPTY_INPUT] empty input: at least one sample is required"
        );
        let duplicate = rolling_mean_series(&[1_000, 1_000], &[1.0, 2.0], 1_000)
            .unwrap_err()
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
        assert!(
            duplicate.starts_with("[DUPLICATE_TIMESTAMP] duplicate timestamp 1000"),
            "unexpected duplicate-timestamp error: {duplicate}"
        );
        let constant = descriptive_stats_series(&[0, 1_000, 2_000], &[5.0, 5.0, 5.0])
            .unwrap_err()
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
        assert!(
            constant.starts_with("[ZERO_VARIANCE] zero variance"),
            "unexpected zero-variance error: {constant}"
        );
    }

    #[wasm_bindgen_test]
    fn placeholder_mean_accepts_owned_vec() {
        assert_eq!(placeholder_mean(vec![1.0, 2.0, 3.0, 4.0]), Ok(2.5));
        assert!(placeholder_mean(Vec::new()).is_err());
        assert!(placeholder_mean(vec![f64::INFINITY]).is_err());
    }

    #[wasm_bindgen_test]
    fn placeholder_count_in_window_is_half_open() {
        let timestamps = [0_i64, 1_000, 2_000, 3_000];
        assert_eq!(
            placeholder_count_in_window(&timestamps, 1_000, 3_000),
            Ok(2)
        );
        assert!(placeholder_count_in_window(&timestamps, 3_000, 3_000).is_err());
        assert!(placeholder_count_in_window(&[], 0, 1).is_err());
    }

    #[wasm_bindgen_test]
    fn data_contract_exports_end_to_end() {
        let timestamps = [0_i64, 1_000, 2_000, 10_000];
        let values = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(largest_gap_ms(&timestamps), Ok(8_000));
        assert_eq!(count_gaps_over_ms(&timestamps, 1_000), Ok(1));
        assert_eq!(
            rolling_mean_series(&timestamps, &values, 2_000),
            Ok(vec![1.0, 1.5, 2.5, 4.0])
        );
        // Buckets [0,1000), [1000,2000), [2000,3000) over the dense part.
        assert_eq!(
            downsample_series(&timestamps, &values, 0, 3_000, 1_000, "mean"),
            Ok(vec![1.0, 2.0, 3.0])
        );
        // Explicit interpolation between the first two samples only.
        assert_eq!(
            upsample_series_linear(&[0, 2_000], &[0.0, 4.0], 0, 2_001, 1_000, 2_000),
            Ok(vec![0.0, 2.0, 4.0])
        );
    }

    #[wasm_bindgen_test]
    fn data_contract_errors_are_returned_not_panics() {
        let timestamps = [0_i64, 1_000, 3_000];
        let values = [1.0, 2.0, 4.0];
        for error in [
            largest_gap_ms(&[]).unwrap_err(),
            largest_gap_ms(&[1, 1]).unwrap_err(),
            count_gaps_over_ms(&timestamps, -1).unwrap_err(),
            rolling_mean_series(&timestamps, &values, 0).unwrap_err(),
            // Empty bucket [1000, 2000) is inside this range? No:
            // samples at 1000 fill it; use a range with an empty bucket.
            downsample_series(&[0, 3_000], &[1.0, 4.0], 0, 4_000, 1_000, "mean").unwrap_err(),
            downsample_series(&timestamps, &values, 0, 3_000, 1_000, "").unwrap_err(),
            downsample_series(&timestamps, &values, 0, 3_000, 0, "mean").unwrap_err(),
            // Extrapolation before the first sample.
            upsample_series_linear(&timestamps, &values, -1_000, 1_000, 500, 5_000).unwrap_err(),
            // Bridging the 2000 ms gap with max_gap_ms = 1000.
            upsample_series_linear(&timestamps, &values, 1_000, 3_001, 1_000, 1_000).unwrap_err(),
        ] {
            assert!(error.as_string().is_some(), "error should be a message");
        }
    }

    #[wasm_bindgen_test]
    fn analytics_exports_end_to_end() {
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        // [count, sum, min, max, mean, std, skew, kurtosis_excess];
        // for 1..=10 skew is 0 by symmetry.
        let stats = descriptive_stats_series(&timestamps, &values)
            .unwrap_or_else(|err| panic!("descriptive stats failed: {err:?}"));
        assert_eq!(&stats[..5], &[10.0, 55.0, 1.0, 10.0, 5.5]);
        assert!(stats[5].is_finite() && stats[6].abs() < 1e-12 && stats[7].is_finite());
        assert_eq!(
            rolling_std_series(&timestamps[..4], &values[..4], 2_000),
            Ok(vec![0.0, 0.5, 0.5, 0.5])
        );
        let acf = autocorrelation_series(&timestamps, &values, 2)
            .unwrap_or_else(|err| panic!("acf failed: {err:?}"));
        assert_eq!(acf[0], 1.0);
        assert!((acf[1] - 0.7).abs() < 1e-12);
        let pacf = partial_autocorrelation_series(&timestamps, &values, 1)
            .unwrap_or_else(|err| panic!("pacf failed: {err:?}"));
        assert!((pacf[1] - 0.777_777_777_777_777_8).abs() < 1e-12);
        // (1..=10 is an arithmetic progression: a perfect ADF fit, so
        // use a zig-zag series here instead.)
        let adf_values = [2.0, 3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0];
        let adf = augmented_dickey_fuller_series(&timestamps, &adf_values, 0, "c")
            .unwrap_or_else(|err| panic!("adf failed: {err:?}"));
        assert_eq!(adf.len(), 5);
        assert!(adf.iter().all(|v| v.is_finite()));
        assert!(adf[1] >= 0.0 && adf[1] <= 1.0, "p-value in [0, 1]");
        // Flat layout: [seasonal (16), trend (12), resid (12)].
        let seasonal_values = [
            12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0,
            17.0, 21.0,
        ];
        let seasonal_timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let decomposed =
            seasonal_decompose_series(&seasonal_timestamps, &seasonal_values, 4, "additive")
                .unwrap_or_else(|err| panic!("seasonal decompose failed: {err:?}"));
        assert_eq!(decomposed.len(), 16 + 12 + 12);
        assert_eq!(decomposed[16], 14.875);
        assert!(decomposed.iter().all(|v| v.is_finite()));
    }

    #[wasm_bindgen_test]
    fn analytics_errors_are_returned_not_panics() {
        let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        let constant = [5.0_f64; 10];
        for error in [
            descriptive_stats_series(&timestamps, &constant).unwrap_err(),
            rolling_std_series(&timestamps, &values, 0).unwrap_err(),
            autocorrelation_series(&timestamps, &values, 10).unwrap_err(),
            autocorrelation_series(&timestamps, &constant, 1).unwrap_err(),
            partial_autocorrelation_series(&timestamps, &values, 6).unwrap_err(),
            augmented_dickey_fuller_series(&timestamps, &values, 0, "C").unwrap_err(),
            augmented_dickey_fuller_series(&timestamps, &values, 4, "c").unwrap_err(),
            seasonal_decompose_series(&timestamps, &values, 6, "additive").unwrap_err(),
            seasonal_decompose_series(&timestamps, &values, 2, "geometric").unwrap_err(),
        ] {
            assert!(error.as_string().is_some(), "error should be a message");
        }
        // Multiplicative decomposition of a zero-containing series
        // must error (the constant series above is positive, so it is
        // not used for this check).
        let mut with_zero = values.clone();
        with_zero[3] = 0.0;
        assert!(seasonal_decompose_series(&timestamps, &with_zero, 2, "multiplicative").is_err());
        assert_eq!(
            autocorrelation_series(&timestamps, &values, 0),
            Ok(vec![1.0])
        );
    }

    #[wasm_bindgen_test]
    fn feature_exports_end_to_end() {
        let timestamps = [0_i64, 1_000, 2_000, 3_000];
        let values = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(
            lag_features_series(&timestamps, &values, 2),
            Ok(vec![20.0, 10.0, 30.0, 20.0])
        );
        assert_eq!(
            differenced_series(&timestamps, &values, 1),
            Ok(vec![10.0, 10.0, 10.0])
        );
        // First rolling row is its anchor alone: [x, 0, x, x, x, 0, 0].
        let rolling = rolling_features_series(&timestamps, &values, 2_000)
            .unwrap_or_else(|err| panic!("rolling features failed: {err:?}"));
        assert_eq!(rolling.len(), 28);
        assert_eq!(&rolling[..7], &[10.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0]);
        // Period-4 cosine: [period, power, bin, frequency] = [4, 64, 4, 0.25].
        let cos_ts: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let mut cosine = Vec::with_capacity(16);
        for _ in 0..4 {
            cosine.extend([1.0, 0.0, -1.0, 0.0]);
        }
        let dominant = dominant_fft_series(&cos_ts, &cosine)
            .unwrap_or_else(|err| panic!("dominant fft failed: {err:?}"));
        assert_eq!(dominant[0], 4.0);
        assert!((dominant[1] - 64.0).abs() < 1e-9);
        assert_eq!(dominant[2], 4.0);
        assert_eq!(dominant[3], 0.25);
        // Selection: [scores (3), ranking (3)] flat layout.
        let features = [
            1.1, 6.2, 2.0, 2.0, 4.9, 5.0, 2.9, 4.1, 1.0, 4.2, 2.8, 6.0, 4.8, 2.1, 3.0, 6.1, 0.9,
            4.0,
        ];
        let target = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let selection = feature_selection_series(&features, &target, 3, "pearson")
            .unwrap_or_else(|err| panic!("feature selection failed: {err:?}"));
        assert_eq!(selection.len(), 6);
        assert!((selection[0] - 0.996_902_831_533_563_5).abs() < 1e-12);
        assert_eq!(&selection[3..], &[1.0, 0.0, 2.0]);
    }

    #[wasm_bindgen_test]
    fn prediction_exports_end_to_end() {
        let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=16).map(f64::from).collect();
        // Flat layout everywhere: [forecasts (horizon), mae, rmse, mape].
        let naive = seasonal_naive_forecast_series(&timestamps[..12], &values[..12], 4, 3)
            .unwrap_or_else(|err| panic!("seasonal naive failed: {err:?}"));
        assert_eq!(&naive[..3], &[9.0, 10.0, 11.0]);
        assert_eq!(naive.len(), 3 + 3);
        let ses = simple_exponential_smoothing_forecast_series(&timestamps[..8], &values[..8], 2)
            .unwrap_or_else(|err| panic!("ses failed: {err:?}"));
        assert_eq!(ses.len(), 2 + 3);
        assert!(ses.iter().all(|v| v.is_finite()));
        let holt = holt_forecast_series(&timestamps[..12], &values[..12], 3)
            .unwrap_or_else(|err| panic!("holt failed: {err:?}"));
        assert!((holt[0] - 13.0).abs() < 1e-6, "holt forecast: {}", holt[0]);
        assert_eq!(holt.len(), 3 + 3);
        let seasonal = [-3.0, -1.0, 1.0, 3.0];
        let hw_values: Vec<f64> = (0..16).map(|t| 20.0 + t as f64 + seasonal[t % 4]).collect();
        let hw = holt_winters_forecast_series(&timestamps, &hw_values, 4, 2, "additive")
            .unwrap_or_else(|err| panic!("holt-winters failed: {err:?}"));
        assert!((hw[0] - 33.0).abs() < 1e-6, "hw forecast: {}", hw[0]);
        let ar = ar_forecast_series(
            &timestamps[..10],
            &[3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0],
            2,
            2,
        )
        .unwrap_or_else(|err| panic!("ar failed: {err:?}"));
        assert!(
            (ar[0] - 12.152_380_952_380_953).abs() < 1e-9,
            "ar forecast: {}",
            ar[0]
        );
        assert_eq!(ar.len(), 2 + 3);
    }

    #[wasm_bindgen_test]
    fn prediction_errors_are_returned_not_panics() {
        let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
        let values: Vec<f64> = (1..=8).map(f64::from).collect();
        for error in [
            seasonal_naive_forecast_series(&timestamps, &values, 0, 1).unwrap_err(),
            seasonal_naive_forecast_series(&timestamps, &values, 2, 0).unwrap_err(),
            simple_exponential_smoothing_forecast_series(&timestamps[..1], &values[..1], 1)
                .unwrap_err(),
            holt_forecast_series(&timestamps, &values, 0).unwrap_err(),
            holt_winters_forecast_series(&timestamps, &values, 9, 1, "additive").unwrap_err(),
            holt_winters_forecast_series(&timestamps, &values, 2, 1, "geometric").unwrap_err(),
            ar_forecast_series(&timestamps, &values, 0, 1).unwrap_err(),
            ar_forecast_series(&timestamps, &values, 2, 0).unwrap_err(),
        ] {
            assert!(error.as_string().is_some(), "error should be a message");
        }
        let mut with_zero = values.clone();
        with_zero[2] = 0.0;
        assert!(
            holt_winters_forecast_series(&timestamps, &with_zero, 2, 1, "multiplicative").is_err()
        );
        // Regression: order = u32::MAX overflowed `order + 1` in a
        // 32-bit `usize` on this target and surfaced as a misleading
        // ArithmeticOverflow; it must be the same domain error as
        // every smaller oversized order (and as on 64-bit native).
        let error = ar_forecast_series(&timestamps, &values, u32::MAX, 1).unwrap_err();
        let message = error
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
        assert!(
            message.starts_with("[INSUFFICIENT_OBSERVATIONS] insufficient observations"),
            "unexpected AR oversized-order error: {message}"
        );
    }

    #[wasm_bindgen_test]
    fn feature_errors_are_returned_not_panics() {
        let timestamps = [0_i64, 1_000, 2_000];
        let values = [1.0, 2.0, 3.0];
        for error in [
            lag_features_series(&timestamps, &values, 0).unwrap_err(),
            lag_features_series(&timestamps, &values, 3).unwrap_err(),
            differenced_series(&timestamps, &values, 0).unwrap_err(),
            rolling_features_series(&timestamps, &values, 0).unwrap_err(),
            dominant_fft_series(&timestamps, &[5.0, 5.0, 5.0]).unwrap_err(),
            feature_selection_series(&[1.0, 2.0], &values, 1, "kendall").unwrap_err(),
            feature_selection_series(&[1.0, 2.0], &values, 2, "pearson").unwrap_err(),
        ] {
            assert!(error.as_string().is_some(), "error should be a message");
        }
    }

    /// Local scale/timing report for the quadratic-cost exports.
    ///
    /// Ignored by default (owner non-goal: no CI bench service); run
    /// manually with `cargo test --release --locked scale_timing_report
    /// -- --ignored --nocapture` and read the printed timings. The
    /// documented limits in `docs/api-reference.md` are calibrated
    /// from this report, so re-run it after changing a budget.
    #[test]
    #[ignore = "local scale timing report; run manually with --ignored --nocapture"]
    fn scale_timing_report() {
        use std::time::Instant;

        fn series(n: usize) -> (Vec<i64>, Vec<f64>) {
            let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
            let values: Vec<f64> = (0..n)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let t = i as f64;
                    10.0 + (t * 0.017).sin() + ((i % 97) as f64) * 0.01 + (i % 7) as f64 * 0.001
                })
                .collect();
            (timestamps, values)
        }
        fn report<T: fmt::Debug>(label: &str, run: impl FnOnce() -> Result<T, SeriesError>) {
            let start = Instant::now();
            let outcome = run();
            let elapsed = start.elapsed();
            match outcome {
                Ok(_) => eprintln!("scale_timing {label}: OK in {elapsed:?}"),
                Err(error) => eprintln!("scale_timing {label}: ERR {error} in {elapsed:?}"),
            }
        }

        for n in [1_000_usize, 8_000, 100_007, 262_144] {
            let (timestamps, values) = series(n);
            report(&format!("dominant_fft_series n={n}"), || {
                compute_dominant_fft(&timestamps, &values)
            });
        }
        let (timestamps, values) = series(4_000);
        report("rolling_features_series n=4000 full-length window", || {
            compute_rolling_features(&timestamps, &values, i64::MAX / 2)
        });
        let (timestamps, values) = series(100_000);
        report(
            "rolling_features_series n=100000 window=100 samples (16M budget)",
            || compute_rolling_features(&timestamps, &values, 100_000),
        );
        for rows in [1_600_usize, 4_000] {
            let (_, target) = series(rows);
            let mut features = Vec::with_capacity(rows * 2);
            for i in 0..rows {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f64;
                features.push((t * 0.031).sin() + t * 0.000_1);
                features.push(((i % 89) as f64) * 0.02 + (t * 0.007).cos());
            }
            report(
                &format!("feature_selection_series mutual_info rows={rows} cols=2"),
                || compute_feature_selection(&features, &target, 2, "mutual_info"),
            );
        }
        for n in [444_usize, 2_000, 5_000] {
            let (timestamps, values) = series(n);
            report(&format!("ses_forecast n={n}"), || {
                compute_simple_exponential_smoothing_forecast(&timestamps, &values, 4)
                    .map(|r| r.forecasts.len())
            });
            report(&format!("holt_forecast n={n}"), || {
                compute_holt_forecast(&timestamps, &values, 4).map(|r| r.forecasts.len())
            });
            report(&format!("holt_winters_forecast n={n} period=12"), || {
                compute_holt_winters_forecast(&timestamps, &values, 12, 4, "additive")
                    .map(|r| r.forecasts.len())
            });
        }
        // Rolling mean/std share the 16M window-sample budget.
        let (timestamps, values) = series(4_000);
        report("rolling_mean_series n=4000 full-length window", || {
            compute_rolling_mean(&timestamps, &values, i64::MAX / 2)
        });
        report("rolling_std_series n=4000 full-length window", || {
            compute_rolling_std(&timestamps, &values, i64::MAX / 2)
        });
        let (timestamps, values) = series(100_000);
        report(
            "rolling_mean_series n=100000 window=100 samples (16M budget)",
            || compute_rolling_mean(&timestamps, &values, 100_000),
        );
        report(
            "rolling_std_series n=100000 window=100 samples (16M budget)",
            || compute_rolling_std(&timestamps, &values, 100_000),
        );
        // ACF/PACF: direct visits exceed 40M, so the FFT
        // autocovariance path runs (PACF also fits Levinson).
        report(
            "autocorrelation_series n=100000 lag=1000 (FFT path)",
            || compute_autocorrelation(&timestamps, &values, 1_000).map(|r| r.len()),
        );
        report(
            "partial_autocorrelation_series n=100000 lag=1000 (FFT path)",
            || compute_partial_autocorrelation(&timestamps, &values, 1_000).map(|r| r.len()),
        );
        // Seasonal trend filter near its visit budget.
        let (timestamps, values) = series(20_000);
        report("seasonal_decompose_series n=20000 period=1000", || {
            compute_seasonal_decomposition(&timestamps, &values, 1_000, "additive")
                .map(|r| r.trend.len())
        });
        // ADF/AR QR: one within-budget fit each, plus the
        // over-budget shapes rejecting in pre-check time.
        let (timestamps, values) = series(2_000);
        report(
            "augmented_dickey_fuller_series n=2000 lag=100 (QR in budget)",
            || {
                compute_augmented_dickey_fuller(&timestamps, &values, 100, "c")
                    .map(|r| r.observations)
            },
        );
        let (timestamps, values) = series(1_201);
        report(
            "augmented_dickey_fuller_series n=1201 lag=200 (QR over budget)",
            || {
                compute_augmented_dickey_fuller(&timestamps, &values, 200, "c")
                    .map(|r| r.observations)
            },
        );
        let (timestamps, values) = series(1_200);
        report(
            "ar_forecast_series n=1200 order=100 horizon=100 (QR in budget)",
            || compute_ar_forecast(&timestamps, &values, 100, 100).map(|r| r.forecasts.len()),
        );
        let (timestamps, values) = series(300);
        report(
            "ar_forecast_series n=300 order=100 horizon=1000000 (over budget)",
            || compute_ar_forecast(&timestamps, &values, 100, 1_000_000).map(|r| r.forecasts.len()),
        );
    }
}
