# Core time-series data contract

This document is the normative data contract for `time-series-wasm-v3`.
Every exported function — the original placeholder exports, the
contract primitives (`largest_gap_ms`, `count_gaps_over_ms`,
`rolling_mean_series`, `downsample_series`, `upsample_series_linear`),
the analytics exports (descriptive statistics, rolling std,
ACF/PACF, ADF, seasonal decomposition; §10.1), the feature
exports (lag features, rolling features, differencing, dominant FFT,
feature selection; §10.2), and the prediction exports (seasonal-naive,
simple exponential smoothing, Holt linear trend, Holt-Winters, AR(p);
§10.3) — implements exactly
the rules below, on the same validation instead of inventing its own. The
rules are implemented in the `src/*.rs` modules behind `src/lib.rs`
(canonical validation in `src/validation.rs`:
`validate_series` / `validate_timestamps` / `validate_window`) and
exercised by the native and `#[wasm_bindgen_test]` suites; the static
checks in `verification/test_data_contract.py` pin this document to the
code and to the Node example.

Chosen following the `timeseries-analysis` skill (see
`docs/project-skills.md`): explicit UTC axis, half-open windows,
deterministic gap/duplicate handling, pure per-window aggregation,
resampling that states aggregate-vs-interpolate, edge-case tests for
empty/single/all-equal/large-gap inputs, finite outputs, and
division-by-zero guards.

## 1. Time axis

- Timestamps are **UTC epoch milliseconds** as `i64`. There is no
  timezone, calendar, DST, leap-second, or string-date handling:
  durations are plain millisecond differences (`t1 - t0`), and a
  "day" is exactly `86_400_000` ms if a caller chooses one — never a
  calendar operation.
- Negative values (before 1970-01-01T00:00:00Z) are valid epoch-ms;
  ordering is ordinary integer ordering.
- **No frequency/cadence is inferred** from the data. Anything that
  needs a spacing (bucket width, grid step, rolling length, gap
  threshold) takes it as an explicit argument.
- In JavaScript, `i64` epoch-ms crosses the boundary as `bigint`
  (`1700000000000n`, `bigint[]`, or `BigInt64Array`). Plain JS numbers
  throw before entering WASM; that is intentional, because epoch-ms
  values exceed the exactly-representable integer range of `number`.

## 2. Input shape

A series is two flat, equal-length arrays:

| Input | Rust | JS |
| --- | --- | --- |
| timestamps | `&[i64]` | `BigInt64Array \| bigint[]` |
| values | `&[f64]` (or owned `Vec<f64>` for `placeholder_mean`) | `Float64Array \| number[]` |
| options / aggregation | `&str` | `string` |
| scalar bounds/durations | `i64` | `bigint` |

`wasm-bindgen` copies slices into WASM linear memory. Resampling
(`downsample_series`, `upsample_series_linear`) allocates one output
per bucket/grid point and rejects more than `MAX_RESAMPLED_POINTS`
(1,000,000) points *before* allocating, so an absurd range is a
catchable error rather than a memory abort (see §9). The
super-linear exports carry additional deterministic work budgets
(§9), also checked before their heavy computation, because a WASM
call cannot be cancelled once it starts.

## 3. Validation order and errors

Validation is deterministic. When several problems exist at once, the
first stage in this order determines the error:

1. **Series structure** — length mismatch, then empty input, then
   timestamp order (duplicate vs unsorted, §4), then finite values.
2. **Scalar parameters** — window bounds, bucket width, grid step,
   `max_gap_ms`, rolling window, gap threshold, aggregation string,
   lag/period counts, ADF regression string, seasonal model string,
   feature/difference lags, feature-matrix shape, selection method
   string, forecast horizon (`InvalidHorizon`/`TooManyForecasts`),
   AR order, and the §9 work budgets (`TooMuchWork`: FFT input size,
   rolling window samples, autocorrelation pair visits, PACF
   Levinson visits, seasonal filter visits, ADF/AR QR work,
   mutual-information pair visits, smoother-fit objective visits),
   each derived from already-validated shape/window counts before
   the computation it bounds. Domain errors that precede a budget
   in an individual export (lag/period/order domains, insufficient
   observations, design entries) keep their existing precedence;
   budgets sit after those checks and before the heavy computation.
3. **Per-window/range computation** — empty bucket/window, grid point
   out of range, gap too large to bridge, arithmetic overflow,
   non-finite result.

All failures are returned as `Result::Err` at the WASM boundary
(a catchable JS throw carrying a message with the offending index or
bounds), never as a panic/abort and never as a sentinel value such as
NaN. At the JS boundary the thrown string is `[<CODE>] <message>`:
`<CODE>` is the stable machine-readable code for the error variant
(single source `SeriesError::code()`; variant → code → remediation
table in `docs/api-reference.md` §1.1) and `<message>` is the human
text verbatim, so callers branch on the code while substring matching
on the prose keeps working. Internal types (`SeriesError`,
`Aggregation`, `ResampledSeries`, …) stay private and never appear in
the generated `.d.ts`.

## 4. Edge-case policy

| Case | Policy | Rationale |
| --- | --- | --- |
| Empty series (both arrays empty) | **Error** (`empty input`) in every operation, including counts and gap diagnostics. | There is nothing to measure; returning `0`/empty would disguise a missing series as a valid measurement. Callers who want empty-input semantics must check length explicitly upstream. |
| Length mismatch | **Error**, reported before emptiness/order/finiteness. | Pairing timestamps with values would otherwise be a guess. |
| Single point | **Valid.** Summary: `count=1`, mean=min=max=value, start=end=that timestamp. Rolling mean: `[value]`. Downsample: one bucket. `largest_gap_ms = 0`, `count_gaps_over_ms = 0`. Upsample: only a grid containing exactly that point (see §8.2). | A single observation is real data; only operations needing an interval are constrained. |
| Duplicate timestamps | **Error** (`duplicate timestamp … at index i`). No aggregation, averaging, first/last-wins, or deduplication is performed. | Two values at one instant are ambiguous; averaging them would invent a value never observed and hide a double-write upstream. Deduplicate explicitly before calling. |
| All-equal timestamps (length ≥ 2) | **Error** as a duplicate at index 1. | Same rule as duplicates; also guarantees no zero-duration division is ever reachable from validated input. |
| Unsorted input (a decrease) | **Error** (`timestamps must be strictly increasing (decrease …)`), distinct from duplicates. No silent sort or reorder. | Sorting silently would reorder the caller's data without them asking; sorting explicitly is a one-liner upstream. |
| Missing samples / gaps | **Not an error by themselves.** A gap is simply the absence of rows between two observed timestamps. Nothing is filled, forward-filled, or carried across a gap. Aggregation windows just contain fewer (possibly zero) samples — see §5–§8 for what each operation does then. | Missingness is a property of the window's contents, not of series validity. Invalidating the whole series would lose every good sample around a hole. |
| Large gaps | Reported, not filled and not fatal — except that interpolation refuses to bridge a gap larger than the caller's `max_gap_ms` (§8.2) and a downsample bucket inside a gap is an empty-bucket error (§8.1). `largest_gap_ms` / `count_gaps_over_ms` quantify gaps; the threshold comparison is strict (`gap > threshold`). | A large gap is exactly where invented data would be most misleading, so the bridging decision is pushed to an explicit parameter. |
| NaN / ±∞ values | **Error** with the offending index. NaN is *not* accepted as a missing-sample marker. | Missing samples are represented by absent timestamps (gaps). A NaN sentinel would either poison aggregates or be silently skipped by them — both are silent data invention/deletion. |
| Pre-epoch (negative) timestamps | **Valid**, ordered normally. | They are ordinary epoch-ms values. |
| Extreme `i64` bounds (e.g. `i64::MIN`/`MAX`) | Duration/bucket/grid arithmetic is done in `i128` and checked; a result that cannot fit the `i64` return type (e.g. the gap from `i64::MIN` to `i64::MAX`) is an `ArithmeticOverflow` error, never a wrap or saturation. | No silent integer truncation or wraparound in data paths. |
| Empty or reversed window (`start >= end`) | **Error** everywhere, including grids and buckets. | `[t, t)` is not a meaningful measurement window in this contract (see §11 for the mapping to library conventions). |
| Empty window inside a valid series | `count_in_window` returns `0` (counting is defined); mean/min/max/sum/count *aggregates* over it are **errors** (`empty window` / `empty bucket`), never NaN or 0-by-default. | `0` samples is a correct count but an undefined mean; conflating the two would leak NaN-or-zero ambiguity into every output. |
| Absurd resample size (> 1,000,000 buckets/points) | **Error** (`too many resampled points`) before allocating. | WASM linear-memory protection: a catchable error beats an abort. |
| Absurd work size for a super-linear export (§9 budgets) | **Error** (`TooMuchWork`, naming the export) before the heavy computation: FFT `n > 1,000,000`, rolling total window samples `> 16,000,000`, autocorrelation direct pair visits `> 40,000,000` on a series over the FFT input cap (otherwise FFT autocovariances), PACF Levinson visits `> 40,000,000`, seasonal filter visits `> 40,000,000`, ADF/AR QR (plus AR prediction) work `> 40,000,000`, mutual-information pair visits `> 40,000,000`, smoother-fit visits `> 40,000,000`. | WASM calls are synchronous/uncancellable: an unbounded quadratic call freezes the page for seconds-to-minutes, while a pre-check turns it into a catchable error the caller can handle by splitting/downsampling upstream. |

Two naming clarifications:

- `placeholder_summary`'s `end_ms` is the **last observed sample**
  (inclusive), retained for backward compatibility with the scaffold.
  It is *not* an exclusive window end. New code in this contract only
  uses `end` for exclusive bounds.
- `largest_gap_ms` returning `0` for a single point is a documented
  sentinel meaning "no inter-sample interval exists", distinguishable
  by the series length; it is not a claim that a zero-width gap was
  observed between samples.

## 5. Windows: half-open `[start, end)`

All partition/window operations use half-open intervals: **inclusive
start, exclusive end**.

- A sample exactly at `start_ms` is inside the window.
- A sample exactly at `end_ms` is outside — it belongs to the next
  window. Adjacent windows therefore partition the timeline with no
  overlap and no hole: every sample is in exactly one window.
- `start_ms >= end_ms` is an error (§4), including the zero-width case.

The single documented exception is the *trailing rolling window*
(§7), which is anchored at a sample and must include that anchor:
`(t - window_ms, t]` (open lower bound, closed anchor). It is not
used to partition time; §7 explains why the two shapes coexist.

## 6. Aggregation is pure per window

Aggregating a window (`count`, `sum`, `min`, `max`, `mean`) depends
only on the samples inside that window — never on neighbouring
samples, previous windows, or series-global state. Only the requested
aggregate is computed: for example `min` over `[1e308, 1e308]`
succeeds (result `1e308`) although the `sum`/`mean` of the same bucket
errors as non-finite. `count` is the one aggregate defined over an
empty window (§4); all others error on an empty window rather than
returning NaN.

## 7. Rolling rules

`rolling_mean_series(timestamps, values, window_ms)` returns one mean
per input sample (same length, aligned with the input timestamps):

- Window for sample `i` at time `t_i`: **`(t_i - window_ms, t_i]`** —
  samples strictly after `t_i - window_ms`, up to and including the
  anchor. A sample exactly `window_ms` before the anchor is excluded.
  The anchor is always in its own window, so the divisor is never
  zero (§9).
- The window is **time-based** (`window_ms` milliseconds), never
  count-based ("last N samples"). Samples on the far side of a large
  gap therefore never leak into a window they do not temporally
  belong to; across a gap ≥ `window_ms` a window contains only its
  anchor.
- `window_ms <= 0` is an error. Empty/duplicate/unsorted/non-finite
  input is an error (§4).
- Each window is aggregated purely from its own samples (no sliding
  subtraction), so a window whose sum overflows fails the **whole
  call** with a non-finite-result error: output is all finite values
  or no output. Cost is an O(n) two-pointer scan plus the total
  window sizes — correctness and determinism over streaming
  cleverness for this core primitive. All three trailing rolling
  exports (mean, std, features — §10.2) measure exactly that total
  with the same O(n) pre-scan and budget it at
  `MAX_ROLLING_WINDOW_SAMPLES` (16,000,000; §9) before any window is
  evaluated; the scan also replaces the per-anchor binary search in
  the computation loops without changing any window.

This is deliberately *not* pandas-style count-based rolling (§11).

## 8. Resampling rules

### 8.1 Downsample = aggregate (never interpolate)

`downsample_series(ts, values, start_ms, end_ms, bucket_ms,
aggregation)` partitions `[start_ms, end_ms)` into buckets
`[start + k·bucket_ms, start + (k+1)·bucket_ms)` (last bucket
truncated at `end_ms` if the range is not a multiple of `bucket_ms`),
each **labelled by its start**, and aggregates the observed samples
in each bucket:

- `aggregation` is explicit and case-sensitive (trimmed): `"mean"`,
  `"sum"`, `"min"`, `"max"`, or `"count"`. There is no empty-string
  default — the caller must state what downsampling means. Unknown
  strings error.
- The bucket origin is the explicit `start_ms` argument. No implicit
  epoch alignment, first-sample alignment, or inferred frequency.
- A boundary sample belongs to the bucket starting at that boundary
  (half-open rule, §5).
- If **any** bucket in range is empty — across a large gap, before the
  first sample, or after the last — the whole call errors with
  `EmptyBucket { index, start_ms, end_ms }`. No bucket is skipped
  (that would silently renumber later buckets) and none is emitted as
  NaN or invented (that would silently fabricate samples).

### 8.2 Upsample = interpolate only when explicitly requested

`upsample_series_linear(ts, values, grid_start_ms, grid_end_ms,
grid_step_ms, max_gap_ms)` is the **only** interpolating operation in
the crate. Calling it is the explicit request; no other function,
default, or option interpolates, fills, or extrapolates. Grid points
are `grid_start_ms + k·grid_step_ms < grid_end_ms` (half-open grid).

- **No extrapolation.** Any grid point outside `[first, last]` errors
  (`GridPointOutOfRange`). Points exactly at `first`/`last` are inside.
- A grid point exactly on a sample returns the **observed** value,
  unchanged.
- Between samples `t0 < t < t1`, linear interpolation uses weight
  `w = (t - t0) / (t1 - t0)` and the weighted form
  `v0·(1−w) + v1·w`. The weighted form keeps opposite-sign extremes
  finite (midpoint of `-1e308` and `1e308` is exactly `0`), where a
  difference form could overflow an intermediate. Constant intervals
  (`v0 == v1`) return the constant exactly. The zero-duration guard
  (`t1 == t0`) exists defensively even though validated timestamps
  make it unreachable (§9).
- **Large-gap gate.** If the bracketing gap `t1 − t0` exceeds
  `max_gap_ms`, the call errors (`GapTooLarge`) instead of bridging a
  hole the caller did not explicitly allow. `max_gap_ms = 0` permits
  only grid points landing exactly on samples; a large `max_gap_ms`
  is the caller's explicit decision to bridge. Negative `max_gap_ms`
  errors.
- Single-point series: only a grid containing exactly that one point
  succeeds (e.g. `[t, t+step)`); any further grid point is
  extrapolation and errors.
- Output is atomic: either every grid value is finite and returned,
  or the call errors and returns nothing. There is no partial series.

### 8.3 Never silently invent data

Downsampling aggregates, upsampling (only §8.2) interpolates between
observed endpoints, and everything else — summaries, counts, gap
diagnostics, rolling means — computes solely from observed samples.
No operation forward-fills, back-fills, zero-fills, repeats the last
value, or otherwise creates a sample at a timestamp where none was
observed, except for the explicitly requested linear interpolation
grid of §8.2.

## 9. Finite outputs, division by zero, overflow

- Input values must be finite (§4), so NaN/∞ can never enter an
  aggregate.
- Every sum is checked finite; an overflowing sum is an error
  (`non-finite result`), never an `inf` output. Means divide only via
  a guarded helper: a zero sample count is a `ZeroDivisor` error
  *before* any division happens, and a non-finite quotient is an
  error. Rolling windows always contain their anchor; empty buckets
  error before aggregating — so no division by zero is reachable, and
  the guard is in code, not just in prose.
- Interpolation is guarded against a zero bracketing duration
  (`ZeroDuration`), unreachable after validation but checked anyway,
  and its output is finite-checked (weighted form, §8.2).
- Integer durations (window lengths, bucket/grid counts, gap
  comparisons) are computed in `i128` from `i64` bounds and converted
  back with checked conversions. Gaps/counts returned to JS are
  checked through `u32` conversion. Nothing silently wraps, saturates,
  or truncates.

### Work budgets for super-linear exports

Nine exports/stages are super-linear in their input shape and are
bounded by deterministic work budgets checked from shape/window
counts *before* the heavy computation (`TooMuchWork { operation,
work, limit }`, validation stage 2 in §3). The budgets exist
because WASM calls run synchronously to completion — there is no
cancellation — so an unbounded quadratic call is a frozen tab, not
a slow answer. Budgets are work *units* in each operation's
natural counting, not wall-clock guesses, and are identical on
every platform. Where an algorithm change removes the quadratic
term instead of rejecting it (ACF/PACF autocovariances via FFT),
the budget still caps the path that replaces it:

| Export / stage | Work units | Limit (constant) |
| --- | --- | --- |
| `dominant_fft_series` | input samples `n` | 1,000,000 (`MAX_FFT_POINTS`) |
| `rolling_mean_series` / `rolling_std_series` / `rolling_features_series` | `sum_i window_size_i` over all anchors | 16,000,000 (`MAX_ROLLING_WINDOW_SAMPLES`) |
| `autocorrelation_series` (direct sums) | direct pair visits `sum_{k=0..max_lag} (n-k)` (lag-0 denominator pass included) | 40,000,000 (`MAX_AUTOCORRELATION_PAIR_VISITS`); above it, FFT autocovariances for `n <= MAX_FFT_POINTS`, else `TooMuchWork` |
| `partial_autocorrelation_series` (gamma sums) | direct pair visits `sum_{k=0..max_lag} (n-k)` | 40,000,000 (`MAX_AUTOCORRELATION_PAIR_VISITS`); FFT selection as ACF |
| `partial_autocorrelation_series` (Levinson-Durbin) | `max_lag * (max_lag - 1)` coefficient visits | 40,000,000 (`MAX_PACF_LEVINSON_VISITS`) |
| `seasonal_decompose_series` | `trend_count * filter_len` weighted filter visits | 40,000,000 (`MAX_SEASONAL_FILTER_VISITS`) |
| `augmented_dickey_fuller_series` (QR) | `observations * parameters^2` | 40,000,000 (`MAX_QR_WORK`), plus the 1,000,000-entry design cap |
| `ar_forecast_series` (QR + prediction) | `observations * parameters^2 + (observations + horizon) * order` | 40,000,000 (`MAX_QR_WORK`), plus design-entry and forecast-point caps |
| `feature_selection_series` with `"mutual_info"` | `n_features * rows^2` ordered pair visits | 40,000,000 (`MAX_MUTUAL_INFO_PAIR_VISITS`) |
| SES/Holt/Holt-Winters fits | `starts * evaluations_per_start * n` worst-case objective visits | 40,000,000 (`MAX_FORECAST_FIT_SAMPLE_VISITS`) |

The implied per-model sample ceilings for the optimised smoothers
are SES `n <= 26,666` (3 starts × 500 evaluations), Holt
`n <= 10,000` (4 × 1,000), and Holt-Winters `n <= 5,000` (4 × 2,000);
typical fits converge far below the evaluation caps, so the budget
bounds the worst case, not the typical fit. The PACF Levinson
budget implies `max_lag <= 6,325`; the seasonal budget bounds
`period` jointly with `n` (roughly `n * period <= 40,000,000`).
Optimisations that keep these budgets honest without changing any
result (within the documented 1e-8 native / 1e-6 WASM golden
tolerances): the FFT is a Bluestein `O(n log n)` convolution above
1,024 samples (§10.2), ACF/PACF autocovariances switch from direct
sums to an `O(n log n)` zero-padded FFT above 40,000,000 pair
visits (the direct path is kept bit-for-bit at/below the budget,
and the FFT sums are cross-checked against it in unit tests —
golden fixtures never reach the switch), the rolling median uses
linear-time selection instead of sorting, the rolling exports use
the two-pointer window scan instead of per-anchor binary search,
mutual-information pair differences are computed once and reused,
and the smoother objectives stream their SSE accumulations instead
of allocating a fitted vector per evaluation (§10.3). The rolling
mean/std, seasonal trend, and QR paths keep their per-window /
per-design arithmetic exactly (no prefix/sliding sums), so their
overflow and rounding behaviour is unchanged; they are bounded,
not approximated. Measured
timings at scale (native release and Node WASM) are recorded in
`docs/api-reference.md` §2.6, reproducible with the ignored local
`scale_timing_report` test
(`cargo test --release --locked scale_timing_report -- --ignored --nocapture`)
and, as a median-of-k recorded baseline with a manual `--compare`
mode, via `python3 verification/timing_audit.py`
(`docs/timing-baseline.json` / `docs/timing-report.md`, Node shapes
from `examples/node_timing.cjs`); there is deliberately no CI
bench service (owner non-goal) and the audit is never a hook.

## 10. Exported API under this contract

| Export | JS signature (generated `.d.ts`) | Output alignment |
| --- | --- | --- |
| `crate_version` | `(): string` | — |
| `placeholder_summary` | `(timestamps_ms, values, options) => string` | `end_ms` = last sample (inclusive, legacy) |
| `placeholder_mean` | `(values) => number` | — |
| `placeholder_count_in_window` | `(timestamps_ms, start_ms, end_ms) => number` | half-open `[start, end)` |
| `largest_gap_ms` | `(timestamps_ms) => bigint` | `0` for a single point (§4) |
| `count_gaps_over_ms` | `(timestamps_ms, threshold_ms) => number` | strict `gap > threshold_ms` |
| `rolling_mean_series` | `(timestamps_ms, values, window_ms) => Float64Array` | one value per input sample (§7) |
| `downsample_series` | `(timestamps_ms, values, start_ms, end_ms, bucket_ms, aggregation) => Float64Array` | one value per bucket; bucket `k` starts at `start_ms + k·bucket_ms` |
| `upsample_series_linear` | `(timestamps_ms, values, grid_start_ms, grid_end_ms, grid_step_ms, max_gap_ms) => Float64Array` | one value per grid point; point `k` is `grid_start_ms + k·grid_step_ms` |
| `descriptive_stats_series` | `(timestamps_ms, values) => Float64Array` | fixed order `[count, sum, min, max, mean, std, skew, kurtosis_excess]` (population moments, §10.1) |
| `rolling_std_series` | `(timestamps_ms, values, window_ms) => Float64Array` | one population std per input sample (§7 window) |
| `autocorrelation_series` | `(timestamps_ms, values, max_lag) => Float64Array` | lags `0..=max_lag` in observations; lag 0 = 1 |
| `partial_autocorrelation_series` | `(timestamps_ms, values, max_lag) => Float64Array` | lags `0..=max_lag` in observations; lag 0 = 1 |
| `augmented_dickey_fuller_series` | `(timestamps_ms, values, max_lag, regression) => Float64Array` | `[statistic, p_value, critical_1pct, critical_5pct, critical_10pct]` |
| `seasonal_decompose_series` | `(timestamps_ms, values, period, model) => Float64Array` | flat `[seasonal (n), trend (m), resid (m)]`, `m = n - filter_len + 1` |
| `lag_features_series` | `(timestamps_ms, values, max_lag) => Float64Array` | flat `(n - max_lag) × max_lag` row-major, row `t` aligns to target `x_t` (§10.2) |
| `differenced_series` | `(timestamps_ms, values, lag) => Float64Array` | `x_t - x_{t-lag}` for `t = lag..n-1` |
| `rolling_features_series` | `(timestamps_ms, values, window_ms) => Float64Array` | flat `n × 7` row-major, `[mean, std, min, max, median, slope, autocorr_lag1]` per sample (§7 window) |
| `dominant_fft_series` | `(timestamps_ms, values) => Float64Array` | `[period_samples, power, bin_index, frequency]` |
| `feature_selection_series` | `(features, target, n_features, method) => Float64Array` | flat `[scores (n_features), ranking (n_features)]` over the row-major matrix |
| `seasonal_naive_forecast_series` | `(timestamps_ms, values, period, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = period` (§10.3) |
| `simple_exponential_smoothing_forecast_series` | `(timestamps_ms, values, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = 1` (§10.3) |
| `holt_forecast_series` | `(timestamps_ms, values, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = 1` (§10.3) |
| `holt_winters_forecast_series` | `(timestamps_ms, values, period, horizon, model) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = 0` (§10.3) |
| `ar_forecast_series` | `(timestamps_ms, values, order, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = order` (§10.3) |

### 10.1 Analytics exports: observation-order semantics

The analytics exports (`descriptive_stats_series`,
`rolling_std_series`, `autocorrelation_series`,
`partial_autocorrelation_series`, `augmented_dickey_fuller_series`,
`seasonal_decompose_series`) reuse `validate_series` unchanged, then
apply the following fixed conventions — each option statsmodels or
SciPy exposes is fixed to one documented value rather than passed
through (§11 tabulates the deviations):

- **Lags and periods count observations, not milliseconds.**
  `max_lag` and `period` are counts of samples in series order, the
  statsmodels convention. Timestamps are validated (strictly
  increasing, finite values) but their millisecond spacing never
  becomes a lag or a period, and no cadence is inferred (§1): a
  monthly series has period 12 whatever its month lengths in ms.
  Callers must supply one row per expected sample; a missing sample
  is a gap in the axis (§4), which these observation-order statistics
  do not detect or bridge — they operate on the rows as given.
- **Descriptive moments are population moments.**
  `std` is `ddof=0`; `skew`/`kurtosis_excess` match SciPy's
  `scipy.stats.skew`/`kurtosis` defaults (`bias=True`, Fisher excess
  kurtosis). A constant (or single-point) series has undefined
  skew/kurtosis: SciPy returns NaN, this contract raises
  `ZeroVariance`. `rolling_std_series` is the same population std
  over the §7 trailing window, so an anchor-only window yields `0`.
- **ACF** is statsmodels `acf(adjusted=False)` (direct formula equal
  to its FFT path); `max_lag = 0` returns `[1.0]` for any valid
  series, otherwise `max_lag < n` is required — statsmodels silently
  truncates oversized `nlags`, this contract errors (`LagTooLarge`).
  Autocovariance sums are direct up to
  `MAX_AUTOCORRELATION_PAIR_VISITS` pair visits and FFT-based
  `O(n log n)` above it (`n <= MAX_FFT_POINTS`), the same
  direct/FFT split statsmodels exposes as an option but fixed here
  by work size (§9); lag 0 is always exactly `1.0`.
- **PACF** is statsmodels' default `ywadjusted` (Levinson-Durbin on
  the adjusted autocovariances, equal to its Yule-Walker solver).
  `max_lag = 0` returns `[1.0]` (statsmodels coerces `nlags=0` to 1;
  this contract does not), otherwise `max_lag <= n/2`, statsmodels'
  domain. The adjusted autocovariances follow the ACF direct/FFT
  selection; the Levinson-Durbin recursion is budgeted separately
  (§9) because it stays quadratic in `max_lag`.
- **ADF** always takes an explicit `max_lag` and `regression`
  (`"c"`/`"ct"`/`"ctt"`/`"n"`, trimmed, case-sensitive); there is no
  `autolag` search and no inferred `maxlag`. The domain matches
  statsmodels (`max_lag <= n/2 - ntrend - 1`, more regression
  observations than parameters, non-constant series). The
  t-statistic comes from a Householder-QR least-squares solve; the
  p-value and 1%/5%/10% critical values are MacKinnon's
  response-surface approximations exactly as in statsmodels
  (`mackinnonp`/`mackinnoncrit`, sample size = regression
  observations). Singular designs and perfect fits error
  (`SingularDesign`/`ZeroResidualVariance`) where statsmodels falls
  back to a pseudo-inverse. The returned p-value tests the
  unit-root null: above the chosen level, the null cannot be
  rejected. The QR work (`observations * parameters^2`) is budgeted
  at `MAX_QR_WORK` on top of the design-entry cap (§9).
- **Seasonal decomposition** is statsmodels'
  `seasonal_decompose` with its centred two-sided filter and
  `model` fixed per call (`"additive"`/`"multiplicative"`, trimmed,
  case-sensitive, no empty default). `period >= 2` with at least two
  complete cycles is required (`InvalidPeriod`); multiplicative
  requires strictly positive values (`NonPositiveValue`). Only
  trend-valid indices are returned: trend/resid start at
  `filter_len / 2` (`filter_len = period + 1` even, `period` odd)
  where statsmodels reports NaN at the edges — this contract omits
  the edges so every returned value is finite. Seasonal indices are
  per-phase means of the detrended valid slice, centred (additive:
  subtract the phase mean; multiplicative: divide by it), tiled to
  full length. Reconstruction at valid indices:
  `observed = trend + seasonal + resid` (additive) or
  `trend · seasonal · resid` (multiplicative). The centred filter
  costs `trend_count * filter_len` weighted visits, budgeted at
  `MAX_SEASONAL_FILTER_VISITS` (§9) — the filter is recomputed per
  window rather than by prefix/sliding sums, preserving
  extreme-value overflow behaviour.

### 10.2 Feature extraction and selection semantics

The feature exports build model-ready matrices/scores from a
validated series (`lag_features_series`, `rolling_features_series`,
`differenced_series`, `dominant_fft_series`) or rank an arbitrary
flat feature matrix (`feature_selection_series`). Every custom
statistic here is defined mathematically below and implemented in
the Python harness first (`verification/generate_fixtures.py`),
then independently in Rust and in the pytest recomputation.

- **Observation order vs time windows.** Lag counts, difference
  lags, FFT bins/periods, and selection rows count *observations*
  (§10.1): no cadence is inferred from millisecond spacing, so a
  gap is simply absent rows. Rolling feature rows are the one
  deliberate exception: they reuse the §7 trailing **time** window
  `(t_i - window_ms, t_i]` (never a count window), so their `mean`
  column is exactly `rolling_mean_series` and their `std` column
  exactly `rolling_std_series` for the same `window_ms`.
- **Lag features are strictly past-only.** For `max_lag >= 1`
  (`max_lag < n`, else `InvalidLag`/`LagTooLarge`), output is the
  flat row-major `(n - max_lag) × max_lag` matrix whose row for
  target index `t` is `[x_{t-1}, ..., x_{t-max_lag}]`, aligned to
  target `x_t`. No entry reads `x_t` or any later sample, so this
  matrix is leak-free for predicting `x_t` (or any target depending
  only on samples at/after `t`). Incomplete rows (`t < max_lag`)
  are omitted, never zero-/NaN-filled. **Leakage warning (general):**
  lag rows overlap — row `t`'s features are row `t+1`'s target — so
  train/test splits must be by time, never shuffled/random; a
  shuffled split leaks neighbouring targets through overlapping
  windows regardless of the per-row past-only rule.
- **Rolling feature rows.** One row per sample over the §7 window
  (in-window samples `x_j`, times `t_j`, count `m`), columns
  `[mean, std, min, max, median, slope, autocorr_lag1]`: population
  mean/std (`ddof=0`), min, max, median (middle value, or mean of
  the two middles for even `m`), OLS slope of value on
  timestamp-ms, `slope = Σ(t_j − t̄)(x_j − x̄) / Σ(t_j − t̄)²`
  (value/ms; `0.0` when `m = 1` or the window is constant — a single
  point determines no slope), and lag-1 autocorrelation
  `Σ c_j c_{j+1} / Σ c_j²` over centred window values
  (`adjusted=False` restricted to the window; `0.0` when `m < 2` or
  the window is constant, so every row stays finite). The call is
  atomic like the rolling mean (an overflowing window sum errors
  the whole call), matrices are capped at
  `MAX_FEATURE_ENTRIES` (1,000,000 entries, checked before
  allocating; same for lag features), and the total window samples
  over all anchors are budgeted at
  `MAX_ROLLING_WINDOW_SAMPLES` (16,000,000; §9) from an
  `O(n)` two-pointer pre-scan before any window is evaluated. The
  median is found by linear-time selection (same middle value(s) as
  sorting), and the std/slope/autocorrelation share one
  shifted/scaled parameterisation per window without materialising
  centred copies — identically valued, fewer passes.
- **Differencing.** `differenced_series(ts, x, lag)` returns
  `x_t − x_{t−lag}` for `t = lag..n−1` (`lag = 1`: ordinary first
  difference), finite-checked per term (opposite extremes error).
- **Alignment/leakage per feature kind.** Lag features pair with
  target `x_t`. Rolling features and differences at index `t` use
  `x_t` itself, so they are leak-free only for targets depending
  strictly on later samples (e.g. predicting `x_{t+1}`) — pairing
  them with target `x_t` leaks the anchor. `dominant_fft_series`
  and `feature_selection_series` are whole-series/whole-matrix
  statistics, not per-row features: a dominant period computed over
  the full series, or a ranking fitted on all rows, must not be fed
  back as a per-row predictor/validator for those same rows without
  a walk-forward/time-split refit (selection bias is leakage too).
- **Dominant FFT.** For `2 <= n <= MAX_FFT_POINTS` (1,000,000;
  above it `TooMuchWork` before allocating — §9) non-constant `x`,
  with centred
  `c_t = x_t − mean(x)`, power is the raw (unnormalised)
  periodogram `P_k = |Σ_t c_t·e^(−2πikt/n)|²` for
  `k = 1..=⌊n/2⌋` (DC excluded; the NumPy/SciPy `rfft` scaling).
  Output is `[period, power, bin, frequency]` for the maximising
  bin — ties to the smallest bin (deterministic) — with
  `period = n/k` observations and `frequency = k/n` cycles per
  observation. Constant/single-point series error
  (`ZeroVariance`/`InsufficientSamples`). Computation is the direct
  DFT for `n <= 1,024` (historical arithmetic, bit-identical) and a
  Bluestein chirp-convolution FFT (`O(n log n)`, arbitrary `n`)
  above it — the same DFT, the same scaling and tie-break (on the
  FFT path, powers within 1e-9 relative count as ties, so exact
  mathematical ties still resolve to the smallest bin), verified
  against the direct definition and the NumPy `rfft` golden
  fixtures (FFT-path cases at n=10,000/10,007 plus an exact
  two-component tie in the unit tests).
- **Feature selection input.** `feature_selection_series(features,
  target, n_features, method)` takes the flat row-major matrix
  (`len(features) = len(target) × n_features`, else
  `InvalidFeatureShape`) whose rows are already-aligned samples
  (typically `lag_features_series` output with `target = x_t`
  values). `method` is explicit and case-sensitive (trimmed):
  `"pearson"`, `"spearman"`, `"f_regression"`, `"mutual_info"` —
  no empty default. At least 3 rows are required (4 for MI), finite
  entries/target are required, and a constant column or target is
  a `ZeroVariance` error for every method (§11).
- **Selection scores.** Pearson is SciPy `pearsonr`'s coefficient
  `r = Σ(x−x̄)(y−ȳ) / √(Σ(x−x̄)²Σ(y−ȳ)²)` per column (clamped to
  `[−1, 1]` against rounding). Spearman is the same formula on
  average ranks (tied values share their mean rank, SciPy
  `spearmanr`/`rankdata` default). F is scikit-learn
  `f_regression`'s statistic converted from Pearson `r`:
  `F = r²/(1−r²)·(n−2)` (perfect correlation diverges:
  `NonFiniteResult` here instead of scikit-learn's `f64::MAX`
  cap). MI is scikit-learn `mutual_info_regression` with its
  defaults fixed: `n_neighbors = 3`, continuous features/target
  only, Kraskov estimator
  `MI = ψ(n) + ψ(3) − mean ψ(n_x+1) − mean ψ(n_y+1)` clamped at 0,
  where radii are Chebyshev joint-space distances to the 3rd
  nearest *other* point on population-std-scaled columns
  (`scale(with_mean=False)`, no centring) and `n_x`/`n_y` count
  marginal neighbours strictly inside the radius. The Rust code
  evaluates the digammas through the integer identity
  `ψ(m) = H_{m−1} − γ` (the Euler constant cancels) and reproduces
  scikit-learn's `1e-10` jitter draws with a legacy MT19937 +
  polar-Gaussian generator seeded `42` (`random_state=42`, the
  harness's fixed choice): omitting the jitter changes boundary
  counts on quantised real data and shifts MI by ~1e-2, far above
  the golden tolerance, so the jitter is part of the fixed
  estimator definition here. The brute-force estimator visits
  `n_features * rows^2` ordered pairs, budgeted at
  `MAX_MUTUAL_INFO_PAIR_VISITS` (40,000,000; §9) before any column
  is copied or scored; the other three methods are linear and
  unbudgeted. Pair differences are computed once per point and
  reused for both the radius selection and the marginal counts
  (identical differences and counts).
- **Ranking (deterministic tie-breaking).** Output is flat
  `[scores (n_features), ranking (n_features as f64)]`: signed
  scores in feature order (correlations stay signed), and
  `ranking` lists feature indices best-first by descending
  criterion — `|score|` for Pearson/Spearman, the score itself for
  F/MI — with exact criterion ties broken by the lower feature
  index. SelectKBest top-k selection is the ranking prefix
  (`ranking[..k]`); see §11 for sklearn's tie handling difference.
  Scores are returned for all features (no hidden `k`).

### 10.3 Prediction exports: fitted-window and leakage semantics

The prediction exports fit a model on the validated series *as
given* — observation order, never millisecond spacing (§10.1) — and
return one flat array per call,
`[forecasts (horizon), mae, rmse, mape]`: point forecasts for steps
`1..=horizon` after the last training observation, plus training
metrics over the model's documented fitted window. A horizon step
is one observation, whatever the timestamp spacing (no cadence is
inferred, §1): callers pass one row per expected sample and are
responsible for a regular training slice. `horizon = 0` is
`InvalidHorizon`; `horizon > MAX_FORECAST_POINTS` (1,000,000, checked
before allocating) is `TooManyForecasts`. Metrics are
`MAE = mean|e_t|`, `RMSE = sqrt(mean e_t²)`, and
`MAPE = 100 · mean|e_t / y_t|` (percent) over the fitted window; a
zero actual inside the window is a `ZeroActualValue` error, never a
NaN/∞ MAPE. Validation order extends §3: series structure, then
horizon, then the model parameter (period / order / seasonal-model
string), then the model's sample domain, then fitting.

- **Leakage and scaling.** An export can only fit what it is given,
  so an honest evaluation passes a *training slice only* and scores
  the returned forecasts against the held-out tail outside the
  call. Splits must be by time, never shuffled (the overlapping-row
  warning of §10.2 applies with full force). No scaling is done
  inside these models — seasonal-naive, the exponential smoothers,
  and AR-by-OLS on raw levels need none — and no fitted quantity
  ever reads a sample after the training slice. A caller who scales
  externally must fit any scaler on the training slice only and
  invert the forecasts with that same scaler; fitting a scaler (or
  a seasonal period, AR order, or smoothing parameter) on the full
  series before splitting leaks the tail into every forecast. The
  golden forecast cases (§10.3 verification below) use strict
  temporal splits with the test slice used only to record
  test-side metrics beside the reference forecasts.
- **Seasonal-naive** (`period >= 1`, `period < n` required): step
  `h` repeats the last cycle, `y_{n-period+((h-1) mod period)}`;
  fitted `y_{t-period}`, window from `t = period`. `period = 1` is
  the plain naive forecast. This is a deterministic formula, exact
  at the global golden tolerances.
- **Simple exponential smoothing (SES).** Level before the first
  observation is `y_0`; fitted is the pre-observation level, then
  `level += alpha · (y_t − level)`. `alpha ∈ [0, 1]` is optimised
  for SSE over the metric window `t = 1..n−1` (the `t = 0` fitted
  value is `y_0` itself, a trivially zero error, so it is excluded,
  as in statsmodels' fitted-value alignment after the initial
  level). Every forecast step is the final level. Requires `n >= 2`.
- **Holt linear trend.** Initial state before the first observation
  is the OLS line of value on `u = 1..=k` over the first
  `k = min(n, 10)` observations (intercept = level, slope = trend;
  the Hyndman-style heuristic statsmodels documents for
  `initialization_method="heuristic"`). Fitted `l + b`; level moves
  `alpha` toward `y_t`, trend moves `beta` of the level change.
  Forecast step `h` is `level + h · trend` — undamped (there is no
  damping option in this contract). `alpha`/`beta` are optimised
  for SSE over `t = 1..n−1`. Requires `n >= 2`.
- **Holt-Winters** (additive trend always; `model` additive or
  multiplicative, trimmed/case-sensitive, no empty default;
  `period >= 2` with at least two full cycles, as in §10.1).
  Initialisation from the first two periods: trend is the per-step
  difference of the two period means, the pre-first level is placed
  so the deseasonalised first period centres on the first period
  mean, and each seasonal index is the first period's deviation
  from (additive) or ratio to (multiplicative) that trend line,
  centred to mean 0 (additive) or 1 (multiplicative, level rescaled
  so first-period fitted values are unchanged). Updates, with
  `base = l + b` and phase seasonal `s`: additive fitted `base + s`,
  level `alpha·(y − s) + (1−alpha)·base`, seasonal
  `gamma·(y − base) + (1−gamma)·s`; multiplicative fitted
  `base·s`, level `alpha·(y/s) + (1−alpha)·base`, seasonal
  `gamma·(y/base) + (1−gamma)·s`; trend
  `beta·(new_level − level) + (1−beta)·b` in both. Forecast step
  `h` combines `level + h·trend` with the stored seasonal index for
  phase `(n−1+h) mod period` (added, or multiplied). Metrics cover
  all observations from `t = 0`. Multiplicative requires strictly
  positive values (`NonPositiveValue`) and errors if any fitted
  base/seasonal state leaves the positive domain during a run.
- **Optimiser (SES/Holt/Holt-Winters).** Smoothing parameters are
  fitted by deterministic multi-start Nelder-Mead in logit space
  (step 0.5 per coordinate, simplex-value tolerance 1e-12 relative,
  budgets 500/1,000/2,000 evaluations per start for SES/Holt/
  Holt-Winters; starts SES `{0.1, 0.5, 0.9}`, Holt
  `{(0.5,0.1), (0.9,0.5), (0.1,0.05), (0.8,0.1)}`, Holt-Winters
  `{(0.5,0.1,0.1), (0.1,0.1,0.5), (0.9,0.3,0.1), (0.3,0.05,0.3)}`;
  best SSE wins, first start wins exact ties). Invalid states
  during the search score `+∞` SSE, never NaN. This is *not*
  statsmodels' optimiser (L-BFGS-B jointly over smoothing
  parameters and estimated initial states, or over smoothers only
  with heuristic/known initialisation), and Nelder-Mead is not a
  global optimiser — exact parameter/forecast parity is therefore
  **not** expected for the optimised smoothers. Verification is by
  metrics/forecast closeness instead: the golden cases on
  AirPassengers (train 120, horizon 24) and CO2 (train 444, horizon
  24) compare Rust against statsmodels `ExponentialSmoothing`
  with heuristic initialisation at per-case relative tolerances
  (forecasts 6%, metrics 15%), and the measured outcome was:
  SES/Holt forecasts and train RMSEs identical to statsmodels'
  heuristic fit to <0.01% on both series (boundary optima
  `alpha ≈ 1`); Holt-Winters forecasts within 3.6% (AirPassengers
  additive, the largest deviation) and 1.6% elsewhere, train RMSEs
  within −6.4%…+2.1% of the heuristic fit and within
  −3.2%…+8.9% of statsmodels' default *estimated*-initialisation
  fit — i.e. the Rust optimiser reaches essentially the same
  optimum through a different search (see
  `docs/verification-harness.md` for the full measured table).
  Cost is `O(starts · evaluations · n)` per fit, bounded before
  optimisation by `MAX_FORECAST_FIT_SAMPLE_VISITS` (40,000,000
  worst-case objective visits; §9 — SES `n <= 26,666`, Holt
  `n <= 10,000`, Holt-Winters `n <= 5,000`). The objective
  evaluations stream the SSE accumulation through the same
  recurrences the fitted-value runners use (identical terms, order,
  and invalid-state `+∞` mapping, pinned by an equivalence test)
  instead of allocating a fitted vector — and, for Holt-Winters, a
  seasonal clone — per evaluation.
- **AR(p) by conditional OLS** (`order >= 1` selectable; more
  regression observations than the `p + 1` parameters required,
  design capped at `MAX_DESIGN_ENTRIES`, and total QR + prediction
  work — `observations * parameters^2 + (observations + horizon) *
  order`, including the recursive `horizon * order` forecast loop —
  budgeted at `MAX_QR_WORK`; §9): regress `y_t` on
  `[1, y_{t-1}, …, y_{t-p}]` for `t = p..n−1` via the Householder-QR
  solver of §10.1 (singular designs error; perfect fits are
  accepted — a forecast needs no residual variance, unlike the ADF
  statistic), then forecast recursively feeding predictions back as
  lags. Metrics cover the regression window `t = p..n−1`. This is
  exactly statsmodels `AutoReg(trend="c")`'s estimator (golden
  cases: tight 1e-6 relative tolerance for QR-vs-SVD rounding), and
  it differs from statsmodels `ARIMA(p, 0, 0)` maximum likelihood
  (Kalman filter, diffuse initialisation, likelihood over all
  observations including the first `p`): on the golden splits the
  OLS train RMSE is within 0.2% of ARIMA's on both series, while
  24-step forecasts deviate by up to 7.8% (AirPassengers AR(3),
  where mean reversion compounds) and 0.5% (CO2) — metric
  comparability, not exact parity, is the ARIMA claim (see §11).

Resampling wrappers return values only, because bucket/grid
timestamps are deterministic functions of the arguments (§7/§8
alignment column) and the flat WASM surface keeps internal types
private; the internal `ResampledSeries` carries both arrays and is
asserted directly in the native tests. Forecast wrappers are the
same shape: the flat `[forecasts, mae, rmse, mape]` array is the
whole boundary result, while the internal `ForecastResult`
(fitted window, parameters) is asserted in the native tests.

## 11. Research note: deviations from pandas / statsmodels

Checked against the pinned verification environment (pandas 3.1.2,
statsmodels 0.15.0; re-verified 2026-12-15 on the updated stack, see
`docs/verification-harness.md`). The deviations are deliberate:
this crate is a boundary-validated primitive for a JS/WASM caller,
not a DataFrame clone. Where pandas offers an option that coincides
with our rule, we *fix* that option instead of exposing it, so the
contract cannot drift per call site.

| Topic | This contract | pandas / statsmodels behaviour | Why we differ |
| --- | --- | --- | --- |
| Duplicate timestamps | Error; caller deduplicates explicitly. | `resample` aggregates duplicates (verified: two samples at `0 ms` resample to their mean). | Averaging two values at one instant invents an unobserved value and hides double-writes. |
| Unsorted input | Error with the decrease index; caller sorts explicitly. | `resample` on an unsorted example returns time-ordered buckets; other operations require `sort_index()` first. Behaviour varies by operation. | One uniform rule (reject) beats per-operation surprise sorting. |
| Missing values | NaN/∞ input is an error; missing = absent row (gap). | NaN is a first-class missing marker: `mean(skipna=True)` silently skips it, resample propagates it per bucket (verified). | A sentinel that is sometimes skipped and sometimes propagated makes aggregates non-deterministic to reason about; gaps make missingness structural. |
| Empty buckets/windows | Error naming the bucket; whole call fails atomically. `count` over an empty window of a valid series is the sole `0` exception. | `resample` emits NaN rows for empty buckets (verified); `rolling` needs `min_periods` bookkeeping. | Emitting NaN would break the finite-output guarantee and silently renumber/shift downstream results if dropped. |
| Empty series | Error in every operation. | Empty-series reductions return NaN / empty results (verified: `Series([]).mean()` is NaN). | NaN-out conflates "no data" with "data existed but aggregate undefined"; an error forces the caller to handle absence explicitly. |
| Bucket closure/label/origin | Fixed `[start, end)`, label = bucket start, origin = explicit `start_ms`. | `resample` exposes `closed`/`label`/`origin`/`offset` options with frequency-dependent anchoring defaults. | Fixing the one combination that partitions time without overlap/gaps removes a whole class of off-by-one-boundary bugs at call sites. |
| Rolling windows | Duration-based only, anchored `(t−w, t]`; no count-based mode. | `rolling(window=int)` counts *observations*, ignoring wall-clock gaps; `rolling(window='2s')` is time-based with its own `closed` option. | Count-based rolling pretends samples across a large gap are contiguous. Time is the only axis this contract defines, so it is the only rolling mode offered. |
| Upsampling/interpolation | One explicit linear function; gated by `max_gap_ms`; no extrapolation; atomic failure. | `reindex(...).interpolate()`/`ffill`/`bfill` fill grids by chaining calls, with `limit_direction='both'` extrapolation available; nothing stops bridging an arbitrarily large hole unless the caller remembers `limit`. | Interpolation is data invention and must be opt-in, gap-bounded, and fail loudly rather than partially. |
| Frequency inference | None. Bucket/step/window/threshold are always explicit arguments. | pandas leans on `DatetimeIndex.freq` and freq-string resampling; statsmodels seasonal/state-space routines commonly assume a regular time index/frequency for their models. | Inferring a cadence from gappy data would silently re-interpret gaps as missing grid points. |
| Output values | Guaranteed finite or the call errors (§9). | NaN/∞ propagate through reductions, rolling, and resampling routinely. | JS callers receiving a bare `number` cannot distinguish a NaN result from a bug; finite-or-error is checkable at the boundary. |
| Labelled results | Flat arrays aligned by deterministic index rules (§10); internal timestamps asserted in native tests. | Returns labelled `Series`/`DataFrame` carrying the index with every result. | The `wasm-bindgen` surface is deliberately flat typed arrays/strings with private internal types; alignment is contractual instead of carried. A future ticket may add a labelled export without changing these rules. |
| Summary `end_ms` naming | Legacy placeholder field = last sample (inclusive); documented, not renamed. | (No analogue; pandas windows/resample ends are exclusive labels.) | Renaming would break the scaffold API for cosmetics; the trap is documented here and in `placeholder_summary`'s docs instead. |
| Descriptive moments | Population (`ddof=0`, `bias=True`) std/skew/kurtosis fixed; constant series is a `ZeroVariance` error. | SciPy defaults are the same population moments, but constant/single inputs return NaN (verified); pandas `std`/`skew` use sample (`ddof=1`) variants. | Matching SciPy's *values* while replacing its NaN sentinel with an error keeps the finite-output guarantee (§9) without changing any finite result. |
| Rolling std | Population std over the §7 time window; anchor-only window = 0. | pandas `rolling.std` defaults to sample `ddof=1` (NaN for one-observation windows). | One std convention (`ddof=0`) across descriptive and rolling statistics, defined on every trailing window the contract admits. |
| ACF lags/domain | Observation lags; `adjusted=False` fixed; `max_lag = 0 → [1.0]`; `max_lag >= n` errors. | statsmodels `acf` counts lags in observations (matching), defaults `adjusted=False` with an FFT path (same values), truncates `nlags >= n`, and returns NaN for a constant series (verified). | The statistic matches where defined; truncating or NaN-ing silently would hide a caller bug and break finite outputs. |
| PACF method/domain | `ywadjusted` fixed (Levinson-Durbin on adjusted autocovariances); `max_lag = 0 → [1.0]`; `max_lag <= n/2` required. | statsmodels `pacf` defaults to `ywadjusted` (matching) but coerces `nlags=0` to 1 and pseudo-inverts singular constant inputs to 0 (verified). | Fixing the default method makes Rust/statsmodels comparable by construction; explicit 0 and domain errors beat silent coercion. |
| ADF lag/regression selection | Explicit `max_lag` + `regression` always; no `autolag`, no inferred `maxlag`. | statsmodels `adfuller` defaults to `autolag="AIC"` over a Schwert-rule `maxlag` range, selecting the lag by information criterion. | Lag choice is a modelling decision with inferential consequences; auto-selection would hide it inside a flat WASM call. The regression itself and MacKinnon surfaces match statsmodels exactly at fixed lag. |
| ADF singular/perfect fits | `SingularDesign` / `ZeroResidualVariance` errors (rank cut-off relative to each column's scale). | statsmodels OLS falls back to a pseudo-inverse (`pinv`) and reports a statistic for singular/perfect-fit designs. | A pseudo-inverse t-statistic for an unidentifiable regression is not a meaningful number to hand a JS caller; an error is. |
| Seasonal decomposition edges | Trend/resid omit the `filter_len/2` edge indices where the centred filter is undefined; every output finite. | statsmodels `seasonal_decompose` (two-sided default) reports NaN trend/resid at those edges (verified) and offers `extrapolate_trend` fills. | Omitting undefined indices (with the documented start offset) preserves every defined statsmodels value exactly, invents none, and keeps outputs finite. |
| Seasonal period/counting | `period` counts observations; at least two complete cycles required; two-sided filter and model fixed per call. | statsmodels likewise counts observations and requires two cycles (matching), but infers `period` from an index frequency when omitted and offers one-sided filters/`extrapolate_trend`. | No frequency is ever inferred in this contract (§1); the centred filter is the documented default fixed, not an option. |

| Lag feature rows | Rows for `t < max_lag` are omitted (output is the complete `(n−max_lag) × max_lag` matrix); strictly past-only columns. | pandas `shift` keeps NaN rows for the incomplete prefix (verified convention). | NaN would break the finite-output guarantee (§9); omitting the prefix rows is the same information with a documented alignment (row 0 ↔ target `x_{max_lag}`). Past-only is stricter than a generic shifted frame, which will happily shift by 0 or −1 into leakage. |
| Rolling feature windows | §7 **time** windows reused (mean/std columns match the existing rolling exports exactly); `slope` is OLS on timestamp-ms and `autocorr_lag1` falls back to defined `0.0` for < 2-sample/constant windows. | ML feature recipes usually use count-based `rolling(window=N)`; pandas slope/autocorr recipes NaN on short/constant windows. | One rolling-window definition crate-wide (§7) beats a second count-based feature window; the slope definition handles irregular spacing that an observation-index slope would silently misstate. The `0.0` fallbacks are the documented feature definitions (§10.2), not sentinel NaNs. |
| Differencing alignment | `x_t − x_{t−lag}` returned for `t = lag..n−1` only (no NaN prefix). | pandas `diff` keeps NaN for the first `lag` rows. | Same finite-or-omit rule as lag features, with the leakage alignment documented in §10.2. |
| Dominant FFT | Raw periodogram power, period in observations, smallest-bin tie-break; constant series errors. | `numpy/scipy.fft.rfft` users must choose normalisation, DC handling, and argmax tie behaviour themselves; constant input gives an all-zero spectrum. | Fixing the scaling/bin/tie rules makes the flat output reproducible; an all-zero "dominant" bin would be a meaningless tie over every bin, so it errors like other zero-variance statistics. |
| Selection constant/perfect cases | Constant column/target = `ZeroVariance` error for every method; perfect correlation under `f_regression` = `NonFiniteResult` error. | SciPy `pearsonr`/`spearmanr` return NaN for constant input (verified); scikit-learn `f_regression(force_finite=True)` (the default) returns `F=0` for constant and `F=f64::MAX` for perfect correlation. | The finite-or-error contract (§9) replaces both NaN sentinels and force-finite caps uniformly, as with descriptive moments and ACF; on every non-degenerate input the scores match the libraries exactly. |
| MI jitter and duplicate radii | The `1e-10` jitter is reproduced exactly (legacy MT19937 polar Gaussian, seed 42, row-major then target draws) so jittered neighbour counts match scikit-learn; exact-duplicate joint points use the strict-`<` count definition (`n_x = 0` at radius 0). | scikit-learn adds the same jitter from its `RandomState` and counts via KD-tree `nextafter(radius, 0)` queries (whose radius-0 edge is implementation-defined). | Matches scikit-learn to 1e-8 on the golden real series, where the jitter alone moves MI by ~1e-2 on quantised data; the strict-count definition only differs at exact triple-duplicate points, where the KD-tree edge has no stable mathematical meaning. |
| Selection ranking ties | Criterion-descending, exact ties to the lower feature index (documented, deterministic); top-k is the ranking prefix. | scikit-learn `SelectKBest` picks top-k via `argpartition`, whose tie handling is unspecified (verified behaviour varies with k/ordering). | A flat WASM ranking must be reproducible call-to-call; deterministic index tie-breaking is the only stable contract, and it agrees with SelectKBest whenever the criterion has no exact tie at the cut. |

| Smoother optimisation | Deterministic multi-start Nelder-Mead over the smoothing parameters only, from fixed heuristic initial states (SES level `y_0`; Holt OLS-on-first-10 state; Holt-Winters two-period-means state), minimising SSE over the documented metric window. | statsmodels `ExponentialSmoothing.fit(optimized=True)` uses L-BFGS-B, by default jointly over smoothers *and* estimated initial states/level/seasonals (`initialization_method="estimated"`), or smoothers only with its heuristic/known initialisation. | Different search + different (fixed) initial states cannot reproduce statsmodels' parameters exactly, and Nelder-Mead has no global guarantee; the contract therefore verifies by metrics/forecast closeness (per-case 6%/15% relative tolerances against the heuristic-init fit, measured ≤3.6% forecast deviation on the golden series — §10.3), not exact parity. |
| Holt-Winters initial seasonals | One seasonal index per phase from the first period only, detrended by the two-period-means trend line. | statsmodels' heuristic averages detrended values over up to five cycles under a centred moving average; its estimated init fits them jointly. | The two-period rule is the documented Hyndman "simple" initialisation, needs only the contract's two-cycle domain, and is reproducible without a centred-MA edge policy; on long training slices the first-cycle indices wash out within a few periods. |
| Smoother metric windows | SES/Holt metrics start at `t = 1` (the `t = 0` fitted value is the initial state itself); Holt-Winters starts at `t = 0`; AR/seasonal-naive at their first predictable index. | statsmodels returns a length-`n` `fittedvalues` array (including an initial-state fitted value at `t = 0`, and for ARIMA Kalman-smoothed early values) whose naive all-rows metrics include those convention-dependent edges. | A metric window must be a documented set of one-step errors; including a trivially-zero SES first error (or an ARIMA diffuse-init residual) would make MAE/RMSE incomparable across models. Windows are per-model constants of the contract (§10.3). |
| AR estimation | Conditional OLS on `[1, lags]` (statsmodels `AutoReg`'s estimator), Householder QR, perfect fits accepted, singular designs error. | statsmodels `ARIMA(p, 0, 0, trend="c")` maximises the Kalman-filter likelihood with diffuse initialisation over all observations, and its OLS/pinv fallbacks report statistics for singular designs. | Conditional OLS is a closed-form, exactly reproducible estimator — the same one verified at 1e-6 against `AutoReg` — while ARIMA-MLE parity is only metric-level (train RMSE within 0.2% on the golden splits, forecasts up to 7.8% apart at horizon 24; §10.3). A pseudo-inverse AR fit for collinear lags would be a meaningless forecast handed to JS. |
| Forecast MAPE at zero actuals | A zero actual anywhere in the metric window errors the whole call (`ZeroActualValue`). | Library MAPE recipes divide by the actual and produce `inf`/`NaN` terms that then poison the mean silently. | Same finite-or-error rule as everywhere (§9): a MAPE that is undefined at one index is an error the caller can catch, not a sentinel in a flat array. |
| Damped trend / Box-Cox / scaling | Not offered: Holt/Holt-Winters trends are undamped, seasonal forms are additive/multiplicative on raw values, and no scaling is performed inside any forecast export. | statsmodels exposes `damped_trend`, `use_boxcox`, and user-side transforms. | Each option is a modelling choice with leakage and back-transform consequences that belong in the caller (fit any scaler on the training slice only — §10.3); fixing their absence keeps every export's equation (§10.3) the whole story. |

Things that deliberately *match* common conventions: half-open
partitioning (the only scheme where adjacent windows tile the axis),
left-labelled buckets when the origin is explicit, trailing rolling
windows anchored inclusively at the evaluating sample, and exact
observed values at exact sample timestamps during interpolation.

## 12. JS example

`examples/node_placeholder.cjs` exercises every export end-to-end,
including catchable errors (empty input, duplicate timestamps, empty
bucket, extrapolation, gap-too-large interpolation) after which
execution continues:

```js
const {
  augmented_dickey_fuller_series, autocorrelation_series, downsample_series,
  partial_autocorrelation_series, seasonal_decompose_series,
  upsample_series_linear, rolling_mean_series, descriptive_stats_series,
  lag_features_series, rolling_features_series, differenced_series,
  dominant_fft_series, feature_selection_series,
  seasonal_naive_forecast_series, simple_exponential_smoothing_forecast_series,
  holt_forecast_series, holt_winters_forecast_series, ar_forecast_series,
} = require("../pkg/time_series_wasm_v3.js");

const ts = [0n, 1000n, 2000n];
const vs = [1.0, 2.0, 3.0];
downsample_series(ts, vs, 0n, 3000n, 1000n, "mean");        // [1, 2, 3]
rolling_mean_series(ts, vs, 2000n);                          // [1, 1.5, 2.5]
upsample_series_linear(ts, vs, 0n, 2001n, 1000n, 2000n);     // [1, 2, 3] (explicit)
upsample_series_linear([0n, 2000n], [1.0, 3.0], 0n, 2001n, 1000n, 1000n);
// throws: 2000 ms gap > max_gap_ms 1000 (refuses to bridge it)
descriptive_stats_series(ts, vs);                            // [3, 6, 1, 3, 2, std, 0, kurt]
autocorrelation_series(ts, vs, 1);                           // [1, 0] for [1, 2, 3]
partial_autocorrelation_series(ts, vs, 1);                   // [1, 0]
augmented_dickey_fuller_series(ts, vs, 0, "c");              // throws: lag domain
seasonal_decompose_series(ts, vs, 2, "additive");            // throws: < 2 cycles
lag_features_series(ts, vs, 1);                              // [1, 2] (past-only rows)
differenced_series(ts, vs, 1);                               // [1, 1]
rolling_features_series(ts, vs, 2000n);                      // 3 rows x 7 cols (§10.2)
dominant_fft_series(ts, vs);                                 // [period 3, power 3, bin 1, freq 1/3]
feature_selection_series([1, 2, 3, 4], [1, 2, 3, 4], 1, "pearson"); // [1, ranking 0]
seasonal_naive_forecast_series(ts, vs, 2, 2);          // [2, 3, mae, rmse, mape] (period 2)
simple_exponential_smoothing_forecast_series(ts, vs, 2); // [level, level, mae, rmse, mape]
holt_forecast_series(ts, vs, 2);                        // [4, 5, ~0, ~0, ~0] on [1, 2, 3]
// Holt-Winters needs >= 2 cycles and AR(p) needs n - p > p + 1
// observations, so those two are called on longer series in the
// runnable example: holt_winters_forecast_series(ts16, vs16, 4, 2, "additive")
// and ar_forecast_series(ts10, vs10, 2, 2), each returning
// [forecasts (horizon), mae, rmse, mape].
```

The full runnable example (`examples/node_placeholder.cjs`) calls
every export, including the analytics functions above on series
where they are defined.

## 13. Conformance for follow-up pillars

Future analytics built on this crate must:

1. Reuse `validate_series`/`validate_window` (or their deliberate
   successors) — no ad-hoc re-validation, sorting, deduplication, or
   NaN skipping in new code.
2. State any new window shape against §5 (half-open, or a documented
   anchored exception like §7) and any new resampling as aggregate or
   explicit interpolation per §8.
3. Keep every division behind an explicit zero guard and every float
   output finite-checked (§9); add a native test and a WASM test for
   each new edge case (empty, single point, duplicate, unsorted,
   large gap, boundary timestamps).
4. Update this document, `README.md`, and
   `verification/test_data_contract.py` in the same change whenever
   the contract moves.
5. For sequence statistics (lags, periods, regressions), state
   whether counts are observations or milliseconds (§10.1) and fix —
   do not expose — library options whose alternatives would silently
   change the statistic; verify finite outputs against the pinned
   SciPy/statsmodels harness (`docs/verification-harness.md`).
