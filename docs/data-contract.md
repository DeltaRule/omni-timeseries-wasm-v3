# Core time-series data contract

This document is the normative data contract for `time-series-wasm-v3`.
Every exported function — the original placeholder exports, the
contract primitives (`largest_gap_ms`, `count_gaps_over_ms`,
`rolling_mean_series`, `downsample_series`, `upsample_series_linear`),
the analytics exports (descriptive statistics, rolling std,
ACF/PACF, ADF, seasonal decomposition; §10.1), the feature
exports (lag features, rolling features, differencing, dominant FFT,
feature selection; §10.2), and the prediction exports (seasonal-naive,
simple exponential smoothing, Holt linear trend, Holt-Winters, AR(p),
and the Theta method; §10.3), and the calendar/frequency exports (frequency inference, the
regular-grid gate, ISO date-time parsing/formatting in explicit
zones, business-day grids, and resampling onto an inferred grid;
§10.4), the sorting/deduplication/multi-series exports
(sort, deduplicate, concat, merge/join, alignment; §10.5), and
the NaN-as-missing imputation/interpolation exports (impute,
interpolate, kind-parameterised upsample; §10.6), and
the count-based/EWMA rolling exports (count-window mean/std/
features, EWMA mean/std; §10.7), the ADF-autolag/exog, KPSS, and
seasonal-decomposition options (§10.9), the calendar-sine and
multi-entry feature-selection exports (§10.10), and the expanded
feature exports — lag/lead features, calendar/time features,
fit-on-train scaling/one-hot encoding, selected rolling columns,
and the Welch/spectrogram/windowed-dominant spectral exports
(§10.11), and the forecast-options exports (auto-selection,
damped trend, transforms, internal preprocessing; §10.12), and
the ARIMA-family exports (ARIMA/SARIMA by conditional sum of
squares with exog, prediction intervals, direct multi-step AR,
and residual diagnostics; §10.13), and the rolling-origin forecast
backtest (expanding/sliding refits with per-fold and aggregate
errors; §10.14), and the multivariate VAR(p) exports (equation-wise
OLS with exog, AIC/BIC/HQIC/FPE order selection, multi-step forecasts,
orthogonalised IRFs and FEVDs; §10.15), and the
conditional-heteroskedasticity exports (Engle ARCH-LM and
constant-mean GARCH(1,1)/GJR-GARCH(1,1)/EGARCH(1,1)
fitting/forecasting; §10.17) —
implements exactly the rules below, on the same validation instead of inventing its own. The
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

- Timestamps are **UTC epoch milliseconds** as `i64` on the core axis:
  durations are plain millisecond differences (`t1 - t0`), and a
  "day" is exactly `86_400_000` ms in that arithmetic. The §10.4
  calendar exports are the only place calendar/timezone/DST/string
  handling exists, always under an explicit `zone` argument; every
  pre-existing epoch-ms export keeps its signature and defaults
  unchanged and never does calendar arithmetic. Leap seconds have
  no distinct epoch-ms value (POSIX axis) and are rejected where
  they can appear (§10.4).
- Negative values (before 1970-01-01T00:00:00Z) are valid epoch-ms;
  ordering is ordinary integer ordering.
- **No frequency/cadence is inferred by the pre-existing epoch-ms
  exports** (§§10.1-10.3): anything that needs a spacing (bucket
  width, grid step, rolling length, gap threshold) takes it as an
  explicit argument there. Frequency inference exists only in the
  explicit §10.4 exports, which error (`IRREGULAR_FREQUENCY`) rather
  than guess when the spacing is not one complete pattern.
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
   timestamp order (duplicate vs unsorted, §4), then finite values
   (the §10.6 NaN-as-missing exports instead mark NaN missing here
   and still error on `+inf`/`-inf`).
2. **Scalar parameters** — window bounds, bucket width, grid step,
   `max_gap_ms`, rolling window, gap threshold, aggregation string,
   calendar zone string and resample-onto-inferred mode string,
   sort direction, deduplication policy, join mode and missing-policy
   strings (§10.5; the flat `series_lengths` partition shape is checked
   with the series structure, before per-sub-series ordering),
   imputation method and interpolation kind strings (§10.6),
   count-based rolling kind string and window/min_periods counts,
   EWMA mode string and parameter (§10.7),
   ISO text shape and zone-era/DST wall-time resolution (§10.4),
   lag/period counts (including ARCH-LM's squared-lag domain and
   GARCH-family forecast horizons, §10.17), Johansen's series-count and
   det_order domains (§10.18), ADF regression string, ADF autolag string and
   exog shape/finiteness, KPSS regression and lags-mode strings,
   seasonal model string, seasonal `extrapolate_trend` string and
   zone string (§10.9),
   calendar-sine zone string then period string, multi-entry
   series count/shape/target index (§10.10),
   lag/lead selection (empty/zero/duplicate/row domain), calendar
   zone string then feature list, scaler method string,
   rolling-column lists, spectral `fs`/window/scaling strings and
   segment shape (§10.11; per-export orders in §10.11),
   feature/difference lags, feature-matrix shape, selection method
   string, forecast horizon (`InvalidHorizon`/`TooManyForecasts`),
   AR order (the §10.3 export; the §10.12 AR export parses the
   criterion first, then the explicit-order domain on its
   no-search path — per-export order in §10.12), the §10.12
   forecast-options criterion/transform/scale
   strings, Box-Cox `lambda`, period-candidate/`max_order` domains
   and deseasonalising period (per-export orders in §10.12),
   ARIMA criterion/alpha strings, seasonal-period and
   differencing/order domains, exog/future-exog shapes, and the
   residual-diagnostics lag/`model_df` domains (per-export orders
   in §10.13), and
   the §9 work budgets (`TooMuchWork`: FFT input size,
   rolling window samples (trailing-time and emitted count windows),
   EWMA std pair visits, autocorrelation pair visits, PACF
   Levinson visits, seasonal filter visits, ADF/AR/ARCH-LM QR work,
   GARCH fit sample visits, Johansen deterministic work,
   mutual-information pair visits,
   smoother-fit objective visits,
   period-search pipeline/fit visits plus winner-forecast horizon
   visits, ARIMA-family CSS fit visits),
   each derived from already-validated shape/window counts before
   the computation it bounds. Domain errors that precede a budget
   in an individual export (lag/period/order domains, insufficient
   observations, design entries) keep their existing precedence;
   budgets sit after those checks and before the heavy computation.
   For the §10.6 NaN-as-missing exports, `AllMissing` is such a
   stage-2 domain check: it is decided *after* scalar and
   method/kind parsing (an all-NaN series with an invalid window,
   step, or `max_gap_ms`, or an unknown method/kind, reports that
   stage-2 error — the parsed method also decides the `zero_fill`
   all-missing exception) and, in `upsample_series`, *before* the
   `TOO_MANY_POINTS` grid budget, so `ALL_MISSING` sits after
   scalar/method/kind validation and before any stage-3
   computation in all three exports alike (§10.6).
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
| Duplicate timestamps | **Error** (`duplicate timestamp … at index i`) in every strict export. No aggregation, averaging, or first/last-wins is performed by them. The opt-in `deduplicate_series` export (§10.5) is the explicit alternative, with the caller-chosen policy stated per call. | Two values at one instant are ambiguous; averaging them inside an unrelated statistic would invent a value never observed and hide a double-write upstream. Aggregation is legitimate only as the caller's stated deduplication policy. |
| All-equal timestamps (length ≥ 2) | **Error** as a duplicate at index 1. | Same rule as duplicates; also guarantees no zero-duration division is ever reachable from validated input. |
| Unsorted input (a decrease) | **Error** (`timestamps must be strictly increasing (decrease …)`) in every strict export, distinct from duplicates. No silent sort or reorder happens there; the opt-in `sort_series` export (§10.5) is the explicit sort. | Sorting silently would reorder the caller's data without them asking; sorting explicitly is one call upstream (`sort_series`), with the stability rule of §10.5. |
| Missing samples / gaps | **Not an error by themselves.** A gap is simply the absence of rows between two observed timestamps. Nothing is filled, forward-filled, or carried across a gap. Aggregation windows just contain fewer (possibly zero) samples — see §5–§8 for what each operation does then. | Missingness is a property of the window's contents, not of series validity. Invalidating the whole series would lose every good sample around a hole. |
| Large gaps | Reported, not filled and not fatal — except that interpolation refuses to bridge a gap larger than the caller's `max_gap_ms` (§8.2) and a downsample bucket inside a gap is an empty-bucket error (§8.1). `largest_gap_ms` / `count_gaps_over_ms` quantify gaps; the threshold comparison is strict (`gap > threshold`). | A large gap is exactly where invented data would be most misleading, so the bridging decision is pushed to an explicit parameter. |
| NaN / ±∞ values | **Error** with the offending index in every strict export. NaN is *not* accepted as a missing-sample marker there; only the opt-in §10.6 exports treat NaN as missing (below), and `±∞` errors everywhere including there. | Missing samples are represented by absent timestamps (gaps) in the strict contract. A NaN sentinel would either poison aggregates or be silently skipped by them — both are silent data invention/deletion. The §10.6 exports make the sentinel an explicit per-call choice with per-method edge rules. |
| NaN-as-missing opt-in (§10.6) | Only `impute_series` / `interpolate_series` / `upsample_series` accept NaN: NaN = missing, `±∞` = `NON_FINITE_VALUE`, timestamps still strictly increasing (a duplicate beside a NaN is still `DUPLICATE_TIMESTAMP`). All-missing, leading/trailing runs, and single-observed cases are defined per method in §10.6 (never silently inherited from pandas). | Callers with dense axes (one row per expected sample) need a missing marker instead of gap rows; making it a separate explicit export keeps every strict export's finite-or-error default byte-identical. |
| Pre-epoch (negative) timestamps | **Valid**, ordered normally. | They are ordinary epoch-ms values. |
| Extreme `i64` bounds (e.g. `i64::MIN`/`MAX`) | Duration/bucket/grid arithmetic is done in `i128` and checked; a result that cannot fit the `i64` return type (e.g. the gap from `i64::MIN` to `i64::MAX`) is an `ArithmeticOverflow` error, never a wrap or saturation. | No silent integer truncation or wraparound in data paths. |
| Empty or reversed window (`start >= end`) | **Error** everywhere, including grids and buckets. | `[t, t)` is not a meaningful measurement window in this contract (see §11 for the mapping to library conventions). |
| Empty window inside a valid series | `count_in_window` returns `0` (counting is defined); mean/min/max/sum/count *aggregates* over it are **errors** (`empty window` / `empty bucket`), never NaN or 0-by-default. | `0` samples is a correct count but an undefined mean; conflating the two would leak NaN-or-zero ambiguity into every output. |
| Absurd resample size (> 1,000,000 buckets/points) | **Error** (`too many resampled points`) before allocating. | WASM linear-memory protection: a catchable error beats an abort. |
| Fewer than 3 timestamps for frequency inference | **Error** (`InsufficientSamples`, required 3) from `infer_frequency_series`; `has_regular_grid_series` returns `false`. One interval is evidence of no cadence. | Two points fit every pattern through them; claiming one would be a guess. Resampling needs only 2 points (its lattice precedence is documented in §10.4). |
| Irregular / gappy spacing for inference | **Error** (`IRREGULAR_FREQUENCY`, first breaking index) from `infer_frequency_series`; `has_regular_grid_series` returns `false`. A frequency is never guessed from a mode/median spacing. | pandas returns `None` from `inferred_freq` for such axes (verified on `synthetic_seeded`); an error code is the WASM-shaped equivalent. |
| Leap-second text (`:60`) | **Error** (`INVALID_DATE_TIME`). No smearing, clamping, or rounding to `:59`/next midnight. | POSIX epoch-ms cannot represent a leap second distinctly (it repeats the previous second); pandas' parser rejects `:60` too (verified). |
| Nonexistent / ambiguous local wall time | **Error** (`NONEXISTENT_LOCAL_TIME` / `AMBIGUOUS_LOCAL_TIME`) in zoned parsing. Never a guessed fold or shift. | The spring-forward hour names no instant and the fall-back hour names two; `zoneinfo`/`tz_localize(ambiguous="raise")` defaults agree. |
| Unknown zone name | **Error** (`UNKNOWN_TIME_ZONE`) naming the supported set; other IANA names are never resolved by guessing. | No tz database is embedded (§10.4 decision); a guessed offset would silently misplace every converted sample. |
| Count window wider than the series (`window > n`) | **Valid** when `min_periods <= n`: emitted windows are the clipped ranges (§10.7). `window = 0`, `min_periods = 0`, or `min_periods > window` errors `INVALID_ROLLING_COUNT`; `min_periods > n` errors `INSUFFICIENT_SAMPLES` (no anchor could ever emit, so the result would be an empty array disguising a shape mistake). | Count windows are observation ranges, so a wide nominal window is meaningful clipped — but only down to a reachable `min_periods`. |
| EWMA `alpha = 1` for the standard deviation | **Error** (`INVALID_EWMA_PARAMETER`). | At alpha 1 every weight sits on the current sample, the bias-correction denominator is 0 at every step, and pandas reports NaN variance throughout (§10.7); the mean at alpha 1 is the identity and stays defined. |
| Absurd work size for a super-linear export (§9 budgets) | **Error** (`TooMuchWork`, naming the export) before the heavy computation: FFT `n > 1,000,000`, rolling total window samples `> 16,000,000`, autocorrelation direct pair visits `> 40,000,000` on a series over the FFT input cap (otherwise FFT autocovariances), PACF Levinson visits `> 40,000,000`, seasonal filter visits `> 40,000,000`, ADF/AR QR (plus AR prediction and any Box-Cox estimate visits) work `> 40,000,000`, mutual-information pair visits `> 40,000,000`, smoother-fit visits `> 40,000,000`, seasonal-naive period-search pipeline/fit visits `> 40,000,000`. | WASM calls are synchronous/uncancellable: an unbounded quadratic call freezes the page for seconds-to-minutes, while a pre-check turns it into a catchable error the caller can handle by splitting/downsampling upstream. |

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

Count-based and exponentially-weighted rolling windows are
additive, explicitly-opt-in exports (§10.7) with their own
emission and parameter rules; nothing in this section changes,
and the exports above remain the default trailing-time windows.

This is deliberately *not* pandas-style count-based rolling *by
default* (§11).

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
grid_step_ms, max_gap_ms)` is an explicit interpolating operation in
the crate — together with the §10.4
`resample_onto_inferred_grid_series` `"interpolate"` mode, which
reuses these rules verbatim on its inferred lattice, and the §10.6
`interpolate_series` / `upsample_series` kinds, which reuse the
gate below verbatim. Calling any of them is the explicit
request; no other function, default, or option interpolates, fills,
or extrapolates. Grid points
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

Downsampling aggregates, upsampling (explicit §8.2, the §10.4
inferred-grid `"interpolate"` mode reusing §8.2, or the §10.6
kind-parameterised grids) interpolates between
observed endpoints, dense interpolation (§10.6) fills only runs
between observed endpoints, imputation (§10.6) fills only under
its explicit method rules, and everything else — summaries, counts, gap
diagnostics, rolling means — computes solely from observed samples.
No strict operation forward-fills, back-fills, zero-fills, repeats the last
value, or otherwise creates a sample at a timestamp where none was
observed, except for the explicitly requested interpolation and
the §10.6 fills. Merge/alignment (§10.5) are exact-match
operations: a missing sample is an error or a dropped row, never a
filled value.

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
  and its output is finite-checked (weighted form, §8.2). The
  §10.6 cubic spline likewise finite-checks every slope, pivot,
  second derivative, and evaluation (extreme opposite-sign values
  can therefore error `NonFiniteResult` under cubic where the
  weighted linear form stays finite — documented in §10.6).
- Integer durations (window lengths, bucket/grid counts, gap
  comparisons) are computed in `i128` from `i64` bounds and converted
  back with checked conversions. Gaps/counts returned to JS are
  checked through `u32` conversion. Nothing silently wraps, saturates,
  or truncates.

### Work budgets for super-linear exports

The exports/stages below are super-linear in their input shape and
are bounded by deterministic work budgets checked from shape/window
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
| `dominant_fft_series` / `dominant_windowed_fft_series` (§10.11) | input samples `n` | 1,000,000 (`MAX_FFT_POINTS`) |
| `welch_psd_series` / `spectrogram_series` (§10.11) | direct-DFT visits `segments × nperseg × (nperseg/2+1)` | 40,000,000 (`MAX_SPECTRAL_VISITS`); spectrogram *total* output (frequencies + centres + `sxx`) also capped at 1,000,000 entries (`MAX_FEATURE_ENTRIES`) |
| `lomb_scargle_series` (§10.11) | point-frequency visits `observations × frequencies` | 40,000,000 (`MAX_LOMB_SCARGLE_VISITS`); flat output also capped at 1,000,000 entries (`MAX_FEATURE_ENTRIES`) |
| `rolling_mean_series` / `rolling_std_series` / `rolling_features_series` | `sum_i window_size_i` over all anchors | 16,000,000 (`MAX_ROLLING_WINDOW_SAMPLES`) |
| `rolling_mean_window_series` / `rolling_std_window_series` / `rolling_features_window_series` (§10.7) | `sum` of emitted clipped window sizes | 16,000,000 (`MAX_ROLLING_WINDOW_SAMPLES`, shared) |
| `ewma_std_series` (§10.7) | `n * (n + 1)` counted work units (retained admission ceiling; evaluation is one West pass) | 16,000,000 (`MAX_EWMA_STD_VISITS`) |
| `autocorrelation_series` (direct sums) | direct pair visits `sum_{k=0..max_lag} (n-k)` (lag-0 denominator pass included) | 40,000,000 (`MAX_AUTOCORRELATION_PAIR_VISITS`); above it, FFT autocovariances for `n <= MAX_FFT_POINTS`, else `TooMuchWork` |
| `partial_autocorrelation_series` (gamma sums) | direct pair visits `sum_{k=0..max_lag} (n-k)` | 40,000,000 (`MAX_AUTOCORRELATION_PAIR_VISITS`); FFT selection as ACF |
| `partial_autocorrelation_series` (Levinson-Durbin) | `max_lag * (max_lag - 1)` coefficient visits | 40,000,000 (`MAX_PACF_LEVINSON_VISITS`) |
| `partial_autocorrelation_series` with `"ols"` (§10.8) | total QR work `sum_k (n-k)(k+1)^2` over the per-lag regressions | 40,000,000 (`MAX_QR_WORK`), plus the 1,000,000-entry per-design cap (`MAX_DESIGN_ENTRIES`) |
| `seasonal_decompose_series` | `trend_count * filter_len` weighted filter visits | 40,000,000 (`MAX_SEASONAL_FILTER_VISITS`) |
| `stl_decompose_series` (§10.9) | `(outer_iter + 1) * inner_iter * ((n + 2 * period) * (seasonal + 3) + n * (trend + low_pass))` LOESS/moving-average visits | 400,000,000 (`MAX_STL_VISITS`) |
| `mstl_decompose_series` (§10.9) | the sum of the STL visit formula over every per-period fit: `iterations * sum_i (outer_iter + 1) * inner_iter * ((n + 2 * period_i) * (seasonal_i + 3) + n * (trend_i + low_pass_i))` | the summed visits 400,000,000 (`MAX_STL_VISITS`, shared) |
| `augmented_dickey_fuller_series` (QR, explicit mode) | `observations * parameters^2` | 40,000,000 (`MAX_QR_WORK`), plus the 1,000,000-entry design cap; autolag mode (§10.9) instead charges `sum over search candidates of rows_search * parameters_L^2` plus the largest final-fit product, capping the largest candidate/final design at the same entry cap |
| `kpss_test_series` (§10.9) | automatic-lag scan `sum_{i=1..covlags} (n-i)` plus sigma-estimator visits `sum_{i=1..L} (n-i)`, each scan charged separately before its loop | 40,000,000 per scan (`MAX_KPSS_PAIR_VISITS`) |
| `phillips_perron_series` (§10.9) | automatic-bandwidth scan `sum_{i=0..n_init} (m-i)` plus Newey-West estimator visits `sum_{i=1..L} (m-i)` over the `m = n - 1` regression residuals, each scan charged separately before its loop | 40,000,000 per scan (`MAX_PP_PAIR_VISITS`) |
| `zivot_andrews_test_series` (§10.9) | break-loop QR `candidates * rows * parameters^2` with `candidates = n - 2*floor(n*trim)`, `rows = n - used_lag - 1` and `parameters = used_lag + basecols` (`basecols` 4 for `"c"`/`"t"`, 5 for `"ct"`); the up-front ADF search charges its own `MAX_QR_WORK` separately | 200,000,000 (`MAX_ZA_WORK`), plus the 1,000,000-entry cap on one auxiliary design (`MAX_DESIGN_ENTRIES`) |
| `granger_causality_series` (§10.9) | Householder-QR work `sum_{L=1..max_lag} (n-L) * ((2L+1)^2 + (L+1)^2)` over the joint and restricted designs of every lag | 40,000,000 (`MAX_QR_WORK`), plus 1,000,000 entries on the largest joint design (`MAX_DESIGN_ENTRIES`); both checked before any design is allocated |
| `ar_forecast_series` (QR + prediction) | `observations * parameters^2 + (observations + horizon) * order` | 40,000,000 (`MAX_QR_WORK`), plus design-entry and forecast-point caps |
| `feature_selection_series` with `"mutual_info"` | `n_features * rows^2` ordered pair visits | 40,000,000 (`MAX_MUTUAL_INFO_PAIR_VISITS`) |
| `multi_series_feature_selection_series` with `"mutual_info"` (§10.10) | `(n_series - 1) * rows^2` ordered pair visits | 40,000,000 (`MAX_MUTUAL_INFO_PAIR_VISITS`, shared; the error names the multi-entry export) |
| `rfe_series` (RFE, §10.2) | Householder-QR work `rows * Σ_{m} (m + 1)^2` over every fitted size `m = k+1..=n_features` (`k` = requested kept count, clamped; `1` when omitted) | 40,000,000 (`MAX_QR_WORK`), plus the 1,000,000-entry matrix cap (`MAX_FEATURE_ENTRIES`) |
| SES/Holt/Holt-Winters fits | `starts * evaluations_per_start * n` worst-case objective visits | 40,000,000 (`MAX_FORECAST_FIT_SAMPLE_VISITS`) |
| forecast-options smoother fits (§10.12) | expanded `starts * evaluations_per_start * n * candidates` visits, plus one `horizon` term for a Holt-Winters search's winner forecasts (per-candidate fits generate fitted values only; the explicit-period path is the `candidates = 1` case), plus 301·n Box-Cox estimate visits when estimating `lambda` | 40,000,000 (`MAX_FORECAST_FIT_SAMPLE_VISITS`) |
| `seasonal_naive_forecast_options_series` (§10.12) | `candidates * n + horizon` visits (one pipeline/fit visit per observation per candidate, charged for the whole search before the loop, plus one visit per winner forecast step — horizon forecasts are generated only for the winning candidate, never per candidate; the explicit-period path is the `candidates = 1` case) plus 301·n Box-Cox estimate visits when estimating `lambda` | 40,000,000 (`MAX_FORECAST_FIT_SAMPLE_VISITS`) |
| `ar_forecast_options_series` (§10.12) | explicit-order path: `observations * parameters^2 + (observations + horizon) * order` plus 301·n estimate visits; search path: sum over candidate orders of the same per-order units, plus 301·n estimate visits (the search retains the winner's fit — its horizon forecasts are generated once after the loop and covered by the per-candidate `horizon * order` terms; no winner refit repeats QR/fitted work) | 40,000,000 (`MAX_QR_WORK`), plus design-entry cap (per candidate on the search path) |
| `arima_forecast_series` (§10.13) | worst-case CSS objective visits `((starts + polish rounds) * evaluations + 1) * (m*(degAR+degMA+1)*(g+1) + rows*(g^2+g+1))` (the `+ 1` is the final CSS re-evaluation at the incumbent) plus horizon prediction visits and once-per-fit setup visits `m*(total_lag+1)*(g+1) + rows*(total_lag+1) + total_lag^2` (differencing, stage alignment, fitted-value integration, interval polynomial), summed over search candidates when searching (`m` differenced observations, `g` profiled linear parameters; §10.13) | 400,000,000 (`MAX_ARIMA_FIT_VISITS`); lag-term visits are cheaper than smoother sample visits, hence the larger cap for the same synchronous-call bound. Aligned-stage entries `(d+D+1)*(n+horizon)` (one full-length stage per differencing stage, not per unit of total lag) are separately capped at 16,000,000 (`MAX_ARIMA_STAGE_ENTRIES`) so the stage allocation itself stays memory-safe |
| `ar_exog_forecast_series` (§10.13) | `observations * parameters^2 + (observations + horizon) * (order + n_exog)` | 40,000,000 (`MAX_QR_WORK`), plus `MAX_DESIGN_ENTRIES` |
| `ar_direct_forecast_series` (§10.13) | sum over steps `h` of `rows_h * parameters^2`, plus `horizon * (order + n_exog)` prediction visits | 40,000,000 (`MAX_QR_WORK`), plus `MAX_DESIGN_ENTRIES` per step model |
| `residual_diagnostics_series` (§10.13) | `n * max_lag` direct ACF pair visits | 40,000,000 (`MAX_AUTOCORRELATION_PAIR_VISITS`, shared) |
| `forecast_backtest_series` (§10.14) | sum over folds of that fold's fit plus horizon-forecast worst case: smoother `starts * evaluations * train_n + horizon`; AR `observations * parameters^2 + (observations + horizon) * order`; Theta `3 * 500 * train_n` plus `(period + 1) * train_n` classical-filter visits plus `horizon`; seasonal-naive `train_n + horizon` (each fold generates its whole `horizon`-step forecast, one charged visit per step, as the §10.12 searches charge their winner's deferred forecasts) | 400,000,000 (`MAX_BACKTEST_VISITS`), checked after fold construction and before the first refit |
| `var_*_series` (§10.15) | fit Householder-QR work `n_series * nobs * params^2` (selection sums it over `p = 1..=maxlags` on the common window), MA/orthogonalisation `(sum_{h=1..periods} min(h, order) + 3*periods + 1) * n_series^3 + periods * n_series^2`, recursive prediction `steps * n_series * (1 + n_exog + order * n_series)` | QR and MA/prediction work each 40,000,000 (`MAX_QR_WORK` / `MAX_VAR_VISITS`); designs 1,000,000 entries (`MAX_DESIGN_ENTRIES`); forecast points 1,000,000 (`MAX_FORECAST_POINTS`); outputs 1,000,000 entries (`MAX_MULTISERIES_ENTRIES`) |
| `johansen_cointegration_series` (§10.18) | level detrending `2 * observations * n_series` for the mean (`det_order = 0`) or `9 * observations * n_series` for the linear-trend QR (`det_order = 1`); auxiliary QR `2 * n_series * T * (k_ar_diff*n_series + d + 1)^2` with `T = observations - k_ar_diff - 1` and `d = 1` when `det_order >= 0` (the shared design is factorised once per target column); moment products `T * 2*n_series^2`; eigen/normalisation `128 * n_series^3` | 40,000,000 (`MAX_JOHANSEN_VISITS`); the aggregate auxiliary QR term also 40,000,000 (`MAX_QR_WORK`); auxiliary design 1,000,000 entries (`MAX_DESIGN_ENTRIES`); output 1,000,000 entries (`MAX_MULTISERIES_ENTRIES`) |
| `vecm_fit_series` / `vecm_forecast_series` (§10.19) | data/lag layout `T * K * (k_ar_diff + 1)`; augmented QR `(3*K + d) * T * (q + 1)^2` with `q = k_ar_diff*K + out + n_exog` (two target blocks then the `K` short-run equations); moment products `T * (K^2 + K*(K+d) + (K+d)^2)`; eigen/normalisation `128 * (K+d)^3 + 4*r^3`; forecast recursion `steps * K * (out + n_exog + k_ar*K)` | 40,000,000 (`MAX_VECM_VISITS`); the aggregate QR term also 40,000,000 (`MAX_QR_WORK`); design 1,000,000 entries (`MAX_DESIGN_ENTRIES`); output 1,000,000 entries (`MAX_MULTISERIES_ENTRIES`); forecasts 1,000,000 points (`MAX_FORECAST_POINTS`) and prediction work 40,000,000 (`MAX_VAR_VISITS`) |
| `ets_forecast_series` (§10.13) | `sum over candidates of starts * evaluations * n * 3` smoothing visits (level, trend, one ring-buffered seasonal slot) plus the winner's `2 * horizon * filter_dimension^3` interval propagation (two dense `d x d` matrix products per step) | 400,000,000 (`MAX_ETS_FIT_VISITS`) |
| `unobserved_components_forecast_series` (§10.16) | `starts * evaluations_per_start * n * state_dim^3` dense Kalman covariance visits plus the winner's `2 * horizon * state_dim^3` forecast propagation | 400,000,000 (`MAX_UC_FIT_VISITS`); the core filter also enforces `MAX_STATESPACE_VISITS` / `MAX_STATESPACE_STATE_ENTRIES` per pass |
| `varmax_fit_series` / `varmax_forecast_series` (§10.20) | `evaluation_pool * per-evaluation work` (one shared pool: the two-step start runs first) with one evaluation = one multivariate filter pass `rows * (state_dim^3 + K*state_dim^2 + K^3)` + Lyapunov doubling `<= 256 * state_dim^3` (85 squarings x 3 dense products) + stationarity retraction `(1 + 12) * (24 * ((p*K)^3 + (q*K)^3) + 26 * ((p*K)^2 + (q*K)^2))` (certified Gelfand upper bounds: 24 companion squarings per check, at most 13 checks per AR/MA block), plus the two-step OLS start with its rank-deficient ridge retry (`K * (2*rows*regressors^2 + regressors^3)` per design, `regressors = d + e + p*K` for the AR design and `q*K` for the MA regression on `rows - p - q` rows), the quasi-Newton inverse-Hessian workspace `parameters^2`, the final stationarity check `24 * (p*K)^3 + 26 * (p*K)^2`, the winner's numerical Hessian `2 * parameters^2` likelihood evaluations (filter + Lyapunov, no retraction) and the forecast propagation `steps *` one likelihood evaluation | 400,000,000 (`MAX_VARMAX_FIT_VISITS`); one evaluation pool derived from the budget and clamped to `200..=4,000` (below 200 errors `TooMuchWork`); the two-step start runs first and the zero-AR/MA and half-shrunk fallbacks only with the remaining `>= 100` evaluations; the multivariate filter also enforces `MAX_STATESPACE_VISITS` / `MAX_STATESPACE_STATE_ENTRIES` per pass; output 1,000,000 entries (`MAX_MULTISERIES_ENTRIES`) and forecasts 1,000,000 points (`MAX_FORECAST_POINTS`), with intervals capped at 1,000,000 entries |
| `arch_lm_test_series` (§10.17) | auxiliary-regression QR work `rows * parameters^2` with `rows = n - lags`, `parameters = lags + 1` | 40,000,000 (`MAX_QR_WORK`), plus 1,000,000 design entries (`MAX_DESIGN_ENTRIES`) |
| `garch_volatility_series` (§10.17) | `(starts * evaluations_per_start + 16 + 1) * n` likelihood sample visits (the optimiser, arch's 16-candidate starting grid and the returned variance path) plus `horizon` forecast steps | 40,000,000 (`MAX_GARCH_FIT_VISITS`); `starts = 5`, evaluations per start derived from the budget and clamped to `100..=2,000` (below 100 errors `TooMuchWork`) |
| `gjr_garch_volatility_series` (§10.17) | `(starts * evaluations_per_start + 64 + 1) * n` likelihood sample visits (the optimiser, arch's 64-candidate GJR starting grid and the returned variance path) plus `horizon` forecast steps | 40,000,000 (`MAX_GARCH_FIT_VISITS`, shared); `starts = 5`, evaluations per start derived from the budget and clamped to `100..=2,000` (below 100 errors `TooMuchWork`) |
| `egarch_volatility_series` (§10.17) | `(starts * evaluations_per_start + 48 + 1) * n` likelihood sample visits (the optimiser, arch's 48-candidate EGARCH starting grid and the returned variance path) plus `horizon` forecast steps | 40,000,000 (`MAX_GARCH_FIT_VISITS`, shared); `starts = 5`, evaluations per start derived from the budget and clamped to `100..=2,000` (below 100 errors `TooMuchWork`) |
| `kalman_filter` state-space core (§10.13) | `observations * state_dim^3` dense covariance work (`T P T'` products dominate a step), plus `observations * state_dim` stored state entries for each of the predicted/filtered mean buffers | 400,000,000 (`MAX_STATESPACE_VISITS`) and 4,000,000 (`MAX_STATESPACE_STATE_ENTRIES`) |
| merge/alignment outputs (§10.5) | output entries `rows x series` | 1,000,000 (`MAX_MULTISERIES_ENTRIES`), checked before allocating |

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
| `descriptive_stats_series` | `(timestamps_ms, values, ddof, bias_corrected) => Float64Array` | fixed order `[count, sum, min, max, mean, std, skew, kurtosis_excess]` under the explicit SciPy options (defaults `(0, false)` = population moments, §10.8) |
| `rolling_std_series` | `(timestamps_ms, values, window_ms) => Float64Array` | one population std per input sample (§7 window) |
| `autocorrelation_series` | `(timestamps_ms, values, max_lag, adjusted, fft, alpha, bartlett_confint) => Float64Array` | lags `0..=max_lag` in observations; lag 0 = 1; with `alpha > 0`, flat `[acf, lower, upper]` (§10.8) |
| `partial_autocorrelation_series` | `(timestamps_ms, values, max_lag, method, alpha) => Float64Array` | lags `0..=max_lag` in observations; lag 0 = 1; with `alpha > 0`, flat `[pacf, lower, upper]` (§10.8) |
| `augmented_dickey_fuller_series` | `(timestamps_ms, values, max_lag, regression, autolag, exog, n_exog) => Float64Array` | `[statistic, p_value, critical_1pct, critical_5pct, critical_10pct, used_lag]` (explicit-mode defaults `autolag=""`, `exog=[]`, `n_exog=0`; §10.9) |
| `kpss_test_series` | `(timestamps_ms, values, regression, nlags_mode, nlags) => Float64Array` | `[statistic, p_value, lags, critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]` (§10.9) |
| `phillips_perron_series` | `(timestamps_ms, values, regression, lags_mode, lags) => Float64Array` | `[statistic, p_value, lags, critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]` (§10.9) |
| `granger_causality_series` | `(timestamps_ms, y, x, max_lag) => Float64Array` | flat lag-major `9 * max_lag`: per lag `[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p, params_f, params_f_p]` (§10.9) |
| `seasonal_decompose_series` | `(timestamps_ms, values, period, model, two_sided, extrapolate_trend, zone) => Float64Array` | flat `[seasonal (n), trend (m), resid (m)]`, `m = n - filter_len + 1` without extrapolation, `m = n` with it (defaults `two_sided=true`, `extrapolate_trend="0"`, explicit `period`; §10.9) |
| `stl_decompose_series` | `(timestamps_ms, values, period, seasonal, trend, low_pass, robust, inner_iter, outer_iter) => Float64Array` | flat `[seasonal (n), trend (n), resid (n)]`, full-length components (zero window/iteration sentinels select the statsmodels defaults; §10.9) |
| `mstl_decompose_series` | `(timestamps_ms, values, periods, seasonal, trend, low_pass, iterate, inner_iter, outer_iter) => Float64Array` | flat `[trend (n), seasonal_1 (n), ..., seasonal_k (n), resid (n)]`, full-length components (zero window/iteration sentinels select the statsmodels MSTL defaults; §10.9) |
| `lag_features_series` | `(timestamps_ms, values, max_lag) => Float64Array` | flat `(n - max_lag) × max_lag` row-major, row `t` aligns to target `x_t` (§10.2) |
| `differenced_series` | `(timestamps_ms, values, lag) => Float64Array` | `x_t - x_{t-lag}` for `t = lag..n-1` |
| `rolling_features_series` | `(timestamps_ms, values, window_ms) => Float64Array` | flat `n × 7` row-major, `[mean, std, min, max, median, slope, autocorr_lag1]` per sample (§7 window) |
| `rolling_mean_window_series` | `(timestamps_ms, values, kind, window, min_periods) => Float64Array` | one mean per *emitted* count-window anchor, in anchor order (§10.7) |
| `rolling_std_window_series` | `(timestamps_ms, values, kind, window, min_periods) => Float64Array` | one population (`ddof=0`) std per emitted anchor (§10.7) |
| `rolling_features_window_series` | `(timestamps_ms, values, kind, window, min_periods) => Float64Array` | flat `rows × 7` row-major over emitted anchors (§10.7; §10.2 columns) |
| `ewma_series` | `(timestamps_ms, values, mode, parameter, adjust) => Float64Array` | one EWMA mean per observation (§10.7) |
| `ewma_std_series` | `(timestamps_ms, values, mode, parameter, adjust) => Float64Array` | one bias-corrected EWMA std per observation (§10.7) |
| `dominant_fft_series` | `(timestamps_ms, values) => Float64Array` | `[period_samples, power, bin_index, frequency]` |
| `feature_selection_series` | `(features, target, n_features, method, k?, threshold?, threshold_mode?, mutual_info_mode?) => Float64Array` | flat `[scores (n_features), ranking (n_features)]`, plus `support (n_features, 0/1)` when `k`/`threshold` is supplied, over the row-major matrix (§10.2) |
| `rfe_series` | `(features, target, n_features, k?) => Float64Array` | flat `[ranking (n_features)]`, plus `support (n_features, 0/1)` when `k` is supplied; recursive OLS elimination matching scikit-learn `RFE(LinearRegression(), step=1)` (§10.2) |
| `seasonal_naive_forecast_series` | `(timestamps_ms, values, period, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = period` (§10.3) |
| `simple_exponential_smoothing_forecast_series` | `(timestamps_ms, values, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = 1` (§10.3) |
| `holt_forecast_series` | `(timestamps_ms, values, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = 1` (§10.3) |
| `holt_winters_forecast_series` | `(timestamps_ms, values, period, horizon, model) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = 0` (§10.3) |
| `ar_forecast_series` | `(timestamps_ms, values, order, horizon) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = order` (§10.3) |
| `theta_forecast_series` | `(timestamps_ms, values, period, horizon, deseasonalize) => Float64Array` | flat `[forecasts (horizon), mae, rmse, mape]`, fitted window from `t = 1`; `period` consulted only when `deseasonalize` (§10.3) |
| `forecast_backtest_series` | `(timestamps_ms, values, model, horizon, mode, initial_train, step, period, order) => Float64Array` | flat per-fold `[origin, one-step forecast/error, h-step forecast/error]` blocks then `mae, rmse, mape` (`mape` is `NaN` when a scored actual is zero); full test blocks `[origin, origin+horizon)` only, origins spaced by `step` from `n-horizon` back to the first origin with `initial_train` training samples (§10.14) |
| `ets_forecast_series` | `(timestamps_ms, values, period, horizon, criterion, alpha) => Float64Array` | flat `[forecasts (horizon), lower (horizon), upper (horizon), selected_code, aic, bic]`; `selected_code = error*6 + trend*3 + seasonal`; intervals at level `1 - alpha` (`alpha = 0` = `0.05`) (§10.13) |
| `unobserved_components_forecast_series` | `(timestamps_ms, values, model, seasonal_period, cycle, ar_order, horizon, alpha) => Float64Array` | flat `[forecasts (horizon), lower (horizon), upper (horizon), log_likelihood, aic, bic, parameters...]` over the documented structural model menu; intervals at level `1 - alpha` (`alpha = 0` = `0.05`) (§10.16) |
| `arch_lm_test_series` | `(timestamps_ms, values, lags) => Float64Array` | `[lm_statistic, lm_p_value, f_statistic, f_p_value, lags]`; `lags = 0` selects statsmodels' default `min(10, n // 5)` (§10.17) |
| `garch_volatility_series` | `(timestamps_ms, values, horizon) => Float64Array` | `[mu, omega, alpha, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` over the constant-mean GARCH(1,1) (§10.17) |
| `gjr_garch_volatility_series` | `(timestamps_ms, values, horizon) => Float64Array` | `[mu, omega, alpha, gamma, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` over the constant-mean GJR-GARCH(1,1) (§10.17) |
| `egarch_volatility_series` | `(timestamps_ms, values, horizon) => Float64Array` | `[mu, omega, alpha, gamma, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` over the constant-mean EGARCH(1,1) (§10.17) |
| `arima_forecast_series` | `(timestamps_ms, values, p, d, q, big_p, big_d, big_q, seasonal_period, horizon, criterion, max_order, exog, future_exog, n_exog, alpha) => Float64Array` | flat `[forecasts (horizon), lower?, upper?, mae, rmse, mape, aic, bic, p, q, P, Q]` (§10.13) |
| `ar_exog_forecast_series` | `(timestamps_ms, values, order, horizon, exog, n_exog, future_exog, alpha) => Float64Array` | flat `[forecasts (horizon), lower?, upper?, mae, rmse, mape]` (§10.13) |
| `ar_direct_forecast_series` | `(timestamps_ms, values, order, horizon, exog, n_exog, future_exog, alpha) => Float64Array` | flat `[forecasts (horizon), lower?, upper?, mae, rmse, mape]`; direct (non-recursive) strategy (§10.13) |
| `residual_diagnostics_series` | `(timestamps_ms, residuals, max_lag, model_df) => Float64Array` | flat `[acf_1..acf_max_lag, lb_statistic, lb_p_value, df]` (§10.13) |
| `infer_frequency_series` | `(timestamps_ms, zone) => string` | pandas-style frequency label or `IRREGULAR_FREQUENCY` error (§10.4) |
| `has_regular_grid_series` | `(timestamps_ms, zone) => boolean` | `true` iff the axis is one complete lattice in `zone` (§10.4) |
| `iso_timestamp_to_epoch_ms` | `(text) => bigint` | UTC epoch-ms; naive text = UTC, `:60` rejected (§10.4) |
| `zoned_timestamp_to_epoch_ms` | `(text, zone) => bigint` | epoch-ms of a local wall time; DST gap/overlap are errors (§10.4) |
| `epoch_ms_to_iso_timestamp` | `(timestamp_ms, zone) => string` | ISO text in `zone` with the offset in effect (§10.4) |
| `business_day_grid_series` | `(start_ms, end_ms, zone) => BigInt64Array` | zone-local Mon-Fri midnights in `[start_ms, end_ms)` (§10.4) |
| `resample_onto_inferred_grid_series` | `(timestamps_ms, values, zone, mode, aggregation, max_gap_ms) => Float64Array` | aggregate/interpolate onto the inferred lattice (§10.4) |
| `sort_series` | `(timestamps_ms, values, direction) => Float64Array` | values in stable-sorted order; axis = sorted input axis (§10.5) |
| `deduplicate_series` | `(timestamps_ms, values, policy) => Float64Array` | one value per sorted unique timestamp (§10.5) |
| `concat_series` | `(timestamps_ms, values, series_lengths) => Float64Array` | stacked values in partition order (§10.5) |
| `merge_series` | `(timestamps_ms, values, series_lengths, join_mode, missing_policy) => Float64Array` | flat row-major `rows x series`; rows = join set ascending (§10.5) |
| `align_series` | `(timestamps_ms, values, series_lengths, grid_timestamps_ms, missing_policy) => Float64Array` | flat row-major on the explicit grid (§10.5) |
| `align_series_onto_inferred_grid` | `(timestamps_ms, values, series_lengths, zone, missing_policy) => Float64Array` | flat row-major on the pooled inferred lattice (§10.5) |
| `impute_series` | `(timestamps_ms, values, method) => Float64Array` | one filled value per input sample; NaN = missing (§10.6) |
| `interpolate_series` | `(timestamps_ms, values, kind, max_gap_ms) => Float64Array` | one interpolated value per input sample; NaN = missing (§10.6) |
| `upsample_series` | `(timestamps_ms, values, grid_start_ms, grid_end_ms, grid_step_ms, max_gap_ms, kind) => Float64Array` | one value per grid point over the observed samples; NaN rows dropped (§10.6) |
| `multi_series_feature_selection_series` | `(values, n_series, target_index, method) => Float64Array` | flat `[scores (n_series-1), ranking (n_series-1, original column indices)]` over the row-major multi-entry matrix (§10.10) |
| `calendar_sine_series` | `(timestamps_ms, period, zone) => Float64Array` | one `sin(π·f)` per timestamp, `f` = epoch fraction of its zone-local day/week/month/year (§10.10) |
| `lag_lead_features_series` | `(timestamps_ms, values, lags, leads) => Float64Array` | flat `(n - max_lag - max_lead) × (len(lags)+len(leads))` row-major; lags then leads in caller order; leads are explicit future reads (§10.11) |
| `calendar_features_series` | `(timestamps_ms, features, zone) => Float64Array` | flat `n × k` row-major zone-local calendar fields/cyclic encodings in caller order (§10.11) |
| `scale_matrix_series` | `(fit_features, features, n_features, method) => Float64Array` | transformed matrix, same shape as `features`; parameters fitted on `fit_features` only (§10.11) |
| `one_hot_encode_series` | `(fit_values, values, n_features) => Float64Array` | flat `rows × Σcategories` row-major; categories from the fit matrix per column ascending (§10.11) |
| `rolling_features_selected_series` | `(timestamps_ms, values, window_ms, columns) => Float64Array` | flat `n × k` row-major subset/order of the §10.2 columns over the §7 window (§10.11) |
| `rolling_features_window_selected_series` | `(timestamps_ms, values, kind, window, min_periods, columns) => Float64Array` | flat `rows × k` over emitted count anchors (§10.11; §10.7 emission) |
| `welch_psd_series` | `(timestamps_ms, values, fs, window, nperseg, noverlap, scaling, normalised) => Float64Array` | flat `[frequencies (bins), psd (bins)]`, SciPy `signal.welch` segment averaging (§10.11) |
| `spectrogram_series` | `(timestamps_ms, values, fs, window, nperseg, noverlap, scaling, normalised) => Float64Array` | flat `[frequencies (bins), segment_centres (segments), sxx (bins×segments freq-major)]` (§10.11) |
| `dominant_windowed_fft_series` | `(timestamps_ms, values, window, normalised) => Float64Array` | `[period, power, bin, frequency, phase, normalised_power]` of the windowed periodogram (§10.11) |
| `lomb_scargle_series` | `(timestamps_ms, values, frequencies, frequency_start, frequency_end, frequency_step, normalised, include_peak) => Float64Array` | `[frequencies (m), powers (m)]` (+ `[peak_frequency, peak_power]`), SciPy `signal.lombscargle` on the irregular axis (§10.11) |

### 10.1 Analytics exports: observation-order semantics

The analytics exports (`descriptive_stats_series`,
`rolling_std_series`, `autocorrelation_series`,
`partial_autocorrelation_series`, `augmented_dickey_fuller_series`,
`granger_causality_series` (one validated axis plus a second,
equal-length finite column), `seasonal_decompose_series`,
`stl_decompose_series`) reuse
`validate_series` unchanged, then
apply the following conventions — the descriptive/ACF/PACF options
statsmodels or SciPy exposes are passed through explicitly with
default-preserving values (§10.8; §11 tabulates the remaining
deviations):

- **Lags and periods count observations, not milliseconds.**
  `max_lag` and `period` are counts of samples in series order, the
  statsmodels convention. Timestamps are validated (strictly
  increasing, finite values) but their millisecond spacing never
  becomes a lag or a period, and no cadence is inferred (§1): a
  monthly series has period 12 whatever its month lengths in ms.
  Callers must supply one row per expected sample; a missing sample
  is a gap in the axis (§4), which these observation-order statistics
  do not detect or bridge — they operate on the rows as given.
  §10.4 states that regular-grid assumption explicitly and provides
  the `has_regular_grid_series` gate and inferred-grid resampling
  for callers who need it enforced; these exports themselves keep
  their signatures and behaviour unchanged.
- **Descriptive moments** take explicit SciPy options (§10.8):
  `ddof` (`0` population — the default — or `1` sample) and
  `bias_corrected` (`false` keeps SciPy's `bias=True` defaults for
  `skew`/`kurtosis_excess`, Fisher excess). The defaults are the
  population moments byte-for-byte as before. A constant (or
  single-point) series has undefined skew/kurtosis: SciPy returns
  NaN, this contract raises `ZeroVariance` (`ddof=1` on one sample
  raises `InsufficientSamples` first, §10.8). `rolling_std_series`
  stays the population std over the §7 trailing window, so an
  anchor-only window yields `0`.
- **ACF** defaults to statsmodels `acf(adjusted=False)` (direct
  formula equal to its FFT path) with the §10.8 explicit
  `adjusted`/`fft`/`alpha`/`bartlett_confint` options;
  `max_lag = 0` returns `[1.0]` for any valid series, otherwise
  `max_lag < n` is required — statsmodels silently truncates
  oversized `nlags`, this contract errors (`LagTooLarge`).
  Autocovariance sums are direct up to
  `MAX_AUTOCORRELATION_PAIR_VISITS` pair visits and FFT-based
  `O(n log n)` above it (`n <= MAX_FFT_POINTS`), the same
  direct/FFT split statsmodels exposes as an option but selected
  here by work size (§9) unless `fft=true` (§10.8); lag 0 is
  always exactly `1.0`.
- **PACF** defaults to statsmodels' `ywadjusted` (Levinson-Durbin
  on the adjusted autocovariances, equal to its Yule-Walker
  solver) with the §10.8 explicit `method` (`ywadjusted`/`ld`/`ols`)
  and `alpha` options. `max_lag = 0` returns `[1.0]`
  (statsmodels coerces `nlags=0` to 1; this contract does not),
  otherwise `max_lag <= n/2`, statsmodels'
  domain. The adjusted autocovariances follow the ACF direct/FFT
  selection; the Levinson-Durbin recursion is budgeted separately
  (§9) because it stays quadratic in `max_lag`.
- **ADF** takes `max_lag`, `regression`
  (`"c"`/`"ct"`/`"ctt"`/`"n"`, trimmed, case-sensitive), `autolag`,
  and optional exogenous regressors (§10.9): the default
  `autolag=""`/`"none"` keeps the explicit lag exactly as before
  (no search, no inferred `maxlag`), while `"AIC"`/`"BIC"`/
  `"t-stat"` run statsmodels' search (with `max_lag=0` selecting
  its inferred cap) and `exog` appends caller regressors beyond
  the reference. The used lag is returned at flat index 5. The
  domain matches statsmodels (`max_lag <= n/2 - ntrend - nexog - 1`,
  more regression observations than parameters, non-constant
  series). The t-statistic comes from a Householder-QR
  least-squares solve; the p-value and 1%/5%/10% critical values
  are MacKinnon's response-surface approximations exactly as in
  statsmodels (`mackinnonp`/`mackinnoncrit`, sample size =
  regression observations, regression-only tables also when exog
  is present — §10.9). Singular designs and perfect fits error
  (`SingularDesign`/`ZeroResidualVariance`) where statsmodels falls
  back to a pseudo-inverse. The returned p-value tests the
  unit-root null: above the chosen level, the null cannot be
  rejected. The QR work is budgeted (§9, §10.9).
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
  extreme-value overflow behaviour. The §10.9 options add the
  one-sided filter, `extrapolate_trend` edge fills, and
  `period = 0` inference from the §10.4 frequency, all with the
  defaults above reproducing this bullet byte-for-byte.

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
  windows regardless of the per-row past-only rule. Non-contiguous
  lag selections and explicit future (lead) columns exist only in
  the separate §10.11 `lag_lead_features_series` export — never in
  this default matrix.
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
  centred copies — identically valued, fewer passes. The
  count-window counterpart `rolling_features_window_series`
  (§10.7) evaluates the same columns over emitted count windows
  (trailing/centred/forward); EWMA has no finite window slice
  and defines no feature rows.
- **Differencing.** `differenced_series(ts, x, lag)` returns
  `x_t − x_{t−lag}` for `t = lag..n−1` (`lag = 1`: ordinary first
  difference), finite-checked per term (opposite extremes error).
- **Alignment/leakage per feature kind.** Lag features pair with
  target `x_t`. Rolling features and differences at index `t` use
  `x_t` itself, so they are leak-free only for targets depending
  strictly on later samples (e.g. predicting `x_{t+1}`) — pairing
  them with target `x_t` leaks the anchor. Centred/forward count
  rows (§10.7) additionally read samples after the anchor, so
  they leak even as `x_t` features in that pairing. `dominant_fft_series`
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
  defaults fixed: `n_neighbors = 3`, continuous features/target in
  the default `"continuous"` mode (the discreteness modes are under
  "Mutual-information discreteness modes" below), Kraskov estimator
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
  index. For the non-negative criteria (F/MI) this is SelectKBest's
  top-k selection, the ranking prefix `ranking[..k]`; Pearson/
  Spearman rank by `|score|` while SelectKBest orders the signed
  score, so the correlation subsets agree only when no correlation
  crossing the cut is negative (e.g. `r = [0.9, -0.95]`, `k = 1`:
  this contract keeps feature 1, SelectKBest keeps feature 0). See
  §11 for sklearn's tie handling difference.
  Scores are returned for all features (the optional support mask
  below is additive, never a hidden score truncation).
- **Selection options (explicit; default output unchanged).**
  `feature_selection_series` takes optional trailing `k` (`u32`),
  `threshold` (`f64`), `threshold_mode` and `mutual_info_mode`
  strings. With none supplied the output is exactly the historical
  `[scores, ranking]`. With `k` and/or `threshold` supplied it is
  `[scores (n), ranking (n), support (n)]`, where `support` is `0`/`1`
  in feature order and is `1` exactly for the kept features: walk
  `ranking` best-first, keep a feature when (no threshold, or the
  criterion is `>= threshold` under `"at_least"` / `<= threshold`
  under `"at_most"`; both inclusive) and, when `k` is supplied, at
  most the first `k` features passing that filter. So the
  `ranking` entries with support are its best-first order, and for
  F/MI (non-negative criteria) `scores[support == 1]` is exactly the
  SelectKBest score subset; for Pearson/Spearman the `|score|`
  ordering can differ from SelectKBest's signed ordering, as above.
  `k = 0` keeps nothing; `k > n_features` is clamped to `n_features`
  (exactly SelectKBest's `[-k:]` slice behaviour), never an error and
  never a truncation inconsistent with the ranking. The threshold
  compares the same criterion as the ordering (`|score|` for
  Pearson/Spearman, the raw score for F/MI); a NaN/infinite
  threshold is `InvalidSelectionThreshold`. `threshold_mode`
  defaults to `"at_least"` and is consulted only with a threshold;
  `mutual_info_mode` is consulted only for `"mutual_info"`.
- **Mutual-information discreteness modes.** `mutual_info_mode`
  selects scikit-learn's `_compute_mi` combination:
  `"continuous"` (default, Kraskov CC as above),
  `"discrete_features"` (`mutual_info_regression(
  discrete_features=True)`: discrete columns stay raw and the
  continuous target is scaled/jittered exactly as above),
  `"discrete_target"` (`mutual_info_classif(discrete_features=False)`:
  continuous columns are scaled/jittered and the discrete target
  stays raw), and `"discrete"` (`mutual_info_classif(
  discrete_features=True)`: the `mutual_info_score` contingency
  estimator on both sides, no jitter). Discrete sides are
  integer-coded columns (any finite `f64` labels; integrality is the
  caller's coding convention). Continuous sides keep the seed-42
  MT19937 jitter replication; discrete sides consume no jitter
  draws. CD/DC are the Ross estimator with the same
  `n_neighbors = 3`, DD the natural-log contingency MI; a discrete
  column with no repeated label in a CD/DC pair is a
  `NoRepeatedLabel` error (row and distinct-label counts in the
  message; scikit-learn raises or returns NaN there), and constant
  columns/targets stay `ZeroVariance` as
  everywhere in this contract (scikit-learn can return 0). The
  AirPassengers lag matrix and a discretised AirPassengers case are
  verified against SelectKBest and `mutual_info_regression`/
  `mutual_info_classif` respectively.
- **Recursive feature elimination (RFE).** `rfe_series(features,
  target, n_features, k?)` takes the same flat row-major
  `rows × n_features` matrix and aligned target as
  `feature_selection_series`, and recursively fits the OLS model
  `target ~ [1, remaining features]` (Householder QR). Each iteration
  eliminates exactly one feature (`step = 1`): the one with the
  smallest absolute fitted coefficient. `LinearRegression` does not
  standardise, so these are the raw `coef_` magnitudes scikit-learn
  squares, not z-scores; exact coefficient-magnitude ties eliminate
  the lower feature index (scikit-learn's stable ascending argsort).
  `ranking` is scikit-learn's `ranking_`: `1` for kept features and
  `2, 3, ...` for eliminated ones, larger meaning eliminated earlier
  (every elimination round increments all already-eliminated
  features). `k` is optional and clamped to `0..=n_features`: with
  `k` supplied elimination stops at `k` (`0` eliminates everything,
  `>= n_features` keeps everything) and the flat output is
  `[ranking (n_features as f64), support (n_features, 0/1)]` with
  support exactly `ranking == 1` (scikit-learn's `support_`); without
  `k` it runs to one feature and returns `[ranking]` only, the
  complete elimination order (`n_features` = first eliminated, ...,
  `2` = last eliminated, `1` = survivor; scikit-learn's `ranking_`
  for `n_features_to_select = 1`). Validation reuses the selection
  rules: shape (`InvalidFeatureShape`; empty target `EmptyInput`),
  finite entries, the `MAX_FEATURE_ENTRIES` matrix cap, at least
  `n_features + 1` rows (`InsufficientObservations` for the
  intercept-plus-features design; scikit-learn's SVD fit also accepts
  an underdetermined matrix), constant column or target
  (`ZeroVariance`), and the QR work budget (§2.6). A collinear design
  is `SingularDesign`. The golden cases verify elimination order,
  `ranking_` and `support_` against scikit-learn `RFE` exactly.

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
  The §10.12 `*_forecast_options_series` exports layer damped
  trend, transforms, internal preprocessing, wider smoothing
  search, and `AIC`/`BIC` order/period selection over these same
  cores without changing this section's exports.
- **Theta method** (`theta_forecast_series(ts, values, period,
  horizon, deseasonalize)`). The forecast combines a linear trend and
  an SES level with the Theta(2) weights (1/2 each), following
  statsmodels `ThetaModel`: when `deseasonalize`, remove the classical
  decomposition's seasonal component at `period` (multiplicative when
  every value is positive, additive otherwise; a multiplicative
  decomposition whose seasonal index is non-positive falls back to
  additive, as statsmodels does), giving `y~`; fit the OLS slope `b0`
  of `y~` on `u = 0..n−1`; fit SES with initial level `y~_0` and
  `alpha` optimised for SSE over `t = 1..n−1`; forecast step
  `h = 1..horizon` as
  `0.5·b0·(h−1 + 1/alpha − (1−alpha)^n/alpha) + level` (the
  `h`-dependent term is omitted at `alpha = 0`), then add (additive)
  or multiply (multiplicative) the seasonal index for phase
  `(n + h − 1) mod period`. `deseasonalize = false` ignores `period`
  entirely (statsmodels' behaviour; `period = 0` is accepted), while
  `true` requires the classical domain `period >= 2` with at least
  two complete cycles. Training metrics cover `t = 1..n−1` on the raw
  scale: the SES one-step fitted values re-seasonalised with the
  in-sample seasonal indices (the SES component's fitted window, as
  for SES). The statsmodels seasonality ACF test is deliberately not
  run (`use_test=False`): the explicit `deseasonalize` flag decides.
  `n >= 2` is required, and a constant series is `ZeroVariance`
  (every `alpha` fits exactly, so the smoothing parameter is
  unidentifiable). `alpha` comes from the same deterministic
  multi-start Nelder-Mead as the smoothers (starts
  `{0.1, 0.5, 0.9}`, 500 evaluations per start); `3 · 500 · n` work is
  checked against `MAX_FORECAST_FIT_SAMPLE_VISITS` before optimisation
  (implied `n <= 26,666`), on top of the decomposition's own
  `MAX_SEASONAL_FILTER_VISITS` budget. Verification against
  statsmodels on the AirPassengers/CO2 splits uses per-case relative
  tolerances (forecasts and metrics 1e-4 deseasonalised, 1e-3
  without: the SES optimum sits on the `alpha = 1` boundary there,
  where statsmodels stops at 0.99987).

### 10.4 Calendar/frequency exports: inference, regular grids, zones

These exports add the calendar-aware axis the core contract
deliberately lacked, *additively*: every §10.1-§10.3 export keeps
its signature, defaults, and observation-order semantics, and none
of them infers a cadence internally. Calling inference or
resampling is the explicit opt-in, exactly like calling
`upsample_series_linear` is the explicit opt-in to interpolate.

**Where the logic lives (decision).** The calendar arithmetic is
hand-rolled Rust in `src/calendar.rs` (proleptic Gregorian civil
date conversions in `i128`, explicit zone rules below), with **no
new dependency** — `wasm-bindgen` remains the only runtime
dependency. A JS-side helper was rejected: `Intl`/host `Date`
behaviour follows the host tz database and engine, so the same
call could resolve differently per browser and could not be pinned
by the golden fixtures that verify native and WASM builds against
each other. The cost of the Rust placement is a deliberately small
supported zone set instead of a tz database (see below), and a
small, measured artefact increase recorded in `README.md`
("Release artefact size") in the same change — the size gate
(`verification/check_release_artefact.py`) re-measures it. General
IANA zones are an explicit `UNKNOWN_TIME_ZONE` error, never a
nearest-match guess.

**Zones and DST.** The `zone` argument (trimmed, case-sensitive) is
`"UTC"` (or `"Z"`), a fixed offset `"+HH:MM"`/`"-HHMM"` (hours
00-23), `"America/New_York"`, or `"Europe/London"`. The two named
zones carry only their modern rules, applied proleptically inside
a stated era and rejected outside it (`INVALID_DATE_TIME`):
`America/New_York` EST (-5h)/EDT (-4h), DST from the second Sunday
of March 02:00 local standard time to the first Sunday of November
02:00 local daylight time, years 2007-2099; `Europe/London`
GMT (0)/BST (+1h), DST from the last Sunday of March 01:00 UTC to
the last Sunday of October 01:00 UTC, years 1996-2099. Resolving a
local wall time tries each candidate offset and keeps the instants
the zone actually has: zero matches is `NONEXISTENT_LOCAL_TIME`,
two distinct matches is `AMBIGUOUS_LOCAL_TIME`. Converting an
instant never has this problem (the offset in effect is unique).

- **ISO parsing** (`iso_timestamp_to_epoch_ms`): the documented
  subset is `YYYY-MM-DD` optionally followed by `[T ]HH:MM[:SS[.fff]]`
  and an optional `Z`/`±HH:MM`/`±HHMM` offset; years are exactly
  four digits (0000-9999), months/days are validated against the
  proleptic Gregorian calendar (2023-02-29 errors, 2024-02-29
  does not), fractional seconds are 1-3 digits (millisecond
  resolution). Text with no offset designator is read as **UTC**
  (the crate axis). `zoned_timestamp_to_epoch_ms` instead takes a
  local wall time with *no* offset (an offset-bearing text is an
  `INVALID_DATE_TIME` there — use the first export for those) plus
  a `zone`. **Leap-second policy:** second `60` is always an
  `INVALID_DATE_TIME` error (reason states this), never clamped or
  smeared — the POSIX epoch-ms axis has no distinct value for it,
  and pandas' parser rejects `:60` the same way (verified).
- **ISO formatting** (`epoch_ms_to_iso_timestamp`): local
  `YYYY-MM-DDTHH:MM:SS[.sss]` plus `Z` for UTC or the numeric
  offset in effect (`-04:00` daylight vs `-05:00` standard), so
  DST transitions are visible. Fractional seconds appear only when
  non-zero. Years outside 0000-9999 print as plain signed decimals
  and do not round-trip through the parser (documented, not
  silent).
- **Frequency inference** (`infer_frequency_series(ts, zone)`):
  deterministic labels in the candidate precedence month-begin,
  month-end, business-day, calendar-daily, fixed-ms, where a
  *calendar* candidate is judged on local date/time components in
  `zone` and a fixed candidate on epoch-ms differences. Labels
  match pandas `inferred_freq` spellings: `MS`, `ME`, `QS-JAN`,
  `QE-JAN`, `YS-JAN`, `YE-JAN`, `{n}MS`/`{n}ME`, `B`/`{n}B`, `D`,
  `W-MON` (weekly anchor weekday), `{n}D`, and fixed units `ms`,
  `s`, `min`, `h`, `D` with multiples (`15min`, `2h`, ...). The
  axis must be *complete* — every consecutive pair exactly one
  lattice step — or the call errors `IRREGULAR_FREQUENCY` at the
  first breaking index; fewer than three timestamps error
  `INSUFFICIENT_SAMPLES`. Two precedence rules keep labels honest:
  a business-day label requires a Friday-start interval crossing a
  weekend (otherwise a Monday-to-Monday axis would mislabel as
  `5B`; pandas labels it `W-MON`, and so does this contract), a
  complete calendar-daily pattern wins over an equivalent
  business-day pattern (weekly Friday axes label `W-FRI`, not
  `5B`), and
  the lattice-step candidate must be evidenced by an actual
  one-step interval (a gcd-of-gaps lattice with no adjacent pair
  proves nothing). Verified against pandas `inferred_freq` on
  AirPassengers and Mauna Loa CO2 (`MS`), sunspots (`YS-JAN`), the
  synthetic irregular fixture (error), and the generated
  `America/New_York` business-day fixture (`calendar_dst_business_day`,
  `B` across DST).
- **Regular-grid gate** (`has_regular_grid_series(ts, zone)`):
  `true` exactly when inference would succeed; `false` for
  irregular or <3-point axes; `Err` only for structural axis
  errors and unknown zones. This is the enforcement of the
  regular-grid assumption (next paragraph) that the pre-existing
  exports deliberately do not perform internally.
- **Regular-grid assumption (stated).** The observation-order
  statistics of §10.1-§10.3 — ACF/PACF lags, ADF lagged
  differences, seasonal periods, lag/differenced/FFT features,
  and every forecast horizon/period — interpret one row as one
  lattice step. On a gappy axis they still compute on the rows as
  given (backward-compatible behaviour, unchanged signatures), so
  a missing sample silently compresses time for those statistics.
  Callers who need the assumption must check
  `has_regular_grid_series` first or resample onto the inferred
  grid (next bullet) and feed the result. This contract exposes
  the check explicitly instead of retroactively erroring inside
  the established exports.
- **Resampling onto an inferred grid**
  (`resample_onto_inferred_grid_series(ts, values, zone, mode,
  aggregation, max_gap_ms)`): the lattice is inferred allowing
  missing points (same candidate precedence; step = the evidenced
  lattice step), then the §8 gap rules are reused verbatim.
  `"aggregate"` buckets are consecutive lattice intervals
  `[g_k, g_{k+1})` (labelled by bucket start, last bucket ending
  at the next lattice point) aggregated with the explicit
  `aggregation`; any empty bucket errors atomically
  (`EMPTY_BUCKET`). `"interpolate"` emits the lattice points in
  `[first, last]`, exact samples unchanged, interior points by
  the §8.2 weighted linear form, refused (`GAP_TOO_LARGE`) when
  the bracketing sample gap exceeds `max_gap_ms`. `aggregation`
  is validated in both modes and used only by `"aggregate"`;
  `max_gap_ms` is validated (>= 0) in both modes and used only by
  `"interpolate"`. No extrapolation: lattice points exist only
  from the first to the last sample. Grid points are capped at
  `MAX_RESAMPLED_POINTS` before generation. Output timestamps are
  not returned (they are the lattice points/bucket starts counting
  from the first sample — reconstructible from the label), except
  that `business_day_grid_series` returns timestamps because the
  grid itself is its output.
- **Business-day grids** (`business_day_grid_series(start_ms,
  end_ms, zone)`): zone-local midnights on Monday-Friday dates
  inside the half-open `[start_ms, end_ms)`, in chronological
  order. Across a DST weekend the epoch-ms spacing is 71h/73h
  while the calendar dates remain Monday-Friday (verified against
  pandas `bdate_range(..., tz="America/New_York")` on the
  generated fixture). The weekmask is Monday-Friday only:
  holidays and `CustomBusinessDay(holidays=...)` calendars are
  **not** modelled (filter the returned grid explicitly if a
  holiday calendar applies). A range containing no business
  midnight returns an empty array; a range spanning over
  1,000,000 candidate days errors `TooManyPoints` before
  generating.



### 10.5 Sorting, deduplication, and multi-series merge/concat/alignment

These exports are the *only* ones that accept unsorted or
duplicated timestamps, or more than one series. Every other export
keeps the strict single-series validation of §4 unchanged; callers
compose (sort, then deduplicate, then feed the one strict series to
the established exports — the golden cases chain exactly this way on
overlapping fixture slices). No operation here fills a gap, and none
emits NaN: the multi-series missing policy is `"error"` or
`"drop_row"` only (below), so imputation stays an explicit upstream
step (`upsample_series_linear`, the §10.4 `"interpolate"` resample,
or a future imputation export) whose output is then aligned exactly.

**Flat partition encoding.** The multi-series exports take one flat
`(timestamps_ms, values)` pair holding every sub-series back-to-back
plus `series_lengths` (`&[u32]`, JS `number[]`/`Uint32Array`) naming
each sub-series' sample count in order. The partition must be
non-empty, every entry positive (`EMPTY_SERIES`), and sum exactly to
the flat length (`INVALID_SERIES_PARTITION`); each sub-series must
then be a valid strict series (`validate_series`). Error indices
inside a sub-series are relative to that sub-series. Wrappers return
values only: row timestamps are the deterministic functions stated
per export, which callers reconstruct from the inputs.

- **Sort** (`sort_series(ts, values, direction)`): `direction` is
  `"ascending"`/`"descending"` (trimmed, case-sensitive, no empty
  default). The sort is **stable in both directions**: equal
  timestamps keep their original relative order, and descending
  reverses only the timestamp comparison — it is not a reversed
  ascending sort (pandas `sort_index(kind="stable")`). Duplicates are
  retained. Output timestamps reconstruct as the input axis sorted
  in the same direction (descending: the exact reverse; equal
  timestamps are indistinguishable, so stability bites only in the
  values). Empty/length-mismatched/non-finite input errors as usual.
- **Deduplicate** (`deduplicate_series(ts, values, policy)`):
  `policy` is `"error"`, `"first"`, `"last"`, `"mean"`, `"sum"`,
  `"min"`, `"max"` or `"count"` (trimmed, case-sensitive, no empty
  default). The series is stable-sorted ascending first, then each
  maximal run of equal timestamps collapses to one row, so output
  timestamps are strictly increasing (reconstructible as the sorted
  unique input timestamps) and feed the strict exports directly.
  `"first"`/`"last"` keep the group's first/last sample in original
  relative order (pandas `drop_duplicates(keep=...)` after a stable
  sort, equivalently sorted-index `groupby.first()/last()`);
  `"mean"`/`"sum"`/`"min"`/`"max"`/`"count"` aggregate the group
  (pandas `groupby(level=0).agg(...)`, whose sorted index matches
  the output order; `count` is the group size as a float, `1` for a
  singleton). `"error"` errors on the first duplicated group
  ascending (`DUPLICATE_TIMESTAMP`, index = the original input index
  of the group's second sample). Aggregates are finite-checked: an
  overflowing group sum errors the whole call (`"min"` over the same
  group still succeeds, exactly as in §6).
- **Concatenate** (`concat_series(ts, values, lengths)`): stacks the
  partition in order (pandas `concat(axis=0)`). Each sub-series must
  be strictly valid, but the stack is *not* sorted or deduplicated
  across seams — overlapping windows stay overlapping until the
  caller sorts/deduplicates. The export's value is the explicit
  partition validation; output timestamps are the concatenated axes.
- **Merge/join** (`merge_series(ts, values, lengths, join_mode,
  missing_policy)`): N-way join on timestamps (pandas `merge`/
  `join` on the index). `join_mode` is `"inner"` (timestamps in
  every series), `"outer"` (in any) or `"left"` (in the first
  series); rows ascend, columns follow partition order, output is
  flat row-major (`rows x series`). Row timestamps reconstruct as
  that set operation over the input axes. Missing samples follow
  `missing_policy` (below).
- **Align onto an explicit grid** (`align_series(ts, values,
  lengths, grid_timestamps_ms, missing_policy)`): the pandas
  `reindex(grid)` shape — rows are the grid (itself a strict axis),
  values exact matches only. Alignment never interpolates: to align
  interpolated series, run `upsample_series_linear` per series onto
  the same grid first, then align with `"error"`.
- **Align onto the inferred grid**
  (`align_series_onto_inferred_grid(ts, values, lengths, zone,
  missing_policy)`): the common grid is the lattice inferred (§10.4
  precedence, missing points allowed) from the *pooled* timestamps
  (sorted union of all axes) in `zone`, from the earliest to the
  latest pooled sample inclusive, capped at `MAX_RESAMPLED_POINTS`
  grid points before generation. Every pooled timestamp must lie on
  that lattice (checked; otherwise `IRREGULAR_FREQUENCY` at its
  pooled index). Row timestamps reconstruct as the lattice points
  counting from the earliest pooled sample (§10.4). Rows/values then
  follow the explicit-grid rule exactly.

**Missing policy (merge/alignment).** `"error"`: the first row (in
output order) missing a sample in any series errors atomically
(`MISSING_SAMPLE` naming series index and timestamp). `"drop_row"`:
incomplete rows are omitted — for `"outer"`/`"left"` joins and for
grid alignment this is the pandas merge/reindex-then-`dropna`
result (so outer/left with `"drop_row"` keeps exactly the jointly
observed rows; that collapse is the documented consequence, not a
bug). A result with no complete rows is an `EMPTY_RESULT` error in
both policies. There is no fill value policy by design: filling is
imputation and belongs to an explicit upstream step, after which
alignment with `"error"` succeeds on the imputed values.

**Limits.** Merge/alignment outputs are capped at
`MAX_MULTISERIES_ENTRIES` (1,000,000) entries (`TOO_MANY_ENTRIES`,
checked before allocating/looking up). Sort, deduplication, and
concatenation outputs are bounded by the input length (already in
memory), so they carry no entry cap; all three are linearithmic
(sort) or linear (the rest) in the input.

Resampling wrappers return values only, because bucket/grid
timestamps are deterministic functions of the arguments (§7/§8
alignment column) and the flat WASM surface keeps internal types
private; the internal `ResampledSeries` carries both arrays and is
asserted directly in the native tests. Forecast wrappers are the
same shape: the flat `[forecasts, mae, rmse, mape]` array is the
whole boundary result, while the internal `ForecastResult`
(fitted window, parameters) is asserted in the native tests. The
§10.4 resampling wrapper follows the resampling shape;
`business_day_grid_series` is the one new export whose timestamps
*are* the result (a generated grid, not a resample).

### 10.6 Missing data: NaN-as-missing, imputation, interpolation kinds

These exports are the *only* ones treating NaN as a missing
marker. Every pre-existing export keeps its finite-or-error
default and signature unchanged (NaN still errors there); NaN
handling exists only when the caller explicitly calls one of
these three, so a dense axis (one row per expected sample, NaN
where a sample is missing) can be repaired without rewriting it
as gap rows first. The logic lives in `src/missing.rs` (no new
dependency), reusing the §8.2 weighted form and `max_gap_ms`
gate, the `checked_point_count` grid cap, and `ratio_i128`
weights. Edge semantics below are this contract's definitions
per method — pandas leaves NaN behind at unresolved edges and
SciPy raises at out-of-bounds points; both are mapped to named
errors here, never emitted as NaN.

**Validation (all three).** Deterministic §3 order: length
mismatch, empty input, timestamp order (duplicate vs unsorted —
a duplicate timestamp errors `DuplicateTimestamp` even when an
adjacent value is NaN, since dropping NaN rows never repairs a
bad axis), then values: NaN marks missing, `+inf`/`-inf` error
`NonFiniteValue` at their index. Scalar parameters follow
(stage 2, in this per-export order: `upsample_series` checks
window bounds, then grid step, then `max_gap_ms`, then the kind
string; `interpolate_series` checks `max_gap_ms`, then the kind
string; `impute_series` checks the method string — strings
trimmed, case-sensitive, no empty-string default). Only after
all of that is the observed count decided: `ALL_MISSING` is a
stage-2 domain check sitting *after* scalar/method/kind
validation and *before* the §9 budgets and any stage-3
computation — concretely, before `TOO_MANY_POINTS` in
`upsample_series` and before unresolved-run/gap/range checks in
all three. So an all-NaN series with an invalid window, step,
or `max_gap_ms`, or an unknown method/kind, reports that
scalar/kind error (never `ALL_MISSING`); with every scalar/kind
valid it reports `ALL_MISSING` (forward/back fill and every
interpolation kind), except `zero_fill`, whose parsed method
makes all-missing defined (all zeros). The *observed* samples
are the finite non-NaN rows, kept with their original indices
(gap errors name original indices).

**Imputation** (`impute_series(ts, values, method)`, output one
value per input sample, no `max_gap_ms` gate — fills are row
operations on the given dense axis; the explicit call is the
opt-in):

| Method | Interior/trailing/leading runs | All-missing | Single observed |
| --- | --- | --- | --- |
| `"forward_fill"` | Interior + trailing take the last observed value; a leading run errors `UNRESOLVED_MISSING` at index 0. | `ALL_MISSING` | Fills after it; errors before it. |
| `"back_fill"` | Interior + leading take the next observed value; a trailing run errors `UNRESOLVED_MISSING` at the run's first index. | `ALL_MISSING` | Fills before it; errors after it. |
| `"zero_fill"` | Every missing sample becomes `0.0`, edges included. | Returns all zeros (the documented exception: the caller's explicit constant needs no observed anchor). | Zeros around it, its value kept. |

With no missing samples every method returns the input values
unchanged (after validation). References: pandas
`Series.ffill()` / `bfill()` / `fillna(0)` on the masked series
(generator and pytest); pandas leaves the unresolved edge runs
as NaN — this contract errors instead (finite-or-error, §9).

**Dense interpolation** (`interpolate_series(ts, values, kind,
max_gap_ms)`, output one value per input sample). Only missing
runs *between* the first and last observed samples fill; a
leading or trailing run errors `UNRESOLVED_MISSING` at the
run's first index for **every** kind (including `nearest` /
`next`, where pandas `interpolate(limit_direction="both")`
would extrapolate one-sidedly), all-missing errors
`ALL_MISSING`, and a single observed sample with any missing
run errors `UNRESOLVED_MISSING` (its runs are leading/trailing).
Runs are validated in axis order before any value is computed:
each run's bracketing observed gap (next observed minus
previous observed, in ms) over `max_gap_ms` errors
`GAP_TOO_LARGE` naming the next observed sample's original
index — the §8.2 gate, boundary inclusive (`gap == max_gap_ms`
passes). With no missing samples the input passes through.

**Grid upsampling** (`upsample_series(ts, values, grid_start_ms,
grid_end_ms, grid_step_ms, max_gap_ms, kind)`): NaN rows are
dropped first, then the §8.2 rules apply verbatim over the
observed samples — half-open grid, no extrapolation outside
`[first observed, last observed]` (leading/trailing NaN rows
shrink that range), exact observed points returned unchanged
and exempt from the gate, any other point refusing a
bracketing observed gap over `max_gap_ms` for every kind
(steps and nearest included: the value may come from one side,
but the interval being evaluated must still be bridgeable).
Finite-only input is accepted; kind `"linear"` then reproduces
`upsample_series_linear` exactly. All-missing is `ALL_MISSING`;
a single observed sample serves only a grid containing exactly
that point. Grid points are capped at `MAX_RESAMPLED_POINTS`
before allocating, as in §8.2.

**Kinds** (shared by dense and grid evaluation between
bracketing observed samples `t0 < t < t1`):

- `"linear"`: the §8.2 time-weighted form
  `v0·(1−w) + v1·w`, `w = (t−t0)/(t1−t0)` (flat shortcut,
  finite-checked). This is *time*-weighted on irregular axes;
  pandas `interpolate(method="linear")` on a datetime index is
  positional instead (verified: a missing sample at 900 ms
  between 0 ms/0.0 and 1000 ms/10.0 interpolates to 5.0 in
  pandas, 9.0 here) — a deliberate consistency deviation (§11),
  matching `numpy.interp` / SciPy `interp1d(kind="linear")` on
  the observed timestamps.
- `"nearest"`: the bracketing observed value nearer in time;
  an exact distance tie takes the **earlier** sample (SciPy
  `interp1d(kind="nearest")` semantics, verified).
- `"previous"` / `"next"`: steps (SciPy `interp1d` kinds of the
  same names) — the last observed value at/before the point,
  resp. the first at/after it. On the dense axis these coincide
  with interior forward/back fill; the edge runs still error
  (above), unlike pandas `ffill`/`bfill` compositions chained
  by the caller.
- `"cubic_spline"`: SciPy `CubicSpline`'s **default not-a-knot**
  interpolating spline over all observed samples (built once
  per call in a span-normalised coordinate; exact observed
  points short-circuit). Two observed samples give the straight
  line; three give the single quadratic through them. The gate
  is the §8.2 bracketing-interval check per evaluated point
  (the spline itself is a global fit — its coefficients see
  every observed sample — so the gate bounds the interval
  being bridged, not the fit stencil). Slopes, pivots, second
  derivatives, and evaluations are finite-checked: opposite-sign
  extremes that linear bridging survives can error
  `NON_FINITE_RESULT` here — documented, never a silent inf.
  Cost is `O(n_observed)` to build plus `O(1)` per evaluation;
  no work budget beyond the grid point cap is needed.
- **No polynomial kind is offered.** A single polynomial through
  all observed points (SciPy `interp1d` kinds
  `"quadratic"`/`"cubic"`-as-polynomial misuse, `numpy.polyfit`
  global fits) oscillates (Runge phenomenon) and its
  Vandermonde system in epoch-ms is ill-conditioned at fixture
  scales; no degree bound would be defensible across the
  fixture lengths (23…468 points), so — per the ticket's
  condition — polynomial interpolation is omitted explicitly
  (`UNKNOWN_INTERPOLATION_KIND`) rather than shipped unbounded.

**Verification.** Golden cases on AirPassengers, Mauna Loa CO2,
sunspots, and the irregular `synthetic_seeded` series: missingness
injected deterministically from seed `1234`
(`MISSING_SEED` in `verification/generate_fixtures.py`, recorded
per case as `missing_seed` with the explicit `missing_indices`
— interior draws plus deterministic edge/all-missing sets).
Generator references: pandas `fillna` fills; explicit
observed-sample interpolation (time-weighted linear, time-
nearest, steps, dense-solve not-a-knot spline). Pytest
recomputation: pandas `ffill`/`bfill`/`fillna(0)` and SciPy
`interp1d` kinds / `CubicSpline` (default boundary) over the
observed samples. All at the global 1e-8 native / 1e-6 WASM
tolerances. Unit tests pin the edge table above (leading/
trailing runs, all-missing, single observed, NaN beside
duplicates/infinities, gap-gate boundary, tie-breaking, cubic
literals) natively and in WASM, plus the validation precedence
above (scalar/kind before `ALL_MISSING`, `ALL_MISSING` before
`TOO_MANY_POINTS`), and the finite-only `"linear"` equality
with `upsample_series_linear` by direct comparison (values and
the gap-gated/out-of-range errors).

### 10.7 Count-based and exponentially-weighted rolling windows

Additive, explicitly-opt-in counterparts of the §7 trailing-time
windows, which keep their signatures, semantics, and budget
unchanged as the default (`rolling_mean_series`,
`rolling_std_series`, `rolling_features_series`). The logic lives
in `src/rolling.rs` (no new dependency), reusing the §10.2 window
statistics and the §9 work budgets.

**Validation (all five).** Deterministic §3 order: series
structure, then the kind/mode string (trimmed, case-sensitive, no
empty-string default), then the numeric shape — `window`/
`min_periods` counts for the count windows, the EWMA
mode/parameter pair (via the resolved alpha) for the EWMA exports
— then the §9 budgets, then computation. `adjust` is a JS
`boolean`.

**Count windows** (`rolling_mean_window_series`,
`rolling_std_window_series`, `rolling_features_window_series`;
`kind`, `window`, `min_periods`). Windows count *observations*
in series order, never milliseconds (the §10.1 observation-order
convention): a large gap changes nothing, and irregular spacing
is a valid input, unlike the §7 time windows. `kind` is
`"trailing_count"`, `"centred"` (alias `"centered"`, the pandas
spelling), or `"forward"`. For anchor index `i` the *nominal*
half-open range is:

| Kind | Nominal range `[lo, hi)` | pandas equivalent |
| --- | --- | --- |
| `trailing_count` | `[i−window+1, i+1)` | `rolling(window)` |
| `centred` | `[i−window/2, i−window/2+window)` (`window/2` floor) | `rolling(window, center=True)` |
| `forward` | `[i, i+window)` | reversed trailing rolling (no pandas forward mode) |

For odd `window = 2k+1` the centred range is `[i−k, i+k]`
inclusive; for even `window = 2k` it is `[i−k, i+k−1]` — exactly
pandas' `center=True` alignment (verified: window 4 over
`10,20,30,40,50,60` first emits at anchor 2 with mean 25).

**Emission / boundary rule (the finite-output rule).** Each
nominal range is clipped to `[0, n)`. An anchor *emits* one output
iff its clipped range holds at least `min_periods` samples;
anchors below that are **omitted** — never NaN-padded and never
partially aggregated below `min_periods`. Outputs are the emitted
anchors' statistics in anchor order; callers reconstruct the
emitted anchors by applying the same nominal/clip/minimum rule.
Consequences:

- `min_periods == window` (full windows only): trailing emits
  anchors `window−1..n−1` (`n−window+1` outputs), centred emits
  only anchors whose whole nominal range fits (e.g. odd window
  `2k+1`: anchors `k..n−1−k`), forward emits anchors
  `0..n−window`. This is the pandas `rolling(...).mean()` /
  `.std(ddof=0)` result with its leading/trailing NaN rows dropped
  (forward: the reversed trailing result, likewise dropped).
- `min_periods < window` additionally emits clipped edge windows
  (pandas' partial-window behaviour at its `min_periods`), e.g.
  trailing prefixes and centred/forward partial edges.
- `window` may exceed `n` when `min_periods <= n` (every emitted
  range is then a clipped range). `window = 0`, `min_periods = 0`,
  or `min_periods > window` errors `INVALID_ROLLING_COUNT`;
  `min_periods > n` errors `INSUFFICIENT_SAMPLES` rather than
  returning an empty array. An unknown kind errors
  `UNKNOWN_ROLLING_KIND`.

**Statistics.** Mean is the per-window sequential-sum mean (no
sliding subtraction; an overflowing window errors the whole call,
§7/§9 style). Std is the **population (`ddof=0`)** standard
deviation over each emitted window — a one-sample window yields
`0.0` — matching pandas `rolling(...).std(ddof=0)`, not its
`ddof=1` default, and matching the crate-wide population
convention (§10.1) until/unless a statistics-variants ticket
selects otherwise. `rolling_features_window_series` evaluates
the §10.2 columns (`[mean, std, min, max, median, slope,
autocorr_lag1]`) over the emitted clipped window; its mean/std
columns are identical to the two exports above for the same
arguments, `slope` is OLS on timestamp-ms within the slice, and
the rows are capped at `MAX_FEATURE_ENTRIES` before allocating.
**Leakage:** trailing-count rows use the anchor sample (target
strictly later, §10.2); centred/forward rows read future samples
relative to the anchor and leak if paired with the anchor as
target. **Work:** the emitted window samples are summed over all
anchors in an allocation-free `O(n)` plan scan (emitted count
and total samples only) and budgeted at
`MAX_ROLLING_WINDOW_SAMPLES` (shared with §7, §9) — feature rows
first against `MAX_FEATURE_ENTRIES` — before any range is
iterated, any output allocated, or any window evaluated; an
overflowing window sum errors atomically.

**EWMA** (`ewma_series`, `ewma_std_series`; `mode`, `parameter`,
`adjust`). One output per observation, in observation order.
`mode` is `"alpha"` (`parameter` is alpha itself), `"span"`
(`alpha = 2/(span+1)`), or `"halflife"`
(`alpha = 1 − 0.5^(1/halflife)`) — the pandas `ewm` conversions;
an unknown mode errors `UNKNOWN_EWMA_MODE`, and a non-finite or
out-of-domain parameter (`alpha ∉ (0,1]`, `span < 1`,
`halflife <= 0`, or a halflife so large the resolved alpha rounds
to `0`) errors `INVALID_EWMA_PARAMETER`. The adjust rule is
pandas':

- `adjust = false`: `y_0 = x_0`, `y_t = (1−alpha)·y_{t−1} +
  alpha·x_t` (weights `(1−alpha)^t` on `x_0`, `alpha(1−alpha)^(t−j)`
  on later samples).
- `adjust = true` (the pandas default): the normalised weighted
  average `y_t = Σ_j (1−alpha)^(t−j) x_j / Σ_j (1−alpha)^(t−j)`
  over `j <= t`, evaluated by the identical convex recurrence
  `y_t = ((W_t−1)/W_t)·y_{t−1} + x_t/W_t`, `W_t = 1 +
  (1−alpha)·W_{t−1}`, so no unnormalised weighted sum is formed.

Each step is a convex combination of finite values and is
finite-checked (opposite-sign extremes stay finite). `alpha = 1`
is the identity for the mean under both rules.

**EWMA standard deviation** is pandas `ewm(...).std()`: for
`t >= 1`, `sqrt(var_pop_t / (1 − Σ_j w_j²))` where `w` are the
matching-rule normalised weights and `var_pop_t` is the weighted
population variance around the EWMA mean — pandas' bias-corrected
(sample-style) EWMA variance. This is deliberately **not**
`ddof=0`: the population rule above governs the count-window
statistics, while the EWMA deviation follows the pandas `ewm`
definition it is verified against. Two documented deviations
from pandas' NaN output: the first output is `0.0` (one effective
sample; the anchor-only convention of §7's rolling std) where
pandas reports NaN, and `alpha = 1` errors
`INVALID_EWMA_PARAMETER` (pandas reports NaN at every step) — a
constant series still yields all zeros. Computation runs on the
shift/scale-normalised series (as the population moments do) and
rescales, so centred squares cannot overflow for ordinary
extremes. Evaluation is West's one-pass incremental recurrence
(mean, weighted sum of squared deviations, and a positively
recursed bias-correction denominator — `D_t = 2βW_{t−1} +
β²D_{t−1}` with `var_t = S_tW_t/D_t` under `adjust = true`;
`D_t = β²D_{t−1} + 2αβ` with `var_t = S_t/D_t` under
`adjust = false`, where `β = 1−α`), never the direct
`1 − Σ_j w_j²` subtraction: as `α → 1` the numerator and
denominator above are both proportional to `β` and their ratio
stays accurate, whereas the direct denominator rounds to `0` at
`α = 0.9999999999999999` (`adjust = true`) and loses roughly
`eps/β` of its value at `α = 0.999999999999` (a native regression
test pins pandas agreement at both alphas under both adjust
rules). Work is one pass over the samples; the `n·(n+1)`
admission ceiling at `MAX_EWMA_STD_VISITS` (§9, the former
direct evaluation's visit count) is retained unchanged and
checked before the scaled copy is allocated or any statistic
runs. EWMA defines no finite window slice, so there are no
EWMA feature rows (§10.2).

**Verification.** Golden cases on AirPassengers, Mauna Loa CO2,
sunspots, and the irregular `synthetic_seeded` series (count
windows over its irregular axis pin the observation-order rule):
trailing/centred (odd and even)/forward means and population stds
at full and partial `min_periods`, centred and trailing feature
rows, and EWMA mean/std in alpha/span/halflife modes under both
adjust rules. Generator references: explicit nominal-range loops
(mean/std/features) and pandas `ewm` (mean/std, first NaN → 0.0).
Pytest recomputation: pandas `rolling(window, min_periods,
center=...)` aggregates (forward via the reversed series) with
`polyfit` slopes and statsmodels window ACF, and direct
normalised-weight formulas for EWMA. All at the global 1e-8
native / 1e-6 WASM tolerances. Unit/WASM tests pin the emission
tables, even-window centred alignment, `alpha`/`span`/`halflife`
conversions, both adjust rules, near-`alpha = 1` EWMA-std
accuracy under both adjust rules, invalid shapes, and both work
budgets.

### 10.8 Sample/bias-corrected statistics, ACF/PACF variants, and confidence bands

The three §10.1 exports whose reference libraries expose options
gain those options explicitly, with the pre-option behaviour as the
default option values, so existing outputs are reproduced exactly
by passing the defaults (`ddof=0`, `bias_corrected=false`,
`adjusted=false`, `fft=false`, `alpha=0`, `bartlett_confint=true`,
`method="ywadjusted"`/`""`). Lags still count observations and lag
0 still reports exactly `1.0` (§10.1); validation order is unchanged
(series structure, then scalar options, then the per-lag domain).

- **Descriptive statistics** (`descriptive_stats_series(ts, values,
  ddof, bias_corrected)`):
  - `ddof=0` (default) is the population standard deviation over
    `n`; `ddof=1` is the sample standard deviation over `n-1`
    (`numpy.std(ddof=1)` / SciPy `std(ddof=1)`). Any other `ddof`
    is an `InvalidDdof` error — the two documented variants only.
  - `bias_corrected=false` keeps SciPy's `bias=True` biased
    skewness/kurtosis (Fisher excess); `true` applies the
    `bias=False` adjusted Fisher-Pearson formulas
    `G1 = sqrt(n(n-1))/(n-2) * g1` and
    `G2 = ((n-1)/((n-2)(n-3))) * ((n+1) * g2 + 6)`, gated exactly
    as SciPy gates them: skewness corrects only for `n > 2` and
    kurtosis only for `n > 3`, keeping the biased value below
    those thresholds.
  - `n=1` under `ddof=1` is an `InsufficientSamples` error
    (`required: 2, actual: 1`), never a NaN standard deviation;
    under `ddof=0` it remains the §10.1 `ZeroVariance` error, as
    is any constant series under either option.
- **ACF** (`autocorrelation_series(ts, values, max_lag, adjusted,
  fft, alpha, bartlett_confint)`), statsmodels `acf` options:
  - `adjusted=false` (default) divides every autocovariance sum by
    `n`; `adjusted=true` divides lag `k` by `n-k` (lag 0 by `n`, so
    `rho_0` stays exactly `1.0`).
  - `fft=false` (default) is the historical budget-driven
    selection (direct sums up to `MAX_AUTOCORRELATION_PAIR_VISITS`,
    FFT `O(n log n)` above it for `n <= MAX_FFT_POINTS`, §9);
    `fft=true` forces the FFT sums whenever the series fits the
    FFT cap, falling back to the direct sums only when `n` exceeds
    the cap but the direct visits fit the budget. The sums are
    mathematically identical either way (FFT rounding only), as in
    statsmodels.
  - `alpha=0` (default; the `None` sentinel of the flat numeric
    boundary) returns the bare ACF of length `max_lag+1`. A finite
    `0 < alpha < 1` requests the statsmodels `acf(alpha=...)`
    bands at level `1-alpha` and appends them flat:
    `[acf (max_lag+1), lower (max_lag+1), upper (max_lag+1)]`,
    centred on the ACF values, aligned lag-for-lag with lag 0
    first. Any other `alpha` (negative, `>= 1`, NaN, infinite) is
    an `InvalidConfintAlpha` error, never an inf/NaN band.
  - `bartlett_confint=true` (the statsmodels default, consulted
    only when `alpha > 0`) uses Bartlett's formula: lag-0 variance
    `0` (band `[1.0, 1.0]`), lag-1 variance `1/n`, lag-`k>=2`
    variance `(1 + 2 * sum_{j<k} rho_j^2) / n`.
    `bartlett_confint=false` uses the white-noise variance `1/n`
    at every lag — including lag 0, whose band is therefore
    `1 +/- z/sqrt(n)`, replicating statsmodels' scalar-variance
    behaviour exactly. Half-widths are
    `Phi^{-1}(1 - alpha/2) * sqrt(var)` (normal quantile, §10.8
    verification). Bands are defined at `max_lag=0` too (length-1
    bands after the `[1.0]`), even for a constant series, like the
    bare lag-0 convention.
- **PACF** (`partial_autocorrelation_series(ts, values, max_lag,
  method, alpha)`), statsmodels `pacf` options:
  - `method="ywadjusted"` (default; `""` also selects it) is the
    §10.1 Levinson-Durbin recursion on the adjusted
    autocovariances.
  - `method="ld"` routes statsmodels through
    `acovf(adjusted=True)` plus its Levinson-Durbin recursion —
    the same adjusted autocovariances and recursion, hence the
    same values to rounding (verified on every golden dataset).
  - `method="ols"` takes, per lag `k`, the coefficient on the
    `k`-th lag of the OLS regression of `x_t` on a constant and
    lags `1..=k` over its maximal sample `t = k..n-1` (statsmodels'
    efficient OLS; the constant is re-estimated per lag). The
    domain `max_lag <= n/2` is unchanged, and `ols` additionally
    requires `n - max_lag >= max_lag + 1` (rows >= parameters at
    the largest lag): below it statsmodels' SVD solve returns a
    minimum-norm coefficient, which this contract reports as
    `InsufficientObservations`. A singular per-lag design (e.g.
    an exact arithmetic progression at lag >= 2) is
    `SingularDesign`, where statsmodels pseudo-inverts — the same
    finite-or-error rule as ADF/AR. Total QR work
    `sum_k (n-k)(k+1)^2` is budgeted at `MAX_QR_WORK` and each
    design at `MAX_DESIGN_ENTRIES` entries, checked before any
    design is allocated (§9).
  - `alpha` bands follow statsmodels `pacf(alpha=...)`: variance
    `1/n` at lags `>= 1` (there is no Bartlett variant for PACF),
    lag-0 band `[1.0, 1.0]`, same flat
    `[pacf, lower, upper]` layout and `alpha` domain as ACF.
  - Any other method string is an `UnknownPacfMethod` error
    (statsmodels' remaining spellings — `ywm`, `ldb`, `burg`,
    `ols-adjusted`, … — are deliberately not exposed).

**Verification.** Golden cases on AirPassengers, Mauna Loa CO2,
sunspots, and `synthetic_seeded` (§10.1 datasets) at the §10.1 lags
(and shorter lags for the FFT/white-noise cases): sample-std and
bias-corrected descriptive moments vs SciPy (`ddof`/`bias`
options), adjusted and FFT ACF and both ACF band flavours vs
statsmodels `acf(adjusted=, fft=, alpha=, bartlett_confint=)`, and
`ld`/`ols` PACF with and without bands vs statsmodels
`pacf(method=, alpha=)`. Generator references are those library
calls themselves; the pytest recomputation repeats them
independently. Unit/WASM tests pin the SciPy small-sample gates,
the `n=1`/`ddof=1` error, invalid `ddof`/`alpha`/method errors,
the constant/short-series OLS error paths, lag-0 band shapes, and
the normal-quantile values. All at the global 1e-8 native /
1e-6 WASM tolerances.

### 10.9 ADF autolag/exog, Zivot-Andrews, KPSS, Phillips-Perron, seasonal decomposition, STL and MSTL

The §10.1 ADF and seasonal exports gain the options their
references expose, plus one exogenous-regressor extension the
reference does not expose, and the Zivot-Andrews, KPSS and
Phillips-Perron exports join them. Every
new option's default value reproduces the pre-option behaviour
byte-for-byte (explicit ADF lag; centred seasonal filter, explicit
period, no extrapolation), so existing callers change only by
passing the documented defaults at the widened signatures.
Validation order is unchanged (series structure, then scalar
options in the order listed per export below, then domains and
budgets, then computation). Lags/periods still count observations
(§10.1).

- **ADF autolag** (`augmented_dickey_fuller_series(ts, values,
  max_lag, regression, autolag, exog, n_exog)`, flat
  `[statistic, p_value, critical_1pct, critical_5pct,
  critical_10pct, used_lag]` — the used lag is flat index 5;
  explicit mode reports the requested `max_lag` there):
  - `autolag=""` or `"none"` (default) is statsmodels'
    `autolag=None`: no search, the caller's `max_lag` is used.
  - `"AIC"`/`"BIC"`/`"t-stat"` (trimmed, case-sensitive; anything
    else is `UnknownAutolagMethod`) search candidate lags
    `0..=search_maxlag` exactly as statsmodels `_autolag`: every
    candidate is fit on the *common* search sample
    `t = search_maxlag+1..n-1` (comparable criteria), AIC/BIC take
    the smallest information criterion (ties to the smallest lag;
    the search compares `rows*ln(ssr/rows) + penalty*parameters`,
    ordering-identical to statsmodels' `aic`/`bic` whose remaining
    terms are common to all candidates), and `"t-stat"` scans down
    from `search_maxlag` for the first candidate whose last-lag
    coefficient (the level coefficient at candidate lag 0) has
    `|t| >= 1.6448536269514722` (statsmodels' `norm.ppf(0.95)`),
    falling back to lag 0. The reported statistic/p-value/critical
    values come from statsmodels' *rerun* at the used lag on its
    own sample `t = used_lag+1..n-1` (trend renumbered from 1),
    which is also the sample size the MacKinnon surfaces use.
  - `search_maxlag` is the caller's `max_lag`, except that
    `max_lag = 0` in an autolag mode selects statsmodels' inferred
    rule (Greene, citing Schwert 1989): `ceil(12 * (n/100)^(1/4))`
    over the series length `n`, capped at the domain bound
    `n/2 - ntrend - nexog - 1` (integer `n/2`; if that cap is
    negative the inferred lag itself errors `LagTooLarge`).
    (Statsmodels' own `maxlag=0` would search only lag 0; the
    flat boundary has no `None`, so 0 is the documented inferred
    sentinel in autolag modes only — explicit mode keeps lag 0.)
  - The domain generalises statsmodels' `maxlag <= n/2 - ntrend - 1`
    by the exog column count: `lag <= n/2 - ntrend - nexog - 1`,
    plus more search/observations than parameters (a singular
    search candidate errors the whole call, §11). Work is charged
    as documented in §9.
- **ADF exogenous regressors** (`exog`, `n_exog`): `exog` is a flat
  row-major `n x n_exog` matrix, one row per series sample —
  regression row `t` uses `exog[t, ..]`, appended after the
  deterministic regressors (column order: level, lagged
  differences, deterministic, exog; the level stays column 0).
  Entries must be exactly `n * n_exog` (`InvalidExogShape`) and
  finite (`NonFiniteValue`, flat index). **Reference difference,
  stated explicitly:** statsmodels 0.15 `adfuller` exposes *no*
  `exog` parameter (verified against the pinned stack; the
  signature is `(x, maxlag, regression, autolag, store,
  regresults)`), so exog is an extension beyond the reference,
  verified here against an independent NumPy least-squares
  recomputation of the documented design in the harness, not
  against statsmodels. The MacKinnon p-value/critical values are
  then the regression-only (`N = 1`) surfaces at the final
  regression sample size, *unadjusted* for exog or autolag —
  exactly as statsmodels applies them after its autolag search —
  so with exog present they are nominal approximations (the
  tables do not account for the extra regressors), and with
  autolag they are the surfaces at the rerun sample size, as in
  statsmodels.
- **KPSS** (`kpss_test_series(ts, values, regression, nlags_mode,
  nlags)`, flat `[statistic, p_value, lags, critical_10pct,
  critical_5pct, critical_2p5pct, critical_1pct]`; statsmodels
  `kpss`): the null is stationarity (the ADF null reversed).
  - `regression="c"` (level) uses residuals `x - mean(x)` and
    Table 1 critical values `[0.347, 0.463, 0.574, 0.739]`;
    `"ct"` (trend) uses OLS residuals on `[1, t]`, `t = 1..=n`,
    and `[0.119, 0.146, 0.176, 0.216]` (10%/5%/2.5%/1%). Anything
    else is `UnknownKpssRegression`. Residuals are computed on a
    shifted/scaled copy of the series: `eta` and `s_hat` share
    the squared scale, so the statistic is unchanged while every
    product stays bounded.
  - `eta = sum(cumsum(residuals)^2) / n^2` (Kwiatkowski et al.
    eq. 11); `s_hat` is the Bartlett/Newey-West long-run variance
    (eq. 10) at the truncation lag `L`:
    `(sum r^2 + 2 * sum_{i=1..L} (1 - i/(L+1)) * sum_t r_t r_{t-i}) / n`;
    statistic `eta / s_hat`.
  - `nlags_mode=""`/`"auto"` (default) is statsmodels' Hobijn
    et al. (1998) rule: with `covlags = int(n^(2/9))`,
    `s0 = gamma_0 + 2*sum_{i<=covlags} gamma_i`,
    `s1 = 2*sum_{i<=covlags} i*gamma_i` (residual
    autocovariances `gamma_i`), `lags = int(1.1447 * (s1/s0)^(2/3)
    * n^(1/3))`, capped at `n-1`. `"legacy"` is Schwert's
    `ceil(12 * (n/100)^(1/4))` capped at `n-1`. `"explicit"` takes
    `nlags` verbatim (`< n`, else `LagTooLarge`); any other mode
    string is `UnknownKpssLagsMode`. The resolved `lags` is
    returned at flat index 2.
  - The p-value is statsmodels' piecewise-linear interpolation
    (`numpy.interp`) of the statistic in the Table 1 knots,
    clamped to 0.10 below the 10% knot and 0.01 above the 1% knot
    (statsmodels warns and returns the same boundary values).
  - Errors instead of statsmodels' NaN: constant series (and
    exactly affine series under `"ct"` — constant first
    differences — whose trend residuals vanish) are
    `ZeroVariance`, as is a zero `s_hat`/`s0`; a negative `s_hat`
    (the Bartlett estimator is mathematically non-negative, so
    this is a rounding-degenerate case) is `NonFiniteResult`.
    Pair visits are budgeted per §9.
- **Phillips-Perron** (`phillips_perron_series(ts, values,
  regression, lags_mode, lags)`, flat `[statistic, p_value, lags,
  critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]`;
  arch `PhillipsPerron`, default `test_type="tau"`): the null is a
  unit root, with the serial correlation of the test regression
  absorbed by a Newey-West long-run-variance correction instead of
  lagged differences.
  - `regression="c"` regresses `y_t` on `[y_{t-1}, 1]` and
    `"ct"` on `[y_{t-1}, 1, t]` for `t = 1..=n-1` (arch's regression
    sample), on the mean-centred series (arch centres under a
    constant/trend; the span is unchanged). Anything else is
    `UnknownPpRegression`.
  - With `rho` the level coefficient, `sigma` its OLS standard
    error, `u` the residuals (`m = n - 1`, `k = 2`/`3` regressors),
    `s2 = sum u^2/(m-k)`, `gamma0 = sum u^2/m` and the Bartlett
    long-run variance `lam2 = (sum u^2 + 2 * sum_{i=1..L}
    (1 - i/(L+1)) * sum_t u_t u_{t-i})/m`, the flat statistic is
    arch's Z-tau correction `sqrt(gamma0/lam2) * ((rho-1)/sigma)
    - 0.5 * ((lam2-gamma0)/sqrt(lam2)) * (m * sigma/sqrt(s2))`.
    arch's Z-alpha (`m*(rho-1) - 0.5*(m^2*sigma^2/s2)*(lam2-gamma0)`,
    `test_type="rho"`) is implemented from the same components and
    verified natively against arch, but the flat output has no slot
    for it: only the default tau surface is exposed.
  - `lags_mode=""`/`"auto"` (default) is the data-dependent
    Andrews (1991)/Newey-West (1994) Bartlett bandwidth on the
    regression residuals (arch `auto_bandwidth`, with
    `n_init = int(4*(m/100)^(2/9))` autocovariances), truncated to
    an integer lag and capped at `n-1`. `"legacy"` is arch's PP
    default, the Schwert (1989) rule `ceil(12*(n/100)^(1/4))`
    capped at `n-1`. `"explicit"` takes `lags` verbatim
    (`< n`, else `LagTooLarge`); any other mode string is
    `UnknownPpLagsMode`. The resolved `lags` is returned at flat
    index 2.
  - The p-value and 1/5/10% critical values are arch's MacKinnon
    adf-t response surfaces evaluated at the `m`-observation
    regression sample. The 2.5% critical value is not published by
    arch (only 1/5/10% surfaces exist), so it is the exact 0.025
    crossing of the same p-value surface, by bisection seeded with
    the 1% and 5% critical values. The p-value surface does not
    depend on the sample size, so on short series both seeds can lie
    below 0.025 (e.g. `n = 10` under `"c"`); the bracket is widened
    until it straddles the target, and `p_value(critical_2p5pct) =
    0.025` holds by construction.
  - Errors instead of arch's `InfeasibleTestException`/NaN: a
    constant series is `ZeroVariance`, as is an exactly affine
    series under `"ct"` (constant first differences; the trend
    regression fits exactly), a zero `lam2`/`s0`, and a zero
    residual variance or standard error is `ZeroResidualVariance`;
    a negative `lam2` (rounding-degenerate) is `NonFiniteResult`.
    Pair visits are budgeted per §9.
- **Zivot-Andrews** (`zivot_andrews_test_series(ts, values, max_lag,
  regression, autolag, trim)`, flat `[statistic, p_value,
  critical_1pct, critical_5pct, critical_10pct, used_lag,
  break_index]`; statsmodels `zivot_andrews`): the unit-root null
  against stationarity with one structural break (the break-under-
  the-null false-non-rejection the plain ADF cannot handle).
  - `regression` is the break surface (trimmed, case-sensitive):
    `"c"` intercept break, `"t"` trend break, `"ct"` both. Each
    auxiliary regression keeps statsmodels' deterministic columns
    (every surface a constant; `"c"` also a full linear trend).
  - Base lag: `autolag=""`/`"none"` (default) uses `max_lag`
    verbatim, except `max_lag = 0`, which selects statsmodels'
    no-search floor rule `int(12 * (n/100)^(1/4))` (truncated).
    `"AIC"`/`"BIC"`/`"t-stat"` run the ADF search above on the
    constant+trend model (`adfuller(x, maxlag, regression="ct",
    autolag=...)`, so `max_lag = 0` selects the ceil inferred cap)
    and reuse its selected lag for every break regression, exactly
    statsmodels' single up-front selection (Baum's approximation,
    not the original per-break search). The flat boundary has no
    `None`, so `max_lag = 0` is the documented inferred sentinel,
    as in the ADF export: statsmodels' explicit `maxlag=0` would
    search only lag 0.
  - `trim` (finite, `[0, 1/3]`; the reference default `0.15`)
    excludes `floor(n * trim)` samples at each end, so candidate
    periods are `floor(n*trim)+1 ..= n-floor(n*trim)`.
  - For each candidate the auxiliary regression is the ADF design
    (lagged level, lagged differences) plus the surface's break
    terms over rows `t = used_lag+1 ..= n-1`: an intercept dummy
    turning on at the candidate, a trend, and (`"t"`/`"ct"`) a
    trend dummy (the `"t"` kink starts one row earlier, mirroring
    statsmodels). The statistic is the smallest t-ratio on the
    lagged level over candidates; ties keep the earliest period.
    `break_index` is statsmodels' `bpidx` (minimising period minus
    one), not the first post-break row.
  - The p-value and 1/5/10% critical values are statsmodels'
    piecewise-linear interpolation (`numpy.interp`) of the
    Zivot-Andrews (1992) simulated quantile tables for the chosen
    surface: the p-value is a table interpolation (not an exact
    tail probability), the critical values are the published
    quantiles at their knots.
  - Errors instead of statsmodels' pseudo-inverse/NaN behaviour:
    candidates whose break leaves no observation on one side are
    skipped, and a call with no admissible candidate is
    `NoAdmissibleBreak` (statsmodels rank-checks only its first
    candidate); a rank-deficient design is `SingularDesign`, a
    perfect fit `ZeroResidualVariance`, and a constant series
    `ZeroVariance`; a non-finite or out-of-range `trim` is
    `InvalidZaTrim`, an unknown surface `UnknownZaRegression`, and
    an unknown autolag `UnknownAutolagMethod`. The up-front ADF
    search keeps its own lag domain. Work is charged per §9.
- **Seasonal options** (`seasonal_decompose_series(ts, values,
  period, model, two_sided, extrapolate_trend, zone)`):
  - `two_sided=true` (default) is the §10.1 centred filter;
    `false` is statsmodels' one-sided (past-only) filter with
    the same weights: trend defined at
    `filter_len-1 .. n-1` (window `[t-filter_len+1, t]`), so only
    the leading edge is undefined. Both define
    `n - filter_len + 1` trend values, hence the same §9 budget.
  - `extrapolate_trend=""`/`"0"` (default) omits the undefined
    edges as before. A positive decimal count `k` fills each
    omitted edge with the least-squares line through the
    `k + 1` closest defined trend points; `"period"` uses
    `period` closest points, and `"freq"` is its alias
    (statsmodels 0.15 deprecated `"freq"` in favour of
    `"period"`, mapping it identically). This replicates
    statsmodels `_extrapolate_trend` segments exactly, including
    the back segment `[max(front, back-npoints), back)` that
    excludes the last defined point from its own fit, and the
    minimum-norm single-point line when a segment holds one
    point (only possible with a two-point defined trend). With
    extrapolation the trend/resid are full-length
    (`trend_start_index = 0`) and seasonal phase means run over
    the full detrended series, as in statsmodels; anything but
    the documented spellings is `UnknownExtrapolateTrend`.
  - `period=0` infers the period from the axis frequency in
    `zone` (always validated against the §10.4 supported set,
    consulted only when `period=0`): the axis must be one
    complete regular lattice (§10.4; irregular axes error
    `IRREGULAR_FREQUENCY`, unmappable frequencies such as
    `15min`/`2MS` error `FrequencyPeriodUnknown`), mapped by
    statsmodels' `freq_to_period` table — yearly 1, quarterly 4,
    monthly 12, weekly 52, daily 7, business-day 5, hourly 24.
    An inferred yearly period of 1 then fails the shared
    `period >= 2` domain (`InvalidPeriod`, e.g. sunspots) — a
    documented deviation from statsmodels' trivial period-1
    decomposition (§11). Explicit `period` behaviour is
    unchanged.
- **STL** (`stl_decompose_series(ts, values, period, seasonal,
  trend, low_pass, robust, inner_iter, outer_iter)`, flat
  `[seasonal (n), trend (n), resid (n)]`; statsmodels `STL`):
  seasonal-trend decomposition by LOESS. Unlike the classical
  decomposition every component is full-length (the LOESS
  smoothers define the edges), and
  `observed = seasonal + trend + resid` at every index.
  - `period` counts observations and must be `>= 2` with
    `n >= 2 * period` (`InvalidPeriod`) — the same domain as the
    classical export. `period=0` inference is deliberately not
    offered here.
  - `seasonal` (statsmodels `ns`) is the seasonal smoother
    length: `0` selects 7; otherwise it must be odd and `>= 3`.
    `trend` (`nt`): `0` selects statsmodels'
    `ceil(1.5 * period / (1 - 1.5 / seasonal))` rounded up to odd;
    otherwise odd, `>= 3` and `> period`. `low_pass` (`nl`): `0`
    selects the smallest odd integer `> period`; otherwise odd,
    `>= 3` and `> period`. Out-of-domain windows are
    `InvalidStlWindow`.
  - `robust` enables the bisquare outlier-downweighting outer
    loop. `inner_iter` (`0` = 2 when robust, else 5) is the number
    of seasonal/trend passes per outer iteration; `outer_iter`
    (`0` = 15 when robust, else 0) is the number of robustness
    updates. The loop runs `outer_iter + 1` times (statsmodels
    increments before breaking), so the non-robust default is one
    pass of five inner iterations and the robust default sixteen
    passes of two.
  - LOESS degrees are fixed at statsmodels' default 1 and the jump
    parameters at 1; only the windows and iteration counts are
    configurable. The seasonal smoother runs per phase over the
    extended `n + 2 * period` buffer; the low-pass filter is two
    period moving averages followed by a 3-term one; the trend is
    a LOESS fit of `y - seasonal`. Robust weights use the median
    absolute residual (`cmad = 6 * median`, taken as the two middle
    order statistics at `n/2` and `n - n/2 - 1`) with the
    0.001/0.999 bisquare cutoffs.
  - Work is charged as documented in §9 (`MAX_STL_VISITS`), after
    the period/window domains resolve and before any workspace is
    allocated.
- **MSTL** (`mstl_decompose_series(ts, values, periods, seasonal,
  trend, low_pass, iterate, inner_iter, outer_iter)`, flat
  `[trend (n), seasonal_1 (n), ..., seasonal_k (n), resid (n)]`;
  statsmodels `MSTL`): multiple seasonal-trend decomposition by
  LOESS, for series with several seasonal periods (hourly: day and
  week; energy: day and year). One STL fit runs per period and the
  whole period cycle is repeated `iterate` times: before each fit
  that period's current seasonal component is added back to the
  deseasonalised series and the freshly estimated component is
  subtracted afterwards, so later periods see the earlier ones
  removed. The returned trend is the last fit's trend and the
  remainder is the final deseasonalised series minus it.
  - `periods` is a non-empty list of observation counts, each
    `>= 2`, **strictly increasing and unique**, with
    `n > 2 * max(periods)`. Unsorted lists are `UnsortedPeriod`,
    repeats `DuplicatePeriod` (statsmodels silently sorts only); a
    period below 2 or a list whose
    maximum leaves at most two cycles is `InvalidPeriod`
    (statsmodels drops periods `>= n / 2` with a warning instead).
    The caller's order is the output order.
  - `seasonal` is either empty (all defaults) or exactly one entry
    per period: `0` selects that period's statsmodels default
    `7 + 4 * (i + 1)` (11, 15, ...), otherwise it must be odd and
    `>= 3`. Any other length is `MstlWindowCountMismatch`.
  - `trend` and `low_pass` are shared across periods: `0` selects each
    STL fit's own default (trend from that period and seasonal
    window, low-pass the smallest odd integer above the period);
    otherwise they must be odd, `>= 3` and greater than **every**
    period. Out-of-domain windows are `InvalidStlWindow`.
  - `iterate`: `0` selects 2. For a single period statsmodels forces
    one iteration regardless of the requested count (documented and
    reproduced); `inner_iter` (`0` = 5) and `outer_iter` (`0` = 0)
    are the STL iteration counts of every fit (non-robust MSTL, the
    statsmodels default).
  - Work is the sum over every fit, charged as documented in §9
    (`MAX_STL_VISITS`, shared with STL), after all periods/windows
    resolve and before any workspace is allocated.
- **Granger causality** (`granger_causality_series(ts, y, x,
  max_lag)`, flat lag-major `9 * max_lag`; statsmodels
  `grangercausalitytests` with `addconst=True` on the column pair
  `[y, x]`): tests whether past values of the candidate cause `x`
  add explanatory power for `y` beyond `y`'s own past, the standard
  leading-indicator screen before feature selection. The null is
  that `x` does not Granger-cause `y`; small p-values are evidence
  against it.
  - `y` and `x` share one validated timestamp axis: `y` is checked by
    `validate_series` (length `n`), `x` must have the same length
    (`GrangerLengthMismatch`) and be finite (`NonFiniteValue` at its
    index). `max_lag >= 1` with `n > 3 * max_lag + 1`
    (`InvalidGrangerLag`), statsmodels' residual-degrees-of-freedom
    rule (`x.shape[0] <= 3 * maxlag + 1` raises there); it is
    checked before any design is built.
  - For each lag `L = 1..=max_lag` the regression rows are
    `t = L..n-1` (statsmodels `lagmat2ds(..., trim="both")`): the
    target is `y_t`; the restricted design is
    `[y_{t-1}, ..., y_{t-L}, 1]`; the joint design adds
    `[x_{t-1}, ..., x_{t-L}]`. Both are solved by Householder QR
    with `n - L` observations and `n - 3L - 1` joint residual
    degrees of freedom.
  - With `SSR_r`/`SSR_j` the restricted/joint residual sums of
    squares, the four statsmodels statistics are
    `ssr_f = ((SSR_r - SSR_j) / L) / (SSR_j / df_resid)` with
    `p = F.sf(ssr_f, L, df_resid)`,
    `ssr_chi2 = (n - L) * (SSR_r - SSR_j) / SSR_j` with
    `p = chi2.sf(ssr_chi2, L)`,
    `lr = (n - L) * ln(SSR_r / SSR_j)` with `p = chi2.sf(lr, L)`
    (the `-2 (llf_r - llf_j)` likelihood ratio; the common
    `-n/2 (ln(2pi) + 1)` terms cancel),
    and `params_f`, the Wald F of the `L` zero restrictions on the
    candidate-lag coefficients, which is algebraically the same
    nested-restriction F and is reported separately exactly as
    statsmodels does.
  - Flat layout, lag-major, nine values per lag:
    `[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p,
    params_f, params_f_p]` for `L = 1..=max_lag` in order (the
    statsmodels key order `ssr_ftest`, `ssr_chi2test`, `lrtest`,
    `params_ftest`).
  - Degenerate inputs error instead of returning NaN: a constant `y`
    or `x` is `ZeroVariance` (statsmodels raises
    `InfeasibleTestError`), a joint fit whose residual sum of
    squares vanishes relative to the target total sum of squares
    (`SSR_j / TSS < eps`) is `ZeroResidualVariance`, and an exactly
    collinear design is `SingularDesign` (statsmodels
    pseudo-inverts). QR work and design entries are budgeted per
    §9 before any design is allocated.

**Verification.** Golden cases on AirPassengers, Mauna Loa CO2,
sunspots, and `synthetic_seeded` at the global 1e-8 native /
1e-6 WASM tolerances: ADF autolag AIC/BIC/t-stat with inferred
and explicit caps vs statsmodels `adfuller(autolag=...)` (used
lag and rerun sample size asserted exactly); ADF exog vs the
independent NumPy design recomputation above (statsmodels has
no exog mode to compare against); KPSS level/trend under
auto/legacy/explicit lags vs statsmodels `kpss`;
Phillips-Perron constant/trend under auto/legacy/explicit lags vs
arch `PhillipsPerron` (Z-tau and Z-alpha, p-value and 1/5/10%
critical values, resolved lag exact; the 2.5% value from the
shared bisection); seasonal
one-sided, `extrapolate_trend` counts/`"period"`/`"freq"`, and
combined one-sided+extrapolated cases vs statsmodels
`seasonal_decompose(two_sided=, extrapolate_trend=)`; monthly
period inference (`period=0`, UTC) on AirPassengers/CO2 vs
statsmodels' own index-frequency inference; STL default,
robust, and explicit-window/iteration cases vs statsmodels
`STL(...).fit(inner_iter=, outer_iter=)` (every component, all
`n` indices); MSTL single-period (AirPassengers, period 12) and
synthetic two-period cases under the defaults and with explicit
windows/iterations vs statsmodels
`MSTL(periods=, windows=, iterate=, stl_kwargs=).fit()` (trend,
every seasonal component and remainder, all `n` indices), and
bivariate Granger cases pairing AirPassengers and CO2 in both
directions vs statsmodels `grangercausalitytests` (every lag's
four statistics and p-values); Zivot-Andrews `"c"`/`"t"`/`"ct"`
under explicit and AIC/BIC/t-stat-selected lags plus a trim-0.2
case vs statsmodels `zivot_andrews` (statistic, break index and
lag selection exact, interpolated p-value, exact critical
values). Unit/WASM tests pin
the inferred-cap formula, the exog shape/domain errors, ZA's
trim/surface/autolag domains, its no-admissible-break/singular/
perfect-fit errors and table interpolation, KPSS
lag-mode/domain/constant errors, the extrapolation edge lines,
the irregular/unmappable/unknown-zone inference errors, the STL
window/period domains (including too-short series and non-finite
input), the zero-sentinel defaults, the STL work budget, the MSTL
period ordering/uniqueness/count/window domains and its summed
work budget, and the
Granger lag/y-x-length/constant/perfect-fit domains with its QR
work budget.

### 10.10 Calendar sine and multi-entry feature selection

Two additive exports answering "which other entry correlates with
this one — and does the date itself matter?": `calendar_sine_series`
turns the timestamp axis into candidate feature series, and
`multi_series_feature_selection_series` ranks every other entry of
a multi-column dataset against a chosen main entry.

- **Calendar sine.** `calendar_sine_series(timestamps_ms, period,
  zone)` validates the axis (`validate_timestamps`: non-empty,
  strictly increasing), then the zone, then the period (trimmed,
  case-sensitive, no empty default: `"day"`, `"week"`, `"month"`,
  `"year"` — an unknown zone or period is its own error,
  `UNKNOWN_TIME_ZONE` / `UNKNOWN_CALENDAR_PERIOD`, zone first).
  Each output is `sin(π·f)` where `f` is the fraction of the
  containing zone-local calendar period elapsed at that instant,
  measured in epoch-ms between the period's zone-local-midnight
  boundaries: a DST day is its true 23h (spring) or 25h (fall),
  a DST week 167h/169h, months and leap years their true epoch
  lengths. Weeks start Monday (the crate's `weekday` convention).
  The sine starts at `0` at each local period start, peaks at `1`
  mid-period, and returns toward `0` at the period end — for
  `"day"`, 00:00–23:59 maps to `sin(0)`–`sin(π)`. One output per
  input timestamp, aligned with the input. Sampling exactly on
  period starts (monthly midnights under `"day"`, weekly instants
  under `"week"`) yields a constant-zero series: finite and
  well-defined as a series, and rejected as constant downstream
  exactly like any other constant column. This is a contract-
  defined feature (no pandas/statsmodels equivalent to mirror);
  the golden reference is pandas tz-aware local-midnight
  boundaries in the generator and an independent
  `zoneinfo`/`datetime` recomputation in the pytest harness.
- **Multi-entry selection.**
  `multi_series_feature_selection_series(values, n_series,
  target_index, method)` takes the flat row-major matrix a
  multi-column CSV cleans to (`rows × n_series`, one row per
  aligned sample; the caller aligns columns on shared timestamps
  upstream, e.g. `merge_series`/`align_series` or the site's
  cleaning pipeline — this export never joins or fills). The
  entry at `target_index` is the main series; every other entry
  is a candidate feature. Scores, ranking criterion/tie-breaks,
  sample minima (≥ 3 rows, 4 for MI), finite-or-error rule, and
  the mutual-info pair-visit budget (`(n_series - 1) × rows²`,
  §9) are exactly `feature_selection_series`'s (§10.2): the
  candidate matrix/target handed to that scoring are the other
  columns and the target column, and its ranking over candidate
  positions is mapped back to *original column indices* (never
  the target). Output is flat `[scores (n_series - 1, candidate
  order ascending column index, signed for correlations),
  ranking (n_series - 1, original indices best-first)]`:
  ranking prefix = the best-correlating entries for the chosen
  main entry. Appending `calendar_sine_series` columns (day,
  week, month, year) to the matrix ranks date relevance in the
  same table. Validation order: series count (`≥ 2`, else
  `TooFewSeries`), non-empty values, matrix shape
  (`InvalidFeatureShape`), finiteness, target index
  (`InvalidTargetIndex`), then the delegated method/sample/
  budget/constant checks (`ZeroVariance` for a constant candidate
  or target errors the whole call, as in §10.2 — callers with
  possibly-constant columns filter them upstream and report the
  exclusions, as the site does).
- **Leakage.** Like §10.2's whole-matrix statistics,
  multi-entry scores are computed over all rows: a ranking fitted
  on the full matrix must not be fed back as a per-row
  predictor/validator for those same rows without a time-split
  refit. Alignment is row-for-row on already-shared timestamps;
  lagging a candidate entry (if wanted) is the caller's explicit
  upstream construction, never done here.

**Verification.** Golden cases: calendar sine for all four
periods on every fixture (UTC) plus the DST business-day fixture
in `America/New_York` (pandas generator reference vs the pandas/
zoneinfo pytest recomputation at 1e-8 native / 1e-6 WASM), and
multi-entry selection on stored aligned entries (the series,
its lag-1 copy, its reversal) for all four methods plus a
non-zero target index (SciPy/scikit-learn references). Unit and
WASM tests pin the sine's boundary/peak/DST values, the
period/zone/axis error precedence, the temperature-vs-wind/
humidity ranking mapping, and the shape/target/constant errors;
the boundary sweep exercises both exports over adversarial axes
and matrices in both the native and WASM drivers.

### 10.11 Expanded features: lag/lead, calendar features, scaling/encoding, selected rolling columns, spectral methods

Four additive slices, each with its own export(s) and per-slice
semantics below. Every pre-existing export keeps its signature and
defaults byte-for-byte: the default lag matrix stays strictly
past-only, the fixed rolling-feature exports keep their seven
columns, and `dominant_fft_series` keeps its raw-power output. The
logic lives in the existing modules (`src/features.rs` lag/scale/
spectral, `src/calendar.rs` calendar features, `src/rolling.rs` +
`src/features.rs` selected rolling rows; no new dependency).

**(a) Lag/lead features** (`lag_lead_features_series(ts, values,
lags, leads)`). `lags` and `leads` are observation-offset lists
(`&[u32]`), each in caller order; at least one list must be
non-empty (`EMPTY_FEATURE_SELECTION`). Columns are the lags first,
then the leads, each exactly as listed (non-contiguous selections
such as `lags = [1, 12]` are the point of the export; a pure
contiguous `lags = [1..=k]`, `leads = []` reproduces
`lag_features_series` byte-for-byte). Rows are the target indices
`t = max_lag .. n-max_lead` (empty-side maxima are 0) whose every
referenced index `t-lag` / `t+lead` is in range; incomplete rows
are omitted, never filled. Every offset must be at least 1
(`InvalidLag` on 0 — the current sample itself is not selectable
here) and may not repeat within its own list
(`DuplicateLagOffset` naming lag vs lead; the same number once as a
lag and once as a lead is two distinct columns and is allowed).
`max_lag + max_lead < n` is required (at least one complete row),
else `InvalidOffsetSelection` (computed in `u128`, so `u32::MAX`
offsets cannot wrap). Output is capped at `MAX_FEATURE_ENTRIES`.
Validation order: series, empty selection, the linear zero/maxima
scan, the row domain, the entry cap, and only then the duplicate
scan — so a duplicate list the domain or cap already rejects
reports that rejection, never the duplicate — which is itself
linear (a seen-set, lags before leads, first repeat in caller
order), not quadratic in the list length.
**Leakage (pinned): a lead column reads samples strictly after its
row's target `t`. Lead columns are therefore leakage-prone by
construction** — they are usable only with targets strictly after
every referenced lead (or as label-side/reconstruction features),
must never be paired with target `x_t`, and they exist *only* in
this explicit export: the default `lag_features_series` matrix
never contains a lead, present or future (§10.2). Splits remain by
time (§10.2's overlapping-row warning applies unchanged).

**(b) Calendar/time features** (`calendar_features_series
(timestamps_ms, features, zone)`). Zone-local fields of each
timestamp under the explicit §10.4 `zone` (always consulted; DST
offsets are those in effect at each instant), as a flat row-major
`n × k` matrix in caller order. `features` is a comma-separated
list (trimmed, case-sensitive; empty list `EMPTY_FEATURE_SELECTION`,
unknown/empty token `UNKNOWN_CALENDAR_FEATURE`, repeat
`DUPLICATE_FEATURE_NAME`; validation order: axis, zone, list, then
the `MAX_FEATURE_ENTRIES` entry cap on the `n × k` output —
mirroring `calendar_sine_series` for the zone/list order).
Documented tokens: `hour`
(0-23), `minute` (0-59), `second` (0-59), `millisecond` (0-999),
`day` (day of month), `month` (1-12), `year` (full proleptic
year), `dayofyear` (1-366), `dayofweek` (Monday = 0 .. Sunday = 6,
the pandas convention), `quarter` (1-4), `weekend` (1.0
Sat/Sun else 0.0), and the cyclic encodings `hour_sin`/`hour_cos`
(`sin/cos(2π·hour/24)`), `dayofweek_sin`/`dayofweek_cos` (period
7), `month_sin`/`month_cos` (`2π·(month-1)/12`), and
`dayofyear_sin`/`dayofyear_cos` (`2π·(dayofyear-1)/days_in_year`
with the leap-aware year length). Cyclic values use the *integer*
field (06:59 encodes as 06:00) — a pinned simplification, never a
fractional interpolation. Calendar features are deterministic
functions of the timestamps alone (no look-ahead, no leakage
beyond the usual whole-series selection-bias warning of §10.2);
categorical fields compose with the one-hot export below.

**Scaling** (`scale_matrix_series(fit_features, features,
n_features, method)`) and **one-hot encoding**
(`one_hot_encode_series(fit_values, values, n_features)`) take the
fit matrix and the transform matrix as separate flat row-major
inputs (the `feature_selection_series` shape rules: `n_features
>= 1`, both lengths whole multiples of it, all entries finite;
validation order: fit shape, transform shape, finiteness, then —
for scaling — the method string). **Fit-on-train leakage rule
(pinned): the fit matrix must be the training slice only** (the
earliest rows, in time order). Fitting a scaler or category set on
the full matrix leaks the held-out tail's location/range/category
support into every transformed row, exactly like fitting any other
preprocessing on unsplit data (§10.3); the two-matrix shape exists
so the fit slice is stated per call. Fitted parameters are not
returned (flat boundary) — re-pass the same fit matrix to
transform further slices consistently. `method` is explicit
(trimmed, case-sensitive, no empty default): `"standard"`
(scikit-learn `StandardScaler` defaults: per-column
`(x-mean_fit)/scale_fit` with *population* variance; a
zero-variance fit column uses scale 1, so its fit value maps to 0
— scikit-learn's `_handle_zeros_in_scale`, not an error) or
`"minmax"` (`MinMaxScaler` defaults with `feature_range=(0,1)`,
`clip=False`: `(x-min_fit)/(max_fit-min_fit)`, zero-range columns
scaled by 1; values outside the fit range extrapolate linearly
outside `[0,1]`, never clipped). Computation is shift/scaled per
column, so ordinary extremes stay finite; an opposite-extremes
fit/transform pair that overflows a difference is a
`NonFiniteResult` error where scikit-learn emits `inf`.
One-hot categories are each fit column's distinct values in
ascending order (exact `f64` equality, with `-0.0`/`0.0`
canonicalised to the single zero category scikit-learn matches —
either sign in the fit matrix or the transform values matches
that category), output flat row-major
`rows × Σcategories` with a single `1.0` per input column; a value
absent from its fit column is an `UNKNOWN_CATEGORY` error
(scikit-learn `handle_unknown="error"`; the `"ignore"` all-zero-row
mode is deliberately not exposed). Both outputs are capped at
`MAX_FEATURE_ENTRIES` before allocating; for scaling the cap is
checked before any column is fitted, so an over-cap transform
matrix reports `TooManyFeatures`, never a fit overflow.

**(c) Selected rolling columns**
(`rolling_features_selected_series(ts, values, window_ms, columns)`
over the §7 trailing-time window, and
`rolling_features_window_selected_series(ts, values, kind, window,
min_periods, columns)` over the §10.7 emitted count windows).
`columns` is a comma-separated list over the documented §10.2
statistic spellings (`"mean"`, `"std"`, `"min"`, `"max"`,
`"median"`, `"slope"`, `"autocorr_lag1"`; empty list
`EMPTY_FEATURE_SELECTION`, unknown/empty token
`UNKNOWN_ROLLING_FEATURE`, repeat `DUPLICATE_FEATURE_NAME`).
Output is the flat row-major `rows × k` matrix of exactly those
columns in caller order, one row per emitted anchor (every
sample for the time window; §10.7 emission for count windows).
Each value is byte-identical to the corresponding column of the
fixed seven-column export for the same window/arguments, and only
selected statistics are evaluated — including their shared centred
window parameters, which are formed only when `std`,
`autocorr_lag1`, or `slope` is selected, so a `mean`/`min`/`max`/
`median`-only selection over opposite extremes (whose centred
differences overflow) succeeds where the fixed export errors,
while a selected `std`/`slope` on the same window still errors.
The fixed exports are the
`k = 7` canonical-order special case and are unchanged. Count
kinds compose as in §10.7 (trailing rows target strictly later
samples; centred/forward read future samples, §10.2 leakage);
EWMA has no finite window slice and defines no selected variant.
Validation order: series, window/kind/count shape (as the fixed
exports), column list, entry cap, shared
`MAX_ROLLING_WINDOW_SAMPLES` budget.

**(d) Spectral methods** (`welch_psd_series`, `spectrogram_series`,
`dominant_windowed_fft_series`, `lomb_scargle_series`).

*Pinned PSD convention (decided before implementation; this
bullet is normative).* Segments are extracted in observation order
(timestamps are validated, spacing never converts — §10.1), each
segment is detrended by subtracting its mean (SciPy
`detrend="constant"`, its Welch/spectrogram default; not exposed
as an option), multiplied by the window, and DFT'd at
`nfft = nperseg` (no zero-padding; not exposed). At bin `k` with
windowed DFT value `X_k`: `"density"` scaling (SciPy's default)
reports `|X_k|²/(fs·Σw²)` — power per unit frequency — while
`"spectrum"` reports `|X_k|²/(Σw)²` — the coherent-gain-normalised
magnitude squared. Both are then made one-sided: every bin except
DC and (for even `nperseg`) the Nyquist bin is doubled. `fs` is
SciPy's sampling frequency in samples per time unit; pass `1.0`
for cycles (and PSD) per observation. Frequencies are
`k·fs/nperseg` for `k = 0..=floor(nperseg/2)`. The two scalings
are related by the constant `(Σw)²/(fs·Σw²)` on a given window —
they are never silently substituted for one another.

Windows are the periodic (`fftbins=True`) SciPy definitions for
the documented six-name subset — `"boxcar"` (all ones), `"hann"`
(`0.5-0.5cos(2πn/M)`), `"hamming"` (`0.54-0.46cos(2πn/M)`),
`"blackman"` (`0.42-0.5cos(2πn/M)+0.08cos(4πn/M)`), `"bartlett"`
(periodic triangle `1-|(n-M/2)/(M/2)|`), `"flattop"` (SciPy's
five alternating-sign cosine coefficients). Other SciPy windows
(`triang`, `kaiser`, `chebwin`, …) are `UNKNOWN_SPECTRAL_WINDOW`,
deliberately not exposed rather than approximated. Segment shape:
`2 <= nperseg <= n` and `noverlap < nperseg`, else
`InvalidSpectralSegment` — in particular `nperseg > n` errors here
where SciPy truncates `nperseg` to `n` with a warning (§11). Full
segments only: starts `0, step, …` with `step = nperseg-noverlap`
while `start+nperseg <= n` (a trailing partial segment is dropped,
as in SciPy). A non-finite or non-positive `fs` is
`InvalidSamplingFrequency`. Direct-DFT work
`segments × nperseg × bins` is budgeted at `MAX_SPECTRAL_VISITS`
(§9) before any segment runs.

Welch (`welch_psd_series(..., fs, window, nperseg, noverlap,
scaling, normalised)`) averages the segment PSDs (SciPy
`average="mean"`) and returns `[frequencies (bins), psd (bins)]`.
`normalised = true` divides by the summed one-sided power (bins
sum to 1); a zero-power (e.g. constant) series is defined
un-normalised (all-zero PSD, SciPy's values) and errors
`ZeroVariance` when normalised. Spectrogram
(`spectrogram_series`, same options) does not average: it returns
`[frequencies (bins), segment_centres (segments), sxx
(bins × segments)]` with `sxx` in SciPy's freq-major (C) order and
centre `j = (start_j + nperseg/2)/fs` (SciPy's returned `t` grid);
`normalised` there normalises *each segment separately*. Total
output entries (`bins + segments + bins × segments`, i.e. the
whole flat vector including the frequency/centre blocks) are
capped at `MAX_FEATURE_ENTRIES` before allocating. The
windowed dominant export (`dominant_windowed_fft_series(ts,
values, window, normalised)`) tapers the whole centred series by
the window (no `fs`/`nperseg`: the §10.2 observation-order frame)
and searches raw power `|X_k|²` over `k = 1..=floor(n/2)` with the
same smallest-bin tie rules (direct DFT `n <= 1,024`, Bluestein
above, 1e-9 FFT-path tie tolerance). It returns `[period, power,
bin, frequency, phase, normalised_power]` with
`phase = arg(X_k) ∈ (-π, π]` (the `atan2` branch-cut value `-π`,
which a real-negative dominant bin with a tiny negative imaginary
residual can produce, is canonicalised to `π` — the same angle —
so the stated range always holds), `normalised_power = P_k / Σ_{j>=1}
P_j` over the searched bins (returned either way;
`normalised = true` places the share in the power slot), period
`n/k` observations and frequency `k/n` cycles/observation. A
constant series errors `ZeroVariance` as in `dominant_fft_series`.

Lomb-Scargle (`lomb_scargle_series(ts, values, frequencies,
frequency_start, frequency_end, frequency_step, normalised,
include_peak)`) is the uneven-sampling spectrum: for every angular
frequency it evaluates SciPy `signal.lombscargle`'s tau-rotated
least-squares power directly on the irregular timestamps. The crate's
epoch-ms axis maps explicitly to SciPy's `x` as **seconds since the
first sample**, `x_i = (t_i - t_0)/1000`, so the frequency arguments
are angular frequencies in radians per second (SciPy's `freqs`), not
cycles per second. Values enter as given: no mean is subtracted
(`precenter=False`) and no per-frequency floating mean is fitted
(`floating_mean=False`), the pinned SciPy defaults; a series with an
offset should be mean-centred by the caller first. `normalised =
false` is SciPy `normalize=False` (raw power scaled by `n/4`);
`normalised = true` is SciPy `normalize=True`, which computes
`pgram = 2·(a·YC + b·YS)` and multiplies it by `0.5/YY` with
`YY = Σy²/n` (uniform weights), i.e. `2/Σy²` times the unnormalised
power; an all-zero series is `ZeroVariance` instead of SciPy's
non-finite result.

The frequency grid is either explicit or a range. An explicit
non-empty `frequencies` grid must be finite and strictly positive in
every entry, with at least two distinct values; the range arguments
are then ignored (pass zeroes). An empty `frequencies` selects the
half-open range `start + k·step < end`, requiring finite `start > 0`,
`end > start` and `step > 0`; an all-zero range is
`EmptyFrequencyGrid`. Both modes must yield at least two distinct
frequencies *after* f64 rounding (a range step below half an ulp of
`start` can collapse every generated entry to `start`); fewer is
`TooFewDistinctFrequencies`. The output is
`[frequencies (m), powers (m)]`, plus `[peak_frequency, peak_power]`
when `include_peak` is true; the peak is the first maximum in caller
order, so ties are deterministic. Point-frequency work `n·m` is
budgeted at `MAX_LOMB_SCARGLE_VISITS` (§9) before any frequency is
evaluated, and the flat output is capped at `MAX_FEATURE_ENTRIES`.

**Verification.** Golden cases on AirPassengers, Mauna Loa CO2,
sunspots, and `synthetic_seeded` (plus the DST fixture for
zone-local calendar features): lag/lead matrices vs explicit
offsets; calendar features vs pandas tz-aware fields (generator)
and an independent `zoneinfo`/`datetime` recomputation (pytest);
standard/min-max scaling vs scikit-learn `StandardScaler`/
`MinMaxScaler` fitted on the recorded training rows; one-hot vs
scikit-learn `OneHotEncoder`; selected rolling rows vs the full
§10.2 rows selected (generator) and vs pandas/polyfit/statsmodels
columns selected (pytest); Welch/spectrogram vs SciPy
`signal.welch`/`signal.spectrogram` at the pinned options
(density and spectrum, normalised variants); windowed dominant
bins/phase/normalised power vs an explicit `scipy.fft.rfft`
recomputation; Lomb-Scargle powers (raw and normalised, explicit grid
and range) vs `scipy.signal.lombscargle` on the irregular
`synthetic_seeded` axis and a gapped AirPassengers subset, with the
epoch-ms axis mapped to seconds since the first sample exactly as the
export documents. All at the global 1e-8 native / 1e-6 WASM
tolerances. Unit/WASM tests pin the lead-leakage labelling, zone
/DST calendar values, fit-on-train scaling (including held-out
extrapolation and constant columns), unseen-category errors
(including `-0.0`/`0.0` matching as a single category),
selected-column order/subsets, SciPy window literals, density vs
spectrum factors, segment-domain errors, dominant-bin phase, and
the calendar/spectrogram total-entry caps, lag/lead
domain/entry-cap precedence over the duplicate scan (and its
caller-order reporting within the caps), selected rolling columns
on opposite extremes skipping the centred parameters, the
scale-matrix entry cap preceding fitting, and dominant-windowed
phase inside `(-π, π]` on the branch-cut bin.

### 10.12 Forecast-options exports: auto-selection, damped trend, transforms, internal preprocessing

The five `*_forecast_options_series` exports add the §10.3 models'
selection, damping, transform, and preprocessing options as
*separate* exports, so the legacy §10.3 exports keep their exact
signatures, starts, and outputs. Every option is off by default
(`criterion`/`transform`/`scale` = `""`/`"none"`, flags `false`),
and the options path additionally widens the smoothing-parameter
search (below). Flat layouts match §10.3 (`[forecasts (horizon),
mae, rmse, mape]` on the **raw** scale), except that the three
discrete-choice models append the selected order/period —
`ar_forecast_options_series`, `holt_winters_forecast_options_series`,
and `seasonal_naive_forecast_options_series` always append it (the
explicit order/period when no search runs, the ADF `used_lag`
precedent of §10.9); SES/Holt have no discrete choice to append.

| Export | Extra inputs beyond §10.3 |
| --- | --- |
| `seasonal_naive_forecast_options_series(ts, values, period, horizon, criterion, period_candidates, transform, boxcox_lambda, scale, detrend, deseasonalise)` | `criterion` (`""`/`"none"`/`"AIC"`/`"BIC"`), `period_candidates` (`u32[]`, searched only under a criterion), transform/scale/preprocessing (below) |
| `simple_exponential_smoothing_forecast_options_series(ts, values, horizon, transform, boxcox_lambda, scale, detrend, deseasonalise, seasonal_period)` | transform/scale/preprocessing; `seasonal_period` consulted only when `deseasonalise` |
| `holt_forecast_options_series(ts, values, horizon, damped_trend, transform, boxcox_lambda, scale, detrend, deseasonalise, seasonal_period)` | `damped_trend` plus the SES options inputs |
| `holt_winters_forecast_options_series(ts, values, period, horizon, model, damped_trend, criterion, period_candidates, transform, boxcox_lambda, scale, detrend, deseasonalise)` | damped trend, period search, transform/preprocessing (deseasonalising uses each candidate's period) |
| `ar_forecast_options_series(ts, values, order, horizon, criterion, max_order, transform, boxcox_lambda, scale, detrend, deseasonalise, seasonal_period)` | `criterion` + `max_order` (search over `1..=max_order`; the explicit `order` is ignored while searching, `max_order` is ignored without a criterion), transform/preprocessing |

**Pipeline (composition order, fit on the training slice only).**
The series handed to an export *is* the training slice (§10.3
leakage rules apply unchanged: criteria, transforms, and every
preprocessing fit read that slice only, never held-out data).
Processing is, in order: (1) **transform** the raw values;
(2) **detrend** — subtract the OLS line on observation index
`0..n-1` (centre-parametrised; requires `n >= 2`); (3)
**deseasonalise** — subtract centred additive phase indices
(phase means minus the grand mean, re-centred to mean 0; period at
least 2 with at least two full cycles. This pipeline domain is
enforced for every model: for seasonal-naive, whose model period
is otherwise `1 <= period < n`, the explicit period and every
search candidate must additionally satisfy it when
`deseasonalise` is on (`InvalidPeriod`, reported after the
model-domain check); with deseasonalising off, seasonal-naive
periods 1 and single-cycle periods remain valid); (4) **scale** —
`(x - offset) / divisor` with population moments (`"standard"`,
scikit-learn `StandardScaler` defaults) or the fit range
(`"minmax"`, `MinMaxScaler` defaults), fit on the step-3 training
series, constant series `ZeroVariance`. The core model fits the
result; forecasts and fitted values map back in reverse (unscale,
re-seasonalise at the forecast step's phase, re-trend extrapolated
to the step's observation index, inverse-transform), and the
training metrics are recomputed on the **raw** scale over the core
model's §10.3 fitted window (a zero raw actual there still errors
`ZeroActualValue`). Internal `parameters` stay the core model's
(preprocessed scale; never exposed). For period searches the
pipeline is rebuilt per candidate, and its candidate dependence
is: the resolved transform `lambda` is shared across candidates
(estimated once, up front) and the detrend fit is
candidate-independent, but the deseasonalising indices depend on
the candidate period — and because the scaler is fit on the
step-3 (deseasonalised) series, the scale offset/divisor also
depend on the candidate whenever deseasonalise and scale are
both on (with deseasonalising off, the scale fit is likewise
candidate-independent). Selection scoring accounts for this
below: search SSEs are expressed on the common pre-scale scale,
never compared on the candidate-scaled scale.

**Transforms.** `"log"` is the natural logarithm (Box-Cox
`lambda = 0`, statsmodels `use_boxcox=0.0`; statsmodels 0.15 has no
`"log"` spelling — verified `TypeError` — so this contract maps the
spelling to the float form). `"boxcox"` is
`(x^lambda - 1) / lambda` (`ln x` at `lambda = 0`, evaluated via
`expm1(lambda * ln x) / lambda`): a finite `boxcox_lambda` is
caller-supplied, **NaN estimates it** by the Box-Cox normal profile
maximum likelihood
(`-(n/2)·ln(var_population) + (lambda - 1)·Σ ln x`, the
`boxcox_normmax(method="mle")` estimator statsmodels
`use_boxcox=True` uses) maximised over `[-5, 5]` by a fixed
0.05 grid plus golden-section refinement, and an infinite `lambda`
errors `InvalidBoxCoxLambda`. The estimate charges
301 visits/observation (201 grid + 100 refinement passes) against
the call's work budget. Log/Box-Cox require strictly positive raw
values (`NonPositiveTransformValue`, first index; statsmodels
returns NaN/-inf there instead) and a non-constant series when
estimating (`ZeroVariance`). Inverse mapping outside the real
domain (`lambda·y + 1 <= 0`, or overflow) is a `NonFiniteResult`
error, never NaN. Smoothing optimisation minimises SSE on the
transformed (preprocessed) scale; reported metrics are raw-scale.

**Damped trend (Holt/Holt-Winters only).** `damped_trend=false`
(the default) is the §10.3 undamped recursion. `true` mirrors
statsmodels `ExponentialSmoothing(damped_trend=True)`: the trend
entering each prediction and trend update is multiplied by `phi`
(internal `parameters` gain a trailing `phi`), forecast step `h`
adds `trend · (phi + ... + phi^h)`, and `phi` is optimised over
statsmodels' bounds `[0.8, 0.995]` jointly with the smoothing
parameters (multi-start Nelder-Mead in bounded logit space;
starts cycle `phi ∈ {0.99, 0.9, 0.85, 0.95}`). The heuristic initial
states are the §10.3 OLS/two-period states, used undamped as the
stored trend (statsmodels' internal initial-trend reporting
divides by `phi`; its fitted/predicted path uses the same stored
state the contract uses).

**Auto-selection criteria (training slice only).** All criteria
score the core model's SSE on the common **pre-scale**
preprocessed scale (after transform/detrend/deseasonalise, before
scaling) over the model's §10.3 fitted-window convention, with
the parameter counts below; the first (smallest/first-listed)
strict minimum wins ties, and a perfect fit (`SSE = 0`) scores
`-inf`. The pre-scale rule matters exactly when the scale divisor
is candidate-dependent (deseasonalise + scale in a period
search): a scaled SSE is the pre-scale SSE divided by
`divisor^2`, so comparing raw scaled SSEs across candidates
would reward whichever candidate's deseasonalised series happens
to be more spread out. Search scores therefore use
`SSE_pre-scale = divisor^2 * SSE_scaled` (the offset cancels;
with no scaling the divisor is 1 and the score is unchanged, and
with scaling but no deseasonalising the divisor is common to all
candidates, so the correction cannot change the ranking).
Period-search fits generate fitted values only during the
search; horizon forecasts are generated once, for the winner,
after the loop (the §9 budgets charge one `horizon` term for
them, never one per candidate).

- **AR order (`AIC`/`BIC`)** — *exact* against a statsmodels
  `AutoReg(trend="c")` search: orders `1..=min(max_order,
  feasible_max)` with `feasible_max = floor((n - 2) / 2)` (the
  §10.3 domain `n - p > p + 1`); each order scored over its *own*
  conditional-OLS window `t = p..n-1` (the `AutoReg` convention —
  deliberately not an ADF-style common sample, which would select
  differently) with `K = p + 2` (coefficients plus error variance),
  `llf = -(nobs/2)·(ln(2π·SSR/nobs) + 1)`, `AIC = -2·llf + 2K`,
  `BIC = -2·llf + K·ln(nobs)`. The SSR entering `llf` is expressed
  on the common **pre-scale** scale first (`SSR_pre-scale =
  divisor² · SSR_scaled`, the general rule above): because
  `nobs = n - p` varies with the order, scoring the scaled SSR
  directly would shift each candidate's criterion by
  `nobs·ln(divisor²)` — a different amount per order — and
  internal scaling alone could change the selected order (on
  AirPassengers train-120 the scaled-SSR AIC picks 5 with
  `"standard"` scaling and 2 with `"minmax"`, against 8 unscaled).
  With the pre-scale SSR the selection is scaling-invariant: it
  is the `AutoReg` search on the pre-scale (transformed/
  detrended/deseasonalised, unscaled) series, up to rounding.
  `max_order = 0` under a criterion is
  `InvalidMaxOrder`; no feasible order is
  `InsufficientObservations`; a singular candidate errors
  `SingularDesign` (the §10.9 autolag precedent). Work is charged
  as the sum over candidates of the §10.3 QR-plus-prediction units
  (each candidate budgeted as a full fit-plus-forecast) plus any
  Box-Cox estimate visits, against `MAX_QR_WORK`, with the
  design-entry cap checked per candidate before fitting. The
  search retains the winning candidate's coefficients and fitted
  values and generates its horizon forecasts once after the loop
  (never a refit), so the actual work — per-candidate QR-plus-
  fitted work plus one `horizon · winner-order` forecast term —
  is bounded by that charge, which carries a `horizon · order`
  term for every candidate. The
  explicit-order (no-criterion) path is charged the same way for
  its single fit: its §10.3 QR-plus-prediction units plus any
  Box-Cox estimate visits (301·n when estimating `lambda`) as one
  `MAX_QR_WORK` sum, checked before the estimate runs — estimating
  `lambda` is never unbudgeted work on either AR path.
- **Holt-Winters period (`AIC`/`BIC`)** — candidates must hold at
  least two cycles (`InvalidPeriod` per candidate; empty list
  `EmptyCandidateSelection`, repeats `DuplicatePeriodCandidate`),
  scored over all `n` observations (the §10.3 HW window, common to
  every candidate) with the statsmodels `ExponentialSmoothing`
  count `k = period + 4 + (damped ? 1 : 0)`:
  `score = n·ln(SSE/n) + penalty·k` (`penalty` 2 or `ln n`). The
  seasonal model (`"additive"`/`"multiplicative"`) stays
  caller-fixed. Multiplicative requires the *preprocessed* core
  series strictly positive (`NonPositiveValue`).
- **Seasonal-naive period (`AIC`/`BIC`)** — candidates scored over
  the *common* window `t = max(candidates)..n-1` (the per-candidate
  §10.3 windows differ and are not comparable), `k = period`. This
  common-window exception is documented here because the naive
  model has no statsmodels criterion to mirror. When
  `deseasonalise` is on, every candidate must also satisfy the
  pipeline deseasonalising domain (at least 2 with at least two
  full cycles, `InvalidPeriod` after the model-domain check).
  The whole search is budgeted before its loop at
  `candidates * n` pipeline/fit visits plus `horizon`
  winner-forecast visits plus any Box-Cox estimate visits against
  `MAX_FORECAST_FIT_SAMPLE_VISITS` (§9); the explicit-period path
  is the `candidates = 1` case of the same charge.
- **SES/Holt** have no discrete candidate set and no `criterion`
  argument: their auto-selection content is the widened
  smoothing-parameter search below (over a fixed `(n, k)` the
  `AIC`/`BIC` ranking would coincide with the SSE ranking).

**Wider smoothing search (options path only).** The options
smoothers use expanded deterministic multi-starts (legacy starts
and budgets unchanged in the §10.3 exports): SES 7 starts
`{0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98}` × 500 evaluations; Holt 8
starts × 1,000 (undamped pairs, damped triples adding the `phi`
cycle above); Holt-Winters 6 starts × 2,000 (triples, damped
quadruples), per candidate under a period search. Budgets are the
§9 visit cap charged over all candidates plus, for Holt-Winters,
one `horizon` term for the winner's deferred forecasts, plus any
Box-Cox estimate visits (implied ceilings at horizon-independent
sizes: SES/Holt `n <= 11,428 / 5,000`, Holt-Winters
`n <= 3,333` per candidate; the budget error names the options
export).

**Validation order** extends §3/§10.3: series structure, horizon,
criterion string (where present), model string (Holt-Winters) /
explicit-order domain (AR no-search path), transform string and
`lambda` (infinite only), scale string, candidate/`max_order`
domains (for seasonal-naive the deseasonalising pipeline domain
rides on the candidate/model period inside this stage, after the
model domain), deseasonalising-period domain (SES/Holt/AR), work
budgets, transform positivity and pipeline fits, then per-candidate
multiplicative positivity. Arguments documented as ignored in a
mode are not validated in that mode (e.g. `period_candidates`
without a criterion, `seasonal_period` without deseasonalising,
`boxcox_lambda` without `"boxcox"`), mirroring the §10.9
consulted-only precedent. The Holt-Winters and AR precedences
above are pinned by multiply-invalid combination tests
(`forecast_options_validation_order_hw_ar_precedence`). The
period-candidate duplicate scan runs inside the candidate-domain
stage, before the work budgets, so it is a linear hashed
seen-set scan reporting the first repeat in caller order — never
a quadratic scan that could freeze the synchronous WASM call
before any budget check applies.

**Gap handling (observation-order statement).** The options
exports keep the §10.3 rule exactly: timestamps are validated
(strictly increasing, finite values) but their spacing is never
read — a gap neither errors nor inserts steps, detrending indexes
observations (not milliseconds), and seasonal phases count
observations. There is **no silent regular-grid assumption**: a
caller who needs calendar cadence resamples/imputes upstream
(§10.4/§10.6) and may gate with `has_regular_grid_series`; feeding
a gappy axis treats consecutive rows as consecutive steps, as
every §10.1–§10.3 export already does.

**Verification.** Golden §10.12 cases live on the same strict
AirPassengers (train 120) / CO2 (train 444) splits: AR `AIC`
search on both, AR `AIC` search with `"standard"` scaling on
AirPassengers (selects the same order 8 as the unscaled search —
the scaled-SSR criterion would pick 5; the harness recomputes
both scorings from the one `AutoReg` fit per candidate via the
pre-scale SSR), AR `BIC` with detrend+deseasonalise, damped
Holt/Holt-Winters, log Holt/Holt-Winters, fixed-`lambda` Box-Cox
(multiplicative HW), estimated-`lambda` Box-Cox SES (AP
`lambda ≈ 0.084`, CO2 `lambda ≈ -3.225`, both recorded),
Holt-Winters period searches (`AIC` on AP, `BIC` on CO2),
seasonal-naive period search with detrending, and preprocessed
(detrend+standard-scale+deseasonalise) SES. AR selection is
asserted **exactly** against the recomputed `AutoReg` search and
its forecasts at 1e-6 (the §10.3 AR tolerance); smoother cases use
the §10.3 per-case 6% forecasts / 15% metrics tolerances against
statsmodels heuristic-init fits (with `damped_trend=True` /
`use_boxcox` where the option demands it, or the documented
pipeline otherwise); the seasonal-naive search case uses 1e-6
(pipeline-arithmetic rounding). All cases pass; the generated
parity report (`docs/parity-report.md`) records the measured
max deviations per operation (combined forecasts+metrics; the
largest is Holt-Winters options at ~0.106 relative, inside the
15% metric tolerance). Unit tests pin the damped streaming-SSE
equivalence, Box-Cox round-trips and the SciPy-MLE `lambda`, the
exact `AutoReg` selection on a constructed AR(2) series, every
option validation error above, the AR explicit-order Box-Cox
estimate budget and the seasonal-naive `candidates * n + horizon`
search budget (both rejected `TooMuchWork` before the heavy
work), the linear first-repeat period-candidate scan, and the
Holt-Winters/AR validation precedence with multiply-invalid
combinations. Dedicated regression tests pin the deferred winner
forecasts (a 999-candidate seasonal-naive search at
`horizon = 1,000,000` completes from its charged budget with
only the winner's forecasts generated; a Holt-Winters search's
forecasts are exactly its explicit-period winner fit's, and its
budget charges the single winner `horizon` term), the
seasonal-naive deseasonalising domain on both the explicit and
search paths (model domain reported first), common-scale
scoring for scale+deseasonalise searches on both discrete-choice
models (a constructed series whose candidate-dependent minmax
divisors would flip the winner on raw scaled SSE selects the
pre-scale winner 12 under both seasonal-naive and Holt-Winters),
and the AR search under internal scaling
(`ar_selection_is_invariant_to_internal_scaling`: on a
constructed series whose minmax-scaled SSR would select order 2,
both `AIC` and `BIC` keep the pre-scale order 7 under
`"standard"`/`"minmax"` scaling — the scaled search inverted to
the raw scale forecasts the unscaled search's path — and the
search's forecasts/fitted values are exactly the explicit
winner-order fit's, the retained-winner/no-refit guarantee the
search budget relies on). The deseasonalising indices are
accumulated streaming into one per-candidate buffer (bit-identical
to the former per-phase collections, which allocated a `Vec` per
phase inside the budgeted period searches).

### 10.13 ARIMA-family exports: ARIMA/SARIMA, exog regressors, prediction intervals, direct multi-step AR, residual diagnostics

The four `*_series` exports below add the ARIMA family as
*separate* exports; the §10.3 recursive conditional-OLS AR(p)
(`ar_forecast_series`) stays the default AR export, unchanged
bit-for-bit, and the §10.12 options exports keep their layouts.
Flat layouts: `[forecasts (horizon), mae, rmse, mape]` on the raw
scale (metrics over the documented fitted window; a zero raw
actual there still errors `ZeroActualValue`), with the additions
noted per export. Lags, differencing lags, and seasonal periods
count observations (§10.1); timestamps are validated but their
spacing is never read, exactly as in §10.12's gap statement.

| Export | Inputs beyond §10.3 | Flat layout beyond `[forecasts, mae, rmse, mape]` |
| --- | --- | --- |
| `arima_forecast_series(ts, values, p, d, q, big_p, big_d, big_q, seasonal_period, horizon, criterion, max_order, exog, future_exog, n_exog, alpha)` | orders/differencing/seasonal period, `criterion` + `max_order` search, flat exog pair, interval `alpha` | prediction intervals when `alpha > 0`, then `aic, bic` and the (selected) orders `p, q, P, Q` appended — always, the §10.12 precedent |
| `ar_exog_forecast_series(ts, values, order, horizon, exog, n_exog, future_exog, alpha)` | flat exog pair, interval `alpha` | prediction intervals when `alpha > 0` |
| `ar_direct_forecast_series(ts, values, order, horizon, exog, n_exog, future_exog, alpha)` | flat exog pair, interval `alpha` | prediction intervals when `alpha > 0`; the direct (non-recursive) strategy |
| `residual_diagnostics_series(ts, residuals, max_lag, model_df)` | a residual series with its own timestamps | `[acf_1..acf_max_lag, lb_statistic, lb_p_value, df]` (below) |

**Model (ARIMA/SARIMA).** With `z_t = y_t - X_t·beta` (the flat
row-major training exog `X`, `n x n_exog`, one row per sample),
`w = Δz` is `z` differenced by the stages
`[(1-B) × d, (1-B^s) × D]` in that application order, and

```
(1 - A(B)) w_t = c + Theta(B) e_t,
A(B) = (1 - sum phi_i B^i)(1 - sum Phi_j B^{s j}),
Theta(B) = 1 + sum theta_j B^j + seasonal cross terms (multiplicative),
```

i.e. `w_t = c + Σ A_i w_{t-i} + Σ T_j e_{t-j} + e_t` with `A`, `T`
the expanded multiplicative coefficients (the MA cross term at
lag `s+1` is `+phi·Phi`-signed `theta·Theta` in the plus
convention). MA/ARMA are the `d = D = 0` cases of the same slice.
The intercept `c` is estimated exactly when `d = D = 0` — the
statsmodels `ARIMA` default trend rule (constant only when
nothing is differenced; verified against the pinned stack: with
any differencing the default fit carries no constant). Exog
enters *inside* the differencing (`Δ(y - X·beta)`, the
`SARIMAX` formulation): the exog coefficients are profiled (below)
on the differenced regressors `ΔX`, forecasts integrate `Δz`
back to `z` stage by stage and add `X_future·beta` — so every
forecast step needs its future exog row (`future_exog`, flat
row-major `horizon x n_exog`, a shape error when missing/wrong:
`InvalidFutureExogShape`; the training matrix reuses the §10.9
`InvalidExogShape`/`NonFiniteValue` rules via the shared
`validate_exog_matrix` helper, which the §10.9 ADF export also
calls — its only callers are ADF and the three §10.13 forecast
exports). A seasonal term (`P`, `D`, or `Q` nonzero)
requires `s >= 2` (`InvalidSeasonalArimaPeriod`); `s` is ignored
when no seasonal term is present (explicit path) or, in a search,
when `s < 2` (seasonal search is then off). Differencing that
leaves no observation is `InvalidDifferencingOrder`. The domain is
`m - t0 > dim + g` (`m` differenced observations,
`t0 = max(deg A, deg Theta)`, `dim = p+P+q+Q`, `g` profiled linear
parameters), reported as `InsufficientObservations`.

**Estimation (deviation from statsmodels MLE, stated).**
Fitting is conditional sum of squares (CSS), not statespace
maximum likelihood: residuals are computed by the recursion above
with the initial residuals before `t0` set to zero (the CSS
convention — computing them from the first observations would
inject their full magnitude into the scored window through the
MA terms), and the SSE over `t = t0..m-1` (differenced index) is
minimised. Deterministic optimiser: multi-start Nelder-Mead
(the §10.3 simplex, step 0.5, value tolerance 1e-12 relative) over
raw partial-autocorrelation coordinates mapped through
`tanh` + the Levinson recursion, so every AR factor is stationary
and every MA factor invertible by construction (the seasonal
factors likewise, multiplicatively). Starts (raw coordinates,
per group): uniform `0`, `+0.5`, `-0.5`, `+1.0`, plus the two
mixed-sign patterns (AR `+1.0`/MA `-1.0` and vice versa) that
reach the ARMA cancellation ridge uniform starts miss; 400
evaluations per start, then two polish restarts (fresh simplex,
step 0.25, 400 evaluations) from the incumbent. At every
evaluation the linear parameters `(c, beta)` are profiled out
exactly: for fixed factors the residuals are linear in them (the
sensitivity recursion is carried alongside the residual
recursion), so one Householder-QR least-squares solve per
evaluation gives the conditional optimum — no scale-sensitive
search over the exog coefficients. Error/policy: an invalid
evaluation (singular profile, non-finite terms) scores `+∞` SSE;
the best finite start wins (first start wins exact ties); if no
start reaches a finite SSE the call errors `NonFiniteResult`; a
perfect fit (`SSE = 0` exactly) errors `ZeroResidualVariance`
(the returned AIC/BIC and intervals need a positive variance —
statsmodels would report its MLE `sigma2` instead). Fitted
values are the model's one-step predictions mapped back through
the differencing stages to the raw scale; the metric window
starts at original index `total_lag + t0`. This differs from
statsmodels `SARIMAX`/`ARIMA` maximum likelihood (Kalman filter,
diffuse initialisation, likelihood over all observations) in
estimator, initialisation, and search — exact parameter parity
is not claimed; verification is by the per-case tolerances below.
Work is charged before optimisation as
`((starts + polish) × evaluations + 1) × (m·(degA+degTA+1)·(g+1) +
rows·(g²+g+1)) + horizon·(degA+degT+total_lag+1) +
m·(total_lag+1)·(g+1) + rows·(total_lag+1) + total_lag²`
visits against `MAX_ARIMA_FIT_VISITS` (400,000,000; §9), summed
over candidates in a search; the `+ 1` charges the final CSS
re-evaluation at the incumbent after the optimiser sweep. The setup
terms cover differencing the series and each exog column, aligning
one full-length stage per
differencing order, integrating fitted values back to the raw
scale, and (for intervals) convolving the differencing and AR
polynomials, so a caller-controlled differencing order is inside the
same budget as the optimiser. Because that budget bounds time, not
the allocation itself, the aligned-stage entries
`(d+D+1)·(n+horizon)` (one full-length stage per differencing
stage, so the stage count is `d + D + 1`, independent of the
seasonal period) are additionally capped at 16,000,000
(`MAX_ARIMA_STAGE_ENTRIES`, checked before the first stage is
materialised): an order whose stages would exhaust WASM memory
errors `TooMuchWork` instead.

**Auto-selection (AIC/BIC).** `criterion` reuses the §10.12
plumbing (`parse_forecast_criterion`): `""`/`"none"` fits the
explicit orders (`max_order` ignored); `"AIC"`/`"BIC"` searches
`p, q ∈ 0..=min(max_order, 10)` and seasonal `P, Q ∈ 0..=1` when
`s >= 2` (the explicit `p/q/P/Q` are ignored while searching, the
§10.12 precedent; `d`, `D`, `s`, and exog stay caller-fixed).
The order cap of 10 bounds the search grid (121·4 candidates
worst case) so it stays enumerable; it does not put the whole grid
inside the work budget. Each candidate is a full explicit-order
CSS fit, so the summed work above is checked against
`MAX_ARIMA_FIT_VISITS` before the first fit and an over-budget
search errors `TooMuchWork` (e.g. a seasonal `max_order = 2`
search on a 444-point split already exceeds it; lower
`max_order`, drop the seasonal terms, or shorten the series).
Explicit fits are uncapped beyond their domain/work checks.
Candidates feasible on their
own CSS window are each fitted exactly as their explicit-order
fit, then scored on the *common* window `t >= t0_common` (the
largest candidate expanded degree) with
`llf = -(nobs/2)(ln(2π·SSE_common/nobs) + 1)`,
`k = dim + g + 1` (variance included), `AIC = -2·llf + 2k`,
`BIC = -2·llf + k·ln(nobs)`; the first strict minimum wins ties,
a candidate with no finite optimum (or a perfect fit) is skipped,
and if none survive the call errors `NonFiniteResult`. The
winner is the retained own-window fit (its forecasts are exactly
the explicit fit's at the selected orders). Training metrics are
computed only for that winner, after selection (the §10.12
deferred-metrics precedent): a zero raw actual inside a losing
candidate's own metric window — between `total_lag` and
`total_lag + t0_common`, where the shorter-window candidates
include it but the common window excludes it — does not abort
the search, while a zero actual in the winner's own window still
errors `ZeroActualValue`, exactly as the winner's explicit fit
would. The reported
`aic`/`bic` are that winner's own-window CSS criteria — not
numerically comparable to statsmodels' Kalman-likelihood
AIC/BIC (different observation count and estimator), which is
why the golden cases assert them finite and assert the selected
orders exactly, comparing forecasts/metrics by tolerance.

**AR with exog (recursive).** `y_t` on `[1, y_{t-1}, .., y_{t-p},
X_t]` by Householder QR — the statsmodels `AutoReg(exog=...)`
alignment (exog row `t` on target row `t`, constant trend) — then
recursive forecasts feeding predictions back as lags, with the
future exog row at each step. Domain/work mirror §10.3 AR with
`parameters = 1 + p + n_exog` (perfect fits accepted, as for the
legacy AR export; singular designs error). Without exog this is
the legacy `ar_forecast_series` fit plus optional intervals.

**Direct multi-step AR (explicit alternative strategy).** For
each step `h = 1..horizon` a separate OLS model
`y_t ~ [1, y_{t-h}, .., y_{t-h-p+1}, X_t]` (exog at the *target*
time `t`) is fitted on its maximal sample `t = h+p-1..n-1` and
applied at the last observation with future exog row `h` —
predictions are never fed back as lags (contrast the recursive
exports). Needs `rows_h > parameters` at every step (worst at
`h = horizon`); QR work is summed over steps and budgeted
(`MAX_QR_WORK`, §9). Reported metrics are the `h = 1` model's
(which is exactly the recursive AR OLS) over `t = p..n-1`.

**Prediction intervals (all three forecast exports).**
`alpha = 0` is the no-intervals sentinel (the ACF/PACF `alpha`
precedent); a finite `0 < alpha < 1` appends `[lower, upper]` at
level `1 - alpha` (else `InvalidConfintAlpha`):
`forecast_h ± z_{1-alpha/2} · sqrt(Var_h)` with `z` the standard
normal quantile (§10.8's `normal_ppf`), finite-checked or the
call errors. For ARIMA and AR-exog, `Var_h = sigma² · Σ_{j<h}
psi_j²` over the psi weights of the integrated model: with
`P(B) = D(B)(1 - A(B))` (`D` the differencing polynomial) and
`alpha_i = -P_i`, `psi_0 = 1`,
`psi_j = Σ_i alpha_i psi_{j-i} + T_j` (`T` past its degree is 0);
`sigma²` is the unbiased CSS/OLS estimate (`SSE/(nobs - estimated
parameters)` on the scored window — ARIMA with
`estimated = dim + g`, AR-exog with `parameters`). These are
*prediction* intervals for a future observation conditional on
the fitted parameters (parameter uncertainty excluded — the
`SARIMAX` `conf_int` conditioning, with our CSS `sigma²` in place
of its MLE `sigma²`); they are not confidence intervals for the
conditional mean. Direct-AR intervals use each step model's own
residual sd, `forecast_h ± z · sigma_h` (the direct model's
residual variance already is its `h`-step error variance; no
psi weights and no leverage term).

**Residual diagnostics.** `residual_diagnostics_series` takes a
residual series (validated as a series) and returns the
`adjusted=False` ACF at lags `1..=max_lag` (demeaned residuals,
full-sample denominator — statsmodels `acf`'s convention), then
the Ljung-Box statistic `Q = n(n+2) · Σ_k rho_k²/(n-k)`, its
chi-square p-value at `df = max_lag - model_df`
(`Q(df/2, Q/2)`, the regularised upper incomplete gamma,
series/continued-fraction; statsmodels `acorr_ljungbox` with
`model_df` = ARMA parameters), and `df`. Deviations from
statsmodels, in the crate's finite-or-error style:
`model_df >= max_lag` errors `InvalidModelDf` (statsmodels
returns a NaN p-value), `max_lag = 0` errors `InvalidLag`,
`max_lag >= n` errors `LagTooLarge`, constant residuals error
`ZeroVariance` (statsmodels NaNs). Pair visits `n·max_lag` are
budgeted (§9).

**Validation order.** ARIMA: series structure, horizon,
criterion string, `alpha`, seasonal-period domain (explicit
seasonal terms, or seasonal differencing under a search),
training/future exog shape + finiteness, differencing/order
domain (`u64`-checked before any lag allocation, so `u32::MAX`
orders report domain errors even on wasm32), work budget, fit.
AR-exog/direct: series, horizon, `alpha`, order `>= 1`, exog
shapes, rows-vs-parameters domain (parameter counts — and, for
direct, the worst-case row count `n - (horizon + order - 1)` —
formed in `u128` first, for the same wasm32 reason, so a
`u32::MAX` direct order reports `InsufficientObservations` rather
than overflowing `horizon + order`), entry/work budgets,
fit. Diagnostics: series, `max_lag >= 1`, `model_df < max_lag`,
lag domain, work budget, computation (constant residuals last).

**ETS / state-space / VAR decision (research note).** The
references exist and are importable in the pinned stack
(verified 2026-12: `statsmodels.tsa.exponential_smoothing.ets.ETSModel`,
`statsmodels.tsa.vector_ar.var_model.VAR`,
`statsmodels.tsa.statespace.varmax.VARMAX`,
`statsmodels.tsa.statespace.structural.UnobservedComponents`).
The ETSModel side is now implemented above: `ets_forecast_series`
selects over the documented ETS grid using the bounded multi-start
optimiser of the state-space core (`src/statespace.rs::optimise_bounded`,
whose convergence/error policy is documented in the module and below),
verified against `ETSModel`. `VAR(p)` itself is now implemented as
the §10.15 exports by equation-wise OLS (a finite-sample
least-squares estimator, no Kalman filter needed), and the VECM as the
§10.19 exports by the two-step reduced-rank estimator on top of the
§10.18 cointegration rank test. The general
diffuse Kalman filter in the same module now backs the §10.16
`unobserved_components_forecast_series` structural fit (exact
diffuse likelihood, bounded multi-start optimiser). The multivariate
state-space surface, `VARMAX`, is now implemented as the §10.20
exports on the multivariate Kalman filter in the same module
(`src/statespace.rs::kalman_filter_multivariate`); structural VAR
restrictions remain a researched follow-on recorded explicitly in §11
instead of silently omitted. Holt-Winters (§10.3) remains the plain
ETS-shaped smoother.

**Verification.** Golden §10.13 cases live on the same strict
AirPassengers (train 120) / CO2 (train 444) splits: airline-form
SARIMA `(0,1,1)(0,1,1,12)` with 95% intervals on both, ARMA(1,1)
on both, ARIMA(1,1,1) with two exog columns and intervals on
both, an AIC search (`d=D=1`, `s=12`, `max_order=1`) on CO2
selecting the airline orders exactly, AR-exog and direct-AR
(both order 3, one exog column) on both, and residual
diagnostics on the airline fit's residuals (recorded explicitly;
ACF/Ljung-Box recomputed by statsmodels). Per-case tolerances
(the Rust estimator is CSS/Nelder-Mead, the reference is
statsmodels statespace MLE): forecasts 6% relative (ARMA(1,1)
cases 10% — measured maximum deviation 7.7%, AirPassengers,
the near-cancellation ridge), metrics 15%, interval half-widths
15% (_bounds are compared through half-widths; a bound near zero
makes bound-relative error meaningless_). The measured maximum
relative deviation across all §10.13 golden comparisons is 7.7%
(parity report, `forecast_arima` operation; the CO2 airline case
itself is within 0.1%). AR-exog and direct-AR are exact
conditional OLS: 1e-6 against `AutoReg` / the independent NumPy
direct-OLS recomputation (measured ~1e-13). Diagnostics are
exact formulas: global tolerance against `acf`/`acorr_ljungbox`
(measured ~1e-15). Unit tests pin the CSS optimiser against
`SARIMAX` on a constructed ARMA(1,1), the seasonal integration,
exact `AutoReg`/direct-OLS values on literal series, interval
ordering/widening, the search winner equalling its explicit fit,
a search whose losing candidates' metric windows contain a zero
actual before the common window (deferred winner metrics; a zero
in the common window still errors), the direct `u32::MAX`-order
domain error on both targets, the Ljung-Box values against statsmodels on literal residuals,
the chi-square survival values behind the p-value, every
validation error above, and the new error codes.

**ETS selection and the state-space core.** The
`ets_forecast_series(ts, values, period, horizon, criterion, alpha)`
export fits the documented ETS grid and returns the selected model's
flat `[forecasts (horizon), lower (horizon), upper (horizon),
selected_code, aic, bic]` (the interval level is `1 - alpha`;
`alpha = 0` selects the documented default `0.05`, otherwise
`0 < alpha < 1`, `InvalidConfintAlpha` outside).

*Candidate grid and validity.* The grid is the product
`error {A, M} x trend {N, A} x seasonal {N, A, M}` enumerated in that
order, with `selected_code = error*6 + trend*3 + seasonal` (each index
in the listed order: `A` before `M`, `N` before `A`, `N` before `A`
before `M`), so e.g. `4` is `AAA` and `11` is `MAM`. A candidate is
rejected, never fitted, when it has a multiplicative error or seasonal
component and the training slice is not strictly positive (statsmodels
raises for the same combinations), or when it is seasonal and the
explicit `period` is below 2. `period < 2` therefore fits the four
non-seasonal candidates only (`2` errors x `2` trends x `1` seasonal);
`period >= 2` fits all twelve on strictly positive data (`2 x 2 x 3`).
On non-positive data multiplicative error and multiplicative seasonal
are both rejected, leaving the four additive-error candidates (`1`
error x `2` trends x `2` seasonals: none/additive).
Seasonal candidates require at least two complete cycles and the
statsmodels heuristic domain: `n >= max(2*period, 10 + 2*(period//2))`
(`InsufficientSamples` otherwise); every call needs `n >= 10`.
A constant series is `ZeroVariance`; non-finite values are the usual
`NonFiniteValue`; a candidate that is numerically singular on the data
is dropped from the selection (never returned as NaN) and if every
candidate is dropped the call errors `NonFiniteResult`. The stable
codes reachable through this export are therefore `EMPTY_INPUT`,
`LENGTH_MISMATCH`, `NON_FINITE_VALUE`, `UNSORTED_TIMESTAMP`,
`DUPLICATE_TIMESTAMP`, `INVALID_HORIZON`, `TOO_MANY_FORECASTS`,
`UNKNOWN_FORECAST_CRITERION`, `INVALID_CONFINT_ALPHA`,
`INSUFFICIENT_SAMPLES`, `ZERO_VARIANCE`, `ZERO_DIVISOR`,
`NON_FINITE_RESULT` and `TOO_MUCH_WORK` (the `[CODE]` prefixes of
`docs/api-reference.md` §1.1).

*Initialisation and likelihood.* Initial states are statsmodels'
`_initialization_heuristic` (centred moving-average seasonal indices,
normalised to sum to zero for additive and to mean one for
multiplicative, then a first-ten-point OLS level/trend). The smoothing
recursion is statsmodels' `_ets_smooth_*` for additive trend and
none/additive/multiplicative seasonality, evaluated in `O(n)` with a
seasonal ring buffer. The likelihood is the innovations
(Ord-Koehler-Snyder) form statsmodels' `ETSModel.loglike` computes:
`-n/2 (log(2 pi s^2) + 1) - sum log|yhat_t|` for multiplicative error
(`s^2` the mean squared relative residual) and the same without the
last term for additive error. `k` counts the fitted smoothing
parameters plus one for the variance (statsmodels `df_model + 1`, its
`aic`/`aicc`/`bic`).

*Estimation (deviation from statsmodels, stated).* The Rust optimiser
is deterministic multi-start Nelder-Mead over
`(alpha, beta* = beta/alpha, gamma* = gamma/(1-alpha))`, each bounded
to `[1e-4, 1 - 1e-4]` (statsmodels' internal traditional bounds), from
the fixed starts `(0.1, 0.01, 0.01)`, `(0.5, 0.1, 0.1)`,
`(0.9, 0.5, 0.5)`, `(0.999, 0.9, 0.9)`, `(0.2, 0.05, 0.05)` and
`(0.7, 0.3, 0.3)` in external `(alpha, beta, gamma)` coordinates, 800
evaluations per start. statsmodels fits the same concentrated
likelihood with L-BFGS-B from one default start; exact parameter parity
is therefore not claimed, and the golden reference deliberately runs
the same multi-start grid so selection compares global optima rather
than one L-BFGS-B trajectory. Selection takes the smallest
`AIC = -2l + 2k`, `AICc = AIC + 2k(k+1)/(n-k-1)` or `BIC = -2l + k log n`
(`criterion` trimmed and case-sensitive: `""`/`"none"`/`"AIC"` default
to AIC, `"AICc"` and `"BIC"` explicit, anything else
`UnknownForecastCriterion`), the first strict minimum in grid order on
ties.

*Prediction intervals.* The state covariance is propagated through the
deterministic transition with the model's error loadings (delta
method), giving `forecast_h +/- z_{1-alpha/2} sqrt(Var_h)`. For the
additive-error models statsmodels implements exactly (`ANN`, `AAN`,
`ANA`, `AAA`) this reproduces its closed-form relative variance
exactly; for multiplicative-error or multiplicative-seasonal models,
which statsmodels verifies by seeded simulation, it is the documented
approximation. The measured deviations are largest on the CO2 simulated
half-widths: 1.85% at step 1, growing with the horizon to 9.9% (parity
report `max_rel_error` 0.0988 for `forecast_ets`). Lower `<=` forecast
`<=` upper is asserted structurally.

*State-space core.* `src/statespace.rs` is the general linear-Gaussian
core the earlier ETS/state-space decision note recorded as the blocker: the
state-space MLE core's bounded optimiser is what the ETS export uses,
while its Kalman filter serves the remaining state-space follow-ons. The filter is
univariate-observation with exact diffuse initialisation
(Durbin-Koopman `P = P_* + kappa P_inf`), the diffuse likelihood
contribution `-log(F_inf)/2` and the ordinary
`-(log(2 pi F) + v^2/F)/2` once `P_inf` resolves. An observation
orthogonal to the unresolved diffuse block (`F_inf = 0`) is processed as
an ordinary proper step and keeps `P_inf`; it is discarded only once
every entry is numerically zero. Once the diffuse block has resolved,
steady-state detection freezes the covariance recursion when `F` and
the gain are unchanged to `1e-12` relative on three consecutive steps
(non-stationary models never freeze), after which the `O(m^3)`
covariance products are skipped entirely. The work budget
`observations * state_dim^3 <= 400,000,000` (`MAX_STATESPACE_VISITS`)
plus the stored-state-entry cap
`observations * state_dim <= 4,000,000`
(`MAX_STATESPACE_STATE_ENTRIES`, the predicted/filtered mean buffers)
are checked from shape counts before any workspace allocation
(`TooMuchWork`). The optimiser is the multi-start Nelder-Mead described
above with an explicit convergence/error policy (simplex value spread
`1e-12` relative or the exact evaluation cap; non-finite starts rank
last; no finite start errors `NonFiniteResult`).

*Work budget.* `ets_forecast_series` charges
`sum over candidates of starts * evaluations * n * 3` smoothing visits
(level, trend and one ring-buffered seasonal slot) plus the winner's
`2 * horizon * filter_dimension^3` interval propagation (two dense
`d x d` matrix products per step), checked against `400,000,000`
(`MAX_ETS_FIT_VISITS`) before any candidate is fitted.

*Verification.* Golden cases cover all real fixtures at strict training
splits: AirPassengers (train 120, horizon 24, period 12), Mauna Loa CO2
(444, 24, 12) and sunspots (200, 24, period 1 disables seasonal
candidates), each for AIC, AICc and BIC, plus a short CO2 slice
(train 36, horizon 6, period 12) where AIC selects `AAM` while AICc and
BIC select `ANM` - so each criterion's dispatch is pinned by a distinct
winner, not just by a shared one - and the too-short (eight
observations) error case on the DST business-day fixture. The selected
code/label matches the reference on every case (asserted exactly).
Per-case tolerances: forecasts 6% relative, AIC/BIC 1%, interval
half-widths `1e-4` relative when statsmodels uses its exact closed form
and 15% when it simulates. The measured maximum relative deviation
across all ETS comparisons is 9.9% (parity report), from simulated
interval half-widths; forecasts and criteria are far closer (the CO2
`AAM` case has the largest criterion gap, 0.42%, because the Rust
multi-start finds a better optimum than the reference's L-BFGS-B
trajectory).

### 10.14 Rolling-origin forecast backtest

`forecast_backtest_series(timestamps, values, model, horizon, mode,
initial_train, step, period, order)` refits an existing §10.3 forecast
core at every origin of a deterministic fold grid and scores the
held-out targets. It is evaluation, not a new model: each fold's fit
receives only its training slice (strictly before the origin), so no
fold can see post-origin data.

*Fold construction.* `initial_train >= 1` is the minimum training
length (and the sliding window length), `step >= 1` the origin spacing,
`horizon >= 1` the test-block length. Every fold must carry a complete
test block `[origin, origin + horizon)` inside the series, so the grid
is anchored at the end: origins are `n - horizon - k*step` for
`k = 0, 1, ...` while `origin >= initial_train`, returned ascending.
A trailing origin without a complete block is simply not a fold -
folds are never truncated and non-dividing steps are usable (`step = 1`
with `horizon > 1` yields every full origin). A too-short series
(`n < initial_train + horizon`) is `InsufficientSamples`
(`INSUFFICIENT_SAMPLES`). Expanding mode trains on `[0, origin)`;
sliding mode on `[origin - initial_train, origin)` (a fixed window).
`step = 0` is `INVALID_FOLD_STEP`, `initial_train = 0` is
`INSUFFICIENT_SAMPLES`, `horizon = 0` is `INVALID_HORIZON`. The fold
arithmetic is evaluated in 64-bit integers, so a valid huge `step`
(e.g. `u32::MAX`) is simply one fold and a huge `initial_train` is a
too-short series on both 32-bit wasm and 64-bit native - never an
overflow. With `step == horizon` this is exactly
`sklearn.model_selection.TimeSeriesSplit(n_splits =
(n - initial_train) / horizon, test_size = horizon, gap = 0)` (plus
`max_train_size = initial_train` for sliding mode) for every tail,
dividing or not: the splitter's first test start is
`n - n_splits*horizon`, exactly where the backwards walk lands. The
fixture origins are generated by that splitter and asserted exactly.

*Models.* `model` (trimmed, case-sensitive) selects an existing core:
`"seasonal_naive"` (§10.3, uses `period`), `"ses"`, `"holt"`,
`"holt_winters_additive"` / `"holt_winters_multiplicative"` (use
`period`), `"ar"` (uses `order`) and `"theta"` (uses `period` with
classical deseasonalisation). `mode` is `"expanding"` or `"sliding"`.
Each fold carries the same per-fit domain checks and work budgets as
its standalone export.

*Output.* Flat `[fold blocks..., mae, rmse, mape]`, one block per
origin: `[origin, one_step_forecast, one_step_error, h_step_forecast,
h_step_error]` with `error = actual - forecast` (the h-step target is
`origin + horizon - 1`; with `horizon = 1` the two entries coincide).
The aggregates pool all `2 * folds` scored pairs: `MAE = mean |e|`,
`RMSE = sqrt(mean e²)`, `MAPE = 100 · mean |e / y|` (percent). MAE and
RMSE are defined for every actual and always score. MAPE divides by
the actual, so a zero scored actual makes it undefined: that aggregate
is the unavailable marker `NaN` (`Number.isNaN` in JS), never a
whole-run error, and consumers can still read every fold block plus
MAE/RMSE or derive a zero-safe alternative such as
`sMAPE = 100 · mean(2|e| / (|y| + |f|))` from them. Every emitted
fold value and the MAE/RMSE aggregates are finite-checked.

*Work budget.* The sum over folds of each fold's fit plus horizon-
forecast worst case is checked against `MAX_BACKTEST_VISITS`
(400,000,000) before the first refit; see §9.

*Verification.* Golden cases on AirPassengers (initial_train 120,
horizon 12, step 12, period 12, AR order 3; expanding and sliding) for
AR, seasonal-naive, Theta, SES, Holt and Holt-Winters
additive/multiplicative, and on Mauna Loa CO2 (444, 12, 12, 12, AR 3)
for AR. Every fold's reference refits the same statsmodels/OLS model on
that fold's training slice; origins match `TimeSeriesSplit` exactly;
per-fold forecasts compare at the model's documented tolerance (1e-6
AR, global seasonal-naive, 1e-4 Theta, 6% forecasts / 15% metrics for
the SES/Holt/Holt-Winters smoothers) and errors/aggregates on the
forecast's scale. MAPE is a percentage, so with a documented forecast
tolerance it is compared in percentage points at that tolerance (a
small pooled MAPE is unstable when the reference's one-step and h-step
errors partly cancel); without one it keeps the metric relative rule.
The golden harness additionally perturbs every sample at/after each
origin and asserts that fold's forecasts are bit-identical, pinning
no-leakage.

### 10.15 Vector autoregression: VAR(p) fitting, order selection, forecasts, IRFs and FEVDs

The four §2.12 exports (`var_fit_series`, `var_select_order_series`,
`var_forecast_series`, `var_irf_fevd_series`) share one input
convention: `endog` is a flat row-major `rows x n_series` matrix (the
`feature_selection_series` matrix convention: `entries = rows *
n_series`, so the column count must divide the flat input),
`n_series >= 1`, and `exog` is an optional flat row-major
`rows x n_exog` matrix (`n_exog = 0` means no exogenous columns and
`exog` must be empty). Rows are observations in order: there is no
timestamp axis, no cadence inference and no gap handling (the caller
orders and gates the data, exactly like every other observation-order
statistic, §10.1).

*Model.* statsmodels `VAR(endog, exog)` with the default `trend="c"`
intercept:

```text
y_t = c + B x_t + A_1 y_{t-1} + ... + A_p y_{t-p} + u_t,
      t = p..rows-1
```

estimated equation by equation by ordinary least squares (Householder
QR). A design row is `[1, x_t, y_{t-1}, ..., y_{t-p}]` in that column
order (statsmodels `get_var_endog`), so there are
`m = 1 + n_exog + n_series * p` regressors per equation. The fit
requires at least one observation beyond the parameters:
`rows - p - m >= 1`. `sigma_u = (1/(rows-p-m)) * sum_t u_t u_t'` is the
unbiased residual covariance and
`sigma_u_mle = (1/(rows-p)) * sum_t u_t u_t' = sigma_u * df_resid / nobs`
is the maximum-likelihood covariance the information criteria use
(Lütkepohl pp. 146-150).

*`var_fit_series(endog, n_series, exog, n_exog, order)`.* `order = p
>= 1`. Returns a flat `[params, residuals, sigma_u, aic, bic, hqic,
fpe]`:

- `params`: `m x n_series`, regressor-major (intercept row, `n_exog`
  exogenous rows, then lag `1..=p`, each lag holding `n_series` rows),
  statsmodels' `params` layout;
- `residuals`: `(rows - p) x n_series`, time-major;
- `sigma_u`: `n_series x n_series`, row-major;
- `aic, bic, hqic, fpe`: the criteria below at this order.

*`var_select_order_series(endog, n_series, exog, n_exog, maxlags)`.*
`maxlags >= 1`. Every candidate `p = 1..=maxlags` is fitted on the same
target window `maxlags..rows` (statsmodels `select_order`'s
`offset = maxlags - p`), so criteria are comparable; let
`n = rows - maxlags` and `m_p = 1 + n_exog + n_series * p`. With
`Sigma_p = sigma_u_mle` of that fit:

```text
AIC  = ln|Sigma_p| + 2/n * (p * n_series^2 + n_series * (1 + n_exog))
BIC  = ln|Sigma_p| + ln(n)/n * (same)
HQIC = ln|Sigma_p| + 2 ln(ln(n))/n * (same)
FPE  = ((n + n_series*p + 1 + n_exog) / (n - m_p))^n_series * |Sigma_p|
```

Returns `maxlags * 4 + 4` entries: `[aic, bic, hqic, fpe]` for
`p = 1..=maxlags` in ascending order, then the four selected orders
(argmin of each criterion; ties keep the lowest order, `numpy.argmin`
semantics) as exact integers in `f64`. Deviation: statsmodels also
considers `p = 0` when a trend or exogenous term is present
(`p_min = 0`); this contract starts at `1` because every fitted VAR
here has order `>= 1` (§11).

*`var_forecast_series(..., order, steps, exog_future)`.* `steps >=
1`, and `exog_future` is the flat `steps x n_exog` future exogenous
path, required when `n_exog > 0` and empty otherwise (never
extrapolated). Returns `steps x n_series` forecasts, step-major, by
statsmodels' recursion from the last `p` observed rows: step `h`
starts from the intercept plus the future exog row's coefficients
and adds `A_i` times the `i`-th prior observation (for `h <= i`) or
forecast (otherwise). `steps * n_series <= 1,000,000` forecast points.

*`var_irf_fevd_series(..., order, periods)`.* `periods >= 1`. The MA
representation is `Phi_0 = I`,
`Phi_h = sum_{j=1..min(h,p)} Phi_{h-j} A_j`; orthogonalised responses
are `Theta_h = Phi_h P` with the lower Cholesky factor `P` of
`sigma_u` (`sigma_u = P P'`), i.e. shock `j` is the `j`-th column of
`P` in the caller's variable order - there is no reordering or other
identification. Returns flat IRFs `(periods+1) x n_series x
n_series` (horizon, response, shock), then the FEVD
`n_series x periods x n_series` (response, horizon, shock):
`fevd[i,h,j] = sum_{s<=h} Theta_s[i,j]^2 / MSE_h[i,i]` with
`MSE_h = sum_{s<=h} Phi_s sigma_u Phi_s'` (statsmodels `irf`/`fevd`);
every `(response, horizon)` row sums to 1.

*Validation order.* Matrix shape (`n_series >= 1`, non-empty,
`endog.len()` divisible by `n_series`), finite `endog` entries, `exog`
shape/finiteness, the scalar parameter (`order`, `maxlags`, `steps` or
`periods`; when several are invalid `order` is reported first), then
observation sufficiency, the work budgets and output caps. Errors are the stable `[CODE] message` `Result` values of §3:
`INVALID_VAR_SHAPE`, `INVALID_VAR_ORDER`, `INVALID_PERIODS`,
`INVALID_HORIZON`, `INVALID_MAX_ORDER`, `INVALID_EXOG_SHAPE`,
`INVALID_FUTURE_EXOG_SHAPE`, `INSUFFICIENT_OBSERVATIONS`,
`SINGULAR_DESIGN`, `SINGULAR_RESIDUAL_COVARIANCE`, `TOO_MUCH_WORK`,
`DESIGN_TOO_LARGE`, `TOO_MANY_ENTRIES`, `TOO_MANY_FORECASTS`,
`NON_FINITE_VALUE`, `NON_FINITE_RESULT`.

*Work budget and caps.* Fit QR work `n_series * nobs * m^2` is checked
against `MAX_QR_WORK` (selection: the sum over `p = 1..=maxlags` on
the common window); MA/orthogonalisation work
`(sum_{h=1..periods} min(h, order) + 3*periods + 1) * n_series^3 +
periods * n_series^2` against `MAX_VAR_VISITS`; prediction work
`steps * n_series * (1 + n_exog + p * n_series)` against
`MAX_VAR_VISITS`; each design against
`MAX_DESIGN_ENTRIES`; the fit output and the IRF/FEVD output against
`MAX_MULTISERIES_ENTRIES`; forecasts against `MAX_FORECAST_POINTS`.
All are checked from shape/order counts before the heavy computation
(§9).

*Finite-or-error policy.* Every emitted value is finite-checked. A
singular design is `SINGULAR_DESIGN` (statsmodels pseudo-inverts). A
non-positive-definite residual covariance (a perfect fit or collinear
residual series) is `SINGULAR_RESIDUAL_COVARIANCE` instead of
statsmodels' `-inf` log-determinant, `inf`/`NaN` FPE and `LinAlgError`
Cholesky; an MA coefficient that overflows is `NON_FINITE_RESULT`.

*Verification.* Golden cases on the synthetic fixture (embedded
seeded 2-series VAR(2) data, 60 observations, with and without two
exogenous columns): fit (params/residuals/`sigma_u`/criteria),
5-step forecasts, 4-horizon IRFs/FEVDs, and a `maxlags = 4`
order-selection case, generated reproducibly by
`verification/generate_fixtures.py` (explicit NumPy OLS/criteria/MA
formulas) and independently recomputed with
`statsmodels.tsa.vector_ar.var_model.VAR` by
`verification/test_golden_fixtures.py`. Coefficients, residuals,
covariances, criteria, forecasts, IRFs and FEVDs match statsmodels
within the 1e-6 WASM / 1e-8 native golden relative tolerance; selected
orders and integer indices match exactly. The Rust side asserts the
same committed cases in `src/golden_tests.rs` (native 1e-8, WASM
1e-6).

### 10.16 Unobserved components: structural state-space fitting and forecasting

`unobserved_components_forecast_series(timestamps_ms, values, model,
seasonal_period, cycle, ar_order, horizon, alpha)` fits a univariate
structural time-series model by maximum likelihood on the exact diffuse
Kalman filter (`src/statespace.rs`) and forecasts it. Reference:
`statsmodels.tsa.statespace.structural.UnobservedComponents` with
`use_exact_diffuse=True`.

*Model menu.* `model` is trimmed and case-sensitive:

| `model` | Trend equations (`y_t = mu_t + ... + eps_t`) |
| --- | --- |
| `"irregular"` | no state: `y_t = eps_t` (one known dummy state, exactly as statsmodels) |
| `"local level"` | `mu_t = mu_{t-1} + eta_t` |
| `"local linear trend"` | `mu_t = mu_{t-1} + beta_{t-1} + eta_t`, `beta_t = beta_{t-1} + zeta_t` |
| `"smooth trend"` | `mu_t = mu_{t-1} + beta_{t-1}` (level integrated, no level disturbance), `beta_t = beta_{t-1} + zeta_t` |

Optional components combine with every entry:

- `seasonal_period >= 2`: a stochastic dummy seasonal, states
  `gamma_t, ..., gamma_{t-s+2}` with
  `gamma_t = -sum_{j=1..s-1} gamma_{t-j} + omega_t`; the period must
  leave at least two complete cycles (`n >= 2 * seasonal_period`,
  `INVALID_PERIOD` otherwise, as must `seasonal_period = 1`; `0` is no
  seasonal component). The check is evaluated as
  `seasonal_period > n / 2` so a huge `u32` period is a domain error
  on every target instead of a 32-bit `usize` overflow.
- `cycle = true`: a stochastic damped cycle with two states and shared
  disturbance variance, transition
  `damping * [[cos f, sin f], [-sin f, cos f]]`.
- `ar_order` in `1..=3`: a stationary autoregressive component
  `u_t = sum phi_i u_{t-i} + zeta_t` after the other components
  (`0` = none; above 3 is `INVALID_UC_AR_ORDER`).

The state vector is ordered level, trend, seasonal (`s - 1`), cycle (2),
AR (`p`), the statsmodels order. The irregular (`eps_t`) is always
present in this menu.

*Parameters and constraints.* The returned parameter vector, for
included components only, is `sigma2.irregular`, `sigma2.level`,
`sigma2.trend`, `sigma2.seasonal`, `sigma2.cycle`, `sigma2.ar`,
`frequency.cycle`, `damping.cycle`, `ar.L1..ar.Lp` (statsmodels names
and order). Every variance is strictly positive (the optimiser searches
log variances); the AR polynomial is stationary by construction
(Levinson recursion from partial autocorrelations in `(-1, 1)`); the
cycle frequency lies in `[2 pi / n, pi)` (a period longer than the
sample is not identifiable, a documented narrowing of statsmodels'
default `(0, pi)`) and its damping in `(0, 1)`. Initialisation mirrors
statsmodels exact diffuse: every state except the AR block is diffuse
(`P_inf = I`); the AR block starts from its stationary covariance
(the exact discrete Lyapunov solution, so it depends on `sigma2.ar`).

*Likelihood and criteria.* The exact diffuse likelihood is evaluated by
the general Kalman filter. The core filter's reported log-likelihood
omits the parameter-independent diffuse `2 pi` constant; this export
adds `-n_diffuse/2 * log(2 pi)` back so the reported `log_likelihood`
matches statsmodels' exact-diffuse convention. With `n` observations,
`AIC = -2 l + 2 k` and `BIC = -2 l + k log n` where `k = fitted
parameters + diffuse states`. That is statsmodels' `df_model` under
exact diffuse initialisation (`df_model` counts the diffuse states on
top of `k_params`), so the criteria are directly comparable to
`UnobservedComponents(...).fit(use_exact_diffuse=True)`.

*Output layout.* Flat
`[forecasts (horizon), lower (horizon), upper (horizon),
log_likelihood, aic, bic, parameters...]`. Forecasts propagate the
final filtered state and covariance through the transition, and each
interval is `forecast +- z_{1-alpha/2} * sqrt(Z P_h Z' + H)` with
`H = sigma2.irregular`: that is the full forecast-error variance of
the observation. statsmodels' `conf_int` on `get_forecast()` is
`z * sqrt(var_pred_mean)`, and its `var_pred_mean` is the
forecast-error covariance `Z P_h Z' + H` (the name mentions the mean
but the stored value includes the observation variance, as verified
numerically), so the half-widths are directly comparable.

*Optimisation, convergence and error policy.* Deterministic
multi-start Nelder-Mead over logistic-bounded coordinates
(`optimise_bounded`), with `starts = clamp(parameters + 1, 4, 6)` and
`evaluations_per_start = clamp(MAX_UC_FIT_VISITS / (starts * n *
state_dim^3), 100, 600)`; a shape whose budget would allow fewer than
100 evaluations is `TOO_MUCH_WORK` before any fit. Starts are
data-scaled variance grids crossed with fixed cycle frequency/damping
and partial-autocorrelation patterns (no randomness). A start
converges when its simplex values agree to `1e-12` relative or its
evaluation cap is spent; the best finite start wins (first start on
exact ties); no finite start is `NON_FINITE_RESULT`. An unresolved
diffuse block after the sample (unbounded forecast variance) is also
`NON_FINITE_RESULT`; every returned value is finite and no interval is
NaN.

*Validation order and errors.* Series structure (length, emptiness,
timestamp order, finite values), then `horizon`, then `alpha`, then the
model name and component domains, then the minimum sample count (10,
`INSUFFICIENT_SAMPLES`), the seasonal period domain, and the constant
series check (`ZERO_VARIANCE`). Stable codes: `EMPTY_INPUT`,
`LENGTH_MISMATCH`, `NON_FINITE_VALUE`, `NON_FINITE_RESULT`,
`UNSORTED_TIMESTAMP`, `DUPLICATE_TIMESTAMP`, `INVALID_HORIZON`,
`TOO_MANY_FORECASTS`, `INVALID_CONFINT_ALPHA`, `UNKNOWN_UC_MODEL`,
`INVALID_UC_AR_ORDER`, `INVALID_PERIOD`, `INSUFFICIENT_SAMPLES`,
`ZERO_VARIANCE`, `TOO_MUCH_WORK`.

*Work budget.* One filter pass is `n * state_dim^3` dense covariance
visits; the export charges
`starts * evaluations_per_start * n * state_dim^3 + 2 * horizon *
state_dim^3` against `MAX_UC_FIT_VISITS` (400,000,000) before fitting
(§9). The core filter additionally enforces its own
`MAX_STATESPACE_VISITS` / `MAX_STATESPACE_STATE_ENTRIES` per pass.

*Verification.* Golden cases on AirPassengers, Mauna Loa CO2 and
Sunspots (100-observation training slices), 14 in total:
AirPassengers local level, local linear trend, smooth trend, local
linear trend + seasonal(12) and irregular AR(2); CO2 local level,
local linear trend, smooth trend, local linear trend + seasonal(12)
and smooth trend + seasonal(12); Sunspots local level, local linear
trend, smooth trend and local level + cycle
(`forecast_uc_local_level_cycle`, the only cycle case). Three error
cases on the calendar fixture cover insufficient samples, an unknown
model and an invalid AR order. The references are multi-start
exact-diffuse statsmodels fits (the same parameter menu,
`stochastic_cycle`/`damped_cycle` when a cycle is requested).
Per-case tolerances: forecasts 6% relative, interval half-widths 15%
relative, log-likelihood/AIC/BIC 1e-3 relative. The fitted parameter
vector is returned for inspection but not part of the acceptance
parity (a variance at the boundary can move while the likelihood is
flat). The generated parity report records the measured maximum over
all structural comparisons as 1.491437e-3 relative (1.210747e-1
absolute); both maxima come from interval half-width comparisons
(`forecast_uc_local_linear_trend_s12` on CO2 for the relative one,
`forecast_uc_smooth_trend` on AirPassengers for the absolute one).
Measured per-category maxima: half-widths 1.491e-3, point forecasts
3.918e-5, log-likelihood/AIC/BIC 4.511e-5 relative; the criteria are
asserted at 1e-3 per case by the golden harness.

### 10.17 Conditional heteroskedasticity: ARCH-LM, GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1)

Four volatility exports join the analytics surface. Lags count
observations (§10.1); the validated timestamp axis still establishes
order/uniqueness/finiteness and no cadence is inferred. Validation
order is the §3 canonical order followed by each export's scalar
domains, then shape/budget, then computation, as listed per export.

- **ARCH-LM** (`arch_lm_test_series(ts, values, lags)`, flat
  `[lm_statistic, lm_p_value, f_statistic, f_p_value, lags]`;
  statsmodels `het_arch`, i.e. `acorr_lm(resid**2, nlags)`): the null is
  no ARCH effects.
  - `lags = 0` is statsmodels' default `min(10, n // 5)`; an explicit
    `lags` must be below `n` (`LagTooLarge` otherwise).
  - The auxiliary regression is the squared series on a constant and
    its first `lags` squared lags over the `rows = n - lags` complete
    rows (statsmodels `lagmat(..., trim="both")`): row `t` regresses
    `r_t^2` on `[1, r_{t-1}^2, ..., r_{t-lags}^2]`.
  - `LM = rows * R^2` with `R^2` the ordinary centred coefficient of
    determination, and `p = chi2.sf(LM, lags)`; the auxiliary
    `F = (R^2/lags) / ((1-R^2)/(rows-lags-1))` and its p-value use the
    `F(lags, rows-lags-1)` survival function.
  - Errors instead of statsmodels' NaN: fewer than five observations
    when `lags = 0` (the default would resolve to zero lags, leaving a
    0/0 F), `rows <= lags + 1` (`InsufficientObservations`), a constant
    series or constant squared series (`ZeroVariance`), a collinear
    design (`SingularDesign`), a non-finite statistic
    (`NonFiniteResult`), and over-budget QR work or design entries.
  - Work: see §9 (`MAX_QR_WORK`, `MAX_DESIGN_ENTRIES`).
- **GARCH(1,1)** (`garch_volatility_series(ts, values, horizon)`, flat
  `[mu, omega, alpha, beta, persistence, log_likelihood, aic, bic,
  sigma2 (n), variance_forecasts (horizon)]`; arch
  `arch_model(y, mean="Constant", vol="GARCH", p=1, q=1)`):
  - Model `y_t = mu + eps_t`, `eps_t = sqrt(sigma2_t) z_t`,
    `sigma2_t = omega + alpha eps_{t-1}^2 + beta sigma2_{t-1}` with
    Gaussian innovations. The likelihood is arch's Gaussian
    quasi-MLE `-0.5 sum(log(2 pi) + log(sigma2_t) + eps_t^2/sigma2_t)`,
    initialised by arch's EWMA backcast (`0.94^j` weights, normalised,
    over the first `min(75, n)` squared residuals around the sample
    mean).
  - Constraints: `omega > 0`, `alpha >= 0`, `beta >= 0` and
    `alpha + beta < 1` (strict stationarity). They are *enforced by
    construction* in the optimiser coordinates (omega searched in log
    space, `beta = (1 - alpha) * fraction` with `alpha` and the
    fraction in `(0, 1)`), matching arch's inequality constraints
    (`omega > 0`, `alpha, beta >= 0`, `sum < 1`); `persistence =
    alpha + beta` is returned so a caller can see how close to the
    boundary the fit is. `horizon >= 1` and at most
    `MAX_FORECAST_POINTS` (`InvalidHorizon` / `TooManyForecasts`).
  - Fit: deterministic multi-start Nelder-Mead through the existing
    bounded optimiser (§9), `starts = 5` (arch's starting-value grid
    winner plus four fixed interior points), evaluation count derived
    from `MAX_GARCH_FIT_VISITS` after charging the 16 starting-grid
    evaluations and the final variance path, and clamped to
    `100..=2,000` per start.
  - Criteria use the four fitted parameters (`mu`, `omega`, `alpha`,
    `beta`): `AIC = -2 l + 8`, `BIC = -2 l + 4 log n` (arch's
    convention). Forecasts are `E[sigma2_{T+h}]`: the one-step
    recursion from the last innovation/variance, then
    `omega + persistence * previous`; a forecast that overflows is
    `NonFiniteResult`, never `NonPositiveVariance`.
  - Errors instead of NaN: fewer than ten observations
    (`InsufficientSamples`), a constant series or zero squared-residual
    scale (`ZeroVariance`), a non-positive recursion variance
    (`NonPositiveVariance`), an overflowing variance or likelihood
    (`NonFiniteResult`), and a fit that cannot run or finds no finite
    stationary likelihood (`GarchNonConvergence`, including a residual
    scale whose optimiser bounds underflow/overflow); every returned
    value is finite.
- **GJR-GARCH(1,1)** (`gjr_garch_volatility_series(ts, values,
  horizon)`, flat `[mu, omega, alpha, gamma, beta, persistence,
  log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]`;
  arch `arch_model(y, mean="Constant", vol="GARCH", p=1, o=1, q=1)`):
  - Model `y_t = mu + eps_t`,
    `sigma2_t = omega + (alpha + gamma I(eps_{t-1} < 0)) eps_{t-1}^2 +
    beta sigma2_{t-1}` with Gaussian innovations, the same constant
    mean, EWMA backcast and Gaussian quasi-MLE as GARCH(1,1). The
    first recursion step uses arch's asymmetric backcast weight
    `0.5 * backcast`.
  - Constraints: `omega > 0`, `alpha >= 0`, `alpha + gamma >= 0`,
    `beta >= 0` and `alpha + beta + gamma/2 < 1`. These are arch's
    effective `p = o = 1` constraints: its asymmetric inequality row
    is `alpha + gamma >= 0`, so `gamma` may be negative (inverse
    leverage) exactly as arch's optimiser allows. They are enforced
    by construction in the optimiser coordinates (`omega` in log
    space, `beta = (1 - alpha - gamma/2) * fraction`), and
    `persistence = alpha + beta + gamma/2` is returned. `horizon >= 1`
    and at most `MAX_FORECAST_POINTS` (`InvalidHorizon` /
    `TooManyForecasts`).
  - Fit: the same deterministic multi-start Nelder-Mead, `starts = 5`
    (arch's GJR starting-value grid winner over its 64 candidates plus
    four fixed interior points), with the evaluation count derived
    from `MAX_GARCH_FIT_VISITS` after charging the 64 starting-grid
    evaluations and the final variance path, clamped to `100..=2,000`
    per start.
  - Criteria use the five fitted parameters (`mu`, `omega`, `alpha`,
    `gamma`, `beta`): `AIC = -2 l + 10`, `BIC = -2 l + 5 log n`.
    Forecasts are `E[sigma2_{T+h}]`: the first step uses the last
    residual with its sign indicator, then
    `omega + persistence * previous`; the overflow/error policy is the
    GARCH one.
- **EGARCH(1,1)** (`egarch_volatility_series(ts, values, horizon)`,
  flat `[mu, omega, alpha, gamma, beta, persistence, log_likelihood,
  aic, bic, sigma2 (n), variance_forecasts (horizon)]`; arch
  `arch_model(y, mean="Constant", vol="EGARCH", p=1, o=1, q=1)`):
  - Model `y_t = mu + eps_t`, `eps_t = sqrt(sigma2_t) z_t`,
    `ln sigma2_t = omega + alpha (|z_{t-1}| - E|z|) +
    gamma z_{t-1} + beta ln sigma2_{t-1}` with `z_t = eps_t /
    sigma_t` and `E|z| = sqrt(2/pi)` for Gaussian innovations; the
    same constant mean, EWMA backcast (in logs, arch's
    `backcast_transform`) and Gaussian quasi-MLE as GARCH(1,1).
    The first recursion step is `omega + beta * backcast` (arch
    omits the innovation terms before the first residual).
  - Constraints: `0 <= beta < 1`, arch's `sum beta <= 1`
    stationarity constraint, enforced by construction in the
    optimiser box; the variance is `exp(ln sigma2)`, strictly
    positive by construction, and `omega` stays inside arch's
    `ln(mean eps^2) +/- ln(10000)` bounds. `persistence = beta` is
    returned. `horizon >= 1` and at most `MAX_FORECAST_POINTS`
    (`InvalidHorizon` / `TooManyForecasts`).
  - Fit: the same deterministic multi-start Nelder-Mead, `starts = 5`
    (arch's EGARCH starting-value grid winner over its 48 candidates
    plus four fixed interior points), with the evaluation count
    derived from `MAX_GARCH_FIT_VISITS` after charging the 48
    starting-grid evaluations and the final variance path, clamped
    to `100..=2,000` per start.
  - Criteria use the five fitted parameters (`mu`, `omega`, `alpha`,
    `gamma`, `beta`): `AIC = -2 l + 10`, `BIC = -2 l + 5 log n`.
    Forecasts are `E[sigma2_{T+h}]`: the first step is the exact
    `exp(ln sigma2_{T+1})` (arch's analytic EGARCH forecast), later
    steps the exact normal expectation of the log-variance recursion
    (the exponential of the affine predictor times the normal
    moment-generating factors); arch only exposes later steps by
    simulation. An overflow is `NonFiniteResult`, never
    `NonPositiveVariance`.
  - Errors instead of NaN: the GARCH set (fewer than ten
    observations, a constant series, a non-positive recursion
    variance, an overflowing variance or likelihood, and
    `GarchNonConvergence`); every returned value is finite.
- **Parity.** ARCH-LM is compared against statsmodels `het_arch` at the
  global 1e-8 native / 1e-6 WASM golden tolerance on the bundled
  fixtures (including AR(1) residuals of a bundled series). GARCH,
  GJR-GARCH and EGARCH are compared against arch `9.0.0` with
  `rescale=False` at documented per-case relative tolerances: 2% for
  the fitted parameters, persistence, log-likelihood and AIC/BIC, and
  5% for the conditional-variance path and forecasts. The golden
  fixtures live on the AirPassengers and Sunspots first differences
  (the Sunspots cases a 100-observation prefix: over the full
  differenced series the GARCH likelihood supremum is on the IGARCH
  boundary where arch's SLSQP returns an interior local optimum, so
  that series is not a stable parity target). The AirPassengers arch
  GARCH fit records persistence `1.0000000000000002` (the GJR fit
  `0.9999999999971193`), i.e. both sit numerically on the IGARCH
  boundary; since this contract enforces persistence `< 1`, the fits
  approach the same boundary from below and the cases are documented
  boundary comparisons at the stated tolerances, not interior-MLE
  claims. EGARCH parity cases live on Mauna Loa CO2 and the Sunspots
  prefix: on the AirPassengers difference arch's EGARCH hits its
  `beta = 1` upper bound (or a worse local optimum), where the
  enforced `0 <= beta < 1` fit is not a stable parity target. arch
  exposes EGARCH multi-step forecasts only by simulation, so the
  fixture records its seeded simulation mean
  (`simulation_seed`/`simulations` in the case) while the exact
  normal expectation is compared at the same 5% forecast tolerance.
  The generated parity report records the measured
  maximum over all ARCH-LM comparisons as 2.540862e-13 relative
  (2.939487e-9 absolute), over all GARCH comparisons as 3.996483e-4
  relative (1.592810e-1 absolute), over all GJR-GARCH comparisons as
  4.220111e-4 relative (3.985881e-1 absolute) and over all EGARCH
  comparisons as 5.014702e-3 relative (2.755815e0 absolute); the
  largest volatility deviations are the early
  conditional-variance path values, whose absolute scale is small
  while parameters and forecasts agree far more tightly.

### 10.18 Johansen cointegration rank test

`johansen_cointegration_series(endog, n_series, k_ar_diff, det_order)`
is the multivariate cointegration rank test, mapped to statsmodels
`tsa.vector_ar.vecm.coint_johansen(endog, det_order, k_ar_diff)`
(pinned 0.15.0). `endog` reuses the §10.15 flat row-major matrix
convention: `rows x n_series` observations in observation order,
`entries = rows * n_series`, with no timestamp axis, cadence
inference or gap handling. `k_ar_diff >= 0` is the number of lagged
differences in the auxiliary VAR, and `det_order` selects the
deterministic terms: `-1` none, `0` a constant, `1` a constant plus
linear trend, exactly statsmodels' three documented values. At most
12 series are supported because the critical-value tables stop
there (statsmodels warns and returns NaNs above 12).

*Algorithm (statsmodels 0.15 `coint_johansen`).* With `Y` the levels
and `T = rows - k_ar_diff - 1`:

1. Detrend `Y` by `det_order`: nothing (`-1`), the column mean
   (`0`), or the OLS residual on `[t, 1]` with `t` a linear grid
   (`1`) - statsmodels' `np.vander(np.linspace(-1, 1, n))` design.
2. `dY = diff(Y)` (so `dY_s = Y_{s+1} - Y_s`) and
   `Z_t = [dY_{t-1}, ..., dY_{t-k_ar_diff}]` for
   `t = k_ar_diff+1..rows-1`, aligning the targets `dY_t` and the
   level `Y_{t-k_ar_diff}` on the same `T = rows - k_ar_diff - 1`
   rows (statsmodels' `lagmat(dx, k)[k:]`, `dx[k:]` and
   `endog[:rows-k][1:]`; the level target is `Y_t` at
   `k_ar_diff = 0`, `Y_{t-1}` at `k_ar_diff = 1`, and
   `Y_{t-k_ar_diff}` for larger lags).
3. When `det_order >= 0`, demean `Z`, the aligned `dY` and the
   levels (statsmodels detrends each by a constant before the
   auxiliary regressions; equivalently the regressions carry an
   intercept).
4. Residualise both targets on `Z` by Householder QR, giving
   `R0` (differences) and `R1` (levels), then form the product
   moments `S00 = R0'R0/T`, `S01 = R0'R1/T`,
   `S10 = S01'`, `S11 = R1'R1/T`.
5. Solve the generalized eigenproblem
   `|lambda S11 - S10 S00^-1 S01| = 0`. The crate computes it through
   the symmetric reduction `C = L11^-1 S10 L00^-T`
   (`S11 = L11 L11'`, `S00 = L00 L00'`), i.e. the symmetric PSD
   eigenproblem `C C' w = lambda w` by cyclic Jacobi rotations, then
   `v = L11^-T w`; eigenvalues are returned in decreasing order.
6. Normalise the eigenvectors exactly as statsmodels:
   `d' S11 d = I` (the `v` above already satisfies it). statsmodels
   then flips the whole matrix by the sign of its first non-zero
   entry, which still leaves every other column's sign to LAPACK;
   this contract additionally pins each column so its first
   non-zero entry is positive, making parity checkable across
   libraries (documented sign convention, not a different
   normalisation).

*Flat output layout* (`n_series^2 + 9 * n_series` entries):

```text
[eig (k), evec (k*k row-major), trace_stat (k), max_eig_stat (k),
 trace_crit (k*3 rank-major), max_eig_crit (k*3 rank-major)]
```

- `eig`: the `k` eigenvalues in decreasing order.
- `evec`: the eigenvectors as columns of a row-major `k x k`
  matrix (`evec[i*k + j]` is entry `i` of relation `j`).
- `trace_stat[r] = -T * sum_{j>=r} ln(1 - eig[j])` and
  `max_eig_stat[r] = -T * ln(1 - eig[r])` for rank `r = 0..k-1`.
- `trace_crit` / `max_eig_crit`: for each rank `r`, the
  90/95/99% critical values with `n = k - r` series from the
  MacKinnon-Haug-Michelis (1999) tables statsmodels uses
  (`c_sjt` / `c_sja`).

*Validation order.* Matrix shape (`n_series >= 1`, non-empty,
`endog.len()` divisible by `n_series`), finite `endog` entries,
`det_order` in `-1..=1` (`INVALID_DET_ORDER`), `n_series <= 12`
(`UNSUPPORTED_SERIES_COUNT`), observation sufficiency (`T > k *
k_ar_diff + d`, where `d = 1` when `det_order >= 0` else `0`;
`INSUFFICIENT_OBSERVATIONS`), the deterministic work budget
(`TOO_MUCH_WORK`), the auxiliary design cap (`DESIGN_TOO_LARGE`) and
the output cap (`TOO_MANY_ENTRIES`).

*Error codes.* The stable `[CODE] message` values of §3:
`INVALID_VAR_SHAPE` (empty column count / ragged flat matrix),
`EMPTY_INPUT`, `NON_FINITE_VALUE`, `INVALID_DET_ORDER`,
`UNSUPPORTED_SERIES_COUNT`, `INSUFFICIENT_OBSERVATIONS`,
`SINGULAR_DESIGN` (collinear lagged differences, e.g. duplicated
series), `SINGULAR_RESIDUAL_COVARIANCE` (`S00`/`S11` not positive
definite, e.g. a perfect fit), `TOO_MUCH_WORK`, `DESIGN_TOO_LARGE`,
`TOO_MANY_ENTRIES` and `NON_FINITE_RESULT` (an eigenvalue at or above
one, where statsmodels would take `log` of a non-positive number).
Every emitted value is finite; nothing panics.

*Work budget.* See §9: `MAX_JOHANSEN_VISITS` bounds the level
detrending, the `2 * n_series` auxiliary QR factorisations (the same
design is factorised once for each target column), the moment products
and the eigen/normalisation sweeps; the aggregate QR work is also
checked against `MAX_QR_WORK` and the auxiliary design against
`MAX_DESIGN_ENTRIES`.

*Verification.* Golden cases embed a seeded 3-series cointegrated
sample (80 observations, two common trends) in the synthetic fixture
and cover `det_order = -1/0/1` with `k_ar_diff = 1` plus
`k_ar_diff = 2` at `det_order = 0`, generated by
`verification/generate_fixtures.py` (explicit NumPy transcription of
the steps above) and independently recomputed with statsmodels
`coint_johansen` by `verification/test_golden_fixtures.py`. The
eigenvalues, eigenvectors (after the documented sign pin), trace and
maximum-eigenvalue statistics and both critical-value matrices match
statsmodels within the global 1e-8 native / 1e-6 WASM golden
tolerance. `src/golden_tests.rs` asserts the same committed cases
(native 1e-8, WASM 1e-6).

### 10.19 Vector error correction: VECM fitting and forecasting

The two exports `vecm_fit_series(endog, n_series, exog, n_exog,
k_ar_diff, coint_rank, deterministic)` and
`vecm_forecast_series(endog, n_series, exog, n_exog, k_ar_diff,
coint_rank, deterministic, steps, exog_future)` fit and forecast the
VECM(`k_ar_diff`) of statsmodels
`tsa.vector_ar.vecm.VECM(endog, exog, k_ar_diff=..., coint_rank=...,
deterministic=...)` (pinned 0.15.0). `endog` reuses the §10.15 flat
row-major matrix convention (`rows x n_series`, observation order, no
timestamp axis), `exog` the optional `rows x n_exog` matrix
(`n_exog = 0` means none and requires an empty `exog`), and
`k_ar_diff >= 0` counts lagged differences (`k_ar = k_ar_diff + 1`
lags in levels). `coint_rank` is the rank `r` of `Pi = alpha beta'`
with the domain `0 <= r <= n_series` (`INVALID_COINT_RANK` outside):
rank 0 is the pure differenced VAR (empty `alpha`/`beta`), rank
`n_series` the full-rank case, and `k_ar_diff = 0` a model with no
lagged differences.

*Model.* With `T = rows - k_ar` estimation rows,

```text
Delta y_t = alpha beta' y_{t-1} + Gamma_1 Delta y_{t-1} + ...
            + Gamma_{k_ar-1} Delta y_{t-k_ar+1} + C D_t + u_t,
```

where `D_t` holds the deterministic terms outside the relation and
`beta` may carry deterministic rows (`det_coef_coint`) for terms
restricted to it. `deterministic` is trimmed and case-sensitive, mapping
exactly to statsmodels' menu (no `seasons`, no `exog_coint` argument
here; the `ci`/`li` shortcuts cover the constant/trend-in-relation
cases):

| value | constant outside | constant inside | trend outside | trend inside |
| --- | --- | --- | --- | --- |
| `""`, `"n"`, `"nc"` | | | | |
| `"co"` | x | | | |
| `"ci"` | | x | | |
| `"lo"` | | | x | |
| `"li"` | | | | x |
| `"coli"` | x | | | x |
| `"cili"` | | x | | x |
| `"colo"` | x | | x | |
| `"cilo"` | | x | x | |

Any other string is `UNKNOWN_DETERMINISTIC`.

*Algorithm (statsmodels `_endog_matrices`, `_sij`,
`_estimate_vecm_ml`).*

1. Align `Delta y_t`, the lagged levels `y_{t-1}` (stacked below with
   the inside deterministic rows, constant then trend) and the
   short-run regressors `Z_t = [Delta y_{t-1}, ...,
   Delta y_{t-k_ar+1}, outside terms, exog_t]` on
   `t = k_ar..rows-1` (`T` rows).
2. Residualise `Delta y` and the stacked levels on `Z` by Householder
   QR, giving `R0` and `R1`.
3. `S00 = R0'R0/T`, `S01 = R0'R1/T`, `S10 = S01'`, `S11 = R1'R1/T`.
4. Generalized eigenproblem
   `|lambda S11 - S10 S00^-1 S01| = 0` solved through the symmetric
   reduction `C = L11^-1 S10 L00^-T` (`S11 = L11 L11'`,
   `S00 = L00 L00'`), cyclic Jacobi on `C C'`, eigenvalues in
   decreasing order; the first `r` `S11`-orthonormal vectors span the
   cointegration space.
5. Normalise `beta` so its first `r` rows are the identity:
   `beta <- beta (beta[:r])^-1` (a singular block is
   `SINGULAR_DESIGN`; statsmodels raises `LinAlgError`).
6. `alpha = S01 beta (beta' S11 beta)^-1`.
7. `Gamma` and the deterministic/exogenous coefficients by OLS of
   `Delta y - alpha beta' y_{t-1}` on `Z`; `sigma_u = (1/T) sum_t u_t u_t'`.

*`vecm_fit_series` flat output layout*:

```text
[beta (K*r), det_coef_coint (d*r), alpha (K*r), gamma (K*K*k_ar_diff),
 det_coef (K*out), exog_coefs (K*n_exog), sigma_u (K*K), aic, bic, hqic]
```

- `beta`: row-major `K x r`, first `r` rows the identity
  (statsmodels `beta`).
- `det_coef_coint`: row-major `d x r`, inside deterministic rows in
  the order constant then trend (statsmodels `det_coef_coint`).
- `alpha`: row-major `K x r` (statsmodels `alpha`).
- `gamma`: row-major `K x (K*k_ar_diff)`, equation-major, column
  `(lag-1)*K + j` the coefficient on `Delta y_{t-lag, j}`
  (statsmodels `gamma`).
- `det_coef`: row-major `K x out`, outside deterministic columns in
  the order constant then trend (statsmodels `det_coef` without its
  trailing exogenous block).
- `exog_coefs`: row-major `K x n_exog` (statsmodels `exog_coefs`).
- `sigma_u`: row-major `K x K` maximum-likelihood residual covariance
  (divisor `T`, as statsmodels returns it).
- `aic, bic, hqic`: `ln|sigma_u| + c * m / T` with `c = 2`, `ln T`,
  `2 ln(ln T)` and the reduced-rank free-parameter count
  `m = k_ar_diff*K^2 + K*(out + n_exog) + 2*K*r - r^2 + d*r` (`alpha`,
  `beta` up to its `r^2` normalisation restrictions, the short-run
  matrices, the outside deterministic terms and the exogenous
  coefficients). statsmodels' `VECMResults` exposes no criteria; these
  are the §10.15 formulas applied to the VECM likelihood and
  reduced-rank count, and they agree with
  `-(2/T) (llf + K T/2 ln(2 pi) + K T/2)` from the statsmodels
  log-likelihood.

*`vecm_forecast_series(..., steps, exog_future)`.* `steps >= 1` and
`exog_future` is the flat `steps x n_exog` future exogenous path
(required when `n_exog > 0`, empty otherwise; never extrapolated).
The VECM is converted to its level VAR(`k_ar`) representation
`A_1 = I + alpha beta' + Gamma_1`, `A_i = Gamma_i - Gamma_{i-1}`,
`A_{k_ar} = -Gamma_{k_ar-1}`, and iterated from the last `k_ar`
observed rows exactly like statsmodels `VECMResults.predict`: the
outside constant is added every step, the inside constant through
`alpha`, the linear trends continue as `rows + 1 + h` (outside) and
`rows + h` (inside) for zero-based `h`, and the future exogenous row
enters with `exog_coefs`. Returns `steps * K` level forecasts,
step-major, with `steps * K <= 1,000,000`.

*Validation order.* Matrix shape (`n_series >= 1`, non-empty,
`endog.len()` divisible by `n_series`), finite `endog` entries, `exog`
shape/finiteness, the deterministic string, `coint_rank <= n_series`,
then (forecast only) `steps >= 1`, observation sufficiency
(`T > k_ar_diff*K + out + n_exog`, `INSUFFICIENT_OBSERVATIONS`), the
forecast-point cap, future-exog shape/finiteness, the prediction work
budget, and the fit work budget/design/output caps.

*Error codes.* The stable `[CODE] message` values of §3:
`INVALID_VAR_SHAPE` (empty column count / ragged flat matrix),
`EMPTY_INPUT`, `NON_FINITE_VALUE`, `INVALID_EXOG_SHAPE`,
`UNKNOWN_DETERMINISTIC`, `INVALID_COINT_RANK`,
`INSUFFICIENT_OBSERVATIONS`, `INVALID_HORIZON`,
`INVALID_FUTURE_EXOG_SHAPE`, `SINGULAR_DESIGN` (collinear short-run
regressors or a singular `beta[:r]` normalisation block),
`SINGULAR_RESIDUAL_COVARIANCE` (`S00`/`S11`/`sigma_u` not positive
definite), `TOO_MUCH_WORK`, `DESIGN_TOO_LARGE`, `TOO_MANY_ENTRIES`,
`TOO_MANY_FORECASTS` and `NON_FINITE_RESULT`. Every emitted value is
finite; nothing panics.

*Work budget.* See §9: `MAX_VECM_VISITS` bounds the data/lag layout,
the `(3*K + d)` augmented QR factorisations of the shared
`T x (q + 1)` design (two target blocks, then the `K` short-run
equations), the moment products, the eigen/normalisation sweeps; the
aggregate QR term is also checked against `MAX_QR_WORK`, the design
against `MAX_DESIGN_ENTRIES`, the fit output against
`MAX_MULTISERIES_ENTRIES`, and the forecast prediction against
`MAX_VAR_VISITS` with its points against `MAX_FORECAST_POINTS`.

*Verification.* Golden cases embed a bundled 3-series cointegrated
sample (80 observations, two common trends) with seeded exogenous
columns and cover `"n"`, `"co"`, `"ci"`, `"lo"`, `"li"`, `"coli"`,
`"cili"`, `"colo"` and `"cilo"` at rank 1, ranks 0 and 3, rank 0 with
`"ci"`, `k_ar_diff = 2`, exog columns, two forecast cases and an exog
forecast, generated reproducibly by `verification/generate_fixtures.py`
(explicit NumPy transcription of the steps above) and independently
recomputed with statsmodels `VECM(...).fit()` / `.predict()` by
`verification/test_golden_fixtures.py`. Alpha, beta, `Gamma`,
`sigma_u`, the criteria derived from the statsmodels likelihood and the
multi-step level forecasts match within the global 1e-8 native / 1e-6
WASM golden tolerance. `src/golden_tests.rs` asserts the same committed
cases (native 1e-8, WASM 1e-6).

### 10.20 VARMAX: vector ARMA fitting and forecasting by Kalman-filter MLE

The two exports `varmax_fit_series(endog, n_series, exog, n_exog,
ar_order, ma_order, trend)` and `varmax_forecast_series(..., steps,
exog_future, alpha)` fit and forecast a stationary VARMAX(p, q) of
statsmodels `tsa.statespace.varmax.VARMAX(endog, exog, order=(p, q),
trend=...)` (pinned 0.15.0) with its defaults `error_cov_type=
"unstructured"`, `measurement_error=False`, `enforce_stationarity=True`
and `enforce_invertibility=True`. `endog` reuses the §10.15 flat
row-major matrix convention (`rows x n_series`, observation order, no
timestamp axis), `exog` the optional `rows x n_exog` matrix
(`n_exog = 0` means none and requires an empty `exog`), `p = ar_order
>= 1` and `q = ma_order >= 0` (a documented narrowing: statsmodels
also admits `p = 0`, this contract does not). `trend` is trimmed and
case-sensitive: `""`/`"n"` none, `"c"` constant, `"t"` linear trend,
`"ct"`/`"tc"` both (`""` and `"tc"` are crate aliases: statsmodels
accepts `"n"` and `"ct"`); the trend row of observation `t` (zero-based) is
`(t + 1)^power` for the included powers (statsmodels `trend_offset = 1`).
Any other spelling is `UNKNOWN_TREND`.

*Model.*

```text
y_t = A(t) + B x_t + A_1 y_{t-1} + ... + A_p y_{t-p}
      + eps_t + M_1 eps_{t-1} + ... + M_q eps_{t-q},
      eps_t ~ N(0, Sigma)
```

with `k = n_series` series, `e = n_exog` exogenous columns and `Sigma`
unstructured positive definite.

*State-space representation.* With `s = max(p, 1)`, `m = k * (s + q)`
states and `z_t = [y_t, ..., y_{t-p+1}, eps_t, ..., eps_{t-q+1}]`:

- transition `T`: the top `k` rows hold `A_1..A_p` in column block
  `i-1` and `M_1..M_q` in column block `s + j - 1`, then identity shift
  blocks for the lagged `y` and `eps` blocks;
- selection `R`: identity in the top `k` rows and, when `q > 0`, in the
  first `eps` block, so one shock enters both;
- design `Z = [I_k, 0]`, observation covariance `H = 0`, state
  covariance `Q = Sigma` on the selected blocks;
- the per-observation intercept `c_t = A(t) + B x_t` is added to the
  top `k` state entries when predicting `z_t` from `z_{t-1}`.

The filter is the exact multivariate Kalman filter
(`kalman_filter_multivariate` in `src/statespace.rs`): initial state
mean `a_0 = (I - T)^{-1} [c_0; 0]` and covariance `P_0` solving
`P = T P T' + R Sigma R'` (doubling solver). As in statsmodels'
stationary initialisation, `c_0` is the intercept of the *second*
observation when the sample has more than one row (`exog[1]`, trend at
index 1) - the value statsmodels stores in `state_intercept` column 0
of its time-varying intercept. The Gaussian log-likelihood includes the
`k log(2 pi)` constant, so it equals statsmodels' `llf` for the same
parameters (verified at the fitted reference parameters to 1e-9).

*Parameter vector and constraints.* The flat parameter vector mirrors
statsmodels' `params` order
`[trend (k*d), ar (p*k*k), ma (q*k*k), exog (k*e), chol
(k*(k+1)/2)]`, `d = k_trend`:

- `trend`: equation-major, trend powers inner (constant before linear);
- `ar[j, i, l]`: coefficient of `y_{t-i-1, l}` in equation `j`; `ma`
  identical; `exog[j, c]`: coefficient of exogenous column `c` in
  equation `j`;
- `chol`: row-major lower triangle of the Cholesky factor `L` of
  `Sigma = L L'`, with a strictly positive diagonal (statsmodels'
  `sqrt.var.*`/`sqrt.cov.*` layout, sign-canonicalised).

The optimiser works on an unconstrained vector of the same length:

- AR and MA blocks are mapped into the stationary region by a
  spectral-radius retraction. A *certified upper bound* on the
  companion spectral radius `rho` comes from Gelfand's formula
  (`rho = lim ||C^n||^(1/n)` with `n = 2^j`, evaluated from above by
  repeated squaring of the companion matrix, so it never
  underestimates), with the coefficient blocks read in the documented
  equation-major layout. When `rho > 1 - 1e-6` the scale is retargeted
  at the boundary and re-certified, up to twelve refinements; a block
  still uncertified is `NON_STATIONARY_SYSTEM`. Because the check is an
  upper bound, the returned block is provably stationary. The MA block
  uses
  the sign-flipped coefficients (`M_i = -phi_i`), so
  `I + M_1 L + ... + M_q L^q` is invertible by construction. A fit whose
  AR polynomial lands on the boundary is `NON_STATIONARY_SYSTEM`
  instead of an unstable model.
- The covariance block is `Sigma = L L'` with `diag(L) = exp(raw)`
  (positive for every raw value) and the off-diagonal entries direct.

*Optimisation.* Deterministic multi-start BFGS (numerical
central-difference gradients, Armijo backtracking) over the
unconstrained vector from the §10.15-style two-step start (OLS of the
endogenous matrix on `[trend, exog, lags]`, then a no-intercept VAR(q)
on its residuals and the Cholesky factor of their covariance), then a
zero-AR/MA start and a half-shrunk start sharing the trend, exogenous
and covariance values. A rank-deficient OLS design (fewer rows than
regressors or collinear columns) is solved by a ridge-regularised
normal-equation fallback (`X'X + lambda I`, `lambda` relative to the
mean diagonal), the deterministic analogue of statsmodels'
pseudo-inverse, instead of failing the start with `SINGULAR_DESIGN`.
The starts share one evaluation pool derived from
`MAX_VARMAX_FIT_VISITS` and clamped to `200..=4,000`: the two-step
start runs first with the whole pool, and a fallback only runs when it
stops with at least 100 evaluations left. The pool is deliberately not
split evenly: the VARMA likelihood is multi-modal, and the parity
study measured that concentrating it on the statsmodels start converges
at least as well as dividing it between starts. The best finite
objective wins (the first start on exact ties); no finite start is
`NON_FINITE_RESULT`. A shape whose pool falls below 200 is
`TOO_MUCH_WORK` before any fit.

*`varmax_fit_series` flat output.*

```text
[params (m), bse (m), log_likelihood, aic, bic, hqic]
```

`m = k*d + p*k^2 + q*k^2 + k*e + k*(k+1)/2`. `bse` are the standard
errors from the inverse observed information: the central-difference
Hessian of the negative log-likelihood with respect to the reported
parameters (the delta method is avoided by differentiating in the
reported coordinates). A diagonal with only one evaluable side is
treated as non-finite rather than estimated from a first difference
(which would measure the slope over the step, not the curvature, and
could inflate the Hessian by orders of magnitude); a non-finite
Hessian entry is replaced by zero
off the diagonal and by the largest finite diagonal entry on it, and a
singular or indefinite Hessian is inverted after clipping its
eigenvalues to a positive floor - so a successful fit always reports
finite standard errors. statsmodels' default `bse` is the
outer-product-of-gradients estimator, so the two agree only within the
documented tolerance. The criteria are statsmodels' `MLEResults`
formulas with `m` parameters and `n = rows`: `AIC = -2 l + 2 m`,
`BIC = -2 l + m log n`, `HQIC = -2 l + 2 log(log n) m`.

*`varmax_forecast_series(..., steps, exog_future, alpha)`.* `steps >=
1`, `exog_future` the flat `steps x n_exog` future path (required when
`n_exog > 0`, empty otherwise; never extrapolated), and `alpha`: `0`
means no intervals; `0 < alpha < 1` appends them. Returns `steps * k`
forecasts, step-major, from the filtered state at the end of the
sample with the trend continued as `(n + h)^power` (one-based) and the
future exogenous row entering each step; with intervals the flat array
is `[forecasts, lower, upper]` (`3 * steps * k` entries), each
half-width `z_{1-alpha/2} sqrt(diag(Z P_h Z'))` from the exact Gaussian
forecast-error covariance (`H = 0`, statsmodels
`get_forecast(steps, exog=...).conf_int(alpha)`). `steps * k <=
1,000,000`; with intervals the flat output (`3 * steps * k` entries)
is also capped at `1,000,000` (`MAX_MULTISERIES_ENTRIES`), so an
interval request needs `steps * k <= 333,333` (`TOO_MANY_ENTRIES`
otherwise).

*Validation order.* Matrix shape (`n_series >= 1`, non-empty,
`endog.len()` divisible by `n_series`), finite `endog` entries, `exog`
shape/finiteness, the trend string, `p >= 1`, observation sufficiency
(`rows > max(p, 1) + q` and `rows * n_series > m`), then (forecast
only) `steps >= 1`, the forecast-point cap, future-exog shape and
`alpha`, then the output cap (the fit output and the interval forecast
layout) and the fit/forecast work budget.

*Error codes.* The stable `[CODE] message` values of §3:
`INVALID_VAR_SHAPE`, `EMPTY_INPUT`, `NON_FINITE_VALUE`,
`INVALID_EXOG_SHAPE`, `UNKNOWN_TREND`, `INVALID_VARMAX_ORDER`,
`INSUFFICIENT_OBSERVATIONS`, `INVALID_HORIZON`,
`INVALID_FUTURE_EXOG_SHAPE`, `INVALID_CONFINT_ALPHA`,
`SINGULAR_RESIDUAL_COVARIANCE` (singular starting covariance or filter
innovation covariance), `NON_FINITE_RESULT`, `NON_STATIONARY_SYSTEM`,
`TOO_MUCH_WORK`, `TOO_MANY_ENTRIES` and `TOO_MANY_FORECASTS`. Every
emitted value is finite; nothing panics.

*Work budget.* See §9: `MAX_VARMAX_FIT_VISITS` bounds
`evaluation_pool * per-evaluation work` (one shared evaluation
pool: the two-step start runs first and may consume all of it; one
filter pass
`rows * (state_dim^3 + k*state_dim^2 + k^3)`, the Lyapunov doubling
solve and the stationarity retraction
`(1 + 12) * (24 * ((p*k)^3 + (q*k)^3) + 26 * ((p*k)^2 + (q*k)^2))`)
plus the two-step OLS
start (with its rank-deficient ridge retry: `k * (2 * rows *
regressors^2 + regressors^3)` per design, `regressors = d + e + p*k`
for the AR design and `q*k` for the MA regression), the
quasi-Newton inverse-Hessian workspace (`m^2`), the final stationarity
check, the winner's numerical Hessian (`2 * m^2` likelihood
evaluations; it differentiates in reported coordinates, so no
retraction) and the forecast propagation. The flat fit output is
bounded by `MAX_MULTISERIES_ENTRIES` and the forecast points by
`MAX_FORECAST_POINTS`.

*Verification.* Golden cases embed seeded samples with their own data:
a 2-series VARMA(1,1) sample (120 observations, correlated
innovations) with two sinusoidal exogenous columns, a 2-series
VARMA(1,2) sample, a 3-series VAR(1) sample, a 3-series VARMA(1,1)
sample and a 2-series trend-plus-noise sample. They cover
VARMAX(1, 0), VARMAX(1, 0) with trend `"n"` (the empty trend block),
VARMAX(2, 0) with trend `"ct"` and exog, VARMAX(1, 1),
VARMAX(1, 2), VARMAX(1, 0) and VARMAX(1, 1) with `k = 3`, forecast
cases for a constant trend (with and without exog), a no-trend case
and a non-constant `"ct"` trend (all with intervals at `alpha = 0.05`),
plus two error cases. The expected values are statsmodels
`VARMAX(...).fit()` results (`params`, `bse`, `llf`, `aic`, `bic`,
`hqic`) and `get_forecast(...).conf_int(alpha)` intervals, generated
by `verification/generate_fixtures.py` and independently recomputed by
`verification/test_golden_fixtures.py`. Per-case relative tolerances
(measured maxima over all VARMAX comparisons in parentheses):
parameters 1e-3..3e-1 (9.12e-2), standard errors 5e-1 (3.48e-1),
log-likelihood/AIC/BIC/HQIC 1e-4 (6.1e-6), forecasts 1e-3 and
interval half-widths 1e-3..1e-2 (9.66e-3). The looser parameter,
standard-error and interval tolerances are documented
optimiser/estimator differences: the ARMA likelihood can have several
local optima (statsmodels itself warns about VARMA identification), so
a `q > 0` fit returns the best point of its deterministic starts within
the work budget and can differ from statsmodels' local optimum - the
per-case tolerances absorb that, and the parity regression includes a
`k = 3`, `q > 0` case; statsmodels reports OPG standard errors, and the
interval variance is a quadratic form of the estimated covariance. `src/golden_tests.rs`
asserts the same committed cases natively (the per-case relative
tolerances apply in both the native and the WASM run).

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
| Duplicate timestamps | Error in every strict export; the opt-in `deduplicate_series` (§10.5) aggregates only under the caller's stated policy (`first`/`last`/`mean`/`sum`/`min`/`max`/`count`/`error`, pandas `groupby(level=0)` semantics on the stable-sorted index). | `resample` aggregates duplicates (verified: two samples at `0 ms` resample to their mean); pandas `drop_duplicates`/`groupby` offer the same policy menu. | Averaging two values at one instant inside an unrelated statistic invents an unobserved value and hides double-writes; as the *stated* deduplication policy it is the caller's explicit decision. |
| Unsorted input | Error with the decrease index in every strict export; the opt-in `sort_series` (§10.5) sorts stably (equal keys keep original order in both directions, pandas `sort_values(kind="stable")`). | `resample` on an unsorted example returns time-ordered buckets; other operations require `sort_index()` first. Behaviour varies by operation. | One uniform rule (reject) plus one explicit stable sort beats per-operation surprise sorting. |
| Missing values | NaN/∞ input is an error in every strict export; missing = absent row (gap). The opt-in §10.6 exports are the sole NaN-as-missing surface (fills/interpolation with per-method edge errors; `±∞` still errors). | NaN is a first-class missing marker: `mean(skipna=True)` silently skips it, resample propagates it per bucket, `interpolate` is positional on datetime indexes (verified), `fillna` leaves edge NaNs behind under `ffill`/`bfill` (verified). | A sentinel that is sometimes skipped and sometimes propagated makes aggregates non-deterministic to reason about; gaps make missingness structural. Where dense axes need a marker, §10.6 states it per call with time-weighted interpolation and finite-or-error edges instead of pandas' positional/NaN-leaving conventions. |
| Empty buckets/windows | Error naming the bucket; whole call fails atomically. `count` over an empty window of a valid series is the sole `0` exception. | `resample` emits NaN rows for empty buckets (verified); `rolling` needs `min_periods` bookkeeping. | Emitting NaN would break the finite-output guarantee and silently renumber/shift downstream results if dropped. |
| Empty series | Error in every operation. | Empty-series reductions return NaN / empty results (verified: `Series([]).mean()` is NaN). | NaN-out conflates "no data" with "data existed but aggregate undefined"; an error forces the caller to handle absence explicitly. |
| Bucket closure/label/origin | Fixed `[start, end)`, label = bucket start, origin = explicit `start_ms`. | `resample` exposes `closed`/`label`/`origin`/`offset` options with frequency-dependent anchoring defaults. | Fixing the one combination that partitions time without overlap/gaps removes a whole class of off-by-one-boundary bugs at call sites. |
| Rolling windows | The default stays duration-based, anchored `(t−w, t]`. Count-based windows are opt-in (§10.7) with an explicit `kind` (`trailing_count`/`centred`/`forward`), `window`, and `min_periods`; unemitted edge anchors are omitted, never NaN. | `rolling(window=int)` counts *observations*, ignoring wall-clock gaps; `rolling(window='2s')` is time-based with its own `closed` option; `center=True` NaN-pads the edges that cannot fill a window. | Time must stay the default (it is the only axis the core contract defines, and pre-existing callers keep byte-identical semantics), but count windows are legitimate *when explicitly requested* as observation-order statistics (§10.1 style) — the gap-blindness is then the caller's stated choice, and finite-or-error replaces pandas' NaN edge padding. |
| Upsampling/interpolation | Explicit functions only (`upsample_series_linear`; §10.6 `interpolate_series`/`upsample_series` kinds linear/nearest/previous/next/cubic_spline); every kind gated by `max_gap_ms` on its bracketing interval; no extrapolation in any kind (leading/trailing missing runs error); atomic failure. No polynomial kind (§10.6 stability note). | `reindex(...).interpolate()`/`ffill`/`bfill` fill grids by chaining calls, linear is positional, with `limit_direction='both'` extrapolation available; nothing stops bridging an arbitrarily large hole unless the caller remembers `limit`. | Interpolation is data invention and must be opt-in, gap-bounded, and fail loudly rather than partially — including for step/nearest/cubic kinds passed explicitly here. |
| Frequency inference | Explicit §10.4 exports only: a complete regular axis labels deterministically (`MS`/`YS-JAN`/`B`/`W-MON`/fixed units, matching pandas `inferred_freq` on the golden fixtures); irregular, gappy, or <3-point axes error `IRREGULAR_FREQUENCY`/`INSUFFICIENT_SAMPLES`, never a guessed label. The pre-existing epoch-ms exports still never infer bucket/step/window arguments. | pandas `DatetimeIndex.inferred_freq` returns the same labels on complete axes and `None` on irregular ones; `resample(freq=...)` then bridges/fills by caller-chosen rules. | Labelling only complete patterns (and erroring otherwise) keeps inference from silently re-interpreting gaps as missing grid points; resampling onto the inferred lattice makes any gap handling an explicit mode with the §8 atomic/gated rules. |
| Time zones / DST / holidays | Two named zones with embedded modern DST rules plus UTC/fixed offsets, eras 2007-2099 (New York) / 1996-2099 (London); unknown IANA names error. Monday-Friday business mask only, no holidays. | pandas/zoneinfo resolve every IANA zone from a tz database and `CustomBusinessDay` accepts holiday calendars/weekmasks. | No tz database is embedded (single-dependency budget, §10.4), so zones outside the supported set — and holiday calendars — are explicit caller filtering/error cases instead of silent approximations. |
| Leap seconds | `:60` in ISO text is an `INVALID_DATE_TIME` error; no smearing/clamping. | pandas' parser also rejects `:60` (verified); some time scales (TAI, leap-smearing services) assign it a distinct or smeared value. | The axis is POSIX epoch-ms, where a leap second has no distinct value; rejecting is the only deterministic finite-or-error option. |
| Output values | Guaranteed finite or the call errors (§9), with one documented exception: the rolling-origin backtest's MAPE aggregate is `NaN` (unavailable) when a scored actual is zero, because MAPE divides by the actual (§10.14); its fold values and MAE/RMSE still score. | NaN/∞ propagate through reductions, rolling, and resampling routinely. | JS callers receiving a bare `number` cannot distinguish a NaN result from a bug; finite-or-error is checkable at the boundary, and the backtest's single explicitly-marked unavailable aggregate keeps every fold rather than discarding the whole run. |
| Labelled results | Flat arrays aligned by deterministic index rules (§10); internal timestamps asserted in native tests. | Returns labelled `Series`/`DataFrame` carrying the index with every result. | The `wasm-bindgen` surface is deliberately flat typed arrays/strings with private internal types; alignment is contractual instead of carried. A future ticket may add a labelled export without changing these rules. |
| Multi-series operations (§10.5) | Opt-in flat-partition merge/join/concat/alignment with `inner`/`outer`/`left` row sets and an explicit `"error"`/`"drop_row"` missing policy; never a fill, never NaN. Existing exports stay strictly single-series. | pandas `merge`/`join`/`concat`/`reindex` align on the index and mark missing cells NaN (then `dropna`/fill as the caller chooses). | A NaN cell would break the finite-output guarantee and silently renumber downstream rows; error-or-drop keeps every returned value observed exact, and imputation composes upstream explicitly instead. |
| Summary `end_ms` naming | Legacy placeholder field = last sample (inclusive); documented, not renamed. | (No analogue; pandas windows/resample ends are exclusive labels.) | Renaming would break the scaffold API for cosmetics; the trap is documented here and in `placeholder_summary`'s docs instead. |
| Descriptive moments | Population (`ddof=0`, `bias=True`) is the default; sample (`ddof=1`) and `bias=False` variants are explicit (§10.8); constant series is a `ZeroVariance` error, `n=1` under `ddof=1` an `InsufficientSamples` error. | SciPy defaults are the same population moments, but constant/single inputs return NaN (verified); pandas `std`/`skew` use sample (`ddof=1`) variants. | Matching SciPy's *values* (defaults and options alike) while replacing its NaN sentinels with errors keeps the finite-output guarantee (§9) without changing any finite result. |
| Rolling std | Population std over the §7 time window; anchor-only window = 0. (Descriptive statistics expose `ddof=1` explicitly, §10.8; rolling windows stay population.) | pandas `rolling.std` defaults to sample `ddof=1` (NaN for one-observation windows). | Rolling windows must be defined on every trailing window the contract admits, including one-sample windows; the descriptive sample variant is a whole-series statistic with its own `n=1` error. |
| ACF lags/domain/options | Observation lags; `adjusted=False`/`fft=false` defaults with explicit `adjusted`/`fft`/`alpha`/`bartlett_confint` options (§10.8); `max_lag = 0 → [1.0]`; `max_lag >= n` errors. | statsmodels `acf` counts lags in observations (matching), defaults `adjusted=False` with an FFT path (same values), truncates `nlags >= n`, and returns NaN for a constant series (verified). | Options are passed through (§10.8); truncating or NaN-ing silently would hide a caller bug and break finite outputs, so the domain stays an error. |
| PACF method/domain | `ywadjusted` default (`ld`/`ols` explicit, §10.8; Levinson-Durbin on adjusted autocovariances); `max_lag = 0 → [1.0]`; `max_lag <= n/2` required; short/singular OLS designs error. | statsmodels `pacf` defaults to `ywadjusted` (matching) but coerces `nlags=0` to 1 and pseudo-inverts singular constant inputs to 0 (verified). | Keeping `ywadjusted` as the default makes Rust/statsmodels comparable by construction; explicit 0 and domain errors beat silent coercion. |
| ADF lag/regression selection | Explicit `max_lag` + `regression` remain the default (`autolag=""`); `"AIC"`/`"BIC"`/`"t-stat"` search and the inferred cap (`max_lag=0` in autolag modes) are explicit §10.9 options replicating statsmodels' two-stage search/rerun; the used lag is returned at flat index 5. | statsmodels `adfuller` defaults to `autolag="AIC"` over a Schwert-rule `maxlag` range, selecting the lag by information criterion. | The previously fixed explicit lag stays the default (byte-identical), while the reference's search is available as a stated option whose selected lag is always returned — never hidden inside the call. |
| ADF exog / MacKinnon handling | Optional flat `exog` (`n x n_exog`, row `t` on regression row `t`) appended after the deterministic regressors; MacKinnon p-values/critical values are the regression-only surfaces at the final sample size, unadjusted for exog/autolag (nominal with exog). | statsmodels 0.15 `adfuller` has no `exog` parameter (verified); where it exists in other libraries it is typically aligned to the regression sample, which shifts with the lag. | Exog is a documented extension beyond the pinned reference (§10.9), verified against an independent NumPy recomputation of the stated design; applying the no-exog MacKinnon surfaces unchanged mirrors statsmodels' own post-autolag handling and is labelled nominal rather than silently exact. |
| KPSS p-values / degenerate inputs | Table-1 interpolation clamped to `[0.01, 0.10]` returns the boundary value as a finite output; constant/exactly-affine series and zero long-run-variance estimates error. | statsmodels `kpss` returns the same clamped boundary values but warns (`InterpolationWarning`), and returns NaN statistics for constant inputs. | The boundary clamp is statsmodels' value without its warning side-channel (a JS caller cannot branch on a Python warning); NaN statistics become catchable errors per §9. |
| Phillips-Perron test | `phillips_perron_series` against pinned `arch` `PhillipsPerron`'s default Z-tau: constant/exactly-affine/degenerate inputs error (arch raises `InfeasibleTestException` or reports NaN), the Newey-West lag follows this contract's auto/legacy/explicit modes (arch defaults to Schwert), and only `trend` `"c"`/`"ct"` and Z-tau are exposed. | statsmodels 0.15 has no Phillips-Perron test (verified); `arch.unitroot.PhillipsPerron` implements Z-tau and Z-alpha for `"n"`/`"c"`/`"ct"`. | PP is verified against arch at the global tolerances; the unexposed variants are a deliberately smaller surface, not an unverified one. |
| Zivot-Andrews break candidates | Only candidates whose break leaves at least one regression row on each side are evaluated; a window with none is `NO_ADMISSIBLE_BREAK`. Rank-deficient designs and perfect fits are typed errors (`SINGULAR_DESIGN`/`ZERO_RESIDUAL_VARIANCE`), and the selected break is the earliest on exact t-statistic ties. | statsmodels rank-checks only its first candidate (raising there) and otherwise relies on Python negative slicing for early breaks, `inv` for later ones, and can report NaN/inf t-values; `argmin` keeps the earliest tie. | A structural break has to be interior to be estimated; silently evaluating a different design (negative slicing) or pseudo-inverting would hand the caller a number for a model they did not request. |
| Conditional heteroskedasticity (§10.17) | `arch_lm_test_series` reproduces statsmodels `het_arch` exactly (same default lag, auxiliary squared-lag regression, LM/F statistics) and errors instead of returning NaN; `garch_volatility_series` fits arch's constant-mean GARCH(1,1) Gaussian QMLE with `alpha + beta < 1` enforced by construction, arch's EWMA backcast, deterministic multi-start Nelder-Mead, and arch's four-parameter AIC/BIC; `gjr_garch_volatility_series` adds the GJR asymmetric term under arch's effective `alpha + gamma >= 0` constraint with the five-parameter AIC/BIC; `egarch_volatility_series` fits the log-variance EGARCH(1,1) with `0 <= beta < 1` enforced by construction, the same backcast and optimiser, and exact normal-expectation multi-step forecasts. | statsmodels `het_arch` returns NaN F statistics on degenerate designs; arch's default `rescale=True` reports the likelihood/criteria of the rescaled series (this contract always works on the input scale), its SLSQP can stop at an interior local optimum when the supremum is on the IGARCH boundary (or on EGARCH's `beta = 1` bound), and degenerate data yields NaN or an exception. | Parity is verified at the stated tolerances (ARCH-LM at the global golden tolerance; GARCH/GJR-GARCH/EGARCH parameters/likelihood 2%, variance path and forecasts 5%), with boundary optima documented rather than asserted, and every degenerate input mapped to a stable error. |
| ADF singular/perfect fits | `SingularDesign` / `ZeroResidualVariance` errors (rank cut-off relative to each column's scale). | statsmodels OLS falls back to a pseudo-inverse (`pinv`) and reports a statistic for singular/perfect-fit designs. | A pseudo-inverse t-statistic for an unidentifiable regression is not a meaningful number to hand a JS caller; an error is. |
| Seasonal decomposition edges | Without extrapolation, trend/resid omit the undefined edge indices (centred: `filter_len/2` start; one-sided §10.9: `filter_len-1` start); every output finite. With `extrapolate_trend`, edges are filled by statsmodels' least-squares lines (full-length trend/resid). | statsmodels `seasonal_decompose` reports NaN trend/resid at undefined edges (verified) and fills them only under `extrapolate_trend`. | Omitting undefined indices (with the documented start offset) preserves every defined statsmodels value exactly and invents none; filling is available only as the explicit §10.9 option, replicating statsmodels' segment fits (including its back-segment range). |
| Seasonal period/counting | `period` counts observations; at least two complete cycles required. `period=0` infers the period from the §10.4 frequency in the caller's `zone` (statsmodels `freq_to_period` table); an inferred yearly period of 1 fails the shared `period >= 2` domain. Centred two-sided filtering remains the default, one-sided an explicit §10.9 option. | statsmodels likewise counts observations and requires two cycles (matching), infers `period` from an index frequency when omitted, offers one-sided filters/`extrapolate_trend`, and decomposes trivially at period 1. | Inference stays opt-in via the documented sentinel + zone (never a silent reinterpretation of an explicit period), complete-pattern-only as in §10.4; period 1 has no seasonal content, so the existing domain error stands instead of a new degenerate path. |
| STL domain/work | `period >= 2` with two complete cycles, odd windows `>= 3` (trend/low-pass `> period`), and a deterministic LOESS visit budget (`MAX_STL_VISITS`) checked first; zero window/iteration sentinels select the statsmodels defaults. | statsmodels `STL` validates positivity/parity of period and windows but has no two-cycle check and no work budget, so a large period/window pair can run unbounded in one synchronous call. | The shared period domain keeps STL consistent with the classical decomposition, and the budget keeps the synchronous WASM call bounded; every in-domain result still matches statsmodels at the global tolerance. |
| STL smoother degrees/jumps | Fixed at statsmodels' defaults: degree 1 for the seasonal, trend and low-pass LOESS, jump 1 for all three. | statsmodels exposes `seasonal_deg`/`trend_deg`/`low_pass_deg` (0 or 1) and `seasonal_jump`/`trend_jump`/`low_pass_jump`. | The ticket's option surface is the windows, robust flag and iteration counts; degrees/jumps change the estimator shape rather than a default-preserving option, and jump 1 keeps the documented budget formula exact. |
| MSTL period list | Non-empty, strictly increasing and unique periods, each `>= 2`, with `n > 2 * max(period)`; violations are typed errors and the caller's order is the flat output order. | statsmodels `MSTL` sorts periods (pairing windows with them) and silently drops any period `>= n / 2` with a `UserWarning`. | Silent sorting would make the per-period flat layout depend on hidden normalisation, and dropping a requested component would return a shorter array than documented; rejecting keeps the layout exactly the caller's request. |
| MSTL windows/defaults | `iterate` `0` = 2 (forced to 1 for a single period, as statsmodels does), per-period seasonal defaults `7 + 4 * (i + 1)`, shared optional trend/low-pass windows, non-robust STL inner/outer `5/0`; zero sentinels select the reference defaults. | statsmodels MSTL defaults are the same (`iterate=2`, windows `7 + 4 * (i + 1)`, `STL.fit()` defaults) but its `stl_kwargs` also exposes robust fitting, degrees and jumps. | The shared trend/low-pass plus per-period seasonal surface covers the documented multi-seasonal use; the unexposed knobs are deliberately a smaller surface, not an unverified one. |
| MSTL work/parity | The summed per-period LOESS visits are checked against `MAX_STL_VISITS` before smoothing; golden fixtures match statsmodels 0.15 `MSTL` at the native 1e-8 rule (measured maxima over all MSTL cases: 1.205080e-11 absolute, 2.422475e-9 relative). | statsmodels has no work budget, so a large period/window/iteration product can run unbounded in one synchronous call. | The budget keeps the synchronous WASM call bounded while every in-domain result still matches the reference within the global tolerance. |

| Lag feature rows | Rows for `t < max_lag` are omitted (output is the complete `(n−max_lag) × max_lag` matrix); strictly past-only columns. | pandas `shift` keeps NaN rows for the incomplete prefix (verified convention). | NaN would break the finite-output guarantee (§9); omitting the prefix rows is the same information with a documented alignment (row 0 ↔ target `x_{max_lag}`). Past-only is stricter than a generic shifted frame, which will happily shift by 0 or −1 into leakage. |
| Rolling feature windows | §7 **time** windows reused by default (mean/std columns match the existing rolling exports exactly); the opt-in §10.7 `rolling_features_window_series` evaluates the same columns over emitted count windows. `slope` is OLS on timestamp-ms and `autocorr_lag1` falls back to defined `0.0` for < 2-sample/constant windows. | ML feature recipes usually use count-based `rolling(window=N)`; pandas slope/autocorr recipes NaN on short/constant windows. | The slope definition handles irregular spacing that an observation-index slope would silently misstate, whichever window kind supplies the slice. The `0.0` fallbacks are the documented feature definitions (§10.2), not sentinel NaNs. |
| Differencing alignment | `x_t − x_{t−lag}` returned for `t = lag..n−1` only (no NaN prefix). | pandas `diff` keeps NaN for the first `lag` rows. | Same finite-or-omit rule as lag features, with the leakage alignment documented in §10.2. |
| Dominant FFT | Raw periodogram power, period in observations, smallest-bin tie-break; constant series errors. | `numpy/scipy.fft.rfft` users must choose normalisation, DC handling, and argmax tie behaviour themselves; constant input gives an all-zero spectrum. | Fixing the scaling/bin/tie rules makes the flat output reproducible; an all-zero "dominant" bin would be a meaningless tie over every bin, so it errors like other zero-variance statistics. |
| Selection constant/perfect cases | Constant column/target = `ZeroVariance` error for every method; perfect correlation under `f_regression` = `NonFiniteResult` error. | SciPy `pearsonr`/`spearmanr` return NaN for constant input (verified); scikit-learn `f_regression(force_finite=True)` (the default) returns `F=0` for constant and `F=f64::MAX` for perfect correlation. | The finite-or-error contract (§9) replaces both NaN sentinels and force-finite caps uniformly, as with descriptive moments and ACF; on every non-degenerate input the scores match the libraries exactly. |
| MI jitter and duplicate radii | The `1e-10` jitter is reproduced exactly (legacy MT19937 polar Gaussian, seed 42, row-major then target draws) so jittered neighbour counts match scikit-learn; exact-duplicate joint points use the strict-`<` count definition (`n_x = 0` at radius 0). The optional discreteness modes follow scikit-learn's `discrete_mask` exactly (discrete sides are neither scaled nor jittered and consume no draws), use NumPy's reduction order for scaling on the continuous side (pairwise summation: `X[:, continuous_mask]` is an F-contiguous view, so every column reduces at unit stride, and the target is 1-D) so the Ross KD-tree radius boundaries agree, CD/DC are the Ross `_compute_mi_cd` estimator, and DD is `mutual_info_score`. | scikit-learn adds the same jitter from its `RandomState` and counts via KD-tree `nextafter(radius, 0)` queries (whose radius-0 edge is implementation-defined); its discrete modes are `mutual_info_regression(discrete_features=True)` / `mutual_info_classif`. | Matches scikit-learn to 1e-8 on the golden real series, where the jitter alone moves MI by ~1e-2 on quantised data; the strict-count definition only differs at exact triple-duplicate points, where the KD-tree edge has no stable mathematical meaning. The discrete modes are verified against scikit-learn on the AirPassengers lag matrix (classification and regression forms) within the global 1e-8 tolerance. |
| Selection ranking ties | Criterion-descending, exact ties to the lower feature index (documented, deterministic); top-k is the ranking prefix, and the optional support mask is that prefix filtered by the threshold (threshold first, then `k`), so it is never a truncation inconsistent with the ranking. | scikit-learn `SelectKBest` picks top-k via `argpartition`, whose tie handling is unspecified (verified behaviour varies with k/ordering), ranks signed scores, and has no threshold option (a caller filters `scores_` afterwards). | A flat WASM ranking must be reproducible call-to-call; deterministic index tie-breaking is the only stable contract. For non-negative criteria (F/MI) it agrees with SelectKBest whenever there is no exact tie at the cut; for Pearson/Spearman it orders the absolute score where SelectKBest orders the signed score, so the two subsets can differ when a correlation crossing the cut is negative. `k > n_features` clamps exactly like SelectKBest's `[-k:]`, while `k = 0` is the explicit empty mask. |
| Recursive feature elimination | OLS with intercept by Householder QR; the smallest absolute coefficient is eliminated per round, exact ties to the lower index; constant column/target and `rows <= n_features` error; `k` clamps to `0..=n_features` (`0` eliminates all) and an omitted `k` ranks the full order to one feature. | scikit-learn `RFE(LinearRegression(), step=1)` fits by SVD least squares (so an underdetermined matrix still "works"), rejects `k = 0`, warns and keeps all features for `k > n_features`, and fits constant inputs (zero coefficients). | The elimination definition and `ranking_`/`support_` are identical on every well-posed golden case (verified exactly); the contract's finite-or-error rule replaces the constant-input fit, and the row domain refuses the underdetermined pseudo-inverse fit that has no residual degrees of freedom. `k = 0`/`k > n` clamping follows the existing `feature_selection_series` option convention. |
| Lag/lead selection (§10.11) | Lags and leads are separate explicit lists in one opt-in export; lead columns read after the row target and are labelled leakage-prone; the default lag matrix never contains them. Zero/current offsets are not selectable. | pandas `shift(-k)` frames happily mix leads into a feature matrix with no marking. | Future reads are legitimate only when labelled as such at the boundary; keeping them out of the default matrix makes the leak-free pairing the path of least resistance. |
| Calendar features (§10.11) | Zone-local integer fields (Monday = 0 weekday, pandas spelling) plus cyclic sin/cos of the *integer* fields; timezone always explicit (§10.4 set). | pandas `.dt` accessors expose the same fields; typical recipes build fractional cyclic encodings from continuous time. | Integer-field cyclic encodings are the documented, reproducible definition here (no hidden fractional interpolation); fractional variants remain a caller-side composition from the raw fields. |
| Scaling / one-hot fit semantics (§10.11) | Two-matrix calls: parameters/categories come only from the stated fit (training) matrix; parameters are not returned (re-pass the fit matrix); unseen one-hot categories error. Constant columns follow scikit-learn's scale-1 handling. | scikit-learn `fit`/`transform` objects persist parameters across calls and `OneHotEncoder(handle_unknown="ignore")` emits all-zero rows. | The flat stateless boundary cannot carry a fitted object; stating the fit slice per call is the leak-free contract, and an unseen-category error beats a silently empty encoding. |
| Selected rolling columns (§10.11) | Caller picks any ordered subset of the seven documented statistics per call (time or count windows); only selected statistics are evaluated. | pandas rolling computes one aggregate per call/attribute access, in whatever order the caller writes. | One call returning the caller's exact column set (subset and order) matches recipe-style feature matrices without computing/discarding the rest; values are the fixed exports' columns verbatim. |
| Welch/spectrogram segment domain (§10.11) | `nperseg > n`, `nperseg < 2`, and `noverlap >= nperseg` error; six periodic windows; `nfft = nperseg` and constant detrend fixed. | SciPy truncates `nperseg` to the signal length with a warning, accepts `nperseg = 1`, zero-pads via `nfft`, and exposes ~20 windows plus detrend options. | Silent truncation/zero-padding would change the frequency grid the caller asked for; fixing the remaining choices keeps the PSD scaling convention (§10.11) the only moving part, verified against SciPy at the same pinned options. |

| Smoother optimisation | Deterministic multi-start Nelder-Mead over the smoothing parameters only, from fixed heuristic initial states (SES level `y_0`; Holt OLS-on-first-10 state; Holt-Winters two-period-means state), minimising SSE over the documented metric window. | statsmodels `ExponentialSmoothing.fit(optimized=True)` uses L-BFGS-B, by default jointly over smoothers *and* estimated initial states/level/seasonals (`initialization_method="estimated"`), or smoothers only with its heuristic/known initialisation. | Different search + different (fixed) initial states cannot reproduce statsmodels' parameters exactly, and Nelder-Mead has no global guarantee; the contract therefore verifies by metrics/forecast closeness (per-case 6%/15% relative tolerances against the heuristic-init fit, measured ≤3.6% forecast deviation on the golden series — §10.3), not exact parity. |
| Theta method (§10.3) | Explicit `deseasonalize` flag (no ACF seasonality test), fixed Theta(2), SES `alpha` by deterministic multi-start Nelder-Mead with initial level `y_0`, constant series error `ZeroVariance`, and training metrics from the re-seasonalised SES one-step fitted values. | statsmodels `ThetaModel` runs a period-ACF seasonality test by default (`use_test=True`), estimates `alpha` with L-BFGS-B, and exposes no training fitted values (a constant series fits with an arbitrary `alpha`). | The explicit flag makes deseasonalisation caller-controlled and reproducible; the documented fitted window and the constant-series error keep the metrics finite and comparable to the other §10.3 exports, verified against `ThetaModel` at per-case relative tolerances (1e-4/1e-3). |
| Holt-Winters initial seasonals | One seasonal index per phase from the first period only, detrended by the two-period-means trend line. | statsmodels' heuristic averages detrended values over up to five cycles under a centred moving average; its estimated init fits them jointly. | The two-period rule is the documented Hyndman "simple" initialisation, needs only the contract's two-cycle domain, and is reproducible without a centred-MA edge policy; on long training slices the first-cycle indices wash out within a few periods. |
| Smoother metric windows | SES/Holt metrics start at `t = 1` (the `t = 0` fitted value is the initial state itself); Holt-Winters starts at `t = 0`; AR/seasonal-naive at their first predictable index. | statsmodels returns a length-`n` `fittedvalues` array (including an initial-state fitted value at `t = 0`, and for ARIMA Kalman-smoothed early values) whose naive all-rows metrics include those convention-dependent edges. | A metric window must be a documented set of one-step errors; including a trivially-zero SES first error (or an ARIMA diffuse-init residual) would make MAE/RMSE incomparable across models. Windows are per-model constants of the contract (§10.3). |
| AR estimation | Conditional OLS on `[1, lags]` (statsmodels `AutoReg`'s estimator), Householder QR, perfect fits accepted, singular designs error. (The legacy `ar_forecast_series` and the §10.13 `ar_exog_forecast_series` estimator; the §10.13 ARIMA export is the separate CSS row below.) | statsmodels `ARIMA(p, 0, 0, trend="c")` maximises the Kalman-filter likelihood with diffuse initialisation over all observations, and its OLS/pinv fallbacks report statistics for singular designs. | Conditional OLS is a closed-form, exactly reproducible estimator — the same one verified at 1e-6 against `AutoReg` — while ARIMA-MLE parity is only metric-level (train RMSE within 0.2% on the golden splits, forecasts up to 7.8% apart at horizon 24; §10.3). A pseudo-inverse AR fit for collinear lags would be a meaningless forecast handed to JS. |
| ARIMA/SARIMA estimation (§10.13) | Conditional sum of squares on the differenced series (zero initial residuals before the scored window), deterministic multi-start Nelder-Mead over partial-autocorrelation coordinates (stationarity/invertibility by construction) with the intercept/exog coefficients profiled by exact least squares at every evaluation; perfect fits error `ZeroResidualVariance`, all-starts-failed errors `NonFiniteResult`. Intercept exactly when nothing is differenced (the `ARIMA` default trend rule). | statsmodels `SARIMAX`/`ARIMA` maximise the diffuse-Kalman statespace likelihood over all observations with L-BFGS-B over covariance-transformed parameters. | Exact MLE parity would require a Kalman-filter optimiser (the ETS/state-space blocker below); CSS is the classical bounded alternative whose forecasts/metrics are verified against the MLE by per-case tolerances (measured ≤7.7% over the golden airline/ARMA/exog cases, §10.13), and whose every step is deterministic and budget-bounded before it runs. |
| Exogenous regressors in forecasts (§10.13) | One flat layout for both matrices: training `exog` is `n x n_exog` row-major (one row per sample, the §10.9 ADF plumbing), `future_exog` is `horizon x n_exog` and *required* whenever `n_exog > 0` (a shape error otherwise — never a silent zero-fill). In `arima_forecast_series` exog enters inside the differencing, `Δ(y − X·beta)` (the `SARIMAX` formulation); in `ar_exog_forecast_series`/`ar_direct_forecast_series` the row at the target time enters the level regression (the `AutoReg` alignment). | statsmodels aligns `exog` rows to the endog index and, for forecast steps, demands future exog from the caller (`SARIMAX.forecast(exog=...)` errors without it) — matching here; `AutoReg` exog is likewise aligned to the target row. | The two alignments differ (differenced vs level exog) because the two references define them differently; both are stated per export in §10.13 instead of being silently unified. Direct-AR target-time exog is the standard direct-method formulation (no single statsmodels class — verified against independent NumPy OLS). |
| Prediction intervals (§10.13) | Psi-weight prediction intervals `forecast ± z_{1-alpha/2}·sqrt(sigma²·Σ psi²)` (integrated-model psi weights; unbiased CSS/OLS `sigma²`; parameter uncertainty excluded), offered only on the §10.13 AR/ARIMA-family exports (`alpha = 0` = none); direct-AR intervals use each step model's residual sd. Finite-or-error throughout. | `SARIMAX.get_forecast().conf_int()` uses the statespace prediction covariance at the MLE (also conditional on the parameters); AutoReg/direct methods have no directly comparable interval. | The psi-weight formula is the exact conditional forecast-error variance of the fitted model class, so intervals are comparable where a reference exists (golden airline/ARMA/exog cases, half-width tolerance §10.13); excluding parameter uncertainty matches the reference conditioning and is stated, not hidden. Legacy §10.3 layouts are unchanged (no intervals) to keep their bytes stable. |
| Direct multi-step strategy (§10.13) | `ar_direct_forecast_series` fits one OLS model per horizon step and never feeds predictions back; metrics are the `h = 1` model's. | No direct-method export in statsmodels 0.15's ARIMA/AutoReg surface (the direct/recursive choice is a modelling decision usually made caller-side). | Recursive iteration compounds one-step errors and can drift off the direct models' error profile; offering the strategy as its own export (with per-step residual intervals) makes the choice explicit at the boundary instead of a caller-side loop over one-step fits. |
| Residual diagnostics edges (§10.13) | `model_df >= max_lag` errors `InvalidModelDf`; constant residuals error `ZeroVariance`; `max_lag >= n` errors `LagTooLarge`. | `acorr_ljungbox` returns a NaN p-value at `df <= 0` and `acf` NaNs on constant input. | Same finite-or-error replacement as the ACF/PACF rows: every defined value matches statsmodels exactly (golden-verified), only the NaN sentinels become catchable errors. |
| ETSModel selection / VARMAX / multivariate state-space | `ets_forecast_series` ships ETSModel selection over the documented grid (heuristic initial states, multi-start Nelder-Mead from the state-space core's bounded optimiser, AIC/AICc/BIC, delta-method intervals for non-exact models; §10.13). VAR(p) itself ships as the §10.15 exports (equation-wise OLS, criteria-based order selection, forecasts, orthogonalised IRF/FEVDs), VECM fitting/forecasting ships as the §10.19 exports (cointegration rank test from §10.18, two-step reduced-rank estimator, level forecast recursion), univariate `UnobservedComponents` fitting ships as the §10.16 export (exact diffuse Kalman MLE), and VARMAX(p, q) fitting/forecasting ships as the §10.20 exports (multivariate Kalman MLE with a spectral-radius stationarity retraction, Cholesky covariance parameterisation, optional exog path and prediction intervals). Structural VARs remain researched follow-ons. | statsmodels fits all of these by statespace MLE with L-BFGS-B; for ETS the parity is by the documented per-case tolerances (selection exact, forecasts/criteria/interval half-widths bounded), VAR and VECM are verified at the global golden tolerance, VARMAX at its documented per-metric relative tolerances (§10.20), and the structural model at its documented per-case tolerances. | Shipping a half-verified multivariate state-space surface would break the crate's verified-parity rule; the ETS, VAR(p), VECM, VARMAX and univariate structural slices are complete, and the remaining structural-VAR follow-on stays explicit rather than silently approximated. |
| Unobserved components (§10.16) | Exact diffuse Kalman MLE with deterministic multi-start Nelder-Mead over log variances, cycle frequency/damping and stationary AR partial autocorrelations; statsmodels' parameter menu/state order and its exact-diffuse `df_model` criteria convention; the cycle frequency is bounded below by `2 pi / n` (period at most the sample); an unresolved diffuse block errors `NON_FINITE_RESULT`; constant/too-short/non-finite/bad-name inputs error with stable codes. | statsmodels `UnobservedComponents(...).fit(use_exact_diffuse=True)` by L-BFGS-B from heuristic start parameters (approximate diffuse by default; cycle frequency bound `(0, pi)`), whose start parameters can be NaN for degenerate AR fits and whose degenerate fits return NaN or raise. | Same structural model and exact diffuse likelihood, but a bounded deterministic optimiser instead of L-BFGS-B (documented per-case tolerances: forecasts 6%, interval half-widths 15%, log-likelihood/AIC/BIC 1e-3 relative); boundary variances are reported for inspection but are not part of the acceptance parity. |
| VAR estimation and selection (§10.15) | Equation-wise OLS (Householder QR) on `[1, exog, lags]` with the intercept always present; order selection by AIC/BIC/HQIC/FPE over a common target window for `p = 1..=maxlags` using statsmodels' exact criteria formulas; singular design/covariance error instead of pseudo-inverse/NaN. Forecasts consume an explicit future-exog path; orthogonalised IRFs/FEVDs use the lower Cholesky factor in the given variable order (no reordering). | statsmodels `VAR(endog, exog).fit(p)` solves by SVD least squares (`rcond=1e-15`, falling back to a pseudo-inverse) and `select_order` includes `p = 0` when a trend/exog is present (returning NaN criteria when a candidate has no residual degrees of freedom); `forecast` takes caller future exog; `irf`/`fevd` default to Cholesky and allow reordering. | The estimator is the same least-squares problem: QR with explicit singular errors replaces the pseudo-inverse/NaN path, and starting selection at `p = 1` matches this API's `order >= 1` domain. Golden cases match statsmodels at the global tolerance for params/residuals/covariance/criteria/forecasts/IRFs/FEVDs, and selected orders exactly. |
| VECM estimation and criteria (§10.19) | Two-step reduced-rank ML exactly as statsmodels `_estimate_vecm_ml` (auxiliary OLS, moment matrices, generalized eigenproblem through a symmetric Cholesky reduction, `beta[:r] = I` normalisation, `alpha`/`Gamma`/`sigma_u` by OLS); `coint_rank` restricted to `0..=n_series`; deterministic menu is the statsmodels string set without `seasons`/`exog_coint`; AIC/BIC/HQIC defined from the VECM likelihood and the reduced-rank free-parameter count; singular designs/covariances error instead of `LinAlgError`/NaN. | statsmodels `VECM(deterministic=...)` uses the same estimator but exposes no information criteria; it accepts `seasons`/`exog_coint` arrays and raises `LinAlgError` for singular auxiliary systems; `predict` continues the deterministic terms and requires future exog. | The estimator is the same; the criteria are the documented extension of the §10.15 formulas (statsmodels has none for VECM), the deterministic surface is the documented subset, and finite-or-error replaces the linear-algebra exceptions. Golden cases match statsmodels for alpha/beta/gamma/sigma_u and the forecasts at the global tolerance, and the criteria are derived from its likelihood. |
| VARMAX estimation (§10.20) | Stationary VARMAX(p, q) by exact multivariate Kalman-filter MLE; the two-step OLS start, then deterministic multi-start BFGS; AR/MA kept stationary/invertible by a spectral-radius retraction, `Sigma = L L'` with a positive Cholesky diagonal; standard errors from the observed-information Hessian; a fit on the stationarity boundary errors `NON_STATIONARY_SYSTEM`; `p >= 1` only; singular covariances/non-finite likelihoods error instead of NaN. | statsmodels `VARMAX` uses L-BFGS-B on the Ansley-Kohn PACF transform, reports OPG standard errors by default, supports `p = 0`, and its optimiser can stop at a local optimum of the (multi-modal) VARMA likelihood. | The model, likelihood and criteria are identical (the likelihood matches statsmodels at fixed parameters to 1e-9); the optimiser, the stationarity transform and the standard-error estimator differ, so parity is asserted at the per-metric relative tolerances of §10.20 rather than the global golden tolerance. A boundary fit and a NaN standard error become catchable errors. |
| Forecast MAPE at zero actuals | A zero actual anywhere in a forecast's metric window errors the whole call (`ZeroActualValue`); the rolling-origin backtest (§10.14) is the documented exception, returning `NaN` for its MAPE aggregate while MAE/RMSE still score. | Library MAPE recipes divide by the actual and produce `inf`/`NaN` terms that then poison the mean silently. | Finite-or-error for single-model forecast metrics: a MAPE undefined at one index is an error the caller can catch, not a sentinel in a flat array. The backtest is an evaluation surface whose MAPE is an optional aggregate beside always-defined MAE/RMSE, so it marks the one unavailable slot explicitly instead of discarding every fold. |
| Damped trend / Box-Cox / scaling / auto-selection (forecasts) | Offered only through the §10.12 `*_forecast_options_series` exports (damped `phi` in statsmodels' `[0.8, 0.995]` bounds, log/Box-Cox with caller or MLE-estimated `lambda`, fit-on-train detrend/deseasonalise/scale, `AIC`/`BIC` AR-order and seasonal-period searches); the §10.3 exports stay undamped, raw-scale, and fixed-order/period. | statsmodels exposes `damped_trend`, `use_boxcox` (`True`/float; no `"log"` spelling in 0.15), and `AutoReg` information criteria. | Preprocessing/selection inside a forecast is exactly where leakage and back-transform mistakes hide, so the options are separate exports with the composition, budgets, and raw-scale metrics pinned in §10.12 (optimisation stays multi-start Nelder-Mead, so smoother parity remains tolerance-based; AR selection mirrors `AutoReg`'s own-window criteria exactly on the common pre-scale SSR — so internal scaling cannot change the selected order — not an ADF-style common sample). |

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
  partial_autocorrelation_series, granger_causality_series,
  seasonal_decompose_series, stl_decompose_series, mstl_decompose_series,
  upsample_series_linear, rolling_mean_series, descriptive_stats_series,
  lag_features_series, rolling_features_series, differenced_series,
  dominant_fft_series, feature_selection_series,
  seasonal_naive_forecast_series, simple_exponential_smoothing_forecast_series,
  holt_forecast_series, holt_winters_forecast_series, ar_forecast_series,
  theta_forecast_series,
} = require("../pkg/time_series_wasm_v3.js");

const ts = [0n, 1000n, 2000n];
const vs = [1.0, 2.0, 3.0];
downsample_series(ts, vs, 0n, 3000n, 1000n, "mean");        // [1, 2, 3]
rolling_mean_series(ts, vs, 2000n);                          // [1, 1.5, 2.5]
upsample_series_linear(ts, vs, 0n, 2001n, 1000n, 2000n);     // [1, 2, 3] (explicit)
upsample_series_linear([0n, 2000n], [1.0, 3.0], 0n, 2001n, 1000n, 1000n);
// throws: 2000 ms gap > max_gap_ms 1000 (refuses to bridge it)
impute_series(ts, [1.0, NaN, 3.0], "forward_fill");       // [1, 1, 3] (NaN = missing, §10.6 only)
interpolate_series(ts, [1.0, NaN, 3.0], "cubic_spline", 2000n); // not-a-knot over observed
upsample_series([0n, 2000n], [1.0, 3.0], 0n, 2001n, 1000n, 2000n, "nearest"); // [1, 1, 3] (tie -> earlier)
descriptive_stats_series(ts, vs, 0, false);                // [3, 6, 1, 3, 2, std, 0, kurt] (defaults, §10.8)
autocorrelation_series(ts, vs, 1, false, false, 0, true);  // [1, 0] for [1, 2, 3] (defaults, §10.8)
partial_autocorrelation_series(ts, vs, 1, "ywadjusted", 0); // [1, 0] (defaults, §10.8)
augmented_dickey_fuller_series(ts, vs, 0, "c", "", [], 0);   // throws: lag domain
kpss_test_series(ts, vs, "c", "", 0);                         // [stat, p, lags, crit...] (§10.9)
phillips_perron_series(ts, vs, "c", "", 0);                  // [stat, p, lags, crit...] (§10.9)
zivot_andrews_test_series(ts, vs, 1, "c", "", 0.15);        // throws: no admissible break on 3 points (§10.9)
seasonal_decompose_series(ts, vs, 2, "additive", true, "0", "UTC"); // throws: < 2 cycles
stl_decompose_series(ts, vs, 2, 0, 0, 0, false, 0, 0);       // [seasonal(3), trend(3), resid(3)] (§10.9)
mstl_decompose_series(ts, vs, [2], [], 0, 0, 0, 0, 0);        // throws: n <= 2 * max(period) (§10.9)
lag_features_series(ts, vs, 1);                              // [1, 2] (past-only rows)
differenced_series(ts, vs, 1);                               // [1, 1]
rolling_features_series(ts, vs, 2000n);                      // 3 rows x 7 cols (§10.2)
dominant_fft_series(ts, vs);                                 // [period 3, power 3, bin 1, freq 1/3]
feature_selection_series([1, 2, 3, 4], [1, 2, 3, 4], 1, "pearson"); // [1, ranking 0]
seasonal_naive_forecast_series(ts, vs, 2, 2);          // [2, 3, mae, rmse, mape] (period 2)
simple_exponential_smoothing_forecast_series(ts, vs, 2); // [level, level, mae, rmse, mape]
holt_forecast_series(ts, vs, 2);                        // [4, 5, ~0, ~0, ~0] on [1, 2, 3]
infer_frequency_series(ts3, "UTC");              // "s" on a 1000 ms cadence (§10.4)
// Holt-Winters, Theta (deseasonalising), AR(p) and Granger need longer
// series, so those are called on longer series in the runnable example:
// holt_winters_forecast_series(ts16, vs16, 4, 2, "additive"),
// theta_forecast_series(ts16, vs16, 4, 2, true),
// ar_forecast_series(ts10, vs10, 2, 2), each returning
// [forecasts (horizon), mae, rmse, mape], and
// granger_causality_series(ts10, vs10, candidate10, 2), returning
// [lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p,
//  params_f, params_f_p] per lag (§10.9).
```

The full runnable example (`examples/node_placeholder.cjs`) calls
every export, including the analytics functions above on series
where they are defined.

## 13. Conformance for follow-up pillars

Future analytics built on this crate must:

1. Reuse `validate_series`/`validate_window` (or their deliberate
   successors) — no ad-hoc re-validation or NaN skipping in new code;
   sorting/deduplication/multi-series handling belongs only to the
   explicit §10.5 exports, never inside a strict export.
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
