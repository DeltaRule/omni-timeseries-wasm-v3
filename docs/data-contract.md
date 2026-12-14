# Core time-series data contract

This document is the normative data contract for `time-series-wasm-v3`.
Every exported function — the original placeholder exports, the
contract primitives (`largest_gap_ms`, `count_gaps_over_ms`,
`rolling_mean_series`, `downsample_series`, `upsample_series_linear`),
and the analytics exports (descriptive statistics, rolling std,
ACF/PACF, ADF, seasonal decomposition; §10.1) — implements exactly
the rules below, on the same validation instead of inventing its own. The
rules are implemented in `src/lib.rs` (canonical validation in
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
catchable error rather than a memory abort (see §9).

## 3. Validation order and errors

Validation is deterministic. When several problems exist at once, the
first stage in this order determines the error:

1. **Series structure** — length mismatch, then empty input, then
   timestamp order (duplicate vs unsorted, §4), then finite values.
2. **Scalar parameters** — window bounds, bucket width, grid step,
   `max_gap_ms`, rolling window, gap threshold, aggregation string,
   lag/period counts, ADF regression string, seasonal model string.
3. **Per-window/range computation** — empty bucket/window, grid point
   out of range, gap too large to bridge, arithmetic overflow,
   non-finite result.

All failures are returned as `Result::Err` at the WASM boundary
(a catchable JS throw carrying a message with the offending index or
bounds), never as a panic/abort and never as a sentinel value such as
NaN. Internal types (`SeriesError`, `Aggregation`, `ResampledSeries`,
…) stay private and never appear in the generated `.d.ts`.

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
  or no output. Cost is O(log n) search plus the total window sizes —
  correctness and determinism over streaming cleverness for this core
  primitive.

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
- **PACF** is statsmodels' default `ywadjusted` (Levinson-Durbin on
  the adjusted autocovariances, equal to its Yule-Walker solver).
  `max_lag = 0` returns `[1.0]` (statsmodels coerces `nlags=0` to 1;
  this contract does not), otherwise `max_lag <= n/2`, statsmodels'
  domain.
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
  rejected.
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
  `trend · seasonal · resid` (multiplicative).

Resampling wrappers return values only, because bucket/grid
timestamps are deterministic functions of the arguments (§7/§8
alignment column) and the flat WASM surface keeps internal types
private; the internal `ResampledSeries` carries both arrays and is
asserted directly in the native tests.

## 11. Research note: deviations from pandas / statsmodels

Checked against the pinned verification environment (pandas 2.3.1,
statsmodels 0.14.5) during this ticket. The deviations are deliberate:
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
