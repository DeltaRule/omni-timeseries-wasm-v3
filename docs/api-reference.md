# Exported API reference

Complete reference for every function exported from
`time-series-wasm-v3` (`src/lib.rs` re-exporting the `src/ffi.rs`
`#[wasm_bindgen]` surface over the internal `src/*.rs` modules).
Normative rules live in [`docs/data-contract.md`](data-contract.md);
this document is the per-function map onto that contract, the Python
libraries each export is verified against, and the measured parity
results in [`docs/parity-report.md`](parity-report.md) (generated;
see [`docs/verification-harness.md`](verification-harness.md)).
`README.md` summarises this document; if the two ever disagree, the
data contract wins and this file is the next authority.

## 1. Global input contract (all exports)

| Input | Rust | JS / WASM | Unit / meaning |
| --- | --- | --- | --- |
| Timestamps | `&[i64]` | `BigInt64Array \| bigint[]` | UTC epoch **milliseconds**. Plain JS `number`s throw before entering WASM (epoch-ms exceeds the exactly-representable integer range of `number`). Negative (pre-1970) values are valid. |
| Values | `&[f64]` (`Vec<f64>` for `placeholder_mean` only) | `Float64Array \| number[]` | The series' own unit (passengers, ppm, sunspots, …). Must be finite; NaN is an error there, never a missing-sample marker — except the opt-in §2.9 exports, where NaN alone marks missing (`±∞` still errors). |
| Window/bucket/grid bounds, durations | `i64` (`bigint` in JS) | `bigint` | Epoch-ms bounds, or a **duration in ms** (`window_ms`, `bucket_ms`, `grid_step_ms`, `max_gap_ms`, `threshold_ms`). |
| Counts (lags, periods, orders, horizons, features) | `u32` (`number` in JS) | `number` | **Observations/steps**, never milliseconds (analytics/features/prediction). |
| Options | `&str` | `string` | Trimmed, case-sensitive; no empty-string default except `placeholder_summary` (`""` = `"summary"`). |
| Zone / ISO text (§2.7 only) | `&str` | `string` | `zone`: trimmed, case-sensitive, supported set only (§2.7); ISO text: the documented subset parsed to epoch-ms (§2.7). The pre-existing exports (§§2.1–2.6) take neither. |

Rules that apply to every export (contract §§1–9):

- **Shape:** a series is two flat, equal-length arrays. Empty series,
  length mismatch, duplicate timestamps, decreasing timestamps, and
  non-finite values are distinct catchable errors — never panics,
  never NaN/∞ sentinels. Validation order is deterministic: series
  structure, then scalar parameters (windows, strings, lags, shape),
  then per-window computation. A single point is valid unless the
  operation needs an interval/lag.
- **Windows:** half-open `[start_ms, end_ms)` (inclusive start,
  exclusive end) everywhere a window partitions time. The one
  exception is trailing rolling windows anchored at a sample:
  `(t - window_ms, t]` (open lower bound, anchor included).
  `start_ms >= end_ms` is always an error.
- **Gaps:** missing samples are gaps (absent timestamps), reported by
  `largest_gap_ms` / `count_gaps_over_ms` (strict `gap > threshold`)
  and never filled. Downsampling errors atomically on any empty
  bucket; interpolating across a gap larger than `max_gap_ms` errors;
  nothing extrapolates. Observation-order statistics (lags, periods,
  FFT, forecasts) operate on the rows as given and neither detect nor
  bridge gaps internally. The regular-grid assumption those exports
  rely on is made explicit only by the separate §2.7 calendar
  exports: `has_regular_grid_series` is the gate and
  `resample_onto_inferred_grid_series` the explicit remedy — the
  observation-order exports themselves keep their signatures and
  behaviour unchanged (contract §10.4).
- **Outputs:** flat arrays/strings/numbers only (internal types stay
  private). Every float output is finite or the whole call errors
  atomically. Resampled/forecast timestamps are **not** returned by
  the resampling/forecast exports: bucket/grid/forecast alignment is
  a deterministic function of the arguments (see per-export rows), so
  JS callers reconstruct it. The one timestamp-returning calendar
  export is `business_day_grid_series` (§2.7), whose zone-local
  midnights are the output itself (`BigInt64Array`).
- **Size caps (checked before allocating):** 1,000,000 resampled
  points (`MAX_RESAMPLED_POINTS`), design entries
  (`MAX_DESIGN_ENTRIES`), feature entries (`MAX_FEATURE_ENTRIES`),
  and forecast points (`MAX_FORECAST_POINTS`).
- **Work budgets (checked before heavy compute):** the super-linear
  exports are additionally bounded by deterministic work budgets
  that fail with `TooMuchWork` (see §2.6): dominant FFT input size,
  total trailing-rolling window samples (mean/std/features),
  autocorrelation pair visits (direct, or FFT-based above the
  budget), PACF Levinson visits, seasonal filter visits,
  ADF/AR QR + prediction work (plus any Box-Cox estimate visits),
  mutual-information pair visits, smoother-fit objective visits, and
  seasonal-naive period-search pipeline/fit visits. WASM calls are
  synchronous and uncancellable, so every budget is checked from shape/window
  counts *before* the computation it bounds.

### 1.1 Stable machine-readable error codes

Every fallible export throws a catchable JS **string** of the form

```text
[<CODE>] <human message>
```

`<CODE>` is a stable, machine-readable identifier with exactly one
code per internal `SeriesError` variant (the single source is the
`code()` method in `src/error.rs`; the table below is its documentation).
Codes are never changed or reused for a different meaning, so JS
callers can branch programmatically on the code — retryable
budget/limit failures (reduce or split the input, then retry) versus
fixable input failures (correct the input or parameters; do not retry
unchanged) versus data-domain failures (the statistic is undefined for
this data; pick different data or a different model) — instead of
substring-matching prose sentences. Parse it with
`/^\[([A-Z_]+)\] /` (see `extractErrorCode` in `demo/demo.js` and
`errorCodeOf` in `examples/node_placeholder.cjs`).

The human message after the prefix is the pre-existing `Display` text
**verbatim**, so existing substring/`RegExp` matching on the message
(and golden `expect_error` substrings) keeps working unchanged. A
documented string prefix was chosen over a `js_sys::Error` carrying a
`code` property because it keeps the thrown value a plain string (the
shape existing JS callers already catch and stringify) and needs no
`js-sys` runtime dependency — `wasm-bindgen` remains the only runtime
dependency. Native Rust callers still see the bare `Display` message;
the prefix exists only at the JS boundary (`to_js_value`).

| `SeriesError` variant | Code | Meaning | Remediation / branching |
| --- | --- | --- | --- |
| `EmptyInput` | `EMPTY_INPUT` | Empty series/input slice. | Fixable input: supply at least one sample; do not retry unchanged. |
| `LengthMismatch` | `LENGTH_MISMATCH` | Timestamps and values have different lengths. | Fixable input: pass equal-length arrays. |
| `NonFiniteValue` | `NON_FINITE_VALUE` | A value is NaN or infinite (index in message). | Fixable input: replace non-finite values upstream; NaN is never a missing marker. |
| `NonFiniteResult` | `NON_FINITE_RESULT` | A computed result overflowed to a non-finite value. | Data-domain: rescale/split the data upstream; never returned as a value. |
| `DuplicateTimestamp` | `DUPLICATE_TIMESTAMP` | A timestamp repeats its predecessor. | Fixable input: deduplicate explicitly upstream (never averaged/kept silently). |
| `UnsortedTimestamp` | `UNSORTED_TIMESTAMP` | A timestamp decreases. | Fixable input: sort explicitly upstream. |
| `UnknownOption` | `UNKNOWN_OPTION` | Placeholder-summary option string not recognised. | Fixable input: pass `""`, `"summary"`, or `"mean"` (trimmed, case-sensitive). |
| `UnknownAggregation` | `UNKNOWN_AGGREGATION` | Downsample aggregation string not recognised. | Fixable input: pass `"mean"`, `"sum"`, `"min"`, `"max"`, or `"count"`. |
| `InvalidWindow` | `INVALID_WINDOW` | Half-open window with `start_ms >= end_ms`. | Fixable input: pass `start_ms < end_ms`. |
| `InvalidBucketWidth` | `INVALID_BUCKET_WIDTH` | Downsample bucket width ≤ 0. | Fixable input: pass a positive `bucket_ms`. |
| `InvalidStep` | `INVALID_STEP` | Upsample grid step ≤ 0. | Fixable input: pass a positive `grid_step_ms`. |
| `InvalidFoldStep` | `INVALID_FOLD_STEP` | Rolling-origin backtest `step` is zero. | Fixable input: pass `step >= 1` (origin spacing in observations). |
| `InvalidMaxGap` | `INVALID_MAX_GAP` | Upsample `max_gap_ms < 0`. | Fixable input: pass `max_gap_ms >= 0`. |
| `InvalidRollingWindow` | `INVALID_ROLLING_WINDOW` | Rolling window ≤ 0. | Fixable input: pass a positive `window_ms`. |
| `InvalidGapThreshold` | `INVALID_GAP_THRESHOLD` | Gap-count threshold < 0. | Fixable input: pass `threshold_ms >= 0`. |
| `EmptyWindow` | `EMPTY_WINDOW` | A half-open window contains no samples (aggregate undefined). | Fixable input: widen/move the window to cover observed samples. |
| `EmptyBucket` | `EMPTY_BUCKET` | A downsample bucket contains no samples. | Fixable input: widen buckets, shrink the range, or upsample upstream explicitly; the whole call errors atomically. |
| `GridPointOutOfRange` | `GRID_POINT_OUT_OF_RANGE` | An upsample grid point lies outside the observed range. | Fixable input: keep grid points inside `[first, last]`; extrapolation is unsupported. |
| `GapTooLarge` | `GAP_TOO_LARGE` | Interpolation would bridge a gap larger than `max_gap_ms`. | Fixable input: raise `max_gap_ms` explicitly or narrow the grid; never bridged silently. |
| `ZeroDivisor` | `ZERO_DIVISOR` | A mean-like divisor was zero (defensive guard). | Internal/defensive: indicates an empty aggregate upstream; treat like `EMPTY_INPUT`/`EMPTY_WINDOW`. |
| `ZeroDuration` | `ZERO_DURATION` | Bracketing timestamps were equal (defensive; unreachable through validated input). | Internal/defensive: treat as a bug signal, not a retryable budget error. |
| `ArithmeticOverflow` | `ARITHMETIC_OVERFLOW` | Checked `i64` arithmetic overflowed (e.g. a gap wider than `i64`). | Fixable input: narrow the span/bounds so results fit `i64`; never wrapped. |
| `TooManyPoints` | `TOO_MANY_POINTS` | Resampled point count exceeds the safety cap. | Budget/limit: reduce points (larger step/bucket or narrower range), then retry. |
| `CountOutOfRange` | `COUNT_OUT_OF_RANGE` | A count does not fit the `u32` returned to JS. | Budget/limit: reduce the input size so the count fits `u32`. |
| `UnknownRegression` | `UNKNOWN_REGRESSION` | ADF regression string not recognised. | Fixable input: pass `"c"`, `"ct"`, `"ctt"`, or `"n"`. |
| `UnknownSeasonalModel` | `UNKNOWN_SEASONAL_MODEL` | Seasonal model string not recognised. | Fixable input: pass `"additive"` or `"multiplicative"`. |
| `ZeroVariance` | `ZERO_VARIANCE` | Series is constant, so a variance-normalised statistic is undefined. | Data-domain: use a non-constant series (or lag 0 where defined); never NaN. |
| `LagTooLarge` | `LAG_TOO_LARGE` | A lag exceeds the maximum defined for this series/operation. | Fixable input: reduce the lag (message gives the maximum allowed). |
| `InvalidPeriod` | `INVALID_PERIOD` | Period < 2 or fewer than two complete cycles. | Fixable input: pass `period >= 2` with at least `2 * period` observations. |
| `InvalidStlWindow` | `INVALID_STL_WINDOW` | An STL smoother window is even, below 3, or (trend/low-pass) not greater than the period. | Fixable input: pass odd windows `>= 3` with `trend > period` and `low_pass > period` (or `0` for the statsmodels defaults). |
| `UnsortedPeriod` | `UNSORTED_PERIOD` | MSTL periods are not strictly increasing. | Sort the period list ascending (and remove repeats) before calling; the caller's order is the output order. |
| `DuplicatePeriod` | `DUPLICATE_PERIOD` | An MSTL period appears twice. | Each seasonal period may appear only once. |
| `MstlWindowCountMismatch` | `MSTL_WINDOW_COUNT_MISMATCH` | The MSTL seasonal-window list is neither empty nor one entry per period. | Pass one seasonal window per period, or none for the statsmodels defaults (`7 + 4 * (i + 1)`). |
| `GrangerLengthMismatch` | `GRANGER_LENGTH_MISMATCH` | The Granger target `y` and candidate cause `x` arrays have different lengths (`granger_causality_series`). | Fixable input: pass both columns with one value per timestamp. |
| `InvalidGrangerLag` | `INVALID_GRANGER_LAG` | Granger `max_lag` is zero, or `n <= 3 * max_lag + 1` leaves no residual degrees of freedom at the largest lag. | Fixable input: pass `max_lag >= 1` with `n > 3 * max_lag + 1` (statsmodels' rule). |
| `InvalidVarShape` | `INVALID_VAR_SHAPE` | A flat multi-column VAR/VECM matrix has zero columns or its entry count does not divide into whole rows. | Fixable input: pass a non-empty matrix whose flat length is `rows * n_series` with `n_series >= 1`. |
| `InvalidVarOrder` | `INVALID_VAR_ORDER` | VAR lag order is zero. | Fixable input: pass `order >= 1` (a VAR(0) is a mean-only model, not offered). |
| `InvalidPeriods` | `INVALID_PERIODS` | IRF/FEVD `periods` is zero. | Fixable input: pass `periods >= 1`. |
| `InvalidDetOrder` | `INVALID_DET_ORDER` | Johansen `det_order` is not `-1`, `0` or `1`. | Fixable input: pass `-1` (no deterministic term), `0` (constant) or `1` (linear trend). |
| `UnsupportedSeriesCount` | `UNSUPPORTED_SERIES_COUNT` | Johansen `n_series` exceeds the 12-series critical-value tables. | Fixable input: pass at most 12 series (statsmodels warns and returns NaNs above 12). |
| `UnknownDeterministic` | `UNKNOWN_DETERMINISTIC` | VECM deterministic-term string not recognised. | Fixable input: pass `""`/`"n"`/`"nc"`, `"co"`, `"ci"`, `"lo"`, `"li"`, `"coli"`, `"cili"`, `"colo"` or `"cilo"` (trimmed, case-sensitive). |
| `InvalidCointRank` | `INVALID_COINT_RANK` | VECM cointegration rank exceeds `n_series`. | Fixable input: pass `0 <= coint_rank <= n_series`. |
| `InvalidVarmaxOrder` | `INVALID_VARMAX_ORDER` | VARMAX autoregressive order is zero. | Fixable input: pass `ar_order >= 1` and `ma_order >= 0`. |
| `UnknownTrend` | `UNKNOWN_TREND` | VARMAX trend string not recognised. | Fixable input: pass `""`/`"n"`, `"c"`, `"t"`, `"ct"` or `"tc"` (trimmed, case-sensitive); `""` and `"tc"` are crate aliases for statsmodels' `"n"` and `"ct"`. |
| `NonStationarySystem` | `NON_STATIONARY_SYSTEM` | The VARMAX likelihood optimum lies on the stationarity boundary (the data are not stationary under the fitted model). | Data-domain: difference or detrend the series; the model is stationary by contract. |
| `SingularResidualCovariance` | `SINGULAR_RESIDUAL_COVARIANCE` | The VAR residual covariance is singular (perfect fit or collinear residuals), so its Cholesky factor / log-determinant is undefined. | Data-domain: use a non-degenerate series or a lower order; statsmodels returns `-inf` criteria / NaNs here. |
| `InsufficientObservations` | `INSUFFICIENT_OBSERVATIONS` | Too few regression observations for the parameter count. | Fixable input: supply more observations or fewer parameters (smaller lag/order). |
| `SingularDesign` | `SINGULAR_DESIGN` | Least-squares/Levinson system is exactly singular. | Data-domain: remove collinear regressors/data choices; no pseudo-inverse fallback. |
| `ZeroResidualVariance` | `ZERO_RESIDUAL_VARIANCE` | Regression fits perfectly, so the t-statistic is undefined. | Data-domain: the fit is exact; handle separately instead of reading a statistic. |
| `NonPositiveValue` | `NON_POSITIVE_VALUE` | A zero/negative value in a multiplicative model. | Fixable input: pass strictly positive values for multiplicative seasonality. |
| `DesignTooLarge` | `DESIGN_TOO_LARGE` | ADF design matrix exceeds the entry safety cap. | Budget/limit: reduce lag/series size, then retry. |
| `InvalidLag` | `INVALID_LAG` | A feature/differencing lag is zero. | Fixable input: pass `lag >= 1`. |
| `UnknownSelectionMethod` | `UNKNOWN_SELECTION_METHOD` | Feature-selection method string not recognised. | Fixable input: pass `"pearson"`, `"spearman"`, `"f_regression"`, or `"mutual_info"`. |
| `InvalidSelectionThreshold` | `INVALID_SELECTION_THRESHOLD` | The optional feature-selection score threshold is NaN or infinite. | Fixable input: pass a finite threshold (or omit it). |
| `UnknownSelectionThresholdMode` | `UNKNOWN_SELECTION_THRESHOLD_MODE` | Threshold-direction string not recognised. | Fixable input: pass `"at_least"` (default, `>=`) or `"at_most"` (`<=`). |
| `UnknownMutualInfoMode` | `UNKNOWN_MUTUAL_INFO_MODE` | Mutual-information discreteness mode not recognised. | Fixable input: pass `"continuous"` (default), `"discrete_features"`, `"discrete_target"`, or `"discrete"`. |
| `InvalidFeatureShape` | `INVALID_FEATURE_SHAPE` | Flat feature matrix shape ≠ rows × features. | Fixable input: pass `rows * n_features` entries matching the target length. |
| `InsufficientSamples` | `INSUFFICIENT_SAMPLES` | Too few samples for the requested statistic (counts in message). | Fixable input: supply the required number of samples (or fewer lags/features). |
| `NoRepeatedLabel` | `NO_REPEATED_LABEL` | A discrete column of a continuous-discrete MI pair has no label occurring twice (row and distinct-label counts in message), so the Ross estimator has no neighbour evidence. | Data-domain: recode/coarsen the discrete labels so at least one repeats, or use a mode without the Ross estimator (e.g. `"discrete"`); scikit-learn raises or returns NaN here. |
| `TooManyFeatures` | `TOO_MANY_FEATURES` | Feature-matrix entries exceed the safety cap. | Budget/limit: reduce rows/features/lag, then retry. |
| `InvalidHorizon` | `INVALID_HORIZON` | Forecast horizon is zero. | Fixable input: pass `horizon >= 1`. |
| `TooManyForecasts` | `TOO_MANY_FORECASTS` | Forecast horizon exceeds the point safety cap. | Budget/limit: reduce the horizon, then retry. |
| `InvalidOrder` | `INVALID_ORDER` | AR order is zero. | Fixable input: pass `order >= 1`. |
| `InvalidForecastPeriod` | `INVALID_FORECAST_PERIOD` | Seasonal-naive period is zero or leaves no fitted observation. | Fixable input: pass `1 <= period < n`. |
| `ZeroActualValue` | `ZERO_ACTUAL_VALUE` | A training actual in the metric window is zero, so MAPE is undefined (the rolling-origin `forecast_backtest_series` is the exception: it returns `NaN` for its MAPE aggregate and still reports MAE/RMSE). | Data-domain: exclude/handle zero actuals upstream or score without MAPE. |
| `TooMuchWork` | `TOO_MUCH_WORK` | A deterministic work budget for a super-linear export was exceeded (export and units named in the message). | Budget/limit: split or downsample the series, or reduce lag/window/features, then retry. Checked before the heavy computation so the call fails fast instead of freezing. |
| `IrregularFrequency` | `IRREGULAR_FREQUENCY` | Spacing is not one complete regular pattern (first breaking index in message), so no frequency can be inferred. | Data-domain: resample onto the inferred lattice / supply a regular axis; never a guessed label. |
| `UnknownTimeZone` | `UNKNOWN_TIME_ZONE` | Zone argument is not `"UTC"`, a fixed offset, `"America/New_York"`, or `"Europe/London"`. | Fixable input: pass a supported zone; no tz database is embedded, so other IANA names are never guessed. |
| `InvalidDateTime` | `INVALID_DATE_TIME` | ISO text malformed/out of range, leap second `:60`, offset in zoned text, or a DST-zone year outside the supported era (reason in message). | Fixable input: correct the text/zone; leap seconds are rejected, never smeared. |
| `AmbiguousLocalTime` | `AMBIGUOUS_LOCAL_TIME` | Local wall time occurs twice at a fall-back DST transition. | Fixable input: pass the instant with an explicit UTC offset (`iso_timestamp_to_epoch_ms`) instead of guessing a fold. |
| `NonexistentLocalTime` | `NONEXISTENT_LOCAL_TIME` | Local wall time is skipped at a spring-forward DST transition. | Fixable input: choose a wall time that exists in the zone (or give an offset). |
| `UnknownResampleMode` | `UNKNOWN_RESAMPLE_MODE` | Resample-onto-inferred-grid mode string not recognised. | Fixable input: pass `"aggregate"` or `"interpolate"`. |
| `UnknownSortDirection` | `UNKNOWN_SORT_DIRECTION` | Sort direction string not recognised (`sort_series`). | Fixable input: pass `"ascending"` or `"descending"`. |
| `UnknownDedupePolicy` | `UNKNOWN_DEDUPE_POLICY` | Deduplication policy string not recognised (`deduplicate_series`). | Fixable input: pass `"error"`, `"first"`, `"last"`, `"mean"`, `"sum"`, `"min"`, `"max"` or `"count"`. |
| `UnknownJoinMode` | `UNKNOWN_JOIN_MODE` | Merge join-mode string not recognised (`merge_series`). | Fixable input: pass `"inner"`, `"outer"` or `"left"`. |
| `UnknownMissingPolicy` | `UNKNOWN_MISSING_POLICY` | Merge/alignment missing-policy string not recognised. | Fixable input: pass `"error"` or `"drop_row"` (there is no fill policy). |
| `InvalidSeriesPartition` | `INVALID_SERIES_PARTITION` | `series_lengths` sum differs from the flat input length. | Fixable input: make the partition sum to the sample count exactly. |
| `EmptySeries` | `EMPTY_SERIES` | A partition entry names zero samples (index in message). | Fixable input: every sub-series must hold at least one sample. |
| `MissingSample` | `MISSING_SAMPLE` | A merge/alignment row has no exact sample in the named series (timestamp in message). | Fixable input: fix the join/grid, impute/interpolate explicitly upstream, or pass `"drop_row"`. |
| `EmptyResult` | `EMPTY_RESULT` | A merge/alignment produced no complete rows. | Fixable input: widen the overlap/grid or change the join mode. |
| `TooManyEntries` | `TOO_MANY_ENTRIES` | Multi-series output entries (`rows x series`) exceed the safety cap. | Budget/limit: reduce rows/series (narrower grid/join), then retry. |
| `AllMissing` | `ALL_MISSING` | Every value is NaN in a §2.9 export that needs an observed sample. | Data-domain: supply at least one finite sample (or use `zero_fill`, defined all-missing). |
| `UnresolvedMissing` | `UNRESOLVED_MISSING` | A leading/trailing missing run has no observed sample on the required side (index in message). | Fixable input: trim edge runs, change fill direction, or use `zero_fill`; extrapolation is never performed. |
| `UnknownImputeMethod` | `UNKNOWN_IMPUTE_METHOD` | Imputation method string not recognised (`impute_series`). | Fixable input: pass `"forward_fill"`, `"back_fill"` or `"zero_fill"`. |
| `UnknownInterpolationKind` | `UNKNOWN_INTERPOLATION_KIND` | Interpolation kind string not recognised. | Fixable input: pass `"linear"`, `"nearest"`, `"previous"`, `"next"` or `"cubic_spline"` (no polynomial kind). |
| `UnknownRollingKind` | `UNKNOWN_ROLLING_KIND` | Count-based rolling window kind string not recognised. | Fixable input: pass `"trailing_count"`, `"centred"`/`"centered"`, or `"forward"`. |
| `InvalidRollingCount` | `INVALID_ROLLING_COUNT` | Count window/min_periods outside their domain. | Fixable input: pass `window >= 1` and `1 <= min_periods <= window` (message states both). |
| `UnknownEwmaMode` | `UNKNOWN_EWMA_MODE` | EWMA parameter-mode string not recognised. | Fixable input: pass `"alpha"`, `"span"`, or `"halflife"`. |
| `InvalidEwmaParameter` | `INVALID_EWMA_PARAMETER` | EWMA parameter non-finite/out of domain, or resolved alpha 1 for the EWMA std. | Fixable input: alpha in `(0, 1]`, span `>= 1`, halflife `> 0` (std also needs resolved alpha `< 1`). |
| `InvalidDdof` | `INVALID_DDOF` | Descriptive `ddof` is neither 0 nor 1. | Fixable input: pass `ddof=0` (population) or `ddof=1` (sample). |
| `InvalidConfintAlpha` | `INVALID_CONFINT_ALPHA` | ACF/PACF band `alpha` is negative, `>= 1`, NaN, or infinite. | Fixable input: pass `alpha=0` for no bands or a finite `0 < alpha < 1`. |
| `UnknownPacfMethod` | `UNKNOWN_PACF_METHOD` | PACF method string not recognised. | Fixable input: pass `"ywadjusted"` (or `""`), `"ols"`, or `"ld"`. |
| `UnknownAutolagMethod` | `UNKNOWN_AUTOLAG_METHOD` | ADF autolag string not recognised. | Fixable input: pass `"AIC"`, `"BIC"` or `"t-stat"`, or `""`/`"none"` for the explicit lag. |
| `InvalidExogShape` | `INVALID_EXOG_SHAPE` | Flat exog matrix shape ≠ observations × `n_exog`. | Fixable input: pass exactly `n * n_exog` row-major entries (one row per series sample). |
| `UnknownKpssRegression` | `UNKNOWN_KPSS_REGRESSION` | KPSS regression string not recognised. | Fixable input: pass `"c"` (level) or `"ct"` (trend). |
| `UnknownKpssLagsMode` | `UNKNOWN_KPSS_LAGS_MODE` | KPSS lags-mode string not recognised. | Fixable input: pass `"auto"` (or `""`), `"legacy"`, or `"explicit"` (with `nlags < n`). |
| `UnknownPpRegression` | `UNKNOWN_PP_REGRESSION` | Phillips-Perron regression string not recognised. | Fixable input: pass `"c"` (constant) or `"ct"` (constant and trend). |
| `UnknownPpLagsMode` | `UNKNOWN_PP_LAGS_MODE` | Phillips-Perron lags-mode string not recognised. | Fixable input: pass `"auto"` (or `""`), `"legacy"`, or `"explicit"` (with `lags < n`). |
| `UnknownZaRegression` | `UNKNOWN_ZA_REGRESSION` | Zivot-Andrews break-surface string not recognised. | Fixable input: pass `"c"` (intercept break), `"t"` (trend break) or `"ct"` (both). |
| `InvalidZaTrim` | `INVALID_ZA_TRIM` | Zivot-Andrews `trim` is non-finite or outside `[0, 1/3]`. | Fixable input: pass a finite fraction in `[0, 1/3]` (reference default `0.15`). |
| `NoAdmissibleBreak` | `NO_ADMISSIBLE_BREAK` | No trimmed candidate break leaves observations on both sides of the auxiliary regression. | Fixable input: reduce `max_lag` or `trim`, or pass a longer series. |
| `NonPositiveVariance` | `NON_POSITIVE_VARIANCE` | A GARCH-family conditional-variance recursion produced a non-positive value (index in message, counted over the `sigma2` path then forecasts). | Fixable input: check the series scale/values; the recursion stays strictly positive for any valid finite series, so this signals numerical underflow (rescale or clean the data). Overflow is reported as `NON_FINITE_RESULT`. |
| `GarchNonConvergence` | `GARCH_NON_CONVERGENCE` | The GARCH optimiser found no finite, stationary likelihood, or the residual scale left no representable optimiser bounds. | Fixable input: pass a longer or better-scaled non-constant series; the `alpha + beta < 1` (GARCH/GJR) and `beta < 1` (EGARCH) constraints themselves are enforced by construction. |
| `UnknownExtrapolateTrend` | `UNKNOWN_EXTRAPOLATE_TREND` | Seasonal `extrapolate_trend` value not recognised. | Fixable input: pass `"0"` (or `""`), a positive decimal count, `"period"`, or `"freq"`. |
| `FrequencyPeriodUnknown` | `FREQUENCY_PERIOD_UNKNOWN` | Inferred frequency has no seasonal-period mapping. | Fixable input: pass an explicit `period`, or use a yearly/quarterly/monthly/weekly/daily/business-day/hourly axis. |
| `UnknownCalendarPeriod` | `UNKNOWN_CALENDAR_PERIOD` | Calendar-sine period string not recognised (`calendar_sine_series`). | Fixable input: pass `"day"`, `"week"`, `"month"` or `"year"` (trimmed, case-sensitive). |
| `TooFewSeries` | `TOO_FEW_SERIES` | Multi-series feature selection was given fewer than two series. | Fixable input: pass at least two series (a target plus at least one candidate). |
| `InvalidTargetIndex` | `INVALID_TARGET_INDEX` | Multi-series feature-selection target index is `>= n_series`. | Fixable input: pass `0 <= target_index < n_series`. |
| `UnknownCalendarFeature` | `UNKNOWN_CALENDAR_FEATURE` | Calendar-feature token not recognised (`calendar_features_series`). | Fixable input: pass a comma-separated list from the §2.11 documented tokens. |
| `DuplicateFeatureName` | `DUPLICATE_FEATURE_NAME` | A calendar feature or rolling-feature column appears twice in one selection list. | Fixable input: list each feature/column once (caller order is preserved). |
| `EmptyFeatureSelection` | `EMPTY_FEATURE_SELECTION` | A feature selection list is empty (lags+leads, calendar features, or rolling columns). | Fixable input: pass at least one entry. |
| `UnknownRollingFeature` | `UNKNOWN_ROLLING_FEATURE` | Rolling-feature column token not recognised (selected rolling exports). | Fixable input: pass a comma-separated list from `"mean"`, `"std"`, `"min"`, `"max"`, `"median"`, `"slope"`, `"autocorr_lag1"`. |
| `DuplicateLagOffset` | `DUPLICATE_LAG_OFFSET` | A lag or lead repeats within its own `lag_lead_features_series` list. | Fixable input: list each lag/lead once (the same number as lag and lead are distinct columns). |
| `InvalidOffsetSelection` | `INVALID_OFFSET_SELECTION` | `max_lag + max_lead >= n`: no complete lag/lead row exists. | Fixable input: reduce the largest lag/lead so their sum is `< n`. |
| `UnknownScaler` | `UNKNOWN_SCALER` | Matrix-scaler method string not recognised (`scale_matrix_series`). | Fixable input: pass `"standard"` or `"minmax"`. |
| `UnknownCategory` | `UNKNOWN_CATEGORY` | A value has no category in its fit-matrix column (`one_hot_encode_series`). | Fixable input: widen the fit matrix (training slice) to cover the value, or transform only covered values. |
| `UnknownSpectralWindow` | `UNKNOWN_SPECTRAL_WINDOW` | Spectral window string not recognised. | Fixable input: pass `"boxcar"`, `"hann"`, `"hamming"`, `"blackman"`, `"bartlett"` or `"flattop"`. |
| `UnknownSpectralScaling` | `UNKNOWN_SPECTRAL_SCALING` | Spectral scaling string not recognised. | Fixable input: pass `"density"` or `"spectrum"` (pinned in contract §10.11). |
| `InvalidSpectralSegment` | `INVALID_SPECTRAL_SEGMENT` | `nperseg < 2`, `nperseg > n`, or `noverlap >= nperseg`. | Fixable input: pass `2 <= nperseg <= n` and `noverlap < nperseg` (SciPy's `nperseg`-truncation is not applied). |
| `InvalidSamplingFrequency` | `INVALID_SAMPLING_FREQUENCY` | `fs` is non-finite or `<= 0`. | Fixable input: pass a finite positive `fs` (`1.0` = cycles per observation). |
| `InvalidFrequency` | `INVALID_FREQUENCY` | A Lomb-Scargle frequency is non-finite or `<= 0`. | Fixable input: every angular frequency must be finite and strictly positive. |
| `InvalidFrequencyRange` | `INVALID_FREQUENCY_RANGE` | Lomb-Scargle range is not finite with `start > 0`, `end > start`, `step > 0`. | Fixable input: pass a positive increasing range and a positive step (or an explicit non-empty grid). |
| `EmptyFrequencyGrid` | `EMPTY_FREQUENCY_GRID` | Lomb-Scargle got neither a frequency grid nor a range. | Fixable input: pass at least two frequencies or a positive start/end/step range. |
| `TooFewDistinctFrequencies` | `TOO_FEW_DISTINCT_FREQUENCIES` | The Lomb-Scargle grid has fewer than two distinct frequencies. | Fixable input: widen the grid/range so at least two distinct frequencies remain. |
| `UnknownForecastCriterion` | `UNKNOWN_FORECAST_CRITERION` | Forecast-options `criterion` string is not `""`/`"none"`/`"AIC"`/`"BIC"`. | Fixable input: pass a documented criterion spelling. |
| `UnknownForecastTransform` | `UNKNOWN_FORECAST_TRANSFORM` | Forecast-options `transform` string is not `""`/`"none"`/`"log"`/`"boxcox"`. | Fixable input: pass a documented transform spelling. |
| `UnknownForecastScale` | `UNKNOWN_FORECAST_SCALE` | Forecast-options `scale` string is not `""`/`"none"`/`"standard"`/`"minmax"`. | Fixable input: pass a documented scale spelling. |
| `InvalidBoxCoxLambda` | `INVALID_BOX_COX_LAMBDA` | Caller-supplied Box-Cox `lambda` is infinite (NaN estimates it). | Fixable input: pass a finite lambda or NaN. |
| `NonPositiveTransformValue` | `NON_POSITIVE_TRANSFORM_VALUE` | A log/Box-Cox transform met a value `<= 0`. | Fixable input: the transform requires strictly positive training values. |
| `EmptyCandidateSelection` | `EMPTY_CANDIDATE_SELECTION` | An `AIC`/`BIC` period search was given no candidates. | Fixable input: pass at least one period candidate. |
| `DuplicatePeriodCandidate` | `DUPLICATE_PERIOD_CANDIDATE` | A period candidate appeared twice in one search. | Fixable input: list each candidate once. |
| `InvalidMaxOrder` | `INVALID_MAX_ORDER` | AR search `max_order` is 0. | Fixable input: pass `max_order >= 1` (and enough observations for a feasible order). |
| `InvalidSeasonalArimaPeriod` | `INVALID_SEASONAL_ARIMA_PERIOD` | A seasonal ARIMA term (`P`/`D`/`Q` > 0) was given with `seasonal_period < 2`. | Fixable input: pass a seasonal period of at least 2 observations, or zero seasonal terms. |
| `InvalidDifferencingOrder` | `INVALID_DIFFERENCING_ORDER` | Differencing orders (`d`, `seasonal_d`, with the seasonal period) consume the whole series. | Fixable input: reduce `d`/`seasonal_d` so differencing leaves observations to fit. |
| `InvalidModelDf` | `INVALID_MODEL_DF` | Residual diagnostics `model_df >= max_lag` (Ljung-Box df would be ≤ 0). | Fixable input: pass `model_df < max_lag` (statsmodels returns a NaN p-value here). |
| `InvalidFutureExogShape` | `INVALID_FUTURE_EXOG_SHAPE` | Flat future-exog matrix shape ≠ horizon × `n_exog`. | Fixable input: pass exactly `horizon * n_exog` row-major future entries (one known row per forecast step) whenever `n_exog > 0`. |
| `UnknownUcModel` | `UNKNOWN_UC_MODEL` | Structural model name not recognised (`unobserved_components_forecast_series`). | Fixable input: pass `"irregular"`, `"local level"`, `"local linear trend"` or `"smooth trend"` (trimmed, case-sensitive). |
| `InvalidUcArOrder` | `INVALID_UC_AR_ORDER` | Structural AR order outside `0..=3`. | Fixable input: pass `0` (no AR component) or `1..=3`. |

## 2. Exported functions

### 2.1 Placeholder / scaffold exports

| Export | Inputs | Output | Window / gap semantics |
| --- | --- | --- | --- |
| `crate_version()` | — | `string` (`CARGO_PKG_VERSION`) | — (exact string, no golden numeric case) |
| `placeholder_summary(ts, values, options)` | series + `options: "" \| "summary" \| "mean"` | `string`: `count=..;start_ms=..;end_ms=..;mean=..;min=..;max=..`, or `mean=..` only | `end_ms` is the **last observed sample (inclusive)** — legacy naming, not an exclusive bound |
| `placeholder_mean(values)` | owned `Vec<f64>` only (no timestamps) | `number` (mean) | Errors on empty/non-finite/overflowing sum |
| `placeholder_count_in_window(ts, start_ms, end_ms)` | timestamps + half-open bounds | `number` count | Sample at `end_ms` excluded; `0` is a valid count over an empty slice of a valid series |

### 2.2 Data-contract primitives

| Export | Inputs | Output | Window / gap semantics |
| --- | --- | --- | --- |
| `largest_gap_ms(ts)` | timestamps | `bigint` ms | Max consecutive difference; `0` for a single point (documented sentinel); overflow past `i64` errors |
| `count_gaps_over_ms(ts, threshold_ms)` | timestamps + `threshold_ms >= 0` (ms) | `number` | Counts gaps **strictly greater** than the threshold; single point → `0` |
| `rolling_mean_series(ts, values, window_ms)` | series + duration `window_ms > 0` (ms) | `Float64Array`, one mean per sample | Trailing `(t-window_ms, t]` **time** window (never count-based); a sample exactly `window_ms` before the anchor is excluded |
| `downsample_series(ts, values, start_ms, end_ms, bucket_ms, aggregation)` | series + `[start, end)` + `bucket_ms > 0` + `"mean"\|"sum"\|"min"\|"max"\|"count"` | `Float64Array`, one aggregate per bucket | Buckets `[start+k·bucket, start+(k+1)·bucket)` (last truncated), labelled by bucket start; boundary sample joins the bucket starting there; **any empty bucket errors the whole call** (never NaN/skipped); aggregates observed samples only, never interpolates |
| `upsample_series_linear(ts, values, grid_start_ms, grid_end_ms, grid_step_ms, max_gap_ms)` | series + grid + `grid_step_ms > 0` + `max_gap_ms >= 0` (ms) | `Float64Array`, one value per grid point `grid_start + k·step < grid_end` | An explicit interpolating export (calling it is the opt-in; the other interpolating exports are `resample_onto_inferred_grid_series` with mode `"interpolate"`, §2.7, and the §2.9 kind-parameterised exports, reusing these gap rules); exact samples returned unchanged; grid points outside `[first, last]` error (no extrapolation); bracketing gap `> max_gap_ms` errors (no bridging); atomic |

### 2.3 Analytics exports (lags/periods count observations, contract §10.1)

| Export | Inputs | Output | Notes |
| --- | --- | --- | --- |
| `descriptive_stats_series(ts, values, ddof, bias_corrected)` | series + `ddof` (`0`\|`1`) + `bias_corrected` (boolean) | `[count, sum, min, max, mean, std, skew, kurtosis_excess]` | Defaults `(0, false)` = population moments (`ddof=0`, SciPy `bias=True`, Fisher excess); `ddof=1` sample std; `bias_corrected=true` = SciPy `bias=False` (gated `n>2` skew / `n>3` kurtosis). Constant/single-point → `zero variance` error; `n=1` under `ddof=1` → `insufficient samples` (contract §10.8) |
| `rolling_std_series(ts, values, window_ms)` | series + duration (ms) | Population std per sample | Same `(t-window_ms, t]` window as the rolling mean; anchor-only window → `0.0` |
| `autocorrelation_series(ts, values, max_lag, adjusted, fft, alpha, bartlett_confint)` | series + `max_lag` (observations) + `adjusted`/`fft`/`bartlett_confint` (booleans) + `alpha` (`0` = no bands, else `0 < alpha < 1`) | ACF lags `0..=max_lag`, lag 0 = 1; with `alpha > 0`, flat `[acf, lower, upper]` (each `max_lag+1`, aligned lag-for-lag) | statsmodels `acf(adjusted=, fft=, alpha=, bartlett_confint=)`; defaults reproduce `adjusted=False` budget-selected sums; `max_lag=0 → [1.0]` (+ length-1 bands); otherwise `max_lag < n`, non-constant (contract §10.8) |
| `partial_autocorrelation_series(ts, values, max_lag, method, alpha)` | series + `max_lag` (observations) + `method` (`"ywadjusted"`\|`"ld"`\|`"ols"`, `""` = default) + `alpha` (`0` = no bands) | PACF lags `0..=max_lag`, lag 0 = 1; with `alpha > 0`, flat `[pacf, lower, upper]` | statsmodels `pacf(method=, alpha=)`; `max_lag=0 → [1.0]` (+ length-1 bands); otherwise `max_lag <= n/2`, non-constant; `"ols"` also needs `n - max_lag >= max_lag + 1` and a non-singular design (contract §10.8) |
| `augmented_dickey_fuller_series(ts, values, max_lag, regression, autolag, exog, n_exog)` | series + `max_lag` (observations; `0` = inferred cap in autolag modes) + `"c"\|"ct"\|"ctt"\|"n"` + `autolag` (`""`/`"none"` explicit, `"AIC"`/`"BIC"`/`"t-stat"`) + flat row-major `exog` (`n × n_exog`) | `[statistic, p_value, critical_1pct, critical_5pct, critical_10pct, used_lag]` | statsmodels `adfuller` incl. autolag search + inferred-maxlag rule (contract §10.9; defaults = `autolag=None` at the explicit lag); exog is a documented extension (statsmodels 0.15 has none) with regression-only MacKinnon surfaces (nominal with exog); singular/perfect fits error |
| `kpss_test_series(ts, values, regression, nlags_mode, nlags)` | series + `"c"\|"ct"` + `nlags_mode` (`""`/`"auto"` Hobijn, `"legacy"` Schwert, `"explicit"` with `nlags < n`) | `[statistic, p_value, lags, critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]` | statsmodels `kpss` (level/trend); Table-1 interpolation clamped to `[0.01, 0.10]`; constant/exactly-affine series error (contract §10.9) |
| `phillips_perron_series(ts, values, regression, lags_mode, lags)` | series + `"c"\|"ct"` + `lags_mode` (`""`/`"auto"` Andrews/Newey-West bandwidth, `"legacy"` Schwert, `"explicit"` with `lags < n`) | `[statistic, p_value, lags, critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]` | arch `PhillipsPerron` (default `test_type="tau"`, `trend` `"c"`/`"ct"`) with the resolved lag passed explicitly; adf-t `MacKinnon` surfaces; the 2.5% value is the 0.025 crossing of the p-value surface; constant/exactly-affine series error (contract §10.9) |
| `zivot_andrews_test_series(ts, values, max_lag, regression, autolag, trim)` | series + `max_lag` (observations; ADF search cap when `autolag` is set, `0` = inferred sentinel — statsmodels' explicit `maxlag=0` searches only lag 0 — fixed base lag otherwise, `0` = statsmodels' floor rule) + `"c"\|"t"\|"ct"` break surface + `autolag` (`""`/`"none"` no search, `"AIC"`/`"BIC"`/`"t-stat"`) + `trim` (finite, `[0, 1/3]`; fraction excluded at each end, reference default `0.15`) | `[statistic, p_value, critical_1pct, critical_5pct, critical_10pct, used_lag, break_index]` | statsmodels `zivot_andrews`: one up-front ADF lag selection on the constant+trend model, then a break regression per trimmed candidate, keeping the break with the smallest unit-root t-statistic; p-value/critical values interpolate the simulated quantile tables (p-value is a table interpolation, not an exact tail probability); `break_index` is statsmodels' `bpidx`; singular/perfect-fit/no-admissible-break windows error (contract §10.9) |
| `arch_lm_test_series(ts, values, lags)` | series + `lags` (squared lags in the auxiliary regression; `0` = statsmodels default `min(10, n // 5)`, else `< n` and `n > 2 * lags + 1`) | `[lm_statistic, lm_p_value, f_statistic, f_p_value, lags]` | statsmodels `het_arch` (`acorr_lm(resid**2, nlags)`): squared series on a constant and its first `lags` squared lags over `n - lags` rows, `LM = rows * R^2` (chi-square p), auxiliary F p-value; constant/singular/over-budget inputs error (contract §10.17) |
| `garch_volatility_series(ts, values, horizon)` | series + `horizon` (`1..=MAX_FORECAST_POINTS` forecast steps) | `[mu, omega, alpha, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` | arch `arch_model(y, mean="Constant", vol="GARCH", p=1, q=1)` Gaussian QMLE on the input scale (`rescale=False`); `alpha + beta < 1` enforced by the optimiser parameterisation; AIC/BIC use the four fitted parameters; deterministic multi-start Nelder-Mead, documented 2%/5% parity tolerances (contract §10.17) |
| `gjr_garch_volatility_series(ts, values, horizon)` | series + `horizon` (`1..=MAX_FORECAST_POINTS` forecast steps) | `[mu, omega, alpha, gamma, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` | arch `arch_model(y, mean="Constant", vol="GARCH", p=1, o=1, q=1)` Gaussian QMLE on the input scale (`rescale=False`); arch's effective constraints `alpha + gamma >= 0` and `alpha + beta + gamma/2 < 1` enforced by the optimiser parameterisation; AIC/BIC use the five fitted parameters; deterministic multi-start Nelder-Mead, documented 2%/5% parity tolerances (contract §10.17) |
| `egarch_volatility_series(ts, values, horizon)` | series + `horizon` (`1..=MAX_FORECAST_POINTS` forecast steps) | `[mu, omega, alpha, gamma, beta, persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts (horizon)]` | arch `arch_model(y, mean="Constant", vol="EGARCH", p=1, o=1, q=1)` Gaussian QMLE on the input scale (`rescale=False`); `0 <= beta < 1` (arch's stationarity constraint) enforced by the optimiser bounds, variance positive by construction; `persistence = beta`; AIC/BIC use the five fitted parameters; deterministic multi-start Nelder-Mead, documented 2%/5% parity tolerances (contract §10.17) |
| `granger_causality_series(ts, y, x, max_lag)` | one timestamp axis + target `y` and candidate cause `x` (equal length, finite) + `max_lag` (observations, `>= 1`, `n > 3 * max_lag + 1`) | Flat lag-major `9 * max_lag`: per lag `L = 1..=max_lag`, `[L, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p, params_f, params_f_p]` | statsmodels `grangercausalitytests(np.column_stack([y, x]), max_lag)` with `addconst=True`: `ssr_ftest`, `ssr_chi2test`, `lrtest`, `params_ftest`; rows `t = L..n-1` (own lags + candidate lags + constant); constant `y`/`x` error (contract §10.9) |
| `seasonal_decompose_series(ts, values, period, model, two_sided, extrapolate_trend, zone)` | series + `period` (observations/cycle, `0` = infer from frequency in `zone`) + `"additive"\|"multiplicative"` + `two_sided` (bool) + `extrapolate_trend` (`""`/`"0"`, count, `"period"`/`"freq"`) + supported `zone` | Flat `[seasonal (n), trend (m), resid (m)]` | Defaults = centred two-sided filter at an explicit period; one-sided filter, least-squares edge extrapolation (full-length trend/resid), and `period=0` inference via the §10.4 frequency + statsmodels `freq_to_period` table are explicit options (§10.9); `period >= 2`, ≥ 2 complete cycles; multiplicative needs strictly positive values |
| `stl_decompose_series(ts, values, period, seasonal, trend, low_pass, robust, inner_iter, outer_iter)` | series + `period` (observations/cycle) + smoother windows (`seasonal`, `trend`, `low_pass`; `0` = statsmodels default) + `robust` (bool) + iteration counts (`0` = default) | Flat `[seasonal (n), trend (n), resid (n)]` | statsmodels `STL(...).fit(inner_iter=, outer_iter=)`; degrees fixed at 1, jumps at 1; `period >= 2`, ≥ 2 complete cycles; windows odd `>= 3`, trend/low-pass `> period` (§10.9) |
| `mstl_decompose_series(ts, values, periods, seasonal, trend, low_pass, iterate, inner_iter, outer_iter)` | series + `periods` (sorted unique observations/cycle, each `>= 2`, `n > 2 * max`) + per-period seasonal windows (`seasonal`; empty or one per period, `0` = default `7 + 4 * (i + 1)`) + shared `trend`/`low_pass` (`0` = per-fit default) + `iterate`/`inner_iter`/`outer_iter` (`0` = 2/5/0) | Flat `[trend (n), seasonal_1 (n), ..., seasonal_k (n), resid (n)]` | statsmodels `MSTL(periods=, windows=, iterate=, stl_kwargs=).fit()`; unsorted/duplicate periods, period `< 2`, `n <= 2 * max(period)`, window-count mismatch and bad windows are typed errors; summed LOESS visits budgeted (§10.9) |

### 2.4 Feature exports (contract §10.2)

| Export | Inputs | Output | Alignment / leakage |
| --- | --- | --- | --- |
| `lag_features_series(ts, values, max_lag)` | series + `max_lag` (observations, `1 <= max_lag < n`) | Flat row-major `(n-max_lag) × max_lag` matrix | Row for target `x_t` is `[x_{t-1}, …, x_{t-max_lag}]` — **strictly past-only**; incomplete prefix rows omitted (never NaN); split by time, never shuffled |
| `rolling_features_series(ts, values, window_ms)` | series + duration (ms) | Flat `n × 7` rows `[mean, std, min, max, median, slope, autocorr_lag1]` | §7 trailing **time** window; population std; OLS slope of value on timestamp-ms (`0.0` for 1-sample/constant windows); window lag-1 ACF (`0.0` for < 2/constant); uses anchor `x_t`, so target must be strictly later; total-window-sample work budget (§2.6) |
| `differenced_series(ts, values, lag)` | series + `lag` (observations) | `x_t - x_{t-lag}` for `t = lag..n-1` | Uses `x_t`: leak-free only for later targets |
| `dominant_fft_series(ts, values)` | series (`n >= 2`, non-constant) | `[period_samples, power, bin_index, frequency]` | Raw (unnormalised) periodogram, non-DC bins `1..=⌊n/2⌋`, ties to smallest bin; period in observations, frequency in cycles/observation; no cadence inferred; Bluestein FFT above 1,024 samples, `n <= 1,000,000` (§2.6) |
| `feature_selection_series(features, target, n_features, method, k?, threshold?, threshold_mode?, mutual_info_mode?)` | Flat row-major matrix (`entries = rows × n_features`, rows = `len(target)`) + `n_features` + `"pearson"\|"spearman"\|"f_regression"\|"mutual_info"` + optional `k` (top-k, `0` = none, `> n` clamps), finite `threshold`, `"at_least"`/`"at_most"`, and MI mode `"continuous"\|"discrete_features"\|"discrete_target"\|"discrete"` | Flat `[scores (n_features), ranking (n_features as f64)]`, plus a `0/1` support mask (`n_features`) when `k`/`threshold` is supplied | Scores in feature order (signed for correlations); ranking best-first by `\|score\|` (correlations) or score (F/MI), ties to lower index; threshold filtering precedes the `k` prefix so the mask is ranking-consistent; ≥ 3 rows (4 for MI); constant column/target → error; MI pair-visit work budget (§2.6) |
| `multi_series_feature_selection_series(values, n_series, target_index, method)` | Flat row-major multi-entry matrix (`entries = rows × n_series`, one row per aligned sample) + `n_series >= 2` + `target_index` (`0 <= target_index < n_series`) + the same `method` set | Flat `[scores (n_series-1), ranking (n_series-1 as f64)]` | Every other entry scored against the chosen target entry (e.g. temperature vs wind/humidity; `calendar_sine_series` columns appended to the matrix rank in the same table); scores in candidate order (ascending column, target skipped), ranking best-first encoded as *original column indices*; same sample minima, constant-column/target errors, and MI budget (`(n_series-1) × rows²`) as `feature_selection_series` (§10.10) |
| `rfe_series(features, target, n_features, k?)` | Flat row-major matrix (`entries = rows × n_features`, rows = `len(target)`) + optional `k` (requested kept count, clamped to `0..=n_features`) | Flat `[ranking (n_features as f64)]`, plus a `0/1` support mask (`n_features`) when `k` is supplied | Recursive feature elimination over OLS with intercept, `step = 1`, exactly scikit-learn `RFE(LinearRegression())`: eliminate the smallest absolute coefficient per round, exact ties to the lower feature index; `ranking` = `ranking_` (1 kept, larger = eliminated earlier); without `k` elimination runs to one feature (complete order); with `k`, `support` = `ranking == 1` (`k = 0` eliminates all, `k >= n_features` keeps all); `rows > n_features`; constant column/target → error; QR work budget (§2.6) |

### 2.5 Prediction exports (contract §10.3)

Every forecast export returns a flat array; the legacy smoothers, AR
and seasonal-naive return `[forecasts (horizon), mae, rmse, mape]`:
point forecasts for steps `1..=horizon` **observations** after the last
training sample, plus training metrics (`MAPE` in percent; a zero actual
in the fitted window errors the whole call) over the model's fitted
window. The §10.13 ARIMA-family and ETS exports extend that layout as
their rows document (intervals, criteria, selected orders/model). Fit on a **training slice only**; split by time, never shuffled;
no internal scaling in the legacy exports (an external scaler must be
fit on the training slice only; the §10.12 options exports below are
the pinned internal-scaling/detrend/deseasonalise opt-in, fit on the
given training slice only). `horizon = 0` errors; `horizon > 1,000,000` errors before
allocating. The optimised smoothers and the Theta method
additionally carry the
fit-work budget of §2.6 (`TooMuchWork` before optimisation), and
AR carries the QR-plus-prediction work budget of §2.6
(`TooMuchWork` before allocating its design). The §10.12 options
exports append the selected order/period (AR, Holt-Winters,
seasonal-naive) as a trailing element after `mape`.

| Export | Extra inputs | Model (fixed choices) | Fitted window for metrics |
| --- | --- | --- | --- |
| `seasonal_naive_forecast_series(ts, values, period, horizon)` | `period` (observations/cycle, `1 <= period < n`) | Repeat last cycle: step `h` = `y_{n-period+((h-1) mod period)}` | `t = period..n-1` vs `y_{t-period}` |
| `simple_exponential_smoothing_forecast_series(ts, values, horizon)` | `n >= 2` | Level-only SES, initial level `y_0`, `alpha` optimised for SSE; every step = final level | `t = 1..n-1` |
| `holt_forecast_series(ts, values, horizon)` | `n >= 2` | Undamped Holt linear trend; OLS-on-first-`min(n,10)` initial state; `alpha`/`beta` optimised; step `h` = `level + h·trend` | `t = 1..n-1` |
| `holt_winters_forecast_series(ts, values, period, horizon, model)` | `period >= 2`, ≥ 2 cycles, `model` additive/multiplicative seasonal | Additive trend always; two-period-means initialisation; `alpha`/`beta`/`gamma` optimised; undamped | `t = 0..n-1` |
| `ar_forecast_series(ts, values, order, horizon)` | `order p >= 1` (observations) | Conditional OLS AR(p) with intercept, forecast recursively; perfect fits accepted, singular designs error | `t = p..n-1` (regression window) |
| `theta_forecast_series(ts, values, period, horizon, deseasonalize)` (§10.3) | `deseasonalize` flag; `period` consulted only when true (then `>= 2` with ≥ 2 complete cycles) | Theta(2): classical decomposition (multiplicative when all values are positive, additive fallback), OLS trend slope `b0` on `t = 0..n-1` + SES level with `alpha` optimised for SSE; step `h` = `0.5·b0·(h-1 + 1/alpha - (1-alpha)^n/alpha) + SES`, re-seasonalised | `t = 1..n-1` (raw scale) |
| `forecast_backtest_series(ts, values, model, horizon, mode, initial_train, step, period, order)` (§10.14) | `model` selects a §10.3 core (`seasonal_naive`, `ses`, `holt`, `holt_winters_additive`, `holt_winters_multiplicative`, `ar`, `theta`); `mode` `"expanding"`/`"sliding"`; `initial_train` (minimum training length/window), `step` and `horizon` define the full-block fold grid anchored at the end of the series; `period`/`order` feed the selected model | Refits the selected core at every origin on that fold's strictly-before-origin training slice (expanding `[0, origin)`, sliding `[origin-initial_train, origin)`); layout `[origin, one-step forecast/error, h-step forecast/error] per fold + mae, rmse, mape` | Not applicable: an evaluation export with no training metrics; MAE/RMSE always score and MAPE is `NaN` (unavailable) when a scored actual is zero |
| `ets_forecast_series(ts, values, period, horizon, criterion, alpha)` (§10.13) | `period` (observations/cycle: `>= 2` enables seasonal candidates and then needs `n >= max(2*period, 10 + 2*(period//2))`; `< 2` fits non-seasonal candidates only), `criterion` (`""`/`"none"`/`"AIC"` default, `"AICc"`, `"BIC"`), `alpha` (interval significance; `0` = documented default `0.05`, else `0 < alpha < 1`) | ETS selection over error {additive, multiplicative} x trend {none, additive} x seasonal {none, additive, multiplicative}; multiplicative components require strictly positive values (else rejected), heuristic initial states, multi-start Nelder-Mead over the bounded smoothing coordinates (statsmodels `ETSModel` innovations likelihood). Layout `[forecasts, lower, upper, selected_code, aic, bic]`; `selected_code = error*6 + trend*3 + seasonal` | Not applicable: the layout carries the selected model's AIC/BIC, not training metrics |
| `unobserved_components_forecast_series(ts, values, model, seasonal_period, cycle, ar_order, horizon, alpha)` (§10.16) | `model` (`"irregular"`, `"local level"`, `"local linear trend"`, `"smooth trend"`), `seasonal_period` (`0` = none, otherwise `>= 2` with `n >= 2*seasonal_period`), `cycle` (adds a stochastic damped cycle), `ar_order` (`0` = none, `1..=3` stationary AR), `horizon >= 1`, `alpha` (interval significance; `0` = `0.05`, else `0 < alpha < 1`) | Exact diffuse Kalman MLE over the documented structural model menu (statsmodels `UnobservedComponents` state order, exact-diffuse `df_model` criteria). Layout `[forecasts (h), lower (h), upper (h), log_likelihood, aic, bic, parameters...]`; parameters in statsmodels order (`sigma2.irregular`, `sigma2.level`, `sigma2.trend`, `sigma2.seasonal`, `sigma2.cycle`, `sigma2.ar`, `frequency.cycle`, `damping.cycle`, `ar.L1..`) for included components only | Not applicable: the layout carries the fitted model's log-likelihood and criteria, not training metrics |
| `seasonal_naive_forecast_options_series(ts, values, period, horizon, criterion, period_candidates, transform, boxcox_lambda, scale, detrend, deseasonalise)` | `criterion` `""`/`"none"`/`"AIC"`/`"BIC"`; candidates (searched only under a criterion); transform/scale/preprocessing (§10.12; deseasonalising at the model period requires period ≥ 2 with ≥ 2 cycles) | §2.5 seasonal-naive over the §10.12 pipeline; period search scored on the common window `t = max(candidates)..n-1` on the common pre-scale scale with `k = period`; horizon forecasts generated only for the winner | `t = selected_period..n-1`; trailing selected period appended |
| `simple_exponential_smoothing_forecast_options_series(ts, values, horizon, transform, boxcox_lambda, scale, detrend, deseasonalise, seasonal_period)` | transform/scale/preprocessing (§10.12); `seasonal_period` only when deseasonalising | §2.5 SES over the §10.12 pipeline with the expanded 7-start search | `t = 1..n-1` (raw-scale metrics) |
| `holt_forecast_options_series(ts, values, horizon, damped_trend, transform, boxcox_lambda, scale, detrend, deseasonalise, seasonal_period)` | `damped_trend` flag; transform/scale/preprocessing (§10.12) | §2.5 Holt over the §10.12 pipeline, expanded 8-start search; damped step `h` adds `trend * (phi + ... + phi^h)` with `phi` in `[0.8, 0.995]` when damped | `t = 1..n-1` (raw-scale metrics) |
| `holt_winters_forecast_options_series(ts, values, period, horizon, model, damped_trend, criterion, period_candidates, transform, boxcox_lambda, scale, detrend, deseasonalise)` | damped flag; period search (statsmodels count `k = period + 4 + damped`, scored on the common pre-scale scale); transform/preprocessing (§10.12) | §2.5 Holt-Winters over the §10.12 pipeline, expanded 6-start search per candidate; horizon forecasts generated only for the winner | `t = 0..n-1` (raw-scale metrics); trailing selected period appended |
| `ar_forecast_options_series(ts, values, order, horizon, criterion, max_order, transform, boxcox_lambda, scale, detrend, deseasonalise, seasonal_period)` | `criterion` + `max_order >= 1` (search ignores explicit `order`); transform/scale/preprocessing (§10.12) | §2.5 conditional-OLS AR over the §10.12 pipeline; order search is statsmodels `AutoReg`-exact (own-window `K = p + 2` criteria) on the common pre-scale SSR, so internal scaling cannot change the selected order; the winner's fit is retained and its horizon forecasts generated once | `t = selected_order..n-1` (raw-scale metrics); trailing selected order appended |
| `arima_forecast_series(ts, values, p, d, q, big_p, big_d, big_q, seasonal_period, horizon, criterion, max_order, exog, future_exog, n_exog, alpha)` (§10.13) | ARIMA/SARIMA orders + differencing (seasonal term needs `seasonal_period >= 2`); `criterion` AIC/BIC search over `p,q <= min(max_order,10)`, `P,Q <= 1` (differencing/exog fixed); flat training + future exog (`n_exog`, future rows required); `alpha` (0 = no intervals) | CSS fit on the differenced series (zero-initial residuals, deterministic multi-start Nelder-Mead over partial autocorrelations, intercept/exog profiled by QR per evaluation; intercept iff `d = D = 0`); exog inside the differencing; search scored on a common window, winner retained | `t = total_lag + max(degA,degT) .. n-1` (raw-scale metrics); layout `[forecasts, lower?, upper?, mae, rmse, mape, aic, bic, p, q, P, Q]` |
| `ar_exog_forecast_series(ts, values, order, horizon, exog, n_exog, future_exog, alpha)` (§10.13) | flat training + future exog; `alpha` intervals | Conditional-OLS AR(p) on `[1, lags, X_t]` (AutoReg alignment), recursive forecasts; psi-weight prediction intervals when `alpha > 0` | `t = order..n-1`; layout `[forecasts, lower?, upper?, mae, rmse, mape]` |
| `ar_direct_forecast_series(ts, values, order, horizon, exog, n_exog, future_exog, alpha)` (§10.13) | flat training + future exog; `alpha` intervals | Direct multi-step: one OLS model per step `h` (`y_t ~ [1, y_{t-h}, .., X_t]`), never recursive; per-step residual-sd intervals | `h = 1` model window `t = order..n-1` |
| `residual_diagnostics_series(ts, residuals, max_lag, model_df)` (§10.13) | `max_lag >= 1`, `model_df < max_lag` | Residual ACF (`adjusted=False`) + Ljung-Box `Q` with chi-square p-value at `df = max_lag - model_df` (statsmodels `acorr_ljungbox`) | `[acf_1..acf_max_lag, lb_statistic, lb_p_value, df]` |

Optimised smoothers (SES/Holt/Holt-Winters) and the Theta method fit
smoothing parameters by
deterministic multi-start Nelder-Mead from fixed heuristic initial
states — **not** statsmodels' L-BFGS-B over parameters plus estimated
initial states. Exact parameter/forecast parity is therefore not
claimed for them; verification is by metrics/forecast closeness (§3).

### 2.6 Complexity and input-size limits

WASM calls are synchronous and cannot be cancelled mid-call, so the
cost of every export is bounded by its input shape. Limits below are
checked *before* the heavy computation (input copies by
`wasm-bindgen` itself excepted) and fail with a catchable
`TooMuchWork` error naming the export; split or downsample the
series upstream to fit. `n` = samples/observations, `w` = rolling
window sizes, `R` = feature-matrix rows, `C` = features.

| Export(s) | Complexity | Limit (constant) | Notes |
| --- | --- | --- | --- |
| `dominant_fft_series` / `dominant_windowed_fft_series` (§2.11) | `O(n log n)` above 1,024 samples (Bluestein); direct `O(n^2)` DFT at or below | `n <= 1,000,000` (`MAX_FFT_POINTS`) | Same raw `rfft` power scaling and smallest-bin tie-break on both paths (1e-9 relative tie tolerance on the FFT path); convolution buffers are `O(n)` |
| `welch_psd_series` / `spectrogram_series` (§2.11) | Direct segment DFTs `O(segments · nperseg · bins)` | visits `segments · nperseg · (nperseg/2+1) <= 40,000,000` (`MAX_SPECTRAL_VISITS`); spectrogram total entries (frequencies + centres + `sxx`) `<= 1,000,000` (`MAX_FEATURE_ENTRIES`) | Exact integer phase steps per bin (SciPy-reference rounding); checked before any segment runs / before allocating `sxx` |
| `lomb_scargle_series` (§2.11) | `O(observations · frequencies)` direct tau-rotated least squares (no FFT for uneven sampling) | point-frequency visits `observations · frequencies <= 40,000,000` (`MAX_LOMB_SCARGLE_VISITS`); flat output `<= 1,000,000` entries (`MAX_FEATURE_ENTRIES`) | Budget checked before evaluating any frequency; the frequency grid/range is validated first |
| `rolling_features_series` / `rolling_features_selected_series` (§2.11) / `rolling_features_window_selected_series` (§2.11) | `O(sum w_i)` | `sum w_i <= 16,000,000` (`MAX_ROLLING_WINDOW_SAMPLES`, shared with rolling mean/std) | Two-pointer pre-scan computes the exact total first; median by linear selection, stats without centred copies; selected variants evaluate only the requested columns |
| `ewma_std_series` (§2.10) | `O(n)` West incremental recurrence (one pass) | `n * (n + 1) <= 16,000,000` (`MAX_EWMA_STD_VISITS`, retained admission ceiling from the former direct two-pass evaluation) | Incremental weighted mean/sum-of-squares/bias-correction recurrences on the shift/scale-normalised series (no `1 - sum w^2` cancellation as `alpha -> 1`); ceiling checked before the scaled copy or any statistic runs |
| `feature_selection_series` / `multi_series_feature_selection_series` (`"mutual_info"` only, all discreteness modes) | `O(C * R^2)` brute force (no KD-tree) for CC/CD/DC; DD is `O(R log R)` but conservatively charged the same budget | `C * R * R <= 40,000,000` (`MAX_MUTUAL_INFO_PAIR_VISITS`; for the multi-entry export `C = n_series - 1` candidates and the error names that export) | Pair differences computed once and reused for radius + counts; other methods are `O(C * R)` with no work budget |
| `rfe_series` (§2.4) | Householder QR `O(R * Σ_m (m + 1)^2)` over every fitted size `m = k+1..=C` (one refit per elimination round) | `R * Σ_m (m + 1)^2 <= 40,000,000` (`MAX_QR_WORK`) and matrix entries `R * C <= 1,000,000` (`MAX_FEATURE_ENTRIES`) | Work summed from shape counts before any design is allocated; `least_squares_qr` errors on a singular reduced design instead of pseudo-inverting |
| SES / Holt / Holt-Winters / Theta fits | `O(starts * evals * n)` worst case; objectives stream SSE with no fitted-vector allocation | `starts * evals * n <= 40,000,000` (`MAX_FORECAST_FIT_SAMPLE_VISITS`) | Budgets: SES 3×500, Holt 4×1,000, Holt-Winters 4×2,000, Theta 3×500 evaluations; real fits converge far below the caps (Theta's deseasonalising path additionally carries the `MAX_SEASONAL_FILTER_VISITS` decomposition budget) |
| `rolling_mean_series`, `rolling_std_series` | `O(sum w_i)` per-window recomputation (no sliding state) | `sum w_i <= 16,000,000` (`MAX_ROLLING_WINDOW_SAMPLES`, shared with rolling features) | Two-pointer pre-scan computes the exact total first (and replaces the per-anchor binary search); values identical to the rolling-feature mean/std columns, evaluated allocation-free, overflow semantics unchanged |
| `rolling_mean_window_series`, `rolling_std_window_series`, `rolling_features_window_series` (§2.10) | `O(sum emitted w_i)` per-window recomputation | `sum emitted w_i <= 16,000,000` (`MAX_ROLLING_WINDOW_SAMPLES`, shared) | An allocation-free `O(n)` plan scan computes the exact emitted count/total first (feature-entry cap and work budget checked before ranges are iterated, the output allocated, or any window evaluated); same per-window arithmetic as the time-based exports |
| `ewma_series` | `O(n)` recurrence / `O(n)` convex recurrence | no budget beyond the input itself | One output per observation; `ewma_std_series` carries the retained admission ceiling above |
| `autocorrelation_series` | `O(n * max_lag)` direct; `O(n log n)` FFT autocovariances above the visit budget | direct pair visits `sum_{k=0..max_lag} (n-k) <= 40,000,000` (`MAX_AUTOCORRELATION_PAIR_VISITS`, lag-0 denominator pass included); FFT path requires `n <= 1,000,000` (`MAX_FFT_POINTS`), else `TooMuchWork` | FFT: zero-padded power spectrum inverted via the radix-2 FFT (same sums, FFT rounding; cross-checked against the direct sums in unit tests); lag 0 always exactly `1.0` |
| `partial_autocorrelation_series` (`"ywadjusted"`/`"ld"`) | FFT/direct autocovariances as ACF, plus Levinson-Durbin `O(max_lag^2)` | gamma pair visits as ACF (`MAX_AUTOCORRELATION_PAIR_VISITS`) **and** Levinson visits `max_lag * (max_lag - 1) <= 40,000,000` (`MAX_PACF_LEVINSON_VISITS`) | Levinson check first (lag-only, before any autocovariance); implied `max_lag <= 6,325` |
| `partial_autocorrelation_series` (`"ols"`) | Per-lag QR regressions `O(sum_k (n-k)(k+1)^2)` | total QR work `<= 40,000,000` (`MAX_QR_WORK`), per-design entries `<= 1,000,000` (`MAX_DESIGN_ENTRIES`) | Both checked from shape counts before any design is allocated (contract §10.8) |
| `seasonal_decompose_series` | `O(trend_count * filter_len)` filter visits, centred or one-sided (`filter_len = period + 1` even, `period` odd) | visits `<= 40,000,000` (`MAX_SEASONAL_FILTER_VISITS`) | Filter recomputed per window (no prefix/sliding sum, so extreme-value overflow behaviour is unchanged); a period near `n/2` is quadratic without the budget; extrapolation adds only the two `O(npoints)` edge-line fits |
| `stl_decompose_series` (§10.9) | `(outer_iter + 1) * inner_iter * ((n + 2·period)·(seasonal + 3) + n·(trend + low_pass))` LOESS/moving-average visits | `<= 400,000,000` (`MAX_STL_VISITS`) | Checked after window/period resolution and before any workspace allocation or smoothing; one pass is `O(n·(seasonal + trend + low_pass))` plus the `O(n·period)` low-pass moving averages, and robust defaults run `16 × 2` passes |
| `mstl_decompose_series` (§10.9) | the sum of the STL formula above over every per-period fit: `iterations × sum_i (outer_iter + 1) × inner_iter × ((n + 2·period_i)·(seasonal_i + 3) + n·(trend_i + low_pass_i))` | the summed visits `<= 400,000,000` (`MAX_STL_VISITS`, shared) | Checked after all periods/windows resolve and before any workspace allocation or smoothing; the single-period case forces one iteration (statsmodels), multi-period defaults run `2` iterations |
| `augmented_dickey_fuller_series` | QR `O(observations * parameters^2)` explicit; autolag sums that product over every search candidate plus the final rerun allowance | QR work `<= 40,000,000` (`MAX_QR_WORK`), on top of `MAX_DESIGN_ENTRIES` | Entries alone admit a ~1,000×1,000 design at ~1e9 QR operations; products are checked before allocating |
| `kpss_test_series` | `O(n * (covlags + lags))` autocovariance pair visits (automatic-lag scan + long-run-variance estimator) | each scan `<= 40,000,000` visits (`MAX_KPSS_PAIR_VISITS`), checked before its loop | Explicit lags near `n` are quadratic without the budget; the trend-residual fit is linear |
| `phillips_perron_series` (§10.9) | `O(n * (n_init + lags))` autocovariance pair visits over the `n - 1` regression residuals (automatic-bandwidth scan `sum_{i=0..n_init} (m-i)` + Newey-West estimator `sum_{i=1..L} (m-i)`) | each scan `<= 40,000,000` visits (`MAX_PP_PAIR_VISITS`), checked before its loop | Explicit lags near `n` are quadratic without the budget; the PP regression itself is a fixed three-column QR solve, linear in `n` |
| `zivot_andrews_test_series` (§10.9) | Break-loop QR `O(candidates * rows * parameters^2)` with `candidates = n - 2*floor(n*trim)`, `rows = n - used_lag - 1` and `parameters = used_lag + basecols` (`basecols` 4 for `"c"`/`"t"`, 5 for `"ct"`) | `<= 200,000,000` (`MAX_ZA_WORK`), plus `MAX_DESIGN_ENTRIES` on one design; the up-front ADF search charges its own `MAX_QR_WORK` | Checked before any break design is allocated; the loop is one ADF-sized fit per candidate, so the single-fit QR budget would reject ordinary series |
| `arch_lm_test_series` (§10.17) | `O(rows * parameters^2)` Householder-QR work with `rows = n - lags`, `parameters = lags + 1` | `<= 40,000,000` (`MAX_QR_WORK`) and `<= 1,000,000` design entries (`MAX_DESIGN_ENTRIES`), both checked before the design is allocated | An explicit lag near `n` is quadratic in `n`; the default lag is capped at 10 |
| `garch_volatility_series` (§10.17) | `(starts * evaluations_per_start + 16 + 1) * n` likelihood sample visits (optimiser, starting grid and returned variance path) plus `horizon` forecast steps | `<= 40,000,000` (`MAX_GARCH_FIT_VISITS`); `starts = 5`, evaluations per start derived from the budget and clamped to `100..=2,000` (below 100 errors `TooMuchWork`) | Each evaluation is one streaming pass over the series (no per-evaluation allocation); the fixed 16-candidate starting grid and the final path are charged too, so the budget bounds every likelihood pass of the synchronous WASM call |
| `gjr_garch_volatility_series` (§10.17) | `(starts * evaluations_per_start + 64 + 1) * n` likelihood sample visits (optimiser, GJR starting grid and returned variance path) plus `horizon` forecast steps | `<= 40,000,000` (`MAX_GARCH_FIT_VISITS`, shared); `starts = 5`, evaluations per start derived from the budget and clamped to `100..=2,000` (below 100 errors `TooMuchWork`) | Each evaluation is one streaming pass over the series (no per-evaluation allocation); the fixed 64-candidate GJR starting grid and the final path are charged too, so the budget bounds every likelihood pass of the synchronous WASM call |
| `egarch_volatility_series` (§10.17) | `(starts * evaluations_per_start + 48 + 1) * n` likelihood sample visits (optimiser, EGARCH starting grid and returned variance path) plus `horizon` forecast steps | `<= 40,000,000` (`MAX_GARCH_FIT_VISITS`, shared); `starts = 5`, evaluations per start derived from the budget and clamped to `100..=2,000` (below 100 errors `TooMuchWork`) | Each evaluation is one streaming pass over the series (no per-evaluation allocation); the fixed 48-candidate EGARCH starting grid and the final path are charged too, so the budget bounds every likelihood pass of the synchronous WASM call |
| `granger_causality_series` (§10.9) | `sum_{L=1..max_lag} (n-L) * ((2L+1)^2 + (L+1)^2)` Householder-QR work (joint plus restricted design per lag) | `<= 40,000,000` (`MAX_QR_WORK`), plus `MAX_DESIGN_ENTRIES` on the largest joint design `(n-L) * (2L+1)` | Summed over every lag and checked before any design is allocated; a large `max_lag` relative to `n` is cubic without the budget |
| `ar_forecast_series` | QR `O(observations * parameters^2)` + fitted/forecast prediction `O((observations + horizon) * order)` | total work `<= 40,000,000` (`MAX_QR_WORK`), on top of `MAX_DESIGN_ENTRIES` / `MAX_FORECAST_POINTS` | `horizon * order` is unbounded without the budget (horizon alone may be 1,000,000) |
| `var_*_series` (§2.12, §10.15) | Fit QR `n_series * nobs * params^2` (selection sums it over `p = 1..=maxlags`); MA/orthogonalisation `(sum_h min(h,p) + 3*periods + 1) * n_series^3 + periods * n_series^2`; prediction `steps * n_series * (1 + n_exog + order * n_series)` | QR and MA/prediction work each `<= 40,000,000` (`MAX_QR_WORK` / `MAX_VAR_VISITS`), designs `<= 1,000,000` entries, outputs `<= 1,000,000` entries and `steps * n_series <= 1,000,000` forecast points | All checked from shape/order counts before any design, factor or forecast buffer is allocated |
| `johansen_cointegration_series` (§2.13, §10.18) | Level detrending `2 * observations * n_series` for the mean (`det_order = 0`) or `9 * observations * n_series` for the linear-trend QR (`det_order = 1`); auxiliary QR `2 * n_series * T * (k_ar_diff*n_series + d + 1)^2` with `T = observations - k_ar_diff - 1`, `d = 1` when `det_order >= 0` (the shared design is factorised once per target column); moment products `T * 2*n_series^2`; eigen/normalisation `128 * n_series^3` | `<= 40,000,000` (`MAX_JOHANSEN_VISITS`); the aggregate QR term also `<= 40,000,000` (`MAX_QR_WORK`); design `<= 1,000,000` entries; output `<= 1,000,000` entries | All checked from shape counts before any matrix is allocated |
| `vecm_fit_series` / `vecm_forecast_series` (§2.14, §10.19) | Layout `T * K * (k_ar_diff + 1)`; augmented QR `(3*K + d) * T * (q + 1)^2` with `q = k_ar_diff*K + out + n_exog` (two target blocks then the `K` short-run equations); moment products `T * (K^2 + K*(K+d) + (K+d)^2)`; eigen/normalisation `128 * (K+d)^3 + 4*r^3`; prediction `steps * K * (out + n_exog + k_ar*K)` | Fit `<= 40,000,000` (`MAX_VECM_VISITS`); the aggregate QR term also `<= 40,000,000` (`MAX_QR_WORK`); design `<= 1,000,000` entries; output `<= 1,000,000` entries; `steps * K <= 1,000,000` forecast points and prediction `<= 40,000,000` (`MAX_VAR_VISITS`) | All checked from shape counts before any matrix is allocated |
| `varmax_fit_series` / `varmax_forecast_series` (§2.15, §10.20) | `evaluations * per-evaluation` (one shared pool: the two-step start runs first) with one evaluation = filter pass `rows * (m^3 + K*m^2 + K^3)` + Lyapunov doubling `<= 256*m^3` + stationarity retraction `(1 + 12) * (24 * ((p*K)^3 + (q*K)^3) + 26 * ((p*K)^2 + (q*K)^2))` (certified Gelfand upper bounds), plus the two-step OLS start with its rank-deficient ridge retry `K * (2*rows*regressors^2 + regressors^3)`, the inverse-Hessian workspace `parameters^2`, the final radius check, the observed-information Hessian `2*parameters^2` likelihood evaluations (no retraction) and the forecast propagation | `<= 400,000,000` (`MAX_VARMAX_FIT_VISITS`); one evaluation pool `200..=4,000` (derived from the budget; below 200 errors `TooMuchWork`); the fallbacks run only with the remaining `>= 100` evaluations; output `<= 1,000,000` entries and `steps * K <= 1,000,000` forecast points (`3 * steps * K <= 1,000,000` with intervals) | All checked from shape/order counts before any matrix is allocated; each filter pass also enforces `MAX_STATESPACE_VISITS` |
| forecast-options smoothers (§2.5, §10.12) | `O(candidates * starts * evals * n)` worst-case visits, plus one `horizon` term for a Holt-Winters search's winner forecasts (per-candidate fits generate fitted values only), plus 301·n Box-Cox estimate visits when estimating `lambda` | `<= 40,000,000` (`MAX_FORECAST_FIT_SAMPLE_VISITS`) | Expanded starts: SES 7×500, Holt 8×1,000, Holt-Winters 6×2,000 per candidate; the error names the options export |
| `seasonal_naive_forecast_options_series` (§2.5, §10.12) | `candidates * n + horizon` visits for the whole period search (pipeline/fit visits per candidate plus winner-only forecast visits, charged before the loop; explicit-period path is `candidates = 1`; losing candidates generate no horizon forecasts) plus 301·n Box-Cox estimate visits when estimating `lambda` | `<= 40,000,000` (`MAX_FORECAST_FIT_SAMPLE_VISITS`) | The error names the options export |
| `ar_forecast_options_series` (§2.5, §10.12) | Explicit-order path: the `ar_forecast_series` QR + prediction work plus 301·n estimate visits; search path: sum over candidate orders of the same per-order work, plus 301·n estimate visits | `<= 40,000,000` (`MAX_QR_WORK`), plus `MAX_DESIGN_ENTRIES` (per candidate on the search path) | Each candidate (or the single explicit fit) is budgeted as a full fit-plus-forecast, estimate included, before any design is allocated and before `lambda` is estimated; on the search path the winner's fit is retained (horizon forecasts generated once, covered by the per-candidate `horizon · order` terms — no winner refit) |
| `forecast_backtest_series` (§2.5, §10.14) | Sum over folds of the per-fold fit plus horizon-forecast worst case: smoother `starts · evals · train_n + horizon`; AR `observations · parameters² + (observations + horizon) · order`; Theta `3·500·train_n` plus `(period+1)·train_n` classical-filter visits plus `horizon`; seasonal-naive `train_n + horizon` (each fold generates its whole `horizon`-step forecast, one charged visit per step, as the §10.12 searches charge their winner's deferred forecasts) | `<= 400,000,000` (`MAX_BACKTEST_VISITS`), checked after fold construction and before the first refit; each fold also carries its own per-fit budget | A small `step` over a long series multiplies the per-fit caps by the fold count |
| `arima_forecast_series` (§2.5, §10.13) | Worst-case CSS objective visits `((starts + polish) × evaluations + 1) × (m·(degA+degT+1)·(g+1) + rows·(g²+g+1))` (the `+ 1` is the final CSS re-evaluation at the incumbent) + horizon prediction visits + setup visits `m·(total_lag+1)·(g+1) + rows·(total_lag+1) + total_lag²`; summed over search candidates | `<= 400,000,000` (`MAX_ARIMA_FIT_VISITS`); aligned-stage entries `<= 16,000,000` (`MAX_ARIMA_STAGE_ENTRIES`) | Lag-term visits (cheaper than smoother sample visits); checked before optimisation over the differenced series length the spec leaves. The setup charge puts differencing/alignment/integration inside the work budget, and the stage cap keeps that allocation memory-safe |
| `ar_exog_forecast_series` / `ar_direct_forecast_series` (§2.5, §10.13) | QR `O(rows · params²)` (direct: summed over steps) + prediction visits | `<= 40,000,000` (`MAX_QR_WORK`), on top of `MAX_DESIGN_ENTRIES` per fit | Checked from shape counts before any design is allocated |
| `residual_diagnostics_series` (§10.13) | Direct ACF pair visits `n · max_lag` | `<= 40,000,000` (`MAX_AUTOCORRELATION_PAIR_VISITS`, shared) | Checked before the centred copy is allocated |
| `ets_forecast_series` (§2.5, §10.13) | `O(candidates * starts * evals * n)` smoothing visits plus `2 * horizon * filter_dimension^3` interval propagation (two dense `d x d` matrix products per step) | `<= 400,000,000` (`MAX_ETS_FIT_VISITS`) | Worst case 12 candidates x 6 starts x 800 evaluations; the general Kalman core is separately capped at `observations * state_dim^3 <= 400,000,000` (`MAX_STATESPACE_VISITS`) plus `observations * state_dim <= 4,000,000` stored state entries (`MAX_STATESPACE_STATE_ENTRIES`) |
| `unobserved_components_forecast_series` (§2.5, §10.16) | `O(starts * evals * n * state_dim^3)` dense Kalman covariance work plus `2 * horizon * state_dim^3` forecast propagation | `<= 400,000,000` (`MAX_UC_FIT_VISITS`) | `starts = clamp(params + 1, 4, 6)`; evaluations per start derived from the budget and clamped to `100..=600` (below 100 errors `TooMuchWork`); the core filter also enforces `MAX_STATESPACE_VISITS`/`MAX_STATESPACE_STATE_ENTRIES` per pass |
| resampling / lag / differencing / seasonal-naive | linear in input + output | `MAX_RESAMPLED_POINTS` / `MAX_FEATURE_ENTRIES` / `MAX_FORECAST_POINTS` (1,000,000 each) | Checked before allocating |
| `merge_series` / `align_series` / `align_series_onto_inferred_grid` | linearithmic in total input (set ops + exact lookups) | output entries `rows x series <= 1,000,000` (`MAX_MULTISERIES_ENTRIES`); inferred grid points additionally capped by `MAX_RESAMPLED_POINTS` | Checked before allocating/looking up; `sort_series`/`deduplicate_series`/`concat_series` outputs are bounded by the input length (no entry cap) |

Measured timings (development machine, release builds, 2026-12-15;
indicative single runs — re-measure locally with the ignored
`scale_timing_report` test:
`cargo test --release --locked scale_timing_report -- --ignored --nocapture`,
plus the committed Node script `examples/node_timing.cjs` over the
`--target nodejs` package). The reproducible median-of-5 baseline
(recorded JSON plus generated report, with a `--compare` mode
using generous 2.0×-plus-25 ms thresholds) is
`docs/timing-baseline.json` / `docs/timing-report.md`, driven by
`python3 verification/timing_audit.py` — manual only, never a
hook; see the paragraph after the table. Pre-change
native baselines on the same harness were FFT 784 ms @8,000,
rolling features 384 ms @4,000 full window, and MI 35/220 ms
@1,600/4,000 rows; the post-change figures are:

| Call | Native release | Node WASM (`--target nodejs`) |
| --- | --- | --- |
| `dominant_fft_series` n=1,000 / 8,000 / 100,007 / 262,144 | 11.8 ms / 2.1 ms / 33.9 ms / 80.4 ms (n=8,000 was 784 ms pre-change) | — / 3.8 ms / 44.9 ms @100,000 / — |
| `rolling_features_series` n=4,000 full window (Σw≈8.0M) | 168 ms (384 ms pre-change) | 334 ms |
| `rolling_features_series` n=100,000, ~100-sample windows (Σw≈10M) | 232 ms | 302 ms |
| `feature_selection_series` MI 1,600×2 / 4,000×2 | 27 ms / 184 ms (35/220 ms pre-change) | 66 ms / 239 ms |
| Holt-Winters n=444 / 2,000 / 5,000 (smooth series, early convergence) | 1.7 / 5.9 / 16.5 ms | 3.8 / 6.2 ms / — |
| `rolling_mean_series` / `rolling_std_series` n=4,000 full window (Σw≈8.0M); n=100,000, ~100-sample windows (Σw≈10M) | 5.8 / 41.7 ms; 6.4 / 51.3 ms | — |
| `autocorrelation_series` n=100,000 lag=1,000 (FFT path; direct would be ~99.6M visits) | 14.5 ms | — |
| `partial_autocorrelation_series` n=100,000 lag=1,000 (FFT gamma + Levinson) | 15.4 ms | — |
| `seasonal_decompose_series` n=20,000 period=1,000 (~19.0M filter visits) | 50.6 ms | — |
| `stl_decompose_series` n=20,000 period=1,000 (~292.3M visits, defaults) | 2,822 ms | — |
| `augmented_dickey_fuller_series` n=2,000 lag=100 (1,899×102 QR, ~19.8M units) | 15.7 ms | — |
| `ar_forecast_series` n=1,200 order=100 horizon=100 (~11.3M units) | 8.8 ms | — |

At the budget caps the worst accepted calls are therefore on the
order of a few hundred milliseconds in Node WASM on this machine
(slower devices proportionally more). Period searches charge
their horizon once (winner forecasts only), so e.g. a
999-candidate seasonal-naive search at `horizon = 1,000,000`
costs ~2M charged visits, not ~1e9 forecast pushes; over-budget calls fail after
an `O(n)` shape/window scan (rolling) or an `O(1)` shape product
(ACF/PACF/seasonal/QR), not after the heavy computation — the
scale report shows the over-budget ADF/AR shapes rejecting in
microseconds. The golden fixtures (≤468 samples) are far below
every budget and are unaffected (the FFT autocovariance path only
engages above 40,000,000 direct pair visits, far beyond fixture
sizes, so fixture arithmetic is unchanged).

Reproducible baseline (manual only — never in the fast/pre-push
hooks, no CI bench service): `docs/timing-baseline.json` records,
per deterministic `scale_timing_report` shape (including the two
over-budget ADF/AR rejects, whose `err` outcome is itself checked)
and per Node WASM shape from `examples/node_timing.cjs` (the
subset tabulated above; the FFT shape is the native `n=100007`,
tabulated rounded as @100,000), the outcome and every run of a
median-of-5 release measurement; `docs/timing-report.md` is
generated from it. Re-measure and compare on the recording
machine with:

```sh
wasm-pack build --release --locked --target nodejs --out-dir pkg
python3 verification/timing_audit.py --compare docs/timing-baseline.json
python3 verification/timing_audit.py --json-out docs/timing-baseline.json --md-out docs/timing-report.md   # re-record, same change
```

`--compare` fails only when a median exceeds both 2.0× and +25 ms
over its baseline (an outcome flip or a missing/new shape always
fails), so it catches constant-factor regressions (per-window
allocation creeping back, a budget check bypassed) without
flaking on small shapes. The table above is the historical
2026-12-15 single-run record kept for the pre/post-optimisation
comparison; the baseline supersedes it as the reproducible one.

### 2.7 Calendar/frequency exports (contract §10.4)

Existing epoch-ms exports keep their signatures and defaults
unchanged; these are additive, explicit-opt-in calls. `zone` below
is trimmed, case-sensitive: `"UTC"`/`"Z"`, a fixed offset such as
`"+05:30"`, `"America/New_York"` (2007-2099 DST era), or
`"Europe/London"` (1996-2099); anything else errors
`UNKNOWN_TIME_ZONE` (no tz database is embedded — see the §10.4
decision for why the logic is Rust-side, not a JS `Intl` helper).

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `infer_frequency_series` | timestamps + `zone` | `string` label | Complete-pattern only (`>= 3` points): `MS`/`ME`/`QS-JAN`/`YS-JAN`/`B`/`D`/`W-MON`/`h`/`15min`/...; irregular or gappy axes error `IRREGULAR_FREQUENCY` (never guessed) |
| `has_regular_grid_series` | timestamps + `zone` | `boolean` | `true` iff inference would succeed — the explicit regular-grid gate for observation-order exports |
| `iso_timestamp_to_epoch_ms` | `text: string` | `bigint` epoch-ms | `YYYY-MM-DD[THH:MM[:SS[.fff]][Z\|±HH:MM]]`; naive = UTC; leap second `:60` rejected |
| `zoned_timestamp_to_epoch_ms` | `text` (no offset) + `zone` | `bigint` epoch-ms | Local wall time in `zone`; DST gap/overlap are `NONEXISTENT_LOCAL_TIME`/`AMBIGUOUS_LOCAL_TIME` errors |
| `epoch_ms_to_iso_timestamp` | `timestamp_ms: bigint` + `zone` | `string` | ISO in `zone` with the offset in effect (`Z` for UTC) |
| `business_day_grid_series` | `start_ms`, `end_ms` (`bigint`) + `zone` | `BigInt64Array` | Zone-local Mon-Fri midnights in `[start_ms, end_ms)`; no holidays; empty array when none |
| `resample_onto_inferred_grid_series` | series + `zone` + `mode` + `aggregation` + `max_gap_ms` | `Float64Array` | `"aggregate"` = per-lattice-bucket aggregation, empty bucket atomic error; `"interpolate"` = linear on lattice points, `max_gap_ms` gate; both reuse the §8 gap rules |
| `calendar_sine_series` | timestamps + `period: "day"\|"week"\|"month"\|"year"` (trimmed, case-sensitive, no empty default) + `zone` | `Float64Array`, one value per timestamp | `sin(π·f)`, `f` = epoch fraction of the containing zone-local period since its local-midnight start (Monday-start weeks; DST days/weeks/months/years at true epoch length, leap years included): `0` at each period start, `1` mid-period (`00:00`–`23:59` → `sin(0)`–`sin(π)` for `"day"`); a candidate feature series for testing date relevance (§10.10) |

### 2.8 Sorting, deduplication, and multi-series exports (contract §10.5)

The only exports accepting unsorted/duplicated input or several
series; every other export keeps strict single-series validation.
Multi-series inputs are one flat pair plus `series_lengths`
(`number[]`/`Uint32Array`, each entry one sub-series' count, in
order; sum must equal the flat length). Wrappers return values only
(row timestamps reconstruct per contract §10.5).

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `sort_series` | series (any order) + `direction: "ascending"\|"descending"` | `Float64Array` values in sorted order | **Stable both directions** (equal timestamps keep original order; descending ≠ reversed ascending); duplicates retained; axis = sorted input axis |
| `deduplicate_series` | series (any order) + `policy: "error"\|"first"\|"last"\|"mean"\|"sum"\|"min"\|"max"\|"count"` | `Float64Array`, one value per sorted unique timestamp | Stable-sorts ascending first, then collapses duplicate groups under the policy; `"error"` errors on the first duplicate group |
| `concat_series` | flat partition (`series_lengths`) | `Float64Array` stacked values | pandas `concat(axis=0)`; each chunk strict, no seam sort/dedupe |
| `merge_series` | flat partition + `join_mode: "inner"\|"outer"\|"left"` + `missing_policy: "error"\|"drop_row"` | Flat row-major `rows x series` | Rows = join set ascending, columns partition order; `"error"` = first missing sample errors, `"drop_row"` = pandas merge+`dropna` |
| `align_series` | flat partition + `grid_timestamps_ms` (strict axis) + `missing_policy` | Flat row-major `rows x series` on surviving grid rows | pandas `reindex(grid)` exact matches only — never interpolates (interpolate upstream first) |
| `align_series_onto_inferred_grid` | flat partition + `zone` + `missing_policy` | Flat row-major `rows x series` on the pooled lattice | Grid = §10.4 lattice over pooled timestamps (earliest..latest inclusive); rows reconstruct by counting lattice steps from the earliest pooled sample |

Missing policy (merge/alignment): `"error"` fails atomically on the
first incomplete row (`MISSING_SAMPLE`), `"drop_row"` omits it; no
complete rows is `EMPTY_RESULT`. There is no fill policy by design —
imputation/interpolation composes upstream explicitly. Output
entries capped at 1,000,000 (`MAX_MULTISERIES_ENTRIES`,
`TOO_MANY_ENTRIES`) before allocating.

### 2.9 Missing-data exports (contract §10.6)

The only exports treating NaN as missing; every other export keeps
the finite-or-error default. NaN = missing, `±∞` errors
(`NON_FINITE_VALUE`), timestamps strictly increasing (a duplicate
beside a NaN is still `DUPLICATE_TIMESTAMP`). Interpolation runs
over the observed (finite, non-NaN) samples only. Validation
order (contract §3/§10.6): series structure, then scalar/
method/kind parsing, then `ALL_MISSING` — in `upsample_series`
before `TOO_MANY_POINTS` — with `zero_fill` the parsed
all-missing exception.

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `impute_series` | series with NaN-marked missing samples + `method: "forward_fill"\|"back_fill"\|"zero_fill"` | `Float64Array`, one value per input sample | Forward fill: trailing/interior fill, leading run `UNRESOLVED_MISSING`, all-missing `ALL_MISSING`. Back fill mirrored. Zero fill: every missing → `0.0`, defined with zero observed samples. No gap gate (row fills on the dense axis). |
| `interpolate_series` | series with NaN missing + `kind` (below) + `max_gap_ms >= 0` | `Float64Array`, one value per input sample | Fills only runs between first/last observed; leading/trailing `UNRESOLVED_MISSING`, all-missing `ALL_MISSING`, single observed + missing unresolved; bracketing gap `> max_gap_ms` errors `GAP_TOO_LARGE` (boundary passes), validated in run order. |
| `upsample_series` | series (NaN rows dropped; finite-only also accepted) + grid + `max_gap_ms` + `kind` | `Float64Array`, one value per grid point | §8.2 rules over observed samples for every kind: no extrapolation outside `[first observed, last observed]`, exact points exempt from the gate, bracketing gap `> max_gap_ms` refuses. Kind `"linear"` on finite input reproduces `upsample_series_linear`. |

Kinds (`kind`, trimmed case-sensitive, no empty default):
`"linear"` (§8.2 time-weighted — pandas `interpolate` is
positional instead, a documented deviation), `"nearest"` (time
distance, ties to the earlier sample), `"previous"`/`"next"`
(SciPy steps), `"cubic_spline"` (SciPy `CubicSpline` default
not-a-knot over the observed samples; 2 points = line, 3 =
quadratic; finite-checked throughout). No polynomial kind
(no defensible stability bound — contract §10.6).
Missingness in the golden cases is seeded (`1234`, recorded per
case with explicit `missing_indices`) on the real fixtures plus
`synthetic_seeded`.

### 2.10 Count-based and EWMA rolling exports (contract §10.7)

Additive opt-ins; the §7 trailing-time exports (§§2.2/2.3 above)
stay the default with unchanged signatures, semantics, and budget.
Count windows count observations (irregular spacing is valid);
EWMA is observation-order with an explicit parameter mode.

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `rolling_mean_window_series` | series + `kind` + `window` (observations) + `min_periods` | `Float64Array`, one mean per emitted anchor | Kinds `"trailing_count"`/`"centred"`/`"forward"` nominal ranges clipped to `[0, n)`; anchors with fewer than `min_periods` clipped samples omitted (never NaN); `min_periods == window` emits full windows only |
| `rolling_std_window_series` | as above | Population (`ddof=0`) std per emitted anchor | Same windows/emission as the mean; one-sample window → `0.0`; pandas `ddof=1` default is not used |
| `rolling_features_window_series` | as above | Flat `rows × 7` `[mean, std, min, max, median, slope, autocorr_lag1]` | Same columns over emitted windows (§10.2); mean/std columns equal the two exports above; centred/forward rows leak if paired with the anchor target |
| `ewma_series` | series + `mode` (`"alpha"`/`"span"`/`"halflife"`) + `parameter` + `adjust: boolean` | `Float64Array`, one EWMA mean per observation | pandas `ewm` conversions (`alpha`, `2/(span+1)`, `1 − 0.5^(1/halflife)`); `adjust=false` recursion vs `adjust=true` normalised weighted average |
| `ewma_std_series` | as above (resolved alpha must be `< 1`) | Bias-corrected EWMA std per observation | pandas `ewm(...).std()` formula, evaluated by West's one-pass incremental recurrence (accurate as `alpha -> 1` under both adjust rules, where direct `1 - sum w^2` cancels); first output `0.0` where pandas reports NaN; `alpha = 1` errors; retained admission ceiling `n·(n+1)` (§2.6) |

Count-window work (`sum` of emitted clipped sizes) shares the
`MAX_ROLLING_WINDOW_SAMPLES` budget with the trailing-time rolling
exports (§2.6). EWMA defines no finite window slice, so there are
no EWMA feature rows.

### 2.11 Expanded feature exports (contract §10.11)

Additive opt-ins; every default above is unchanged (the lag matrix
stays past-only, the fixed rolling exports keep seven columns,
`dominant_fft_series` keeps raw power). PSD scaling is pinned in
contract §10.11 before the exports: `"density"` =
`|DFT|²/(fs·Σw²)`, `"spectrum"` = `|DFT|²/(Σw)²`, constant detrend,
one-sided doubling except DC/Nyquist.

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `lag_lead_features_series(ts, values, lags, leads)` | series + `lags`/`leads: Uint32Array` (observation offsets `>= 1`, no repeats within a list, not both empty) | Flat `(n-max_lag-max_lead) × (len(lags)+len(leads))` | Caller order, lags then leads, non-contiguous allowed; **lead columns read after the target (leakage-prone)** and exist only here; pure contiguous lags reproduce `lag_features_series`; entry cap (§2.6) |
| `calendar_features_series(ts, features, zone)` | timestamps + comma-separated `features` list + supported `zone` | Flat `n × k` zone-local fields/cyclic encodings | Tokens: `hour,minute,second,millisecond,day,month,year,dayofyear,dayofweek` (Mon=0)`,quarter,weekend,hour_sin/hour_cos,dayofweek_sin/dayofweek_cos,month_sin/month_cos,dayofyear_sin/dayofyear_cos`; cyclic uses integer fields; zone always consulted (DST-aware); `n × k <= 1,000,000` entries (`MAX_FEATURE_ENTRIES`, checked before allocating) |
| `scale_matrix_series(fit_features, features, n_features, method)` | Flat fit + transform matrices (`× n_features`) + `"standard"\|"minmax"` | Transformed matrix (shape of `features`) | scikit-learn `StandardScaler`/`MinMaxScaler` defaults (population std; zero-variance/range columns scale 1; minmax unclipped); **fit on the training slice only** — parameters not returned, re-pass the fit matrix |
| `one_hot_encode_series(fit_values, values, n_features)` | Flat fit + transform matrices (`× n_features`) | Flat `rows × Σcategories` | Categories = fit columns' distinct values ascending (`-0.0`/`0.0` are the single zero category, as in scikit-learn); one `1` per column; unseen category errors (`UNKNOWN_CATEGORY`); fit on the training slice only for splits |
| `rolling_features_selected_series(ts, values, window_ms, columns)` | series + §7 window + comma-separated `columns` | Flat `n × k` selected §10.2 columns | Caller subset/order of `mean,std,min,max,median,slope,autocorr_lag1`; values identical to the fixed export's columns; shared rolling budget (§2.6) |
| `rolling_features_window_selected_series(ts, values, kind, window, min_periods, columns)` | as `rolling_features_window_series` + `columns` | Flat `rows × k` over emitted anchors | §10.7 count windows (trailing/centred/forward) with the selected columns; the fixed export is `k = 7` canonical; no EWMA variant (no finite slice) |
| `welch_psd_series(ts, values, fs, window, nperseg, noverlap, scaling, normalised)` | series + `fs > 0` + window (`boxcar\|hann\|hamming\|blackman\|bartlett\|flattop`) + `2 <= nperseg <= n`, `noverlap < nperseg` + `"density"\|"spectrum"` + bool | `[frequencies (bins), psd (bins)]` | SciPy `signal.welch` (`nfft=nperseg`, constant detrend, segment-mean average); frequencies `k·fs/nperseg`; `normalised` makes bins sum to 1; spectral work budget (§2.6) |
| `spectrogram_series(ts, values, fs, window, nperseg, noverlap, scaling, normalised)` | as `welch_psd_series` | `[frequencies (bins), segment_centres (segments), sxx (bins×segments)]` | SciPy `signal.spectrogram` per segment (no averaging), freq-major `sxx`, centres `(start+nperseg/2)/fs`; `normalised` per segment; total-entry cap (`bins+segments+bins×segments <= 1,000,000`) + work budget (§2.6) |
| `dominant_windowed_fft_series(ts, values, window, normalised)` | series (`n >= 2`, non-constant) + window + bool | `[period, power, bin, frequency, phase, normalised_power]` | Whole-series windowed periodogram (raw power, smallest-bin ties); `phase = arg(X_k)`; normalised share over non-DC bins, placed in the power slot when `normalised`; `dominant_fft_series` cap (§2.6) |
| `lomb_scargle_series(ts, values, frequencies, frequency_start, frequency_end, frequency_step, normalised, include_peak)` | series (`n >= 2`) + explicit grid (non-empty: every entry finite `> 0`; range args ignored) or range (`frequencies` empty: `start > 0`, `end > start`, `step > 0`); both need `>= 2` distinct frequencies after f64 rounding + two bools | `[frequencies (m), powers (m)]`, plus `[peak_frequency, peak_power]` when `include_peak` | SciPy `signal.lombscargle` defaults (`precenter=False`, `floating_mean=False`, uniform weights); x = seconds since first sample, so frequencies are angular (`rad/s`); `normalised` = SciPy `normalize` (raw `n/4` scaling vs mean-square); work budget over `n · m` (§2.6) |

### 2.12 Vector autoregression exports (contract §10.15)

Multivariate VAR(p) over a flat row-major `rows x n_series` matrix
(the `feature_selection_series` matrix convention) with an intercept
and optional flat row-major `rows x n_exog` exogenous matrix
(`n_exog = 0` = none, `exog` must then be empty). Reference:
statsmodels `VAR(endog, exog)` with the default `trend="c"` intercept
(`fit`, `select_order`, `forecast`, `irf`, `fevd`). A fitted VAR has
`order >= 1`; every criterion, coefficient and forecast uses exactly
the observations `order..rows` (order selection scores every candidate
on the common window `maxlags..rows`, statsmodels' `offset`).

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `var_fit_series(endog, n_series, exog, n_exog, order)` | flat endog matrix + `n_series >= 1` + optional flat exog matrix + `order >= 1` | Flat `[params, residuals, sigma_u, aic, bic, hqic, fpe]`: params `(1 + n_exog + n_series*order) x n_series` regressor-major (intercept, exog, lag 1..p), residuals `(rows-order) x n_series` time-major, `sigma_u` `n_series x n_series` | Equation-wise OLS by Householder QR; `rows - order > 1 + n_exog + n_series*order` (at least one residual degree of freedom); singular design or residual covariance errors instead of statsmodels' pseudo-inverse/NaN |
| `var_select_order_series(endog, n_series, exog, n_exog, maxlags)` | same matrix inputs + `maxlags >= 1` | Flat `maxlags * 4 + 4`: `[aic, bic, hqic, fpe]` for `p = 1..=maxlags` ascending, then the four selected orders (exact integers) | Lütkepohl criteria from the ML covariance `sse/nobs` (statsmodels `info_criteria`); deviation: statsmodels also considers `p = 0` when a trend/exog is present, this contract starts at `1` |
| `var_forecast_series(endog, n_series, exog, n_exog, order, steps, exog_future)` | as `var_fit_series` + `steps >= 1` + flat `steps x n_exog` future exog matrix (required iff `n_exog > 0`) | Flat `steps x n_series`, step-major | Recursive linear minimum-MSE forecast from the last `order` rows; the future exog path is caller-supplied, never extrapolated |
| `var_irf_fevd_series(endog, n_series, exog, n_exog, order, periods)` | as `var_fit_series` + `periods >= 1` | Flat orthogonalised IRFs `(periods+1) x n_series x n_series` (horizon, response, shock), then FEVD `n_series x periods x n_series` (response, horizon, shock) | `Phi_0 = I`, `Phi_h = sum_{j<=min(h,p)} Phi_{h-j} A_j`; orthogonalised by the lower Cholesky factor of `sigma_u` (`sigma_u = P P'`) in the given variable order (no reordering); FEVD rows sum to 1; a singular `sigma_u` errors |

Work budgets (§2.6): fit QR `n_series * nobs * params^2`; MA/
orthogonalisation `(sum_h min(h,p) + 3*periods + 1) * n_series^3 +
periods * n_series^2`; prediction `steps * n_series * (1 + n_exog +
order * n_series)`.

Validation order: matrix shape (`n_series >= 1`, non-empty,
`endog.len()` divisible by `n_series`), finite endog entries, exog
matrix shape/finiteness, the scalar parameter (`order`/`maxlags`/
`steps`/`periods`; `order` first when several are invalid), observation
sufficiency, then the work budgets
(§2.6) and output caps. Every error is the stable `[CODE] message`
`Result` of §1.1 (`INVALID_VAR_SHAPE`, `INVALID_VAR_ORDER`,
`INVALID_PERIODS`, `INSUFFICIENT_OBSERVATIONS`, `SINGULAR_DESIGN`,
`SINGULAR_RESIDUAL_COVARIANCE`, `TOO_MUCH_WORK`, `DESIGN_TOO_LARGE`,
`TOO_MANY_ENTRIES`, `TOO_MANY_FORECASTS`, `NON_FINITE_VALUE`,
`NON_FINITE_RESULT`); no non-finite value is ever returned.

### 2.13 Johansen cointegration rank test (contract §10.18)

Multivariate Johansen test over the same flat row-major
`rows x n_series` matrix convention as §2.12 (observation order, no
timestamp axis), with at most 12 series (the critical-value tables'
range). Reference: statsmodels
`tsa.vector_ar.vecm.coint_johansen(endog, det_order, k_ar_diff)`
(pinned 0.15.0).

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `johansen_cointegration_series(endog, n_series, k_ar_diff, det_order)` | flat endog matrix + `1 <= n_series <= 12` + `k_ar_diff >= 0` + `det_order` in `-1/0/1` | Flat `n_series^2 + 9*n_series`: `[eig (k), evec (k*k row-major), trace_stat (k), max_eig_stat (k), trace_crit (k*3), max_eig_crit (k*3)]` | VAR(`k_ar_diff`) auxiliary regressions by Householder QR; `S00/S01/S11/S10` moment matrices with divisor `T`; generalized eigenproblem solved through its symmetric reduction (Jacobi); eigenvectors normalised `d' S11 d = I` and sign-pinned per column (first non-zero entry positive); statistics `-T*sum ln(1-lambda)` / `-T*ln(1-lambda)`; critical values from the MacKinnon-Haug-Michelis tables at `n = k - rank` series |

`det_order` selects the deterministic terms exactly as statsmodels:
`-1` none, `0` a constant in the auxiliary regressions, `1` a linear
trend removed from the levels plus a constant in the auxiliary
regressions. Eigenvalues are returned in decreasing order and the
critical-value blocks are rank-major with the 90/95/99% levels.

Validation order: matrix shape (`n_series >= 1`, non-empty,
`endog.len()` divisible by `n_series`), finite endog entries,
`det_order` in `-1..=1`, `n_series <= 12`, observation sufficiency
(`T > k_ar_diff * n_series + d`, `d = 1` when `det_order >= 0`),
work budget, design cap, output cap. Errors are the stable
`[CODE] message` `Result` of §1.1 (`INVALID_VAR_SHAPE`, `EMPTY_INPUT`,
`NON_FINITE_VALUE`, `INVALID_DET_ORDER`, `UNSUPPORTED_SERIES_COUNT`,
`INSUFFICIENT_OBSERVATIONS`, `SINGULAR_DESIGN`,
`SINGULAR_RESIDUAL_COVARIANCE`, `TOO_MUCH_WORK`, `DESIGN_TOO_LARGE`,
`TOO_MANY_ENTRIES`, `NON_FINITE_RESULT`); no non-finite value is ever
returned.

### 2.14 Vector error-correction model exports (contract §10.19)

Multivariate VECM over the same flat row-major `rows x n_series` matrix
convention as §2.12 (observation order, no timestamp axis), with an
optional flat row-major `rows x n_exog` exogenous matrix and
`k_ar_diff >= 0` lagged differences (`k_ar = k_ar_diff + 1` lags in
levels). Reference: statsmodels
`tsa.vector_ar.vecm.VECM(endog, exog, k_ar_diff, coint_rank,
deterministic)` (`fit`, `predict`; pinned 0.15.0).

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `vecm_fit_series(endog, n_series, exog, n_exog, k_ar_diff, coint_rank, deterministic)` | flat endog matrix + `n_series >= 1` + optional flat exog matrix + `k_ar_diff >= 0` + `0 <= coint_rank <= n_series` + deterministic string | Flat `[beta (k*r), det_coef_coint (d*r), alpha (k*r), gamma (k*k*p), det_coef (k*out), exog_coefs (k*e), sigma_u (k*k), aic, bic, hqic]` | Two-step reduced-rank ML: residualise `dy` and the lagged levels on the short-run regressors, generalized eigenproblem for `beta`, normalise `beta[:r] = I`, then `alpha`/`gamma`/`sigma_u` by OLS |
| `vecm_forecast_series(..., steps, exog_future)` | as above + `steps >= 1` + flat `steps x n_exog` future exog matrix (required iff `n_exog > 0`) | Flat `steps x n_series`, step-major | Level forecasts from the VECM's implied VAR(`k_ar`) representation iterated from the last `k_ar` rows; deterministic terms continued as statsmodels |

`deterministic` is trimmed and case-sensitive: `""`/`"n"`/`"nc"` none,
`"co"` a constant outside the cointegration relation, `"ci"` a constant
inside it, `"lo"`/`"li"` a linear trend outside/inside, and `"coli"`,
`"cili"`, `"colo"`, `"cilo"` for the documented combinations (the
statsmodels menu without seasons or `exog_coint`). Inside terms enter
the cointegration relation (`det_coef_coint`, rows constant then trend);
outside terms enter the short-run regression (`det_coef`, columns
constant then trend) before the exogenous columns.

The information criteria extend the §2.12 formulas to the VECM:
`ln|sigma_u| + c * m / T` with `c = 2` (AIC), `ln T` (BIC) and
`2 ln(ln T)` (HQIC), and the reduced-rank free-parameter count
`m = k_ar_diff*K^2 + K*(out + n_exog) + 2*K*r - r^2 + d*r` (`alpha`,
`beta` up to its `r^2` normalisation restrictions, the short-run
matrices, the outside deterministic terms and the exogenous
coefficients). `sigma_u` is the maximum-likelihood covariance
(divisor `T`), as statsmodels returns it.

Validation order: matrix shape (`n_series >= 1`, non-empty,
`endog.len()` divisible by `n_series`), finite endog entries, exog
matrix shape/finiteness, the deterministic string, `coint_rank <=
n_series`, then (forecast only) `steps >= 1`, observation sufficiency
(`T = rows - k_ar > k_ar_diff * n_series + out + n_exog`), the forecast
point cap, future-exog shape/finiteness, the prediction work budget,
and finally the fit work budget, design cap and output cap. Errors are
the stable `[CODE] message` `Result` of §1.1 (`INVALID_VAR_SHAPE`,
`EMPTY_INPUT`, `NON_FINITE_VALUE`, `INVALID_EXOG_SHAPE`,
`UNKNOWN_DETERMINISTIC`, `INVALID_COINT_RANK`,
`INSUFFICIENT_OBSERVATIONS`, `INVALID_HORIZON`,
`INVALID_FUTURE_EXOG_SHAPE`, `SINGULAR_DESIGN`,
`SINGULAR_RESIDUAL_COVARIANCE`, `TOO_MUCH_WORK`, `DESIGN_TOO_LARGE`,
`TOO_MANY_ENTRIES`, `TOO_MANY_FORECASTS`, `NON_FINITE_RESULT`); no
non-finite value is ever returned.

### 2.15 VARMAX(p, q) exports (contract §10.20)

Stationary vector ARMA with a polynomial trend and optional exogenous
regressors over the §2.12 flat row-major `rows x n_series` matrix
convention. Reference: statsmodels
`tsa.statespace.varmax.VARMAX(endog, exog, order=(p, q), trend=...)`
with its defaults (`error_cov_type="unstructured"`,
`measurement_error=False`, `enforce_stationarity=True`,
`enforce_invertibility=True`; pinned 0.15.0). `p >= 1`, `q >= 0`, and
`trend` is trimmed and case-sensitive: `""`/`"n"` none, `"c"` constant,
`"t"` linear trend, `"ct"`/`"tc"` both (`""` and `"tc"` are crate
aliases; statsmodels accepts `"n"` and `"ct"`); the trend row of
observation `t` is `(t + 1)^power`, `trend_offset = 1`.

| Export | Inputs | Output | Semantics |
| --- | --- | --- | --- |
| `varmax_fit_series(endog, n_series, exog, n_exog, ar_order, ma_order, trend)` | flat endog matrix + `n_series >= 1` + optional flat exog matrix + `p >= 1` + `q >= 0` + trend string | Flat `[params (m), bse (m), log_likelihood, aic, bic, hqic]` with `m = k*d + p*k^2 + q*k^2 + k*e + k*(k+1)/2` | Multivariate Kalman-filter MLE (statsmodels parameter order `[trend, ar, ma, exog, chol]`, positive Cholesky diagonal); AR stationary and MA invertible by construction; standard errors from the observed-information Hessian (eigenvalue-clipped when it is singular or indefinite) |
| `varmax_forecast_series(..., steps, exog_future, alpha)` | as above + `steps >= 1` + flat `steps x n_exog` future exog matrix (required iff `n_exog > 0`) + `alpha` (`0` = none, else in `(0, 1)`) | Flat `steps x n_series` forecasts, step-major; `alpha > 0` appends lower then upper bounds (`3 * steps * k` entries, capped at 1,000,000 like every flat output) | Propagates the filtered state with the future exog path and continued trend; half-widths `z_{1-alpha/2} sqrt(diag(Z P_h Z'))` |

The parameter vector mirrors statsmodels: trend equation-major with the
trend powers inner, `ar[j, i, l]` the coefficient of `y_{t-i-1, l}` in
equation `j` (MA identical), `exog[j, c]` equation-major, then the
row-major lower triangle of the Cholesky factor of the innovation
covariance. AIC/BIC/HQIC are statsmodels' `MLEResults` formulas
`-2 l + 2 m`, `-2 l + m ln n`, `-2 l + 2 ln(ln n) m`. A fit whose AR
polynomial lands on the stationarity boundary is
`NON_STATIONARY_SYSTEM`. The fit is deterministic multi-start BFGS:
the statsmodels-style two-step start runs first with the whole work
pool and the zero-AR/MA and half-shrunk fallbacks only with what it
leaves (at least 100 evaluations). The VARMA likelihood is multi-modal
for `q > 0`, so the returned point is the best of those starts within
the work budget (statsmodels itself warns about VARMA identification).

Validation order: matrix shape, finite endog entries, exog
shape/finiteness, trend string, `p >= 1`, observation sufficiency
(`rows > max(p, 1) + q` and `rows * n_series > m`), then (forecast)
`steps >= 1`, forecast-point cap, future-exog shape, `alpha`, then the
output cap and work budget. Errors are the stable `[CODE] message`
`Result` of §1.1 (`INVALID_VAR_SHAPE`, `EMPTY_INPUT`,
`NON_FINITE_VALUE`, `INVALID_EXOG_SHAPE`, `UNKNOWN_TREND`,
`INVALID_VARMAX_ORDER`, `INSUFFICIENT_OBSERVATIONS`, `INVALID_HORIZON`,
`INVALID_FUTURE_EXOG_SHAPE`, `INVALID_CONFINT_ALPHA`,
`SINGULAR_RESIDUAL_COVARIANCE`, `NON_FINITE_RESULT`,
`NON_STATIONARY_SYSTEM`, `TOO_MUCH_WORK`, `TOO_MANY_ENTRIES`,
`TOO_MANY_FORECASTS`); no non-finite value is ever returned.

## 3. Per-function Python reference and tolerances

Golden fixtures (`verification/fixtures/`) store Python-computed
`expected` values. Three implementations must agree: the fixture
generator, the independent pytest recomputation, and Rust
(`docs/verification-harness.md`). Unless a row says otherwise, golden
comparison is `|actual - expected| <= absolute + relative·|expected|`
with **native `1e-8` / WASM `1e-6`** (both), and integer-valued
results (counts, gaps, timestamps, rankings, indices) are compared
**exactly**. Measured maxima per function are generated in
[`docs/parity-report.md`](parity-report.md) — this table states the
*allowed* tolerance; the report states the *measured* error.

| Export | Python reference (pinned stack, `requirements-verification.txt`) | Tolerance |
| --- | --- | --- |
| `placeholder_summary` | NumPy reductions (`count/min/max/mean`); pytest recomputes independently | Global |
| `placeholder_mean` | `numpy.mean` | Global |
| `placeholder_count_in_window` | NumPy count over `[start, end)`; pandas equivalent in pytest | Exact (integer) |
| `crate_version` | — (no Python equivalent; exact `CARGO_PKG_VERSION`) | Exact (string) |
| `largest_gap_ms` / `count_gaps_over_ms` | `numpy.diff` max / strict-threshold count | Exact (integer ms) |
| `rolling_mean_series` | Generator: NumPy searchsorted trailing windows. Pytest: pandas time-based `rolling(window=Timedelta, min_periods=1)` | Global |
| `downsample_series` | Generator: explicit per-bucket NumPy aggregation. Pytest: pandas `resample(closed="left", label="left", origin=start)` restricted to `[start, end)` | Global |
| `upsample_series_linear` | Generator: `numpy.interp`. Pytest: SciPy `interp1d(kind="linear")` | Global |
| `impute_series` | pandas `Series.ffill()` / `bfill()` / `fillna(0)` on the seeded masked series (generator and pytest); unresolved edge runs pandas leaves as NaN error here | Global |
| `interpolate_series` | Generator: explicit observed-sample interpolation (time-weighted linear / time-nearest / steps / dense-solve not-a-knot). Pytest: SciPy `interp1d` kinds / `CubicSpline` default over the observed samples | Global |
| `upsample_series` | Generator: explicit observed-sample interpolation as above. Pytest: SciPy `interp1d` kinds / `CubicSpline` default over the observed (NaN-dropped) samples | Global |
| `infer_frequency_series` / `has_regular_grid_series` | pandas `DatetimeIndex.inferred_freq` (generator and pytest, in `zone`) | Exact (string/boolean) |
| `iso_timestamp_to_epoch_ms` / `zoned_timestamp_to_epoch_ms` | pandas `Timestamp` parsing / `tz_localize(zone)` | Exact (integer ms) |
| `epoch_ms_to_iso_timestamp` | pandas `Timestamp.tz_convert(zone).isoformat()` | Exact (string) |
| `business_day_grid_series` | pandas `bdate_range` (`CustomBusinessDay` mask) in `zone`, filtered to `[start, end)` | Exact (integer ms) |
| `resample_onto_inferred_grid_series` | pandas inferred-freq `date_range` lattice + per-bucket mean / `numpy.interp` (generator and pytest) | Global (interpolate); exact grid timestamps |
| `sort_series` | pandas `Series.sort_index(kind="stable")` both directions (generator and pytest) | Global (values copied exactly); exact sorted timestamps |
| `deduplicate_series` | pandas stable `sort_index` + `groupby(level=0)` `first`/`last`/`mean`/`sum`/`min`/`max`/`count` (generator and pytest) | Global; exact unique timestamps |
| `concat_series` | pandas `concat(axis=0)` of fixture slices (generator and pytest) | Global (values copied exactly); exact concatenated timestamps |
| `merge_series` | Generator: pandas `merge(how=...)` on indexes. Pytest: `reindex` on intersection/union/left index + `dropna` | Global; exact row timestamps |
| `align_series` | Generator: explicit exact-match rows. Pytest: pandas `reindex(grid)` (+ `dropna`) | Global; exact row timestamps |
| `align_series_onto_inferred_grid` | pandas pooled-index inferred-freq `date_range` lattice + exact-match rows / `reindex` (+ `dropna`); irregular pooled axes error (generator and pytest) | Global; exact grid timestamps |
| `descriptive_stats_series` | SciPy `scipy.stats.skew`/`kurtosis` (`bias=` per `bias_corrected`, Fisher) + NumPy `std(ddof=)` /sum/min/max/mean | Global |
| `rolling_std_series` | pandas `rolling(...).std(ddof=0)` over the time window; NumPy direct moments in the generator | Global |
| `autocorrelation_series` | statsmodels `acf(adjusted=, fft=, alpha=, bartlett_confint=)` (generator and pytest; flat `[acf, lower, upper]` when banded) | Global |
| `partial_autocorrelation_series` | statsmodels `pacf(method=ywadjusted\|ld\|ols, alpha=)` (generator and pytest; flat `[pacf, lower, upper]` when banded) | Global |
| `augmented_dickey_fuller_series` | statsmodels `adfuller(autolag=None)` explicit cases and `adfuller(autolag="AIC"/"BIC"/"t-stat", maxlag=None-or-explicit)` search cases, incl. MacKinnon p-values/critical values and the used lag; `exog` cases vs an independent NumPy recomputation of the documented design (statsmodels 0.15 has no exog mode) | Global |
| `kpss_test_series` | statsmodels `kpss(regression="c"/"ct", nlags="auto"/"legacy"/explicit)` incl. Table-1 p-value interpolation | Global |
| `phillips_perron_series` | arch `PhillipsPerron(trend="c"/"ct", lags=resolved)` (`test_type="tau"` for the statistic/p-value/1/5/10% critical values, `"rho"` for the Z-alpha cross-check) with the lag resolved by the documented auto/legacy rules; the 2.5% critical value inverts arch's adf-t p-value surface at 0.025 | Global |
| `zivot_andrews_test_series` | statsmodels `zivot_andrews(trim=, maxlag=, regression="c"/"t"/"ct", autolag="AIC"/"BIC"/"t-stat"/None)`: statistic, interpolated p-value, 1/5/10% critical values, base lag and break index; the p-value is the reference's simulated-table interpolation | Global (critical values exact table knots) |
| `arch_lm_test_series` | statsmodels `het_arch(resid, nlags)` (`None` for the `lags=0` default; the pinned 0.15.0 stack) | Global |
| `garch_volatility_series` | arch `arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")`: parameters/persistence/log-likelihood/AIC/BIC at 2% relative, conditional-variance path and `forecast(horizon=h).variance` at 5% relative (contract §10.17) | Per-case |
| `gjr_garch_volatility_series` | arch `arch_model(y, mean="Constant", vol="GARCH", p=1, o=1, q=1, rescale=False).fit(disp="off")`: parameters/persistence/log-likelihood/AIC/BIC at 2% relative, conditional-variance path and `forecast(horizon=h).variance` at 5% relative (contract §10.17) | Per-case |
| `egarch_volatility_series` | arch `arch_model(y, mean="Constant", vol="EGARCH", p=1, o=1, q=1, rescale=False).fit(disp="off")`: parameters/persistence/log-likelihood/AIC/BIC at 2% relative, conditional-variance path at 5%; the multi-step forecast is arch's seeded simulation mean (its analytic EGARCH forecast is one-step only) compared at 5% relative against the exact normal expectation (contract §10.17) | Per-case |
| `granger_causality_series` | statsmodels `grangercausalitytests(np.column_stack([y, x]), max_lag)` (`addconst=True`; every lag's `ssr_ftest`/`ssr_chi2test`/`lrtest`/`params_ftest` statistic and p-value) | Global |
| `seasonal_decompose_series` | statsmodels `seasonal_decompose(two_sided=, extrapolate_trend=)` for the explicit-period cases (NaN edges sliced to the contract's valid indices; extrapolated cases full-length); `period=0` cases vs statsmodels' own DatetimeIndex-frequency inference | Global |
| `stl_decompose_series` | statsmodels `STL(period=, seasonal=, trend=, low_pass=, robust=).fit(inner_iter=, outer_iter=)` (zero sentinels = the reference defaults; full-length components, no NaN edges) | Global |
| `mstl_decompose_series` | statsmodels `MSTL(periods=, windows=, iterate=, stl_kwargs=).fit()` (zero sentinels = the reference defaults; periods are required sorted/unique here, statsmodels sorts silently) | Global |
| `lag_features_series` | Explicit NumPy walks (generator); column-sliced shifted frames (pytest) | Global (values copied exactly in practice) |
| `rolling_features_series` | Explicit NumPy rolling rows (generator); pandas rolling aggregates + `numpy.polyfit` slopes + per-window statsmodels ACF (pytest) | Global |
| `rolling_mean_window_series` | Generator: explicit nominal-range loops. Pytest: pandas `rolling(window=N, min_periods=m, center=...)` (forward via reversed series), NaN rows dropped | Global |
| `rolling_std_window_series` | As the mean window, with pandas `.std(ddof=0)` in pytest | Global |
| `rolling_features_window_series` | Generator: explicit nominal-range rows. Pytest: pandas count-rolling aggregates at emitted anchors + `numpy.polyfit` slopes + per-window statsmodels ACF | Global |
| `ewma_series` | Generator: pandas `ewm(alpha/span/halflife, adjust=...)`. Pytest: direct normalised-weight formulas (both adjust rules) | Global |
| `ewma_std_series` | Generator: pandas `ewm(...).std()` (first NaN → `0.0`). Pytest: direct bias-corrected weighted variance around the direct weighted mean | Global |
| `differenced_series` | NumPy lag subtraction; pandas `diff` (pytest) | Global |
| `dominant_fft_series` | `numpy.fft.rfft` raw power (generator); `scipy.fft.rfft` (pytest); DC excluded, argmax = smallest bin on ties | Global |
| `feature_selection_series` | SciPy `pearsonr`/`spearmanr`; scikit-learn `f_regression`; scikit-learn `mutual_info_regression`/`mutual_info_classif` (`n_neighbors=3`, `random_state=42`, Kraskov CC plus the `discrete_features`/`discrete_target` Ross and contingency modes); `SelectKBest` for the `k` support | Global |
| `multi_series_feature_selection_series` | SciPy `pearsonr`/`spearmanr`; scikit-learn `f_regression` / `mutual_info_regression` (`n_neighbors=3`, `random_state=42`, Kraskov) on the candidate-entry matrix vs the target entry (generator and pytest, stored aligned entries) | Global |
| `rfe_series` | scikit-learn `RFE(LinearRegression(), step=1, n_features_to_select=k)` on the lag matrix vs the current value (generator records `ranking_`/`support_`; pytest recomputes the same selector independently) | Exact (integer ranking and 0/1 support) |
| `calendar_sine_series` | Generator: pandas tz-aware local-midnight boundaries per period in `zone`. Pytest: independent `zoneinfo`/`datetime` local-date boundaries. Neither is a library statistic — the contract's own `sin(π·f)` definition (epoch fraction) | Global |
| `lag_lead_features_series` | Explicit offset walks (generator); column-sliced series frames (pytest) | Global (values copied exactly) |
| `calendar_features_series` | Generator: pandas tz-aware `.dt`-style fields in `zone`. Pytest: independent `zoneinfo`/`datetime` fields + the contract's cyclic formulas | Global (integer fields exact) |
| `scale_matrix_series` | scikit-learn `StandardScaler` / `MinMaxScaler` fitted on the recorded training rows (generator and pytest) | Global |
| `one_hot_encode_series` | scikit-learn `OneHotEncoder(sparse_output=False, handle_unknown="error")` fitted on the recorded rows (generator and pytest) | Global (0/1 exact) |
| `rolling_features_selected_series` | Generator: full §10.2 rows selected. Pytest: pandas timed rolling + `polyfit`/statsmodels window ACF, selected in caller order | Global |
| `rolling_features_window_selected_series` | Generator: full count-window rows selected. Pytest: pandas count-rolling aggregates at emitted anchors + `polyfit`/statsmodels ACF, selected | Global |
| `welch_psd_series` | SciPy `signal.welch(fs=, window=, nperseg=, noverlap=, nfft=nperseg, detrend="constant", scaling=)` (generator and pytest; normalised cases divide by the bin sum per contract §10.11) | Global |
| `spectrogram_series` | SciPy `signal.spectrogram(fs=, window=, nperseg=, noverlap=, nfft=nperseg, detrend="constant", scaling=)` (generator and pytest; freq-major flattening) | Global |
| `dominant_windowed_fft_series` | Explicit `scipy.fft.rfft` of the centred, `scipy.signal.get_window`-tapered series (generator NumPy/SciPy window spelling, pytest `scipy.fft.rfft`); phase = `arg(X_k)` | Global (bin exact) |
| `lomb_scargle_series` | `scipy.signal.lombscargle(x, y, freqs, normalize=)` with `x = (timestamps_ms - timestamps_ms[0]) / 1000` (generator and pytest; default `precenter=False`, `floating_mean=False`, no weights); peak = first `argmax` | Global |
| `seasonal_naive_forecast_series` | Explicit last-cycle repeat / shifted series | Global |
| `simple_exponential_smoothing_forecast_series` | statsmodels `ExponentialSmoothing(initialization_method="heuristic").fit(optimized=True)` | **Per-case: forecasts 6% relative, metrics 15% relative** |
| `holt_forecast_series` | statsmodels `ExponentialSmoothing` heuristic-init (as above) | **Per-case: 6% / 15% relative** |
| `holt_winters_forecast_series` | statsmodels `ExponentialSmoothing` heuristic-init (as above), additive + multiplicative cases | **Per-case: 6% / 15% relative** |
| `ar_forecast_series` | Generator: NumPy `lstsq` conditional OLS. Pytest: statsmodels `AutoReg(trend="c")` (plus loose bounds vs `ARIMA(p,0,0)` MLE) | **Per-case: 1e-6 pure relative** |
| `theta_forecast_series` | Generator: statsmodels `ThetaModel(period=, deseasonalize=, use_test=False)`. Pytest: an independent `ThetaModel` fit plus `ExponentialSmoothing` fitted-value reconstruction at the fitted `alpha` | **Per-case: 1e-4 relative (deseasonalised), 1e-3 relative (alpha = 1 boundary, no deseasonalisation)** |
| `forecast_backtest_series` (§10.14) | Per fold, the same reference as the selected model's row above (statsmodels `AutoReg` / `ExponentialSmoothing` / `ThetaModel` / explicit seasonal-naive), refit on that fold's training slice only; origins generated by `sklearn.model_selection.TimeSeriesSplit` in the documented equivalent configuration and asserted exactly | **Per-case by model: AR 1e-6 pure relative, seasonal-naive global, Theta 1e-4, SES/Holt/Holt-Winters 6% forecasts / 15% metrics; MAE/RMSE on the forecast scale, MAPE in percentage points at the forecast tolerance** |
| `ets_forecast_series` (§10.13) | Generator + pytest: statsmodels `ETSModel(initialization_method="heuristic")` over the documented grid, multi-start `fit` per candidate, AIC/AICc/BIC selection; interval bounds from its exact closed form where implemented, otherwise its seeded simulation | **Per-case: forecasts 6% relative, AIC/BIC 1%, interval half-widths 1e-4 relative (exact) / 15% (simulated); selected code and label exact** |
| `unobserved_components_forecast_series` (§10.16) | Generator + pytest: statsmodels `UnobservedComponents(..., use_exact_diffuse=True)` with deterministic multi-start L-BFGS-B fits; forecasts from `get_forecast`, interval bounds from its `conf_int` (compared as half-widths), log-likelihood/AIC/BIC from the fitted exact-diffuse model | **Per-case: forecasts 6% relative, interval half-widths 15%, log-likelihood/AIC/BIC 1e-3 relative; the parameter vector is reported but not tolerance-checked** |
| `seasonal_naive_forecast_options_series` | Explicit common-window criterion + pipeline repeat (generator); independent `lstsq`-pipeline recomputation (pytest); selected period exact | **Per-case: 1e-6 pure relative; selection exact** |
| `simple_exponential_smoothing_forecast_options_series` | statsmodels `ExponentialSmoothing` heuristic-init on the identically preprocessed series (generator pipeline; pytest via statsmodels `use_boxcox` where applicable) | **Per-case: forecasts 6% relative, metrics 15% relative** |
| `holt_forecast_options_series` | statsmodels `ExponentialSmoothing` heuristic-init, `damped_trend=True` where the case sets it (generator and pytest) | **Per-case: 6% / 15% relative** |
| `holt_winters_forecast_options_series` | statsmodels `ExponentialSmoothing` heuristic-init with damped/`use_boxcox` equivalents; period search rescored per candidate (generator and pytest); selected period exact | **Per-case: 6% / 15% relative; period selection exact** |
| `ar_forecast_options_series` | Generator: NumPy `lstsq` at the `AutoReg`-searched order. Pytest: statsmodels `AutoReg(trend="c")` `AIC`/`BIC` search recomputed exactly on the common pre-scale SSR (`divisor² · SSR_scaled`; selected order asserted equal, scaling-invariant) | **Per-case: 1e-6 pure relative; order selection exact** |
| `arima_forecast_series` | Generator + pytest: statsmodels `SARIMAX` MLE (ARIMA-default trend rule; search case: MLE AIC grid over the same candidate grid, selected orders asserted equal) | **Per-case: forecasts 6% relative (ARMA(1,1) 10%), metrics 15%, interval half-widths 15%; orders exact; reported CSS AIC/BIC asserted finite (not MLE-comparable)** |
| `ar_exog_forecast_series` | Generator + pytest: statsmodels `AutoReg(exog=..., trend="c")` conditional OLS | **Per-case: 1e-6 pure relative** |
| `ar_direct_forecast_series` | Generator + pytest: independent NumPy direct-OLS recomputation of the documented per-step design (no single statsmodels class) | **Per-case: 1e-6 pure relative** |
| `residual_diagnostics_series` | Generator + pytest: statsmodels `acf(adjusted=False)` + `acorr_ljungbox` on the recorded residuals | **Global** |
| `var_fit_series` / `var_select_order_series` / `var_forecast_series` / `var_irf_fevd_series` (§10.15) | Generator: explicit NumPy OLS, Lütkepohl criteria, MA-recursion and FEVD formulas. Pytest: statsmodels `VAR(endog, exog)` `fit` / `select_order` (`p >= 1` slice) / `forecast` / `irf` + `fevd` | **Global (1e-8 native / 1e-6 WASM); selected orders and integer indices exact** |
| `johansen_cointegration_series` (§10.18) | Generator: explicit NumPy transcription of statsmodels 0.15 `coint_johansen` (two-stage detrending, lagged-difference auxiliary regressions, `S00/S01/S11/S10`, generalized eigenproblem, `d' S11 d = I` normalisation, MacKinnon critical-value tables). Pytest: statsmodels `coint_johansen(endog, det_order, k_ar_diff)` | **Global (1e-8 native / 1e-6 WASM); eigenvectors compared after the documented per-column sign pin** |
| `vecm_fit_series` / `vecm_forecast_series` (§10.19) | Generator: explicit NumPy transcription of statsmodels 0.15 `VECM` (auxiliary OLS, `S00/S01/S11`, symmetric Cholesky eigen reduction, `beta[:r] = I` normalisation, `alpha`/`Gamma`/`sigma_u`, criteria from the likelihood and the reduced-rank parameter count, level forecast recursion). Pytest: statsmodels `VECM(endog, exog).fit()` / `.predict(steps, exog_fc=...)` | **Global (1e-8 native / 1e-6 WASM)** |
| `varmax_fit_series` / `varmax_forecast_series` (§10.20) | Generator and pytest: statsmodels `VARMAX(endog, exog, order=(p, q), trend=...).fit()` (`params`, `bse`, `llf`, `aic`, `bic`, `hqic`) and `get_forecast(steps, exog=...).conf_int(alpha)` | **Per-metric relative**: parameters 1e-3..3e-1, standard errors 5e-1, log-likelihood/AIC/BIC/HQIC 1e-4, forecasts 1e-3, interval half-widths 1e-3..1e-2 (documented optimiser/estimator differences; measured maxima in §10.20) |

For the optimised smoothers the measured outcome on the golden splits
(AirPassengers train 120 / horizon 24; CO2 train 444 / horizon 24) is:
SES/Holt forecasts and train RMSEs identical to statsmodels'
heuristic-init fit to <0.01% (both sit at a boundary optimum);
Holt-Winters forecasts within 3.6% of the heuristic fit with train
RMSEs within −6.4%…+2.1% of it. These are the *measured* deviations
behind the 6%/15% allowances — see the parity report for the pooled
per-function maxima and `docs/verification-harness.md` for the
train/test RMSE table. AR-OLS matches `AutoReg` exactly (1e-6 counts
QR-vs-SVD rounding); against `ARIMA(p,0,0)` MLE only metric-level
comparability is claimed (train RMSE within 0.2% on the golden splits,
24-step forecasts up to 7.8% apart) — see §6.

## 4. Real-data sources and licences

Every golden fixture records provenance in its JSON manifest
(source, citation, licence, CSV SHA-256); licences below are copied
from those manifests (normative copies: `verification/fixtures/*.json`).
The redistributable attribution copy is [`NOTICE`](../NOTICE), which
quotes each dataset's source, citation, and licence exactly from its
manifest and is shipped with `LICENSE` in the `pkg/` package (see
README "Licence and dataset attribution"); the crate's MIT licence
(`LICENSE`) does not licence these datasets.

| Fixture | Data | Source | Licence |
| --- | --- | --- | --- |
| `air_passengers` | 144 monthly totals (thousands of international airline passengers), 1949-01-01…1960-12-01, month-start timestamps | R `datasets::AirPassengers` via Rdatasets, fetched by statsmodels `get_rdataset`; Box, Jenkins & Reinsel (1976), series G | Rdatasets redistribution of the R data (repository licence GPL-3; Rdatasets records the underlying R data as believed free to redistribute) |
| `mauna_loa_co2` | 468 monthly mean CO₂ values (ppm) at Mauna Loa, 1959-01-01…1997-12-01, month-start timestamps | NOAA Global Monitoring Laboratory monthly file `co2_mm_mlo.txt` (early data via C. D. Keeling, Scripps) | Free public use with attribution/citation per the NOAA GML data-use notice in the source header |
| `sunspots` | 309 yearly sunspot numbers, 1700-01-01…2008-01-01, 1-January timestamps (negative epoch-ms before 1970) | National Geophysical Data Center, bundled with statsmodels (`datasets.sunspots`, loaded offline) | Public domain, per the statsmodels dataset metadata |
| `synthetic_seeded` | 23 irregular points — deliberately **not** observed data; exercises irregular spacing and the large-gap paths | Generated by `verification/generate_fixtures.py`: `numpy.random.default_rng(42)`, increments/values per the manifest, indices 11–13 dropped for the gap | Generated for this project; no external data |
| `calendar_dst_business_day` | 8 generated `America/New_York` business-day midnights (2024-03-07…2024-03-18) across spring-forward, with literal index-point values `[3, 5, 4, 7, 6, 8, 9, 11]` | Generated by `verification/generate_fixtures.py` (`pandas.bdate_range(..., tz="America/New_York")`, offline) | Generated for this project; no external data |

## 5. Unsupported features (explicit)

Each entry below states its scope: either no export offers it, or it
exists only in the named explicit opt-in export and never in a default
("unsupported" does not mean "disabled" where an opt-in exists). Each
is either a deliberate contract fix (one documented option, not a
menu) or out of scope; silent absence is never implied — if a feature
matters, it needs a contract change first. Researched follow-ons are
kept under "Future work" at the end of this section.

**Platform / process**

- **No CI/CD test pipeline.** By owner decision there is no hosted
  general test pipeline anywhere in this repository; the full checks
  run only via local pre-commit hooks and the manual commands in
  `README.md` (see `docs/verification-harness.md`). The sole GitHub
  Actions workflow (`.github/workflows/pages.yml`) builds `site/`
  via `site/build.sh` — whose site tests/type-check gate the deploy
  — and deploys it to GitHub Pages; it runs none of the Rust/Python
  verification checks above.
- No server/daemon, no HTTP API, no CLI, no file/CSV/JSON I/O inside
  the crate (the browser demo does CSV parsing in JS), no streaming
  or incremental updates, no parallel/async execution guarantees.
- No model persistence/serialisation: fits are call-local; fitted
  values, smoothing parameters, and other fitted state stay internal
  and are never returned across the boundary, except the VAR exports'
  explicitly documented coefficient/residual/covariance layout
  (§2.12) and the flat criteria/order outputs of the other
  selection-returning exports.

**Time axis / input handling**

- No general timezone database, historical DST rules, holiday
  calendars, or leap-second representation. Calendar/timezone-aware
  handling exists only in the explicit §2.7 exports, over the
  supported zone set (`"UTC"`/`"Z"`, fixed offsets,
  `"America/New_York"` 2007–2099, `"Europe/London"` 1996–2099):
  other IANA names error `UNKNOWN_TIME_ZONE`, years outside a DST
  zone's era error `INVALID_DATE_TIME`, ambiguous (fall-back) and
  nonexistent (spring-forward) local wall times error rather than
  guess a fold/shift, and a leap second (`:60`) errors
  `INVALID_DATE_TIME` rather than being smeared or clamped. ISO
  date-string parsing/formatting is limited to the documented §2.7
  subset (four-digit years, millisecond resolution). Business-day
  grids use a Monday–Friday mask only — no holidays or custom
  weekmask (filter the returned grid upstream if a holiday calendar
  applies).
- No calendar arithmetic, frequency inference, or regular-grid
  enforcement inside the pre-existing epoch-ms exports (§§2.1–2.6):
  they keep their signatures and defaults, infer no bucket/step/
  window/period, and the observation-order statistics consume the
  rows as given. Frequency inference exists only as the explicit
  §2.7 call `infer_frequency_series` (complete patterns only;
  otherwise `IRREGULAR_FREQUENCY`, never a guessed label), and the
  regular-grid assumption is enforced only by explicitly calling
  `has_regular_grid_series` or resampling onto the inferred grid
  (§2.7) first. Callers who rely on one row per expected sample
  must gate or resample explicitly.
- No NaN-as-missing or imputation inside any strict export (NaN
  still errors there); both exist only as the explicit §2.9
  opt-in exports (`impute_series` forward/back/zero fill,
  `interpolate_series`, `upsample_series` kinds), alongside the
  explicit linear `upsample_series_linear` and
  `resample_onto_inferred_grid_series` `"interpolate"` mode
  (§2.7). No interpolation or imputation extrapolates, including
  every §2.9 kind (leading/trailing missing runs error); the §10.9
  seasonal-decompose `extrapolate_trend` option is the only edge
  fill (least-squares trend/resid lines at existing sample indices,
  a decomposition option rather than new samples).
- No sorting, deduplication, or merging/joining/concatenation/
  alignment *inside* the strict single-series exports: they still
  reject unsorted/duplicated input and take one series per call
  (except the flat feature matrix of `feature_selection_series`).
  Those operations exist only as the explicit opt-in §2.8 exports
  (`sort_series`, `deduplicate_series`, `concat_series`,
  `merge_series`, `align_series`,
  `align_series_onto_inferred_grid`); merge/alignment never fill a
  missing sample (no fill policy by design — see §2.8).
- Count-based (trailing/centred/forward), centred/forward, and
  exponentially-weighted rolling exist only as the explicit §2.10
  opt-in exports; rolling's default stays the trailing time window
  in ms, and time-based kinds other than trailing (centred/forward
  in ms) are not offered. Interpolation kinds are the §2.9 set only (linear,
  nearest, previous/next steps, not-a-knot cubic spline): no
  polynomial kind (no defensible stability bound, §10.6), no
  `limit`/count-based gap bridging, and no `limit_direction`
  extrapolation options.

**Statistics / features**

- Descriptive moments offer only `ddof` 0/1 and the `bias=False`
  correction (§10.8; no arbitrary `ddof`, no Pearson kurtosis). ACF
  offers `adjusted`/`fft`/Bartlett-or-white bands (§10.8); PACF
  offers `ywadjusted`/`ld`/`ols` and bands, but not statsmodels'
  remaining methods (`ywm`, `ldb`, `burg`, `ols-adjusted`,
  `ols-inefficient`, …), and `ols` errors instead of returning
  statsmodels' minimum-norm/pseudo-inverse coefficients on
  short/singular designs.
- ADF offers `autolag` (`"AIC"`/`"BIC"`/`"t-stat"`, §10.9) and
  exogenous regressors, but no other ADF variants (no GLS-detrended
  DF-GLS, no extra MacKinnon covariate adjustments — the surfaces
  stay regression-only, nominal with exog). Phillips-Perron ships as
  `phillips_perron_series` (§10.9), verified against the pinned
  `arch` package: only arch's default `test_type="tau"` (Z_t) is
  exposed, its `"rho"` (Z-alpha) variant and `trend="n"` surface are
  not, and the lag is chosen by this contract's auto/legacy/explicit
  modes rather than arch's fixed Schwert default. Zivot-Andrews ships
  as `zivot_andrews_test_series` (§10.9) with statsmodels' three break
  surfaces (`"c"`/`"t"`/`"ct"`) and its simulated-table p-values;
  breaks without observations on both sides error instead of being
  evaluated through negative slicing. KPSS is the stationarity-null
  test; ADF, Zivot-Andrews and PP share the unit-root null.
- Seasonal decomposition models are additive/multiplicative only
  (no custom `filt` filter); STL/LOESS is the separate
  `stl_decompose_series` export (§10.9), with degree/jump parameters
  fixed at statsmodels' defaults. Period inference maps only the
  statsmodels `freq_to_period` frequencies (yearly period 1 then
  fails the `period >= 2` domain).
- Features: the *default* lag matrix stays contiguous past-only
  `1..=max_lag` and the fixed rolling exports keep their seven
  columns; the §2.11 opt-ins are the only lead/future, calendar-
  feature, scaling/encoding, and custom-column paths (leads are
  never in the default matrix). Spectrally: six periodic windows
  only (no `kaiser`/`chebwin`/… window menu, no `nfft` padding or
  detrend options — both fixed per contract §10.11), and
  `dominant_fft_series` itself stays the raw single-bin export
  (window/phase/normalised power live in
  `dominant_windowed_fft_series`); the Lomb-Scargle export pins
  SciPy's `precenter=False`, `floating_mean=False` and uniform
  weights (no mean-centring option), maps epoch-ms to seconds since
  the first sample, and takes angular frequencies (`rad/s`).
- Feature selection: univariate only the four documented base methods
  (`pearson`/`spearman`/`f_regression`/`mutual_info`). Discrete mutual
  information and `SelectKBest`-style `k`/score threshold exist only as
  the explicit options of `feature_selection_series` (the default
  output stays `[scores, ranking]`); the multivariate wrapper surface is
  `rfe_series` only (recursive elimination over OLS with `step = 1`) —
  no forward/backward stepwise selection, exhaustive subset search, or
  other base estimators.

**Prediction**

- No automatic model/order/period selection in the legacy §2.5
  forecast exports (no AIC/BIC search over AR order, seasonal
  period, or smoothing parameters beyond each model's documented
  fixed search); smoothing/horizon/period/order there are explicit
  or fixed-start optimised as documented. (The §10.12
  `*_forecast_options_series` exports are the explicit opt-in:
  `AIC`/`BIC` AR-order and seasonal-period searches plus a wider
  documented multi-start smoothing search.)
- No damped trend, no Box-Cox/log/other transforms, no scaling
  inside the legacy §2.5 forecast exports (explicit fit-on-train
  matrix scaling there is a §2.11 caller-preprocessing opt-in,
  never applied internally; trends undamped, Holt-Winters
  seasonal forms additive/multiplicative on raw values with
  additive trend only). The §10.12 options exports are the pinned
  opt-in for damped trend (`phi` in `[0.8, 0.995]`), log/Box-Cox
  transforms, and internal scaling/detrending/deseasonalising.
- Exogenous regressors, prediction intervals, residual
  diagnostics, and direct multi-step AR are offered only through
  the explicit §10.13 exports (`arima_forecast_series`,
  `ar_exog_forecast_series`, `ar_direct_forecast_series`,
  `residual_diagnostics_series`); the legacy §2.5 exports keep
  their exact layouts (no exog input, no intervals). ARIMA/SARIMA
  fitting is CSS-based (§10.13, a documented deviation from
  statsmodels MLE). ETSModel selection now ships as the explicit
  `ets_forecast_series` (§2.5) using the bounded multi-start optimiser
  of the state-space core (contract §10.13). VAR(p) ships as the
  explicit §2.12 exports (`var_fit_series`, `var_select_order_series`,
  `var_forecast_series`, `var_irf_fevd_series`; contract §10.15) with
  equation-wise OLS, criteria-based order selection, forecasts and
  orthogonalised IRF/FEVDs, and the VECM ships as the explicit §2.14
  exports (`vecm_fit_series`, `vecm_forecast_series`; contract §10.19)
  with the two-step reduced-rank estimator and level forecast
  recursion. Unobserved-components fitting now ships as
  the explicit `unobserved_components_forecast_series` (§2.5, contract
  §10.16): the structural model menu, exact diffuse Kalman MLE and
  bounded multi-start optimisation over `src/statespace.rs`. VARMAX(p, q)
  ships as the explicit §2.15 exports (`varmax_fit_series`,
  `varmax_forecast_series`; contract §10.20) on the multivariate
  Kalman core with a stationarity retraction, Cholesky covariance
  parameterisation and optional exog path / prediction intervals.
  Still not offered: structural VARs (no alternate variable
  ordering / long-run restrictions) — a researched follow-on
  (contract §11).
- No gap detection or filling inside the forecast exports: they fit
  the rows as given in observation order, so a gaps-as-missing
  training slice silently compresses time unless the caller first
  gates it with `has_regular_grid_series` or resamples onto the
  inferred grid (§2.7). Missing samples are explicit caller
  preprocessing, never a forecast-internal fill.

**Future work (researched follow-ons, not shipped)**

"Unsupported" above is not a permanent "disabled": these follow-ons
are recorded in the repository so the plan is not rediscovered per
ticket. Each needs a contract change and its own verification before
it can ship.

- **The VAR/VARMAX family beyond VAR(p), the VECM and VARMAX:
  structural VARs** (contract §10.13 decision note and §11): VAR(p)
  ships (§2.12, contract §10.15) with equation-wise OLS, order
  selection, forecasts and orthogonalised IRF/FEVDs, the VECM ships
  (§2.14, contract §10.19) with the two-step reduced-rank estimator and
  level forecasts, VARMAX(p, q) ships (§2.15, contract §10.20) with
  multivariate Kalman-filter MLE, and the univariate `UnobservedComponents` fit
  ships as §10.16. The remaining multivariate piece is the structural
  VAR (alternate orderings, long-run restrictions); the multivariate
  Kalman-filter core, stationarity transforms and covariance parameterisations
  it needed are now in `src/statespace.rs` and `src/varmax.rs`. The
  pinned Python stack already provides the reference implementations.
- **Volatility models beyond constant-mean GARCH(1,1)/GJR-GARCH(1,1)/
  EGARCH(1,1)** (contract §10.17): TARCH and other asymmetric forms,
  higher-order or multivariate GARCH, exogenous variance regressors,
  non-Gaussian distributions, and ARMA-mean combinations. Each needs
  its own model/constraint surface and arch parity cases; the shipped
  exports deliberately fix the three simplest univariate models so
  their constraints and forecasts stay documented and verified.

## 6. Known deviations from SciPy / statsmodels / scikit-learn / pandas

Summary only — the normative, row-by-row table (with verification
notes) is `docs/data-contract.md` §11. In short, values match the
libraries wherever both are defined; deviations replace library
NaN/∞/truncation/auto-selection behaviours with errors or fixed
options so every output is finite and reproducible:

| Area | Deviation (this crate → library behaviour) |
| --- | --- |
| NaN / constant / empty inputs | Error (`ZeroVariance`, empty-input, non-finite) → SciPy/statsmodels/pandas return NaN; scikit-learn `force_finite` caps F at `0`/`f64::MAX` (perfect correlation errors here instead) |
| Duplicates / unsorted / gaps | Error in strict exports, caller fixes upstream via the opt-in §2.8 `sort_series`/`deduplicate_series` (stable sort; stated groupby-style policies) → pandas resample aggregates duplicates, may sort, emits NaN empty buckets, skips/propagates NaN. Duplicates error even beside NaN in the §2.9 exports |
| Missing-data fills/interpolation (§2.9) | NaN-as-missing only in the explicit §2.9 exports; time-weighted linear (pandas `interpolate` is positional), nearest ties to the earlier sample, no edge extrapolation (leading/trailing runs error instead of pandas' leftover NaN / `limit_direction="both"` fills), every kind `max_gap_ms`-gated, not-a-knot cubic matching SciPy `CubicSpline` default, no polynomial kind → pandas/SciPy fill/interpolate with their positional and boundary conventions |
| Multi-series merge/alignment | Flat-partition `inner`/`outer`/`left` joins and exact-match grid alignment with `"error"`/`"drop_row"` missing policies, never NaN/fill (§2.8) → pandas merge/reindex emit NaN cells for missing combinations |
| Rolling | Time-based `(t-w, t]` by default; opt-in count windows (§2.10) omit unemitted edges instead of NaN-padding, population (`ddof=0`) std, EWMA std matching pandas' bias-corrected formula with first output `0.0` (pandas NaN) → pandas count-based `rolling(N)` NaN-pads edges, sample `ddof=1` std (NaN for 1-observation windows), `ewm` std NaN at index 0 and at alpha 1 |
| ACF/PACF domains | `max_lag=0 → [1.0]`; oversized lags error → statsmodels truncates `nlags >= n`, coerces PACF `nlags=0` to 1, pseudo-inverts constant inputs |
| ADF | Explicit lag remains the default; `autolag` search/inferred cap and flat `exog` are explicit options (§10.9), QR solve, singular/perfect fits error → statsmodels defaults to `autolag="AIC"` with inferred `maxlag`, OLS pseudo-inverse fallbacks, and has no `exog` parameter (MacKinnon surfaces stay regression-only/nominal with exog here) |
| KPSS / Phillips-Perron | KPSS Table-1 p-values clamped as finite boundary values (statsmodels warns instead); constant/exactly-affine inputs error (→ NaN there). Phillips-Perron follows arch's default Z-tau (Z-alpha computed but not exposed), errors instead of arch's `InfeasibleTestException`/NaN for degenerate inputs, and selects its Newey-West lag by this contract's modes → statsmodels has no PP test; arch defaults to the Schwert lag and also offers `test_type="rho"` and `trend="n"` |
| Volatility (§10.17) | ARCH-LM reproduces statsmodels `het_arch` exactly but errors instead of returning NaN F statistics on degenerate designs. GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1) fit on the input scale (`rescale=False` equivalent), enforce the arch persistence constraints by construction, and error on constant/too-short/non-positive-variance/non-converged inputs; parity is by documented per-case tolerances (2% parameters/likelihood, 5% variance path/forecasts) because the optimiser is deterministic multi-start Nelder-Mead → arch's SLSQP with its own rescaling default, which can stop at an interior local optimum when the likelihood supremum is on the IGARCH boundary (or EGARCH's `beta = 1` bound) and returns NaN or raises on degenerate data |
| Seasonal decomposition | NaN filter edges omitted without extrapolation (documented start offsets, centred and one-sided); `extrapolate_trend` fills edges with statsmodels' least-squares lines only when explicitly requested; `period=0` infers from the §10.4 frequency + `freq_to_period` table, inferred yearly period 1 errors → statsmodels reports NaN edges, infers period from index frequency, offers those options, and decomposes at period 1 |
| Lag/difference prefixes | Incomplete rows omitted, every value finite → pandas `shift`/`diff` keep NaN prefixes |
| Dominant FFT | Fixed raw-power scaling, DC exclusion, smallest-bin ties; constant series errors → NumPy/SciPy users choose normalisation/DC/ties; constant input gives an all-zero spectrum |
| Lag/lead + calendar features (§2.11) | Leads only as a separate labelled argument (never in the default past-only matrix); calendar fields zone-local with integer-field cyclic encodings → pandas `shift(-k)` / `.dt` recipes mix future reads and fractional cycles silently |
| Scaling / one-hot (§2.11) | Stateless two-matrix fit-on-train calls (parameters not returned); unseen one-hot categories error → scikit-learn fitted objects persist state and `handle_unknown="ignore"` emits all-zero rows |
| Welch / spectrogram (§2.11) | Pinned density-vs-spectrum scaling, constant detrend, `nfft=nperseg`, six windows; `nperseg > n` errors → SciPy truncates `nperseg` with a warning, zero-pads via `nfft`, and exposes the full window/detrend menus |
| Feature-selection ranking | Deterministic criterion-descending order, ties to lower index; optional `k`/threshold support mask is the threshold-filtered ranking prefix (`k > n` clamps, `k = 0` empty) → scikit-learn `SelectKBest` tie handling via `argpartition` is unspecified and it has no threshold option |
| MI estimator | scikit-learn's `1e-10` jitter reproduced exactly (legacy MT19937, seed 42) and strict-`<` neighbour counts → KD-tree `nextafter(radius, 0)` counts (radius-0 edge implementation-defined); omitting jitter shifts MI by ~1e-2 on quantised data. Discrete modes follow `discrete_mask` (no scaling/jitter of discrete sides), NumPy's reduction-order scaling on continuous sides (pairwise at unit stride, sequential for multi-column strided reductions) and the Ross/contingency estimators → the same scikit-learn functions, whose boundary rounding is otherwise algorithm-dependent |
| Smoother fitting | Fixed heuristic initial states + deterministic multi-start Nelder-Mead over smoothing parameters only → statsmodels `ExponentialSmoothing` default L-BFGS-B jointly over parameters **and** estimated initial states (parity is by 6%/15% closeness, §3) |
| Theta method (§10.3) | Explicit `deseasonalize` flag (no ACF seasonality test), fixed Theta(2), SES `alpha` by deterministic multi-start Nelder-Mead, constant series errors (`ZeroVariance`), metrics from re-seasonalised SES one-step fitted values → statsmodels `ThetaModel` tests the period ACF by default, optimises `alpha` with L-BFGS-B, and exposes no fitted values (a constant series fits with an arbitrary `alpha`) |
| Holt-Winters initial seasonals | First-period indices only (two-period-means trend) → statsmodels heuristic averages up to five cycles under a centred moving average |
| AR estimation | Conditional OLS (`AutoReg`'s estimator), exact at 1e-6 → `ARIMA(p,0,0)` Kalman-filter MLE over all observations (train RMSE within 0.2% on golden splits, 24-step forecasts up to 7.8% apart — metric comparability, not parity) |
| ARIMA/SARIMA fitting (§10.13) | CSS estimation (zero-initial residuals, deterministic multi-start Nelder-Mead over partial autocorrelations, intercept/exog profiled by QR; intercept iff nothing differenced), flat exog with required future rows, psi-weight prediction intervals, direct multi-step AR as a separate export, Ljung-Box diagnostics with `InvalidModelDf`/`ZeroVariance` errors; general state-space not offered (researched follow-on; ETSModel selection is the separate ETS row) → statsmodels `SARIMAX` diffuse-Kalman MLE (`conf_int` at MLE sigma²), `AutoReg` exog alignment, `acorr_ljungbox` NaN p-values at df ≤ 0 |
| ETS selection (§10.13) | Heuristic initial states exactly statsmodels' and its innovations concentrated likelihood; deterministic multi-start Nelder-Mead over `(alpha, beta*, gamma*)` bounded to statsmodels' `[1e-4, 1-1e-4]`; AIC/AICc/BIC selection; delta-method intervals where statsmodels only simulates; singular candidates dropped (all dropped -> `NonFiniteResult`) → statsmodels `ETSModel` defaults to L-BFGS-B from one start with estimated initial states, exact intervals only for additive models and random simulation otherwise |
| Unobserved components (§10.16) | Exact diffuse Kalman MLE with deterministic multi-start Nelder-Mead over log variances, cycle frequency/damping and stationary AR partial autocorrelations; statsmodels' parameter menu/state order and exact-diffuse `df_model` criteria convention; cycle frequency bounded below by `2 pi / n`; unresolved diffuse block errors `NON_FINITE_RESULT` → statsmodels `UnobservedComponents(...).fit(use_exact_diffuse=True)` uses L-BFGS-B from heuristic starts with the approximate diffuse initialisation by default (cycle bound `(0, pi)`), can return NaN for degenerate AR starts, and returns NaN or raises on degenerate data |
| VAR (§2.12, §10.15) | Intercept + optional exog + lags by equation-wise Householder QR (statsmodels uses SVD `lstsq` with `rcond=1e-15`) and errors on a singular design/covariance instead of pseudo-inverting or returning NaN; order selection starts at `p = 1` (statsmodels includes `p = 0` with a trend/exog) and requires a common window with positive residual degrees of freedom; forecasts take an explicit future-exog path; IRFs/FEVDs use the lower Cholesky factor in the given variable order (no reordering) → statsmodels `VAR` `fit`/`select_order`/`forecast`/`irf`/`fevd` |
| VARMAX (§2.15, §10.20) | Multivariate Kalman MLE with a spectral-radius stationarity retraction, sign-canonicalised Cholesky covariance, deterministic multi-start BFGS and observed-information standard errors; `p >= 1` only; a boundary fit errors `NON_STATIONARY_SYSTEM` instead of returning an unstable model; singular covariances/non-finite likelihoods error instead of NaN → statsmodels `VARMAX` uses L-BFGS-B on the Ansley-Kohn PACF transform, reports OPG standard errors, admits `p = 0`, and can stop at a local optimum of the multi-modal VARMA likelihood (verified at per-metric relative tolerances, §10.20) |
| Forecast options (§10.12) | Damped trend, Box-Cox/log transforms, internal detrend/deseasonalise/scale, and `AIC`/`BIC` order/period selection exist only in the separate `*_forecast_options_series` exports with raw-scale metrics and appended selected order/period; AR selection mirrors `AutoReg`'s own-window criteria exactly, on the common pre-scale SSR so internal scaling cannot change the selected order → statsmodels folds `damped_trend`/`use_boxcox` into `ExponentialSmoothing` itself (and has no `"log"` spelling in 0.15) |
| Forecast metric windows / MAPE | Per-model documented fitted windows; zero actual errors the call → statsmodels returns length-`n` `fittedvalues` (incl. trivial initial-state rows); library MAPE recipes produce inf/NaN at zero actuals |
| Labelled results | Flat arrays with contractual alignment; resampled/forecast timestamps reconstructed by the caller (exception: `business_day_grid_series` returns its grid timestamps, §2.7) → pandas/statsmodels return labelled `Series`/`DataFrame` carrying the index |
| Calendar/frequency inference | Explicit `zone` argument, supported-set-only DST rules with era bounds, complete-pattern inference or `IRREGULAR_FREQUENCY` error, Monday-Friday-only business mask, leap-second `:60` rejected → pandas resolves any IANA zone from tzdata, infers freq returning `None` (no error), and `CustomBusinessDay` accepts holidays/weekmasks |

## 7. Verification results (summary)

Exact measured maxima per function are generated — never hand-copied —
in [`docs/parity-report.md`](parity-report.md) /
`docs/parity-report.json` (regenerate:
`cargo test --locked generate_parity_report -- --ignored --nocapture`;
the normal test suite fails if the committed report is stale).
Headlines: every non-smoother operation is within the global
`1e-8` (native) golden rule over all fixture cases (most maxima are at
float64 rounding level, ~1e-13…1e-15 relative, except strongly scaled
outputs such as FFT power and F-statistics whose *relative* errors are
likewise ~1e-11 or smaller); integer-valued operations match exactly;
the optimised smoothers sit inside their per-case 6%/15% allowances
with Holt-Winters the largest deviation (see §3), the ETS selection
cases match the selected model exactly with a 9.9% measured maximum
relative deviation (simulated interval half-widths; see §3), ARCH-LM
matches statsmodels `het_arch` with a measured maximum of 2.5e-13
relative, the GARCH(1,1)/GJR-GARCH(1,1)/EGARCH(1,1) cases stay
inside their 2%/5% per-case allowances with a measured maximum of
5.01e-3 relative (see §3), and the VARMAX cases are compared against
statsmodels `VARMAX` at the per-metric relative tolerances of §10.20
(parameters `<= 0.3`, standard errors `<= 0.5`, criteria `<= 1e-4`,
forecast `<= 1e-3`, interval half-widths `<= 1e-2`; measured maxima in contract §10.20). The WASM build runs the same golden cases under Node (`wasm-pack test --node`): cases without a per-case tolerance use the WASM global `1e-6`, while the per-case rows (including the VARMAX tolerances above) apply unchanged.
