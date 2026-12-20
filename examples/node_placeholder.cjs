// End-to-end JS smoke call for the placeholder and data-contract WASM
// exports (see docs/data-contract.md).
//
// Prerequisite: build the Node-target package first (the `--target web`
// package used by the Docker image needs `init()`/a server-like loader
// and is not require()-able):
//
//   wasm-pack build --release --locked --target nodejs --out-dir pkg
//   node examples/node_placeholder.cjs
//
// Typing notes demonstrated here (see `pkg/*.d.ts`):
// - `i64` timestamps/bounds cross the boundary as JS `bigint`
//   (`1700000000000n`, `bigint[]` or `BigInt64Array`). Plain numbers
//   throw "Cannot convert ... to a BigInt" before entering WASM.
// - `f64` values cross as `number[]` / `Float64Array`.
// - Fallible calls throw a catchable JS value instead of aborting the
//   process; the assertions after the catch prove we keep running.
// - Thrown errors are strings `[<CODE>] <message>`: branch on the stable
//   machine-readable `<CODE>` (see errorCodeOf / assertThrowsCode below
//   and docs/api-reference.md §1.1), never on the prose after it. The
//   message is kept verbatim, so the substring assertions below still pass.

"use strict";

const assert = require("node:assert/strict");

const {
  augmented_dickey_fuller_series,
  kpss_test_series,
  phillips_perron_series,
  zivot_andrews_test_series,
  arch_lm_test_series,
  garch_volatility_series,
  gjr_garch_volatility_series,
  egarch_volatility_series,
  granger_causality_series,
  autocorrelation_series,
  count_gaps_over_ms,
  crate_version,
  descriptive_stats_series,
  differenced_series,
  dominant_fft_series,
  downsample_series,
  calendar_sine_series,
  feature_selection_series,
  multi_series_feature_selection_series,
  lag_features_series,
  lag_lead_features_series,
  calendar_features_series,
  scale_matrix_series,
  one_hot_encode_series,
  rolling_features_selected_series,
  rolling_features_window_selected_series,
  welch_psd_series,
  spectrogram_series,
  dominant_windowed_fft_series,
  lomb_scargle_series,
  johansen_cointegration_series,
  vecm_fit_series,
  vecm_forecast_series,
  largest_gap_ms,
  partial_autocorrelation_series,
  placeholder_count_in_window,
  placeholder_mean,
  placeholder_summary,
  ar_forecast_series,
  theta_forecast_series,
  forecast_backtest_series,
  ets_forecast_series,
  unobserved_components_forecast_series,
  ar_forecast_options_series,
  arima_forecast_series,
  ar_exog_forecast_series,
  ar_direct_forecast_series,
  residual_diagnostics_series,
  holt_forecast_series,
  holt_forecast_options_series,
  holt_winters_forecast_series,
  holt_winters_forecast_options_series,
  seasonal_naive_forecast_options_series,
  simple_exponential_smoothing_forecast_options_series,
  rolling_features_series,
  rolling_features_window_series,
  rolling_mean_series,
  rolling_mean_window_series,
  rolling_std_series,
  rolling_std_window_series,
  ewma_series,
  ewma_std_series,
  seasonal_decompose_series,
  stl_decompose_series,
  mstl_decompose_series,
  seasonal_naive_forecast_series,
  simple_exponential_smoothing_forecast_series,
  upsample_series_linear,
  infer_frequency_series,
  has_regular_grid_series,
  iso_timestamp_to_epoch_ms,
  zoned_timestamp_to_epoch_ms,
  epoch_ms_to_iso_timestamp,
  business_day_grid_series,
  resample_onto_inferred_grid_series,
  sort_series,
  deduplicate_series,
  concat_series,
  merge_series,
  align_series,
  align_series_onto_inferred_grid,
  impute_series,
  interpolate_series,
  upsample_series,
} = require("../pkg/time_series_wasm_v3.js");

const timestamps = [1700000000000n, 1700000001000n, 1700000002000n];
const values = [1.0, 2.0, 3.0];

// Stable machine-readable error codes: every fallible export throws
// `[<CODE>] <message>`. Parse the code from the prefix and branch on
// it — e.g. TOO_MUCH_WORK is retryable after splitting/downsampling,
// while input codes must be fixed before any retry (full table:
// docs/api-reference.md §1.1).
function errorCodeOf(thrown) {
  const match = String(thrown).match(/^\[([A-Z_]+)\] /);
  assert.ok(match, `error lacks a [<CODE>] prefix: ${thrown}`);
  return match[1];
}

function assertThrowsCode(fn, expectedCode) {
  let caught;
  assert.throws(fn, (thrown) => {
    caught = thrown;
    return true;
  });
  assert.equal(errorCodeOf(caught), expectedCode);
  return caught;
}

assert.equal(crate_version(), "0.1.0");
console.log(`crate_version() = ${crate_version()}`);

const summary = placeholder_summary(timestamps, values, "summary");
console.log(`placeholder_summary(..., "summary") = ${summary}`);
assert.equal(
  summary,
  "count=3;start_ms=1700000000000;end_ms=1700000002000;" +
    "mean=2.000000;min=1.000000;max=3.000000",
);

const meanOnly = placeholder_summary(
  new BigInt64Array(timestamps),
  new Float64Array(values),
  "mean",
);
console.log(`placeholder_summary(..., "mean") = ${meanOnly}`);
assert.equal(meanOnly, "mean=2.000000");

const mean = placeholder_mean(values);
console.log(`placeholder_mean([1, 2, 3]) = ${mean}`);
assert.equal(mean, 2);

// Half-open [start, end): the sample exactly at `end` is excluded.
const inWindow = placeholder_count_in_window(
  timestamps,
  1700000001000n,
  1700000002000n,
);
console.log(
  `placeholder_count_in_window(ts, 1700000001000n, 1700000002000n) = ${inWindow}`,
);
assert.equal(inWindow, 1);

// --- Core data-contract exports (docs/data-contract.md) ---

// Gap diagnostics on a series with a large gap (7000 ms between the
// 2nd and 3rd samples relative to the 1000 ms cadence before it).
const gappyTimestamps = [0n, 1000n, 8000n, 9000n];
assert.equal(largest_gap_ms(gappyTimestamps), 7000n);
console.log(`largest_gap_ms(gappy) = ${largest_gap_ms(gappyTimestamps)}`);
assert.equal(count_gaps_over_ms(gappyTimestamps, 1000n), 1);
console.log(`count_gaps_over_ms(gappy, 1000n) = 1 (strictly greater)`);

// Trailing rolling mean, window (t-2000, t] per sample.
const rolling = rolling_mean_series(gappyTimestamps, [1.0, 2.0, 3.0, 4.0], 2000n);
console.log(`rolling_mean_series(..., 2000n) = ${rolling}`);
assert.deepEqual([...rolling], [1, 1.5, 3, 3.5]);

// Downsample = aggregate per half-open bucket [start, end); values are
// aligned to bucket starts start + k*bucket_ms.
const downsampled = downsample_series(
  [0n, 500n, 1000n, 1500n],
  [1.0, 3.0, 10.0, 20.0],
  0n,
  2000n,
  1000n,
  "mean",
);
console.log(`downsample_series(..., "mean") = ${downsampled}`);
assert.deepEqual([...downsampled], [2, 15]);

// Upsample = linear interpolation, only because it is requested here;
// grid point 500n interpolates between the observed endpoints.
const upsampled = upsample_series_linear(
  [0n, 1000n],
  [0.0, 2.0],
  0n,
  1001n,
  500n,
  1000n,
);
console.log(`upsample_series_linear(..., 500n step) = ${upsampled}`);
assert.deepEqual([...upsampled], [0, 1, 2]);

// --- Analytics exports (verified against SciPy/statsmodels) ---

// Descriptive statistics in the documented flat order
// [count, sum, min, max, mean, std, skew, kurtosis_excess] with
// population (bias=True) moments matching scipy.stats defaults.
const desc4 = descriptive_stats_series([0n, 1000n, 2000n, 3000n], [1.0, 2.0, 3.0, 10.0], 0, false);
console.log(`descriptive_stats_series([1,2,3,10]) = ${desc4}`);
assert.deepEqual([...desc4.slice(0, 5)], [4, 16, 1, 10, 4]);
assert.ok(Math.abs(desc4[5] - 3.5355339059327378) < 1e-12, "population std");
assert.ok(Math.abs(desc4[6] - 1.0182337649086284) < 1e-12, "skew vs scipy");
assert.ok(Math.abs(desc4[7] - -0.7696) < 1e-12, "excess kurtosis vs scipy");
assert.equal(desc4.length, 8);
// Explicit variants (§10.8): sample std (ddof=1) and bias=False
// skew/kurtosis match scipy.stats with those options.
const descSample = descriptive_stats_series(
  [0n, 1000n, 2000n, 3000n],
  [1.0, 2.0, 3.0, 10.0],
  1,
  true,
);
assert.ok(Math.abs(descSample[5] - 4.08248290463863) < 1e-12, "sample std ddof=1");
assert.ok(Math.abs(descSample[6] - 1.763632614803888) < 1e-12, "bias=False skew");
assert.ok(Math.abs(descSample[7] - 3.228) < 1e-12, "bias=False kurtosis");
assert.throws(
  () => descriptive_stats_series([0n], [42.0], 1, false),
  /\[INSUFFICIENT_SAMPLES\] insufficient samples/,
);
assert.throws(
  () => descriptive_stats_series([0n, 1000n], [1.0, 2.0], 2, false),
  /\[INVALID_DDOF\] invalid ddof/,
);

// Rolling population std over the same trailing (t-window, t] windows
// as rolling_mean_series; a window holding only its anchor gives 0.
const rollingStd = rolling_std_series(gappyTimestamps, [1.0, 2.0, 3.0, 4.0], 2000n);
console.log(`rolling_std_series(gappy, 2000n) = ${rollingStd}`);
assert.deepEqual([...rollingStd], [0, 0.5, 0, 0.5]);

// Count-based rolling windows (§10.7): observation-order ranges, edge
// anchors below min_periods omitted (never NaN). Centred window 4
// aligns like pandas center=True; forward window 3 with
// min_periods=2 emits the clipped tail window [50, 60].
const countTs = Array.from({ length: 6 }, (_, i) => BigInt(i * 1000));
const countVs = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
assert.deepEqual(
  [...rolling_mean_window_series(countTs, countVs, "centred", 4, 4)],
  [25, 35, 45],
);
assert.deepEqual(
  [...rolling_mean_window_series(countTs, countVs, "trailing_count", 3, 1)],
  [10, 15, 20, 30, 40, 50],
);
assert.deepEqual(
  [...rolling_mean_window_series(countTs, countVs, "forward", 3, 2)],
  [20, 30, 40, 50, 55],
);
const centredStd = rolling_std_window_series(countTs, countVs, "centred", 4, 4);
assert.ok(Math.abs(centredStd[0] - 11.180339887498949) < 1e-12, "population std ddof=0");
const centredRows = rolling_features_window_series(countTs, countVs, "centred", 3, 3);
assert.equal(centredRows.length, 28);
console.log(`rolling_*_window_series centred/trailing/forward OK`);
// EWMA (§10.7): alpha/span/halflife modes, both adjust rules.
assert.deepEqual(
  [...ewma_series(countTs, countVs, "alpha", 0.5, false)],
  [10, 15, 22.5, 31.25, 40.625, 50.3125],
);
const ewmaStd = ewma_std_series(countTs, countVs, "span", 3, true);
assert.equal(ewmaStd[0], 0);
assert.ok(ewmaStd.every((value) => Number.isFinite(value) && value >= 0));
console.log(`ewma_series/ewma_std_series OK`);

// ACF/PACF count observation lags (statsmodels semantics), verified
// against statsmodels.tsa.stattools on the series 1..10.
const tenTs = Array.from({ length: 10 }, (_, i) => BigInt(i * 1000));
const tenVs = Array.from({ length: 10 }, (_, i) => i + 1);
const acf = autocorrelation_series(tenTs, tenVs, 2, false, false, 0, true);
console.log(`autocorrelation_series(1..10, 2) = ${acf}`);
assert.equal(acf[0], 1);
assert.ok(Math.abs(acf[1] - 0.7) < 1e-12, "acf lag 1 vs statsmodels");
const pacf = partial_autocorrelation_series(tenTs, tenVs, 1, "ywadjusted", 0);
console.log(`partial_autocorrelation_series(1..10, 1) = ${pacf}`);
assert.ok(Math.abs(pacf[1] - 0.7777777777777778) < 1e-12, "pacf lag 1 vs statsmodels");
// Explicit variants (§10.8): adjusted ACF, FFT ACF, Bartlett and
// white-noise confint bands (flat [values, lower, upper]), PACF
// "ld"/"ols" with bands — all vs statsmodels on 1..10 above.
const acfAdjusted = autocorrelation_series(tenTs, tenVs, 2, true, false, 0, true);
assert.ok(Math.abs(acfAdjusted[1] - 0.7777777777777778) < 1e-12, "adjusted acf lag 1");
const acfFft = autocorrelation_series(tenTs, tenVs, 2, false, true, 0, true);
assert.ok(Math.abs(acfFft[1] - 0.7) < 1e-12, "fft acf lag 1");
const acfBanded = autocorrelation_series(tenTs, tenVs, 2, false, false, 0.05, true);
assert.equal(acfBanded.length, 9);
assert.equal(acfBanded[3], 1, "Bartlett lag-0 lower degenerates to 1");
assert.ok(Math.abs(acfBanded[4] - 0.0802049676954384) < 1e-12, "Bartlett lower lag 1");
const acfWhite = autocorrelation_series(tenTs, tenVs, 2, false, false, 0.05, false);
assert.ok(Math.abs(acfWhite[3] - 0.3802049676954384) < 1e-12, "white-noise lag-0 lower");
const pacfLd = partial_autocorrelation_series(tenTs, tenVs, 1, "ld", 0);
assert.ok(Math.abs(pacfLd[1] - 0.7777777777777778) < 1e-12, "ld pacf lag 1");
const pacfOlsBanded = partial_autocorrelation_series(
  tenTs.slice(0, 8),
  [2.0, 8.0, 0.0, 4.0, 1.0, 9.0, 9.0, 0.0],
  2,
  "ols",
  0.05,
);
assert.equal(pacfOlsBanded.length, 9);
assert.ok(Math.abs(pacfOlsBanded[1] + 0.3953125) < 1e-12, "ols pacf lag 1");
assert.throws(
  () => partial_autocorrelation_series(tenTs, tenVs, 1, "burg", 0),
  /\[UNKNOWN_PACF_METHOD\] unknown PACF method/,
);
assert.throws(
  () => autocorrelation_series(tenTs, tenVs, 1, false, false, 1.5, true),
  /\[INVALID_CONFINT_ALPHA\] invalid confidence alpha/,
);

// ADF with explicit lag/regression: [statistic, p_value, crit1, crit5,
// crit10, used_lag]. Autolag "" is the explicit-lag mode; "AIC" with
// max_lag 0 selects statsmodels' inferred cap and searches it.
const adfValues = [2.0, 3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0];
const adf = augmented_dickey_fuller_series(tenTs, adfValues, 0, "c", "", [], 0);
console.log(`augmented_dickey_fuller_series(..., 0, "c", "", [], 0) = ${adf}`);
assert.equal(adf.length, 6);
assert.equal(adf[5], 0, "explicit mode reports the requested lag");
const adfAuto = augmented_dickey_fuller_series(tenTs, adfValues, 0, "c", "AIC", [], 0);
console.log(`augmented_dickey_fuller_series(..., 0, "c", "AIC", [], 0) = ${adfAuto}`);
assert.ok(adfAuto.every(Number.isFinite), "adf autolag outputs finite");
// KPSS stationarity test: [statistic, p_value, lags, crit10, crit5, crit2.5, crit1].
const kpss = kpss_test_series(tenTs, adfValues, "c", "", 0);
console.log(`kpss_test_series(..., "c", "", 0) = ${kpss}`);
assert.equal(kpss.length, 7);
assert.ok(kpss.every(Number.isFinite), "kpss outputs finite");
assert.ok(kpss[1] >= 0.01 && kpss[1] <= 0.1, "kpss p-value in table range");
// Phillips-Perron unit-root test: [statistic, p_value, lags, crit10, crit5, crit2.5, crit1].
const pp = phillips_perron_series(tenTs, adfValues, "c", "", 0);
console.log(`phillips_perron_series(..., "c", "", 0) = ${pp}`);
assert.equal(pp.length, 7);
assert.ok(pp.every(Number.isFinite), "pp outputs finite");
assert.ok(pp[1] >= 0 && pp[1] <= 1, "pp p-value in [0, 1]");
const ppExplicit = phillips_perron_series(tenTs, adfValues, "ct", "explicit", 2);
assert.equal(ppExplicit[2], 2, "explicit mode reports the requested lag");
// Zivot-Andrews structural-break unit root: [statistic, p_value, crit1,
// crit5, crit10, used_lag, break_index]. Needs a longer, varying series
// than the unit-root smoke above (the 10-point zig-zag leaves the
// auxiliary design singular for every trimmed candidate).
const zaValues = Array.from(
  { length: 80 },
  (_, t) => ((t * 13) % 23) - 11 + (t % 2 === 0 ? 3 : -4),
);
const zaTs = Array.from({ length: 80 }, (_, i) => BigInt(i * 1000));
const za = zivot_andrews_test_series(zaTs, zaValues, 2, "c", "AIC", 0.15);
console.log(`zivot_andrews_test_series(..., 2, "c", "AIC", 0.15) = ${za}`);
assert.equal(za.length, 7);
assert.ok(za.every(Number.isFinite), "za outputs finite");
assert.ok(za[1] >= 0 && za[1] <= 1, "za p-value in [0, 1]");
// ARCH-LM test: [lm, lm_p, f, f_p, lags].
const archLm = arch_lm_test_series(tenTs, adfValues, 2);
console.log(`arch_lm_test_series(..., 2) = ${archLm}`);
assert.equal(archLm.length, 5);
assert.equal(archLm[4], 2);
assert.ok(archLm.every(Number.isFinite), "arch-lm outputs finite");
assert.ok(archLm[1] >= 0 && archLm[1] <= 1, "arch-lm p-value in [0, 1]");
// GARCH(1,1): [mu, omega, alpha, beta, persistence, loglik, aic, bic,
// sigma2 (n), variance forecasts (h)].
const garch = garch_volatility_series(tenTs, adfValues, 5);
console.log(`garch_volatility_series(..., 5) = ${garch}`);
assert.equal(garch.length, 8 + adfValues.length + 5);
assert.ok(garch.every(Number.isFinite), "garch outputs finite");
assert.ok(garch[4] >= 0 && garch[4] < 1, "garch persistence in [0, 1)");
// GJR-GARCH(1,1): [mu, omega, alpha, gamma, beta, persistence, loglik,
// aic, bic, sigma2 (n), variance forecasts (h)].
const gjrGarch = gjr_garch_volatility_series(tenTs, adfValues, 5);
console.log(`gjr_garch_volatility_series(..., 5) = ${gjrGarch}`);
assert.equal(gjrGarch.length, 9 + adfValues.length + 5);
assert.ok(gjrGarch.every(Number.isFinite), "gjr garch outputs finite");
assert.ok(gjrGarch[5] >= 0 && gjrGarch[5] < 1, "gjr garch persistence in [0, 1)");
// EGARCH(1,1): same flat header with log-variance persistence beta.
const egarch = egarch_volatility_series(tenTs, adfValues, 5);
console.log(`egarch_volatility_series(..., 5) = ${egarch}`);
assert.equal(egarch.length, 9 + adfValues.length + 5);
assert.ok(egarch.every(Number.isFinite), "egarch outputs finite");
assert.ok(egarch[5] >= 0 && egarch[5] < 1, "egarch persistence in [0, 1)");
// Granger causality: flat per-lag blocks of
// [lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p, params_f, params_f_p].
const grangerX = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0];
const granger = granger_causality_series(tenTs, adfValues, grangerX, 2);
console.log(`granger_causality_series(..., 2) = ${granger}`);
assert.equal(granger.length, 2 * 9);
assert.equal(granger[0], 1);
assert.equal(granger[9], 2);
assert.ok(granger.every(Number.isFinite), "granger outputs finite");
for (let block = 0; block < 2; block += 1) {
  for (const index of [2, 4, 6, 8]) {
    const p = granger[block * 9 + index];
    assert.ok(p >= 0 && p <= 1, "granger p-value in [0, 1]");
  }
}
assert.ok(adf.every(Number.isFinite), "adf outputs finite");
assert.ok(adf[1] >= 0 && adf[1] <= 1, "adf p-value in [0, 1]");
assert.ok(adf[2] < adf[3] && adf[3] < adf[4], "adf critical values ordered");

// Seasonal decomposition: flat [seasonal(n), trend, resid] with the
// trend/resid edge indices (where statsmodels reports NaN) omitted.
const seasValues = [12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0, 17.0, 21.0];
const seasTs = Array.from({ length: 16 }, (_, i) => BigInt(i * 1000));
const decomposed = seasonal_decompose_series(seasTs, seasValues, 4, "additive", true, "0", "UTC");
console.log(`seasonal_decompose_series(..., 4, "additive", true, "0", "UTC") length = ${decomposed.length}`);
// One-sided filter with trend extrapolation: full-length trend/resid.
const decomposedOpts = seasonal_decompose_series(seasTs, seasValues, 4, "additive", false, "period", "UTC");
console.log(`seasonal_decompose_series(..., false, "period", "UTC") length = ${decomposedOpts.length}`);
assert.equal(decomposedOpts.length, 16 + 16 + 16);
assert.ok(decomposedOpts.every(Number.isFinite), "seasonal option outputs finite");
assert.equal(decomposed.length, 16 + 12 + 12);
assert.ok(Math.abs(decomposed[0] - -2.375) < 1e-12, "seasonal phase 0 vs statsmodels");
assert.equal(decomposed[16], 14.875);

// STL decomposition: full-length [seasonal(n), trend(n), resid(n)];
// zero sentinels select the statsmodels defaults for every window and
// iteration count.
const stl = stl_decompose_series(seasTs, seasValues, 4, 0, 0, 0, false, 0, 0);
console.log(`stl_decompose_series(..., 4, 0, 0, 0, false, 0, 0) length = ${stl.length}`);
assert.equal(stl.length, 3 * 16);
assert.ok(stl.every(Number.isFinite), "stl outputs finite");
// Additive identity at every index.
for (let i = 0; i < 16; i += 1) {
  assert.ok(Math.abs(seasValues[i] - (stl[i] + stl[16 + i] + stl[32 + i])) < 1e-8);
}
const stlRobust = stl_decompose_series(seasTs, seasValues, 4, 0, 0, 0, true, 0, 0);
console.log(`stl_decompose_series(..., true, 0, 0) length = ${stlRobust.length}`);
assert.equal(stlRobust.length, 3 * 16);
assert.ok(stlRobust.every(Number.isFinite), "robust stl outputs finite");

// MSTL: flat [trend(n), seasonal_1(n), seasonal_2(n), resid(n)]; the
// seasonal windows default to the statsmodels MSTL values 11 and 15.
const mstl = mstl_decompose_series(seasTs, seasValues, [4, 7], [], 0, 0, 0, 0, 0);
console.log(`mstl_decompose_series(..., [4, 7]) length = ${mstl.length}`);
assert.equal(mstl.length, 4 * 16);
assert.ok(mstl.every(Number.isFinite), "mstl outputs finite");
for (let i = 0; i < 16; i += 1) {
  assert.ok(
    Math.abs(seasValues[i] - (mstl[i] + mstl[16 + i] + mstl[32 + i] + mstl[48 + i])) < 1e-8,
    "mstl additive identity",
  );
}

// --- Feature extraction/selection exports (docs/data-contract.md §10.2) ---

// Past-only lag matrix on the zig-zag series: row for target index t
// is [x_{t-1}, x_{t-2}] — x_t itself never appears (leak-free for
// predicting x_t; splits must still be by time, rows overlap).
const zigzag = [1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0];
const zigTs = Array.from({ length: 8 }, (_, i) => BigInt(i * 1000));
const lagMatrix = lag_features_series(zigTs, zigzag, 2);
console.log(`lag_features_series(zigzag, 2) = ${lagMatrix}`);
assert.deepEqual([...lagMatrix], [3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5]);

// §10.11 lag/lead: non-contiguous lag 2 then explicit lead 1
// (the lead reads x_{t+1} — leakage-prone, never in the default
// past-only matrix above). Rows t = 2..6, first row [x0, x3].
const lagLead = lag_lead_features_series(zigTs, zigzag, [2], [1]);
console.log(`lag_lead_features_series(zigzag, [2], [1]) = ${lagLead}`);
assert.deepEqual([...lagLead.slice(0, 2)], [1, 4]);
assert.equal(lagLead.length, 10);

// Lag-2 differences are all +1 on this series.
const diffs = differenced_series(zigTs, zigzag, 2);
console.log(`differenced_series(zigzag, 2) = ${diffs}`);
assert.deepEqual([...diffs], [1, 1, 1, 1, 1, 1]);

// Rolling feature rows: 8 rows x 7 cols [mean, std, min, max, median,
// slope, autocorr_lag1] over the trailing (t-2000, t] window. The
// first row holds only its anchor sample.
const rollingRows = rolling_features_series(zigTs, zigzag, 2000n);
console.log(`rolling_features_series(zigzag, 2000n) length = ${rollingRows.length}`);
assert.equal(rollingRows.length, 56);
assert.deepEqual([...rollingRows.slice(0, 7)], [1, 0, 1, 1, 1, 0, 0]);

// §10.11 selected rolling columns: subset/order are caller-chosen;
// values are the corresponding fixed-export columns.
const selectedRows = rolling_features_selected_series(zigTs, zigzag, 2000n, "median,mean");
console.log(`rolling_features_selected_series(zigzag, columns="median,mean") length = ${selectedRows.length}`);
assert.equal(selectedRows.length, 16);
assert.deepEqual([...selectedRows.slice(0, 2)], [1, 1]);
const selectedCountRows = rolling_features_window_selected_series(
  zigTs, zigzag, "trailing_count", 2, 2, "max,mean",
);
console.log(`rolling_features_window_selected_series(zigzag) length = ${selectedCountRows.length}`);
assert.deepEqual([...selectedCountRows.slice(0, 2)], [3, 2]);

// §10.11 scaling / one-hot, fitted on a separate (training) matrix.
const scaled = scale_matrix_series([1.0, 10.0, 3.0, 10.0, 5.0, 20.0], [7.0, 30.0], 2, "minmax");
console.log(`scale_matrix_series(fit, [7, 30], "minmax") = ${scaled}`);
assert.deepEqual([...scaled], [1.5, 2]);
const encoded = one_hot_encode_series([0.0, 1.0, 1.0, 1.0, 0.0, 2.0], [1.0, 2.0], 2);
console.log(`one_hot_encode_series(fit, [1, 2]) = ${encoded}`);
assert.deepEqual([...encoded], [0, 1, 0, 1]);

// Dominant FFT of the zig-zag: period 2 samples, raw power 64.
const dominant = dominant_fft_series(zigTs, zigzag);
console.log(`dominant_fft_series(zigzag) = ${dominant}`);
assert.equal(dominant[0], 2);
assert.ok(Math.abs(dominant[1] - 64) < 1e-9, "dominant power");
assert.equal(dominant[2], 4);
assert.equal(dominant[3], 0.5);

// §10.11 spectral exports on the ramp 0..7 (boxcar segments of 4,
// overlap 2): density PSD [0, 4, 1] at frequencies [0, 0.25, 0.5];
// spectrogram centres 2, 4, 6 in observation units (fs = 1).
const ramp = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
const welch = welch_psd_series(zigTs, ramp, 1.0, "boxcar", 4, 2, "density", false);
console.log(`welch_psd_series(ramp, density) = ${welch}`);
assert.deepEqual([...welch.slice(0, 3)], [0, 0.25, 0.5]);
assert.ok(Math.abs(welch[4] - 4) < 1e-9, "welch density bin 1");
const spectrogram = spectrogram_series(zigTs, ramp, 1.0, "boxcar", 4, 2, "density", false);
console.log(`spectrogram_series(ramp, density) length = ${spectrogram.length}`);
assert.equal(spectrogram.length, 15);
assert.deepEqual([...spectrogram.slice(3, 6)], [2, 4, 6]);
// Windowed dominant bin of the zig-zag (Hann): bin 4, power 9, phase pi.
const windowedDominant = dominant_windowed_fft_series(zigTs, zigzag, "hann", false);
console.log(`dominant_windowed_fft_series(zigzag, "hann") = ${windowedDominant}`);
assert.equal(windowedDominant[2], 4);
assert.ok(Math.abs(windowedDominant[1] - 9) < 1e-9, "windowed dominant power");
assert.ok(Math.abs(Math.abs(windowedDominant[4]) - Math.PI) < 1e-9, "windowed dominant phase");

// Lomb-Scargle on the ramp at angular frequencies [0.5, 1, 2] rad/s
// (the epoch-ms axis maps to seconds since the first sample):
// SciPy's raw powers [46.01341761, 5.68162218, 2.34144248], peak 0.5.
const lomb = lomb_scargle_series(
  zigTs,
  ramp,
  [0.5, 1.0, 2.0],
  0,
  0,
  0,
  false,
  true,
);
console.log(`lomb_scargle_series(ramp, [0.5, 1, 2]) = ${lomb}`);
assert.deepEqual([...lomb.slice(0, 3)], [0.5, 1, 2]);
assert.ok(Math.abs(lomb[3] - 46.01341761) < 1e-8, "lomb raw power");
assert.equal(lomb[6], 0.5);
assert.equal(lomb[7], lomb[3]);
// The same grid can be requested as a half-open range.
const lombRange = lomb_scargle_series(
  zigTs,
  ramp,
  [],
  0.5,
  2.5,
  0.5,
  false,
  true,
);
console.log(`lomb_scargle_series(ramp, range [0.5, 2.5) step 0.5) = ${lombRange}`);
assert.deepEqual([...lombRange.slice(0, 4)], [0.5, 1, 1.5, 2]);

// Johansen cointegration rank test on two random-walk levels whose
// spread is stationary (80 rows, constant, one lagged difference).
const johansenRows = 80;
const johansenEndog = [];
let johansenLevelA = 0;
let johansenLevelB = 0;
for (let t = 0; t < johansenRows; t += 1) {
  johansenLevelA += Math.sin(t * 0.7) + 0.4;
  johansenLevelB += Math.cos(t * 0.3) + 0.2;
  johansenEndog.push(johansenLevelA, johansenLevelB + 0.5 * johansenLevelA + ((t % 5) - 2) * 0.1);
}
const johansen = johansen_cointegration_series(johansenEndog, 2, 1, 0);
console.log(`johansen_cointegration_series(2 series, k_ar_diff=1, det_order=0) = ${johansen}`);
assert.equal(johansen.length, 22);
assert.ok(johansen[0] >= johansen[1], "johansen eigenvalues are descending");
assert.ok(johansen[2 + 4] >= 0, "johansen trace statistic is non-negative");

// VECM fit and level forecast on the same cointegrated levels (one
// lagged difference, rank 1, constant outside the relation). The fit
// returns beta, det. coefficients, alpha, Gamma, sigma_u and criteria;
// the forecast iterates the implied level VAR.
const vecm = vecm_fit_series(johansenEndog, 2, [], 0, 1, 1, "co");
console.log(`vecm_fit_series(2 series, k_ar_diff=1, coint_rank=1, "co") = ${vecm}`);
assert.ok(vecm.length > 0, "vecm fit returned parameters");
const vecmForecast = vecm_forecast_series(johansenEndog, 2, [], 0, 1, 1, "co", 3, []);
console.log(`vecm_forecast_series(..., steps=3) = ${vecmForecast}`);
assert.equal(vecmForecast.length, 6, "vecm forecast is step-major (3 steps x 2 series)");

// Selection over the lag matrix against the current values (the
// leak-free pairing): lag-2 (column 1) wins, ranking encoded as
// numbers after the scores in the flat output.
const selection = feature_selection_series(
  [...lagMatrix],
  [2.0, 4.0, 3.0, 5.0, 4.0, 6.0],
  2,
  "pearson",
);
console.log(`feature_selection_series(lagMatrix, target, "pearson") = ${selection}`);
assert.ok(Math.abs(selection[0] - 0.1348399724926484) < 1e-12, "pearson lag1");
assert.ok(Math.abs(selection[1] - 1.0) < 1e-12, "pearson lag2");
assert.deepEqual([...selection.slice(2)], [1, 0]);

// Mutual information (sklearn mutual_info_regression, seed 42)
// on a small matrix; scores then ranking [1, 0, 2].
const miSelection = feature_selection_series(
  [1.1, 6.2, 2.0, 2.0, 4.9, 5.0, 2.9, 4.1, 1.0, 4.2, 2.8, 6.0, 4.8, 2.1, 3.0, 6.1, 0.9, 4.0],
  [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
  3,
  "mutual_info",
);
console.log(`feature_selection_series(..., "mutual_info") = ${miSelection}`);
assert.ok(Math.abs(miSelection[0] - 0.40833333333333344) < 1e-12, "MI col0 vs sklearn");
assert.ok(Math.abs(miSelection[1] - 0.45) < 1e-12, "MI col1 vs sklearn");
assert.deepEqual([...miSelection.slice(3)], [1, 0, 2]);

// Multi-entry selection: columns [temperature, wind, humidity]
// against temperature (target 0) — humidity ranks first (|r| = 1),
// wind second (r = 0.8); ranking carries original column indices.
const multiSelection = multi_series_feature_selection_series(
  [
    10.0, 10.0, 50.0,
    20.0, 30.0, 40.0,
    30.0, 20.0, 30.0,
    40.0, 50.0, 20.0,
    50.0, 40.0, 10.0,
  ],
  3,
  0,
  "pearson",
);
console.log(`multi_series_feature_selection_series(temperature target) = ${multiSelection}`);
assert.ok(Math.abs(multiSelection[0] - 0.8) < 1e-12, "wind vs temperature");
assert.ok(Math.abs(multiSelection[1] + 1.0) < 1e-12, "humidity vs temperature");
assert.deepEqual([...multiSelection.slice(2)], [2, 1]);

// Calendar sine: 2024-01-15T00:00Z and noon UTC are sin(0) and
// sin(pi/2) = 1 of the UTC day; appended as a candidate column it
// can rank alongside the data entries above.
const daySine = calendar_sine_series([1705276800000n, 1705320000000n], "day", "UTC");
console.log(`calendar_sine_series(midnight, noon, "day", "UTC") = ${daySine}`);
assert.equal(daySine[0], 0);
assert.equal(daySine[1], 1);

// §10.11 calendar features: 2024-01-15 (Monday) 00:00 / 06:00 UTC.
const calendarFeatures = calendar_features_series(
  [1705276800000n, 1705298400000n], "hour,dayofweek", "UTC",
);
console.log(`calendar_features_series(midnight, 06:00, "UTC") = ${calendarFeatures}`);
assert.deepEqual([...calendarFeatures], [0, 0, 6, 0]);

// --- Prediction exports (docs/data-contract.md §10.3) ---
// Every forecast export returns the flat layout
// [forecasts (horizon), mae, rmse, mape] with metrics over the
// model's fitted training window. Fit on a training slice only:
// the held-out tail must never enter the fit (no leakage, and no
// scaling is done inside these models).
const naiveForecast = seasonal_naive_forecast_series(zigTs, zigzag, 2, 4);
console.log(`seasonal_naive_forecast_series(zigzag, 2, 4) = ${naiveForecast}`);
assert.deepEqual([...naiveForecast.slice(0, 4)], [4, 6, 4, 6]);
assert.equal(naiveForecast[4], 1); // mae: every lag-2 error is 1
assert.equal(naiveForecast.length, 4 + 3);

const sesForecast = simple_exponential_smoothing_forecast_series(tenTs.slice(0, 8), tenVs.slice(0, 8), 2);
console.log(`simple_exponential_smoothing_forecast_series(1..8, 2) = ${sesForecast}`);
assert.ok(Math.abs(sesForecast[0] - 8) < 1e-3, "ses ramp forecast at the last level");
assert.equal(sesForecast.length, 2 + 3);

const holtForecast = holt_forecast_series(tenTs, tenVs, 2);
console.log(`holt_forecast_series(1..10, 2) = ${holtForecast}`);
assert.ok(Math.abs(holtForecast[0] - 11) < 1e-6, "holt linear forecast");

const hwSeries = Array.from({ length: 16 }, (_, t) => 20 + t + [-3, -1, 1, 3][t % 4]);
const hwTs = Array.from({ length: 16 }, (_, i) => BigInt(i * 1000));
const hwForecast = holt_winters_forecast_series(hwTs, hwSeries, 4, 2, "additive");
console.log(`holt_winters_forecast_series(..., "additive") = ${hwForecast}`);
assert.ok(Math.abs(hwForecast[0] - 33) < 1e-6, "holt-winters additive forecast");
const hwMulTs = Array.from({ length: 16 }, (_, i) => BigInt(i * 1000));
const hwMulSeries = Array.from({ length: 16 }, (_, t) => [16, 20, 24, 20][t % 4]);
const hwMulForecast = holt_winters_forecast_series(hwMulTs, hwMulSeries, 4, 2, "multiplicative");
console.log(`holt_winters_forecast_series(..., "multiplicative") = ${hwMulForecast}`);
assert.ok(Math.abs(hwMulForecast[0] - 16) < 1e-6, "holt-winters multiplicative forecast");

const arForecast = ar_forecast_series(
  tenTs,
  [3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0],
  2,
  2,
);
console.log(`ar_forecast_series(..., order 2, 2) = ${arForecast}`);
assert.ok(Math.abs(arForecast[0] - 12.152380952380953) < 1e-9, "ar(2) OLS forecast vs numpy lstsq");
assert.equal(arForecast.length, 2 + 3);

const thetaForecast = theta_forecast_series(tenTs, tenVs, 0, 2, false);
console.log(`theta_forecast_series(1..10, period ignored, 2) = ${thetaForecast}`);
assert.ok(thetaForecast.every(Number.isFinite), "theta forecasts finite");
assert.equal(thetaForecast.length, 2 + 3);

// A non-degenerate series for the backtest: the perfectly linear 1..10
// design is exactly collinear at AR(2), which this contract rejects with
// SINGULAR_DESIGN rather than pseudo-inverting.
const backtestVs = [3, 5, 4, 7, 6, 9, 8, 11, 10, 13];
const backtest = forecast_backtest_series(tenTs, backtestVs, "ar", 2, "expanding", 6, 2, 0, 2);
console.log(`forecast_backtest_series(1..10, ar, h=2, expanding, init=6, step=2) = ${backtest}`);
assert.ok(backtest.every(Number.isFinite), "backtest outputs finite");
assert.equal(backtest.length, 2 * 5 + 3);
assert.deepEqual([backtest[0], backtest[5]], [6, 8], "backtest fold origins");

const etsForecast = ets_forecast_series(tenTs, tenVs, 1, 2, "AIC", 0.05);
console.log(`ets_forecast_series(1..10, non-seasonal, 2) = ${etsForecast}`);
assert.ok(etsForecast.every(Number.isFinite), "ets outputs finite");
assert.equal(etsForecast.length, 3 * 2 + 3);
assert.ok(Number.isInteger(etsForecast[6]) && etsForecast[6] >= 0 && etsForecast[6] <= 11, "ets selected code");

// §10.16 structural state-space MLE: local level on the ten-point series
// returns [forecasts, lower, upper, loglik, aic, bic, sigma2.irregular,
// sigma2.level] with ordered intervals.
const ucForecast = unobserved_components_forecast_series(tenTs, tenVs, "local level", 0, false, 0, 2, 0.05);
console.log(`unobserved_components_forecast_series(1..10, local level, 2) = ${ucForecast}`);
assert.ok(ucForecast.every(Number.isFinite), "unobserved components outputs finite");
assert.equal(ucForecast.length, 3 * 2 + 3 + 2);
assert.ok(ucForecast[2] <= ucForecast[0] && ucForecast[0] <= ucForecast[4], "uc interval ordering");
assert.ok(ucForecast[9] >= 0 && ucForecast[10] >= 0, "uc variances non-negative");

// §10.12 options exports: damped trend, log transform, AIC order
// search (selected order appended), and internal detrending.
const holtDamped = holt_forecast_options_series(tenTs, tenVs, 2, true, "", Number.NaN, "", false, false, 0);
console.log(`holt_forecast_options_series(1..10, damped) = ${holtDamped}`);
assert.ok(holtDamped[0] < holtForecast[0] && holtDamped[0] > 10, "damped holt bends below the linear extrapolation");
assert.equal(holtDamped.length, 2 + 3);
const sesLog = simple_exponential_smoothing_forecast_options_series(tenTs, tenVs, 2, "log", Number.NaN, "", false, false, 0);
console.log(`simple_exponential_smoothing_forecast_options_series(1..10, log) = ${sesLog}`);
assert.ok(sesLog[0] > 9 && sesLog[0] < 11, "log ses forecast inverse-transformed to the raw scale");
const naiveOptions = seasonal_naive_forecast_options_series(zigTs, zigzag, 2, 4, "BIC", [2, 4], "", Number.NaN, "", false, false);
console.log(`seasonal_naive_forecast_options_series(zigzag, BIC [2,4]) = ${naiveOptions}`);
assert.equal(naiveOptions[naiveOptions.length - 1], 2);
assert.equal(naiveOptions.length, 4 + 4);
const hwOptions = holt_winters_forecast_options_series(hwTs, hwSeries, 4, 2, "additive", true, "", [], "", Number.NaN, "", false, false);
console.log(`holt_winters_forecast_options_series(..., damped) = ${hwOptions}`);
assert.equal(hwOptions.length, 2 + 4);
const arOptions = ar_forecast_options_series(
  tenTs,
  [3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0],
  1,
  2,
  "AIC",
  3,
  "",
  Number.NaN,
  "",
  false,
  false,
  0,
);
console.log(`ar_forecast_options_series(..., AIC max 3) = ${arOptions}`);
assert.equal(arOptions.length, 2 + 4);
assert.ok(arOptions[arOptions.length - 1] >= 1 && arOptions[arOptions.length - 1] <= 3, "selected order in range");

// §10.13 ARIMA-family exports: CSS ARMA with prediction intervals,
// AR with exog, direct multi-step AR, and residual diagnostics.
const arimaTs14 = Array.from({ length: 14 }, (_, i) => BigInt(i * 1000));
const arimaVs14 = [3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0, 12.0, 15.0, 14.0, 17.0];
const arimaExog14 = [0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, 0.25, -2.0, 1.0, 0.75, -1.25, 2.5, 0.1];
const arimaFc = arima_forecast_series(arimaTs14, arimaVs14, 1, 0, 1, 0, 0, 0, 0, 2, "", 0, [], [], 0, 0.05);
console.log(`arima_forecast_series(ARMA(1,1), 95% intervals) = ${arimaFc}`);
assert.equal(arimaFc.length, 2 + 4 + 3 + 2 + 4);
assert.ok(arimaFc[2] < arimaFc[0] && arimaFc[0] < arimaFc[4], "prediction interval brackets the forecast");
const arExogFc = ar_exog_forecast_series(arimaTs14, arimaVs14, 2, 2, arimaExog14, 1, [0.3, -0.7], 0);
console.log(`ar_exog_forecast_series(AR(2) + exog) = ${arExogFc}`);
assert.equal(arExogFc.length, 2 + 3);
const arDirectFc = ar_direct_forecast_series(arimaTs14, arimaVs14, 2, 2, arimaExog14, 1, [0.3, -0.7], 0);
console.log(`ar_direct_forecast_series(AR(2) direct) = ${arDirectFc}`);
assert.equal(arDirectFc.length, 2 + 3);
const diagResid = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0, -0.5, 0.0, 1.5, -2.5, 0.75, -0.25, 2.25, -1.75];
const diagOut = residual_diagnostics_series(arimaTs14, diagResid, 5, 2);
console.log(`residual_diagnostics_series(lags=5, model_df=2) = ${diagOut}`);
assert.equal(diagOut.length, 5 + 3);
assert.equal(diagOut[7], 3.0);

// Fallible boundary: an empty series is a catchable error, not an abort.
assert.throws(
  () => placeholder_summary([], [], "summary"),
  /empty input/,
);
console.log("placeholder_summary([], [], ...) threw catchably: empty input");

// Duplicate timestamps are a catchable error, never averaged away.
assert.throws(
  () => rolling_mean_series([1000n, 1000n], [1.0, 2.0], 1000n),
  /duplicate timestamp/,
);
console.log("rolling_mean_series(duplicate ts) threw catchably");

// A downsample bucket inside a large gap errors instead of emitting NaN.
assert.throws(
  () => downsample_series([0n, 3000n], [1.0, 4.0], 0n, 4000n, 1000n, "mean"),
  /empty bucket 1/,
);
console.log("downsample_series(empty bucket) threw catchably");

// Interpolation refuses to bridge a gap larger than max_gap_ms and
// refuses to extrapolate outside the observed range.
assert.throws(
  () => upsample_series_linear([0n, 2000n], [1.0, 3.0], 0n, 2001n, 1000n, 1000n),
  /exceeds max_gap_ms/,
);
assert.throws(
  () => upsample_series_linear([0n, 2000n], [1.0, 3.0], 2000n, 3001n, 1000n, 2000n),
  /extrapolation is not supported/,
);
console.log("upsample_series_linear(gap/extrapolation) threw catchably");

// Analytics failures are catchable errors too (never NaN sentinels):
// zero-variance skewness, an out-of-domain lag, an unknown ADF
// regression, and a seasonal period without two complete cycles.
assert.throws(
  () => descriptive_stats_series([0n, 1000n, 2000n], [5.0, 5.0, 5.0], 0, false),
  /zero variance/,
);
assert.throws(
  () => autocorrelation_series(tenTs, tenVs, 10, false, false, 0, true),
  /exceeds the maximum allowed lag/,
);
assert.throws(
  () => augmented_dickey_fuller_series(tenTs, tenVs, 0, "C", "", [], 0),
  /unknown regression/,
);
assert.throws(
  () => zivot_andrews_test_series(tenTs, tenVs, 1, "c", "", 0.5),
  /\[INVALID_ZA_TRIM\] invalid Zivot-Andrews trim/,
);
assert.throws(
  () => seasonal_decompose_series(tenTs, tenVs, 6, "additive", true, "0", "UTC"),
  /invalid period/,
);
assert.throws(
  () => stl_decompose_series(tenTs, tenVs, 6, 0, 0, 0, false, 0, 0),
  /invalid period/,
);
assert.throws(
  () => granger_causality_series(tenTs, tenVs, adfValues.slice(0, 9), 1),
  /\[GRANGER_LENGTH_MISMATCH\] length mismatch/,
);
assert.throws(
  () => granger_causality_series(tenTs, adfValues, grangerX, 0),
  /\[INVALID_GRANGER_LAG\] invalid Granger max_lag/,
);
assert.throws(
  () => stl_decompose_series(tenTs, tenVs, 2, 8, 0, 0, false, 0, 0),
  /invalid STL seasonal window/,
);
assert.throws(
  () => mstl_decompose_series(tenTs, tenVs, [4, 2], [], 0, 0, 0, 0, 0),
  /\[UNSORTED_PERIOD\] unsorted MSTL periods/,
);
console.log("analytics exports threw catchably (zero variance/lag/regression/period)");

// Feature failures are catchable too: invalid lag, constant FFT,
// unknown selection method, and a shape-mismatched feature matrix.
assert.throws(() => lag_features_series(tenTs, tenVs, 0), /invalid lag/);
assert.throws(() => dominant_fft_series(tenTs, [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]), /zero variance/);
assert.throws(
  () => feature_selection_series([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1, "kendall"),
  /unknown selection method/,
);
assert.throws(
  () => feature_selection_series([1.0, 2.0], [1.0, 2.0, 3.0], 2, "pearson"),
  /invalid feature matrix shape/,
);
console.log("feature exports threw catchably (lag/fft/method/shape)");

// Prediction failures are catchable too: zero horizon, a single
// point for SES, AR order 0, and a zero in a multiplicative
// Holt-Winters series.
assert.throws(() => seasonal_naive_forecast_series(tenTs, tenVs, 2, 0), /invalid horizon/);
assert.throws(() => simple_exponential_smoothing_forecast_series([0n], [1.0], 1), /insufficient samples/);
assert.throws(() => ar_forecast_series(tenTs, tenVs, 0, 1), /invalid AR order/);
assert.throws(
  () => holt_winters_forecast_series(hwTs, hwSeries.map((v, i) => (i === 3 ? 0 : v)), 4, 1, "multiplicative"),
  /non-positive value/,
);
console.log("prediction exports threw catchably (horizon/samples/order/non-positive)");

// The same failures carry stable machine-readable codes in the
// `[<CODE>] ` prefix (docs/api-reference.md §1.1): branch on these,
// not on the prose that follows them.
assertThrowsCode(() => placeholder_summary([], [], "summary"), "EMPTY_INPUT");
assertThrowsCode(
  () => rolling_mean_series([1000n, 1000n], [1.0, 2.0], 1000n),
  "DUPLICATE_TIMESTAMP",
);
assertThrowsCode(
  () => downsample_series([0n, 3000n], [1.0, 4.0], 0n, 4000n, 1000n, "mean"),
  "EMPTY_BUCKET",
);
assertThrowsCode(
  () => upsample_series_linear([0n, 2000n], [1.0, 3.0], 0n, 2001n, 1000n, 1000n),
  "GAP_TOO_LARGE",
);
assertThrowsCode(
  () => upsample_series_linear([0n, 2000n], [1.0, 3.0], 2000n, 3001n, 1000n, 2000n),
  "GRID_POINT_OUT_OF_RANGE",
);
assertThrowsCode(
  () => descriptive_stats_series([0n, 1000n, 2000n], [5.0, 5.0, 5.0], 0, false),
  "ZERO_VARIANCE",
);
assertThrowsCode(
  () => autocorrelation_series(tenTs, tenVs, 10, false, false, 0, true),
  "LAG_TOO_LARGE",
);
assertThrowsCode(
  () => augmented_dickey_fuller_series(tenTs, tenVs, 0, "C", "", [], 0),
  "UNKNOWN_REGRESSION",
);
assertThrowsCode(
  () => seasonal_decompose_series(tenTs, tenVs, 6, "additive", true, "0", "UTC"),
  "INVALID_PERIOD",
);
assertThrowsCode(
  () => stl_decompose_series(tenTs, tenVs, 6, 0, 0, 0, false, 0, 0),
  "INVALID_PERIOD",
);
assertThrowsCode(
  () => stl_decompose_series(tenTs, tenVs, 2, 8, 0, 0, false, 0, 0),
  "INVALID_STL_WINDOW",
);
assertThrowsCode(() => lag_features_series(tenTs, tenVs, 0), "INVALID_LAG");
assertThrowsCode(
  () => feature_selection_series([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1, "kendall"),
  "UNKNOWN_SELECTION_METHOD",
);
assertThrowsCode(
  () => feature_selection_series([1.0, 2.0], [1.0, 2.0, 3.0], 2, "pearson"),
  "INVALID_FEATURE_SHAPE",
);
assertThrowsCode(
  () => calendar_sine_series([1705276800000n], "hour", "UTC"),
  "UNKNOWN_CALENDAR_PERIOD",
);
assertThrowsCode(
  () => multi_series_feature_selection_series([1.0, 2.0, 3.0, 4.0], 2, 2, "pearson"),
  "INVALID_TARGET_INDEX",
);
assertThrowsCode(
  () => multi_series_feature_selection_series([1.0, 2.0, 3.0], 1, 0, "pearson"),
  "TOO_FEW_SERIES",
);
assertThrowsCode(
  () => seasonal_naive_forecast_series(tenTs, tenVs, 2, 0),
  "INVALID_HORIZON",
);
assertThrowsCode(
  () => simple_exponential_smoothing_forecast_series([0n], [1.0], 1),
  "INSUFFICIENT_SAMPLES",
);
assertThrowsCode(() => ar_forecast_series(tenTs, tenVs, 0, 1), "INVALID_ORDER");
assertThrowsCode(
  () => rolling_mean_window_series(countTs, countVs, "sideways", 3, 3),
  "UNKNOWN_ROLLING_KIND",
);
assertThrowsCode(
  () => rolling_std_window_series(countTs, countVs, "centred", 0, 1),
  "INVALID_ROLLING_COUNT",
);
assertThrowsCode(
  () => lag_lead_features_series(zigTs, zigzag, [1, 1], []),
  "DUPLICATE_LAG_OFFSET",
);
assertThrowsCode(
  () => calendar_features_series([1705276800000n], "bogus", "UTC"),
  "UNKNOWN_CALENDAR_FEATURE",
);
assertThrowsCode(
  () => welch_psd_series(zigTs, zigzag, 1.0, "kaiser", 4, 2, "density", false),
  "UNKNOWN_SPECTRAL_WINDOW",
);
assertThrowsCode(
  () => lomb_scargle_series(zigTs, zigzag, [1.0, 1.0], 0, 0, 0, false, false),
  "TOO_FEW_DISTINCT_FREQUENCIES",
);
assertThrowsCode(() => ewma_series(countTs, countVs, "decay", 0.5, true), "UNKNOWN_EWMA_MODE");
assertThrowsCode(() => ewma_std_series(countTs, countVs, "alpha", 1.0, true), "INVALID_EWMA_PARAMETER");
assertThrowsCode(
  () =>
    holt_winters_forecast_series(
      hwTs,
      hwSeries.map((v, i) => (i === 3 ? 0 : v)),
      4,
      1,
      "multiplicative",
    ),
  "NON_POSITIVE_VALUE",
);
console.log("error codes parsed from the [<CODE>] prefix (EMPTY_INPUT … NON_POSITIVE_VALUE)");

// Work budgets are catchable errors checked before the heavy
// computation (docs/api-reference.md §2.6): a full-length rolling
// window over 6,000 samples visits 18,003,000 window samples
// (> 16,000,000), a 5,000-row x 2-column mutual-information matrix
// visits 50,000,000 pairs (> 40,000,000), and a 5,001-observation
// Holt-Winters fit budgets 40,008,000 objective visits
// (> 40,000,000) — none of them runs the quadratic computation.
{
  const bigTs = Array.from({ length: 6000 }, (_, i) => BigInt(i * 1000));
  const bigVs = Array.from({ length: 6000 }, (_, i) => i % 97);
  assert.throws(
    () => rolling_features_series(bigTs, bigVs, 9223372036854775807n),
    /too much work for rolling_features_series: 18003000 work units requested, limit is 16000000/,
  );
  assert.throws(
    () => rolling_mean_series(bigTs, bigVs, 9223372036854775807n),
    /too much work for rolling_mean_series: 18003000 work units requested, limit is 16000000/,
  );
  const miFeatures = Array.from({ length: 10000 }, (_, i) => i % 89);
  const miTarget = Array.from({ length: 5000 }, (_, i) => i % 97);
  assert.throws(
    () => feature_selection_series(miFeatures, miTarget, 2, "mutual_info"),
    /too much work for feature_selection_series \(mutual_info\): 50000000 work units requested, limit is 40000000/,
  );
  const hwBigTs = Array.from({ length: 5001 }, (_, i) => BigInt(i * 1000));
  const hwBigVs = Array.from({ length: 5001 }, (_, i) => 10 + (i % 7));
  assert.throws(
    () => holt_winters_forecast_series(hwBigTs, hwBigVs, 12, 2, "additive"),
    /too much work for holt_winters_forecast_series: 40008000 work units requested, limit is 40000000/,
  );
  // Budget failures are the retryable kind: reduce/split the input, then retry.
  assertThrowsCode(
    () => rolling_mean_series(bigTs, bigVs, 9223372036854775807n),
    "TOO_MUCH_WORK",
  );
  console.log("work-budgeted exports threw catchably (rolling_features/mutual_info/holt_winters)");
}


// --- Calendar/frequency exports (docs/data-contract.md §10.4) ---

// Monthly UTC lattice: frequency inference is deterministic and a
// gappy axis is an explicit IRREGULAR_FREQUENCY error, never a guess.
{
  const monthlyTs = [1704067200000n, 1706745600000n, 1709251200000n];
  const monthlyVs = [10.0, 20.0, 30.0];
  assert.equal(infer_frequency_series(monthlyTs, "UTC"), "MS");
  console.log(`infer_frequency_series(monthly, "UTC") = MS`);
  assert.equal(has_regular_grid_series(monthlyTs, "UTC"), true);
  const gappyTs = [1704067200000n, 1709251200000n, 1711929600000n];
  assert.equal(has_regular_grid_series(gappyTs, "UTC"), false);
  assertThrowsCode(() => infer_frequency_series(gappyTs, "UTC"), "IRREGULAR_FREQUENCY");
  // ISO parsing: naive text is UTC; offsets are honoured; a leap
  // second (:60) is rejected, never smeared.
  assert.equal(iso_timestamp_to_epoch_ms("2024-01-01"), 1704067200000n);
  assert.equal(iso_timestamp_to_epoch_ms("2024-01-01T05:30:00+05:30"), 1704067200000n);
  assertThrowsCode(() => iso_timestamp_to_epoch_ms("2016-12-31T23:59:60Z"), "INVALID_DATE_TIME");
  // Zoned parsing/DST: 2024-03-11 is already EDT (-04:00) in New York.
  assert.equal(
    zoned_timestamp_to_epoch_ms("2024-03-11T00:00:00", "America/New_York"),
    1710129600000n,
  );
  assert.equal(
    epoch_ms_to_iso_timestamp(1710129600000n, "America/New_York"),
    "2024-03-11T00:00:00-04:00",
  );
  assertThrowsCode(
    () => zoned_timestamp_to_epoch_ms("2024-03-10T02:30:00", "America/New_York"),
    "NONEXISTENT_LOCAL_TIME",
  );
  assertThrowsCode(
    () => business_day_grid_series(0n, 86400000n, "Asia/Tokyo"),
    "UNKNOWN_TIME_ZONE",
  );
  // Business-day grid + resampling onto the inferred MS lattice.
  const grid = business_day_grid_series(1709787600000n, 1710302400000n, "America/New_York");
  assert.deepEqual(
    [...grid],
    [1709787600000n, 1709874000000n, 1710129600000n, 1710216000000n],
  );
  console.log(`business_day_grid_series(NY DST week) = ${[...grid].join(", ")}`);
  const aggregated = resample_onto_inferred_grid_series(
    monthlyTs,
    monthlyVs,
    "UTC",
    "aggregate",
    "mean",
    0n,
  );
  assert.deepEqual([...aggregated], monthlyVs);
  // Interpolating the gappy monthly lattice fills February 1st
  // (31/60 of the way from 10 to 20 is 15.1666...) only when the
  // caller explicitly allows the 60-day bracketing gap.
  const filled = resample_onto_inferred_grid_series(
    gappyTs,
    monthlyVs,
    "UTC",
    "interpolate",
    "mean",
    61n * 86400000n,
  );
  assert.equal(filled.length, 4);
  assert.ok(Math.abs(filled[1] - (10 + (10 * 31) / 60)) < 1e-9, `filled[1]=${filled[1]}`);
  assertThrowsCode(
    () =>
      resample_onto_inferred_grid_series(gappyTs, monthlyVs, "UTC", "interpolate", "mean", 0n),
    "GAP_TOO_LARGE",
  );
  console.log("calendar/frequency exports: infer/parse/grid/resample + catchable errors");
}

// --- Sorting / deduplication / multi-series exports (docs/data-contract.md §10.5) ---
{
  // Stable sort: equal timestamps keep original relative order in both
  // directions (descending reverses the comparison, not the list).
  const dupTs = [2000n, 1000n, 2000n, 1000n];
  const dupVs = [21.0, 11.0, 22.0, 12.0];
  assert.deepEqual([...sort_series(dupTs, dupVs, "ascending")], [11, 12, 21, 22]);
  assert.deepEqual([...sort_series(dupTs, dupVs, "descending")], [21, 22, 11, 12]);
  console.log("sort_series stable both directions = [11,12,21,22] / [21,22,11,12]");
  // Deduplication collapses each timestamp group under the chosen policy
  // (output rows are the sorted unique timestamps 1000, 2000).
  assert.deepEqual([...deduplicate_series(dupTs, dupVs, "mean")], [11.5, 21.5]);
  assert.deepEqual([...deduplicate_series(dupTs, dupVs, "first")], [11, 21]);
  assert.deepEqual([...deduplicate_series(dupTs, dupVs, "count")], [2, 2]);
  assertThrowsCode(() => deduplicate_series(dupTs, dupVs, "error"), "DUPLICATE_TIMESTAMP");
  assertThrowsCode(() => sort_series(dupTs, dupVs, "sideways"), "UNKNOWN_SORT_DIRECTION");
  assertThrowsCode(() => deduplicate_series(dupTs, dupVs, "median"), "UNKNOWN_DEDUPE_POLICY");

  // Two overlapping windows as one flat partition (lengths [3, 3]).
  const flatTs = [0n, 1000n, 2000n, 1000n, 2000n, 3000n];
  const flatVs = [1.0, 2.0, 3.0, 20.0, 30.0, 40.0];
  assert.deepEqual([...concat_series(flatTs, flatVs, [3, 3])], flatVs);
  assert.deepEqual(
    [...merge_series(flatTs, flatVs, [3, 3], "inner", "error")],
    [2, 20, 3, 30],
  );
  assert.deepEqual(
    [...merge_series(flatTs, flatVs, [3, 3], "outer", "drop_row")],
    [2, 20, 3, 30],
  );
  assert.deepEqual(
    [...align_series(flatTs, flatVs, [3, 3], [1000n, 2000n], "error")],
    [2, 20, 3, 30],
  );
  const monthlyA = [1704067200000n, 1706745600000n, 1709251200000n];
  const monthlyB = [1706745600000n, 1709251200000n, 1711929600000n];
  assert.deepEqual(
    [
      ...align_series_onto_inferred_grid(
        [...monthlyA, ...monthlyB],
        [1.0, 2.0, 3.0, 20.0, 30.0, 40.0],
        [3, 3],
        "UTC",
        "drop_row",
      ),
    ],
    [2, 20, 3, 30],
  );
  console.log("concat/merge/align/inferred-align on overlapping windows OK");
  // Missing policies never fill: "error" names the first missing sample,
  // disjoint inner joins are an empty result, bad partitions are shape errors.
  assertThrowsCode(
    () => merge_series(flatTs, flatVs, [3, 3], "outer", "error"),
    "MISSING_SAMPLE",
  );
  assertThrowsCode(
    () => merge_series([0n, 1000n], [1.0, 2.0], [1, 1], "inner", "error"),
    "EMPTY_RESULT",
  );
  assertThrowsCode(() => concat_series(flatTs, flatVs, [3]), "INVALID_SERIES_PARTITION");
  assertThrowsCode(
    () => merge_series(flatTs, flatVs, [3, 3], "right", "error"),
    "UNKNOWN_JOIN_MODE",
  );
  assertThrowsCode(
    () => align_series(flatTs, flatVs, [3, 3], [1000n], "fill"),
    "UNKNOWN_MISSING_POLICY",
  );

  // Composition: concat overlapping windows -> stable sort -> deduplicate
  // recovers the original strict series values (identical overlaps).
  const originalTs = [0n, 1000n, 2000n, 3000n, 4000n];
  const originalVs = [5.0, 3.0, 8.0, 1.0, 9.0];
  const windowTs = [...originalTs.slice(0, 4), ...originalTs.slice(2)];
  const windowVs = [...originalVs.slice(0, 4), ...originalVs.slice(2)];
  const stacked = concat_series(windowTs, windowVs, [4, 3]);
  const sortedTs = [...windowTs].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const sortedVs = sort_series(windowTs, [...stacked], "ascending");
  assert.deepEqual([...deduplicate_series(sortedTs, [...sortedVs], "first")], originalVs);
  console.log("concat -> sort -> deduplicate(first) recovers the original series");
}

// --- Missing-data exports (docs/data-contract.md §10.6) ---
{
  // NaN marks missing ONLY here; the strict exports above still
  // error on NaN (e.g. rolling_mean_series with a NaN value).
  const ts = [0n, 1000n, 2000n, 3000n];
  const vs = [1.0, NaN, NaN, 4.0];
  assertThrowsCode(() => rolling_mean_series(ts, vs, 2000n), "NON_FINITE_VALUE");
  assert.deepEqual([...impute_series(ts, vs, "forward_fill")], [1, 1, 1, 4]);
  assert.deepEqual([...impute_series(ts, vs, "back_fill")], [1, 4, 4, 4]);
  assert.deepEqual([...impute_series(ts, vs, "zero_fill")], [1, 0, 0, 4]);
  assert.deepEqual([...interpolate_series(ts, vs, "linear", 3000n)], [1, 2, 3, 4]);
  assert.deepEqual(
    [...interpolate_series(ts, vs, "previous", 3000n)],
    [1, 1, 1, 4],
  );
  console.log("impute/interpolate over NaN runs OK (strict exports still reject NaN)");
  // Kind-parameterised grid upsampling: NaN rows dropped, exact
  // points exempt from the gate, ties to the earlier sample.
  assert.deepEqual(
    [...upsample_series([0n, 2000n], [0.0, 4.0], 0n, 2001n, 1000n, 2000n, "nearest")],
    [0, 0, 4],
  );
  const cubic = upsample_series(
    [0n, 1000n, 2000n, 3000n],
    [0.0, 1.0, 4.0, 9.0],
    0n,
    3001n,
    500n,
    3000n,
    "cubic_spline",
  );
  assert.ok(Math.abs(cubic[1] - 0.25) < 1e-9, `cubic[1]=${cubic[1]}`);
  assert.ok(Math.abs(cubic[3] - 2.25) < 1e-9, `cubic[3]=${cubic[3]}`);
  console.log("upsample_series nearest/cubic_spline on a grid OK");
  // Edge semantics are errors, never NaN or extrapolation: a
  // leading run under forward fill, an all-missing series under
  // interpolation (zero-fill is the documented exception), an
  // unknown kind, and a bracketing gap over max_gap_ms.
  assertThrowsCode(
    () => impute_series([0n, 1000n], [NaN, 2.0], "forward_fill"),
    "UNRESOLVED_MISSING",
  );
  assert.deepEqual(
    [...impute_series([0n, 1000n], [NaN, NaN], "zero_fill")],
    [0, 0],
  );
  assertThrowsCode(
    () => interpolate_series([0n, 1000n], [NaN, NaN], "linear", 1000n),
    "ALL_MISSING",
  );
  assertThrowsCode(
    () => upsample_series(ts, vs, 0n, 3001n, 1000n, 3000n, "quadratic"),
    "UNKNOWN_INTERPOLATION_KIND",
  );
  assertThrowsCode(
    () => interpolate_series(ts, vs, "linear", 2999n),
    "GAP_TOO_LARGE",
  );
  assertThrowsCode(() => impute_series(ts, vs, "ffill"), "UNKNOWN_IMPUTE_METHOD");
  console.log("missing-data edge errors carry stable codes (UNRESOLVED_MISSING …)");
  // Shared validation precedence (§3/§10.6): scalar/kind errors
  // precede ALL_MISSING in every §10.6 export; ALL_MISSING
  // precedes the TOO_MANY_POINTS grid budget in upsample_series.
  assertThrowsCode(
    () => interpolate_series([0n, 1000n], [NaN, NaN], "polynomial", 1000n),
    "UNKNOWN_INTERPOLATION_KIND",
  );
  assertThrowsCode(
    () => interpolate_series([0n, 1000n], [NaN, NaN], "linear", -1n),
    "INVALID_MAX_GAP",
  );
  assertThrowsCode(
    () => impute_series([0n, 1000n], [NaN, NaN], "ffill"),
    "UNKNOWN_IMPUTE_METHOD",
  );
  assertThrowsCode(
    () => upsample_series([0n, 1000n], [NaN, NaN], 0n, 0n, 1000n, 0n, "linear"),
    "INVALID_WINDOW",
  );
  assertThrowsCode(
    () => upsample_series([0n, 1000n], [NaN, NaN], 0n, 2000000n, 1n, 0n, "linear"),
    "ALL_MISSING",
  );
  // Finite-only "linear" reproduces upsample_series_linear
  // exactly, including the gap-gated refusal (§10.6).
  assert.deepEqual(
    [...upsample_series([0n, 2000n], [0.0, 4.0], 0n, 2001n, 1000n, 2000n, "linear")],
    [...upsample_series_linear([0n, 2000n], [0.0, 4.0], 0n, 2001n, 1000n, 2000n)],
  );
  assertThrowsCode(
    () => upsample_series([0n, 2000n], [0.0, 4.0], 0n, 2001n, 1000n, 1999n, "linear"),
    "GAP_TOO_LARGE",
  );
  console.log("missing-data validation precedence + finite-linear equivalence OK");
}

// And execution demonstrably continues after the caught errors.
assert.equal(placeholder_mean([4.0]), 4);
console.log("node_placeholder: OK");
