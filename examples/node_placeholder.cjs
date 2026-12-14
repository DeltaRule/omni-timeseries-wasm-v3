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

"use strict";

const assert = require("node:assert/strict");

const {
  augmented_dickey_fuller_series,
  autocorrelation_series,
  count_gaps_over_ms,
  crate_version,
  descriptive_stats_series,
  downsample_series,
  largest_gap_ms,
  partial_autocorrelation_series,
  placeholder_count_in_window,
  placeholder_mean,
  placeholder_summary,
  rolling_mean_series,
  rolling_std_series,
  seasonal_decompose_series,
  upsample_series_linear,
} = require("../pkg/time_series_wasm_v3.js");

const timestamps = [1700000000000n, 1700000001000n, 1700000002000n];
const values = [1.0, 2.0, 3.0];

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
const desc4 = descriptive_stats_series([0n, 1000n, 2000n, 3000n], [1.0, 2.0, 3.0, 10.0]);
console.log(`descriptive_stats_series([1,2,3,10]) = ${desc4}`);
assert.deepEqual([...desc4.slice(0, 5)], [4, 16, 1, 10, 4]);
assert.ok(Math.abs(desc4[5] - 3.5355339059327378) < 1e-12, "population std");
assert.ok(Math.abs(desc4[6] - 1.0182337649086284) < 1e-12, "skew vs scipy");
assert.ok(Math.abs(desc4[7] - -0.7696) < 1e-12, "excess kurtosis vs scipy");
assert.equal(desc4.length, 8);

// Rolling population std over the same trailing (t-window, t] windows
// as rolling_mean_series; a window holding only its anchor gives 0.
const rollingStd = rolling_std_series(gappyTimestamps, [1.0, 2.0, 3.0, 4.0], 2000n);
console.log(`rolling_std_series(gappy, 2000n) = ${rollingStd}`);
assert.deepEqual([...rollingStd], [0, 0.5, 0, 0.5]);

// ACF/PACF count observation lags (statsmodels semantics), verified
// against statsmodels.tsa.stattools on the series 1..10.
const tenTs = Array.from({ length: 10 }, (_, i) => BigInt(i * 1000));
const tenVs = Array.from({ length: 10 }, (_, i) => i + 1);
const acf = autocorrelation_series(tenTs, tenVs, 2);
console.log(`autocorrelation_series(1..10, 2) = ${acf}`);
assert.equal(acf[0], 1);
assert.ok(Math.abs(acf[1] - 0.7) < 1e-12, "acf lag 1 vs statsmodels");
const pacf = partial_autocorrelation_series(tenTs, tenVs, 1);
console.log(`partial_autocorrelation_series(1..10, 1) = ${pacf}`);
assert.ok(Math.abs(pacf[1] - 0.7777777777777778) < 1e-12, "pacf lag 1 vs statsmodels");

// ADF with explicit lag/regression: [statistic, p_value, crit1, crit5, crit10].
const adf = augmented_dickey_fuller_series(
  tenTs,
  [2.0, 3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0],
  0,
  "c",
);
console.log(`augmented_dickey_fuller_series(..., 0, "c") = ${adf}`);
assert.equal(adf.length, 5);
assert.ok(adf.every(Number.isFinite), "adf outputs finite");
assert.ok(adf[1] >= 0 && adf[1] <= 1, "adf p-value in [0, 1]");
assert.ok(adf[2] < adf[3] && adf[3] < adf[4], "adf critical values ordered");

// Seasonal decomposition: flat [seasonal(n), trend, resid] with the
// trend/resid edge indices (where statsmodels reports NaN) omitted.
const seasValues = [12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0, 17.0, 21.0];
const seasTs = Array.from({ length: 16 }, (_, i) => BigInt(i * 1000));
const decomposed = seasonal_decompose_series(seasTs, seasValues, 4, "additive");
console.log(`seasonal_decompose_series(..., 4, "additive") length = ${decomposed.length}`);
assert.equal(decomposed.length, 16 + 12 + 12);
assert.ok(Math.abs(decomposed[0] - -2.375) < 1e-12, "seasonal phase 0 vs statsmodels");
assert.equal(decomposed[16], 14.875);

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
  () => descriptive_stats_series([0n, 1000n, 2000n], [5.0, 5.0, 5.0]),
  /zero variance/,
);
assert.throws(
  () => autocorrelation_series(tenTs, tenVs, 10),
  /exceeds the maximum allowed lag/,
);
assert.throws(
  () => augmented_dickey_fuller_series(tenTs, tenVs, 0, "C"),
  /unknown regression/,
);
assert.throws(
  () => seasonal_decompose_series(tenTs, tenVs, 6, "additive"),
  /invalid period/,
);
console.log("analytics exports threw catchably (zero variance/lag/regression/period)");

// And execution demonstrably continues after the caught errors.
assert.equal(placeholder_mean([4.0]), 4);
console.log("node_placeholder: OK");
