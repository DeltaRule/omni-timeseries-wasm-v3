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
  count_gaps_over_ms,
  crate_version,
  downsample_series,
  largest_gap_ms,
  placeholder_count_in_window,
  placeholder_mean,
  placeholder_summary,
  rolling_mean_series,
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

// And execution demonstrably continues after the caught errors.
assert.equal(placeholder_mean([4.0]), 4);
console.log("node_placeholder: OK");
