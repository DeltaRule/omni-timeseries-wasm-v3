// End-to-end JS smoke call for the placeholder WASM exports.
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
  crate_version,
  placeholder_count_in_window,
  placeholder_mean,
  placeholder_summary,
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

// Fallible boundary: an empty series is a catchable error, not an abort.
assert.throws(
  () => placeholder_summary([], [], "summary"),
  /empty input/,
);
console.log("placeholder_summary([], [], ...) threw catchably: empty input");

// And execution demonstrably continues after the caught error.
assert.equal(placeholder_mean([4.0]), 4);
console.log("node_placeholder: OK");
