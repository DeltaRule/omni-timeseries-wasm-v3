// Fast, deterministic Node tests for the browser demo's pure logic
// (demo/demo.js): CSV parsing, the time split, held-out metrics, the
// analysis / feature-selection / forecast wrappers around the WASM exports
// (via a stub module with the documented flat layouts), the catchable
// invalid-input checks, and the inline-SVG chart builder. No WASM build
// and no browser are needed:
//
//   node --test demo/demo.test.mjs
//
// The real WASM build's browser glue is exercised end-to-end (offline,
// no browser) by demo/demo.web.test.mjs against the `--target web`
// package in pkg/ (see demo/build.sh and the README "Browser demo"
// section), and the same exports are checked against golden fixtures by
// `wasm-pack test --node` / `examples/node_placeholder.cjs`.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import {
  buildLineChartSvg,
  computeMetrics,
  extractErrorCode,
  parseDatasetCsv,
  runAnalysis,
  runErrorChecks,
  runFeatureSelection,
  runForecast,
  splitSeries,
} from "./demo.js";

const SAMPLE_CSV = [
  "timestamp_ms,value",
  "0,10",
  "2678400000,20", // 1970-02-01T00:00:00Z
  "5097600000,30", // 1970-03-01T00:00:00Z
  "",
].join("\n");

test("parseDatasetCsv returns BigInt64Array timestamps and Float64Array values", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  assert.ok(timestamps instanceof BigInt64Array);
  assert.ok(values instanceof Float64Array);
  assert.deepEqual([...timestamps], [0n, 2678400000n, 5097600000n]);
  assert.deepEqual([...values], [10, 20, 30]);
});

test("parseDatasetCsv rejects malformed input with a line-numbered error", () => {
  assert.throws(() => parseDatasetCsv(""), /dataset is empty/);
  assert.throws(
    () => parseDatasetCsv("value,timestamp_ms\n0,1\n"),
    /header must be/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\nsoon,1\n"),
    /invalid timestamp_ms/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,NaN\n"),
    /not a finite number/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n1000,1\n1000,2\n"),
    /strictly increasing/,
  );
});

test("parseDatasetCsv rejects empty and hex fields instead of inventing samples", () => {
  // BigInt("") === 0n and Number("") === 0 must not become a sample.
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n,10\n"),
    /dataset line 2: invalid timestamp_ms ""/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n ,10\n"),
    /dataset line 2: invalid timestamp_ms ""/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,\n"),
    /dataset line 2: value "" is not a finite number/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0, \n"),
    /dataset line 2: value "" is not a finite number/,
  );
  // Line numbers track the offending row, not just the first data row.
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,10\n20,\n"),
    /dataset line 3: value "" is not a finite number/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,10\n,20\n"),
    /dataset line 3: invalid timestamp_ms ""/,
  );
  // Radix-prefixed forms are not decimal CSV fields.
  for (const bad of ["0x10", "0X10", "0b101", "0o17"]) {
    assert.throws(
      () => parseDatasetCsv(`timestamp_ms,value\n${bad},10\n`),
      /dataset line 2: invalid timestamp_ms/,
      `timestamp ${bad}`,
    );
    assert.throws(
      () => parseDatasetCsv(`timestamp_ms,value\n0,${bad}\n`),
      /dataset line 2: value .* is not a finite number/,
      `value ${bad}`,
    );
  }
  // Other coerced-but-not-plain-decimal forms stay rejected, including
  // a decimal that overflows the finite f64 range.
  for (const bad of ["Infinity", "-Infinity", "1e999", "1_000"]) {
    assert.throws(
      () => parseDatasetCsv(`timestamp_ms,value\n0,${bad}\n`),
      /is not a finite number/,
      `value ${bad}`,
    );
  }
  for (const bad of ["1000.0", "1e3", "1_000"]) {
    assert.throws(
      () => parseDatasetCsv(`timestamp_ms,value\n${bad},1\n`),
      /invalid timestamp_ms/,
      `timestamp ${bad}`,
    );
  }
  // A timestamp outside the i64 range would wrap in a BigInt64Array.
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n9223372036854775808,1\n"),
    /dataset line 2: invalid timestamp_ms .*out of range/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n-9223372036854775809,1\n"),
    /dataset line 2: invalid timestamp_ms .*out of range/,
  );
  // Blank lines are skipped but do not shift the reported line number.
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n\n0,10\n\n,20\n"),
    /dataset line 5: invalid timestamp_ms ""/,
  );
});

test("parseDatasetCsv still accepts plain signed decimal fields", () => {
  const { timestamps, values } = parseDatasetCsv(
    "timestamp_ms,value\n+1000,1.5e2\n2000,.5\n3000,5.\n",
  );
  assert.deepEqual([...timestamps], [1000n, 2000n, 3000n]);
  assert.deepEqual([...values], [150, 0.5, 5]);
});

test("parseDatasetCsv parses the bundled AirPassengers dataset unchanged", () => {
  const text = readFileSync(
    new URL("./air_passengers.csv", import.meta.url),
    "utf8",
  );
  const { timestamps, values } = parseDatasetCsv(text);
  assert.equal(timestamps.length, 144);
  assert.equal(values.length, 144);
  // Negative (pre-1970) timestamps in the bundled file stay valid.
  assert.equal(timestamps[0], -662688000000n);
  assert.equal(values[0], 112);
  assert.equal(values[values.length - 1], 432);
});

test("splitSeries splits by time into typed-array slices", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  const split = splitSeries(timestamps, values, 2);
  assert.deepEqual([...split.trainTimestamps], [0n, 2678400000n]);
  assert.deepEqual([...split.testValues], [30]);
  assert.throws(() => splitSeries(timestamps, values, 3), /train count/);
  assert.throws(() => splitSeries(timestamps, values.slice(0, 2), 1), /mismatch/);
});

test("computeMetrics matches hand-computed MAE/RMSE/MAPE and rejects zero actuals", () => {
  const metrics = computeMetrics([100, 200], [110, 190]);
  assert.equal(metrics.mae, 10);
  assert.equal(metrics.rmse, 10);
  // mean(|10/100|, |10/200|) = 7.5% (within binary rounding of 0.05).
  assert.ok(Math.abs(metrics.mape - 7.5) < 1e-12, `mape ${metrics.mape}`);
  assert.throws(() => computeMetrics([0], [1]), /zero actual/);
  assert.throws(() => computeMetrics([1, 2], [1]), /cannot score/);
});

// Stub WASM module speaking the documented flat layouts (see README):
// descriptive stats (8), ADF (5), lag matrix then scores+ranking, and
// forecasts as [forecasts..., mae, rmse, mape].
function stubWasm() {
  return {
    descriptive_stats_series: (timestamps, values) => {
      if (timestamps.length === 0) {
        throw new Error(
          "[EMPTY_INPUT] empty input: at least one sample is required",
        );
      }
      if ([...values].some((value) => Number.isNaN(value))) {
        throw new Error("[NON_FINITE_VALUE] non-finite value at index 1");
      }
      return [4, 16, 1, 10, 4, 3.5, 1.01, -0.77];
    },
    augmented_dickey_fuller_series: () => [-1.0, 0.7, -3.4, -2.9, -2.6],
    rolling_mean_series: () => {
      throw new Error(
        "[DUPLICATE_TIMESTAMP] duplicate timestamp 1000 at index 1: timestamps must be strictly increasing",
      );
    },
    lag_features_series: (timestamps, values, maxLag) => {
      const rows = timestamps.length - maxLag;
      return Array.from({ length: rows * maxLag }, (_, i) => i + 1);
    },
    feature_selection_series: (features, target, nFeatures, method) => {
      if (method === "kendall") {
        throw new Error(
          '[UNKNOWN_SELECTION_METHOD] unknown selection method "kendall": expected "pearson", ...',
        );
      }
      const scores = Array.from({ length: nFeatures }, (_, i) => i);
      const ranking = Array.from({ length: nFeatures }, (_, i) => nFeatures - 1 - i);
      return [...scores, ...ranking];
    },
    seasonal_naive_forecast_series: (timestamps, values, period, horizon) => {
      if (horizon === 0) {
        throw new Error(
          "[INVALID_HORIZON] invalid horizon 0: horizon must be at least 1 forecast step",
        );
      }
      return [...Array.from({ length: horizon }, () => 42), 1, 2, 3];
    },
    holt_winters_forecast_series: (timestamps, values, period, horizon, model) => {
      assert.equal(period, 12);
      assert.equal(model, "additive");
      return [...Array.from({ length: horizon }, () => 100), 5, 6, 7];
    },
    ar_forecast_series: () => [...Array.from({ length: 24 }, () => 90), 1, 1, 1],
    simple_exponential_smoothing_forecast_series: (t, v, horizon) => [
      ...Array.from({ length: horizon }, () => 80),
      1,
      1,
      1,
    ],
    holt_forecast_series: (t, v, horizon) => [
      ...Array.from({ length: horizon }, () => 70),
      1,
      1,
      1,
    ],
  };
}

test("runAnalysis labels the descriptive stats and ADF outputs", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  const analysis = runAnalysis(stubWasm(), timestamps, values);
  assert.equal(analysis.descriptive.length, 8);
  assert.deepEqual(analysis.descriptive[0], { label: "count", value: 4 });
  assert.equal(analysis.descriptive[4].label, "mean");
  assert.equal(analysis.adf.length, 5);
  assert.equal(analysis.adf[1].label, "p-value");
});

test("runFeatureSelection ranks lag 12 first when the stub ranking is reversed", () => {
  const timestamps = BigInt64Array.from(
    Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
  );
  const values = Float64Array.from(
    Array.from({ length: 20 }, (_, i) => i + 1),
  );
  const rows = runFeatureSelection(stubWasm(), timestamps, values, "pearson");
  assert.equal(rows.length, 12);
  assert.deepEqual(rows[0], { rank: 1, lag: 12, featureIndex: 11, score: 11 });
  assert.equal(rows[11].lag, 1);
  assert.throws(
    () => runFeatureSelection(stubWasm(), timestamps, values, "kendall"),
    /unknown selection method/,
  );
});

test("runForecast dispatches by model and scores the held-out slice", () => {
  const timestamps = BigInt64Array.from(
    Array.from({ length: 30 }, (_, i) => BigInt(i * 1000)),
  );
  const values = Float64Array.from(
    Array.from({ length: 30 }, (_, i) => 100 + i),
  );
  const { trainTimestamps, trainValues, testValues } = splitSeries(
    timestamps,
    values,
    28,
  );
  const result = runForecast(
    stubWasm(),
    "holt-winters-additive",
    trainTimestamps,
    trainValues,
    testValues,
  );
  assert.deepEqual(result.forecasts, [100, 100]);
  assert.deepEqual(result.trainMetrics, { mae: 5, rmse: 6, mape: 7 });
  // Held out: |128-100| and |129-100| -> MAE 28.5 (stub forecasts, not WASM).
  assert.equal(result.testMetrics.mae, 28.5);
  assert.throws(
    () => runForecast(stubWasm(), "nope", trainTimestamps, trainValues, testValues),
    /unknown forecast model/,
  );
});

test("extractErrorCode parses the [<CODE>] prefix and tolerates its absence", () => {
  assert.equal(
    extractErrorCode("[EMPTY_INPUT] empty input: at least one sample is required"),
    "EMPTY_INPUT",
  );
  assert.equal(
    extractErrorCode("[TOO_MUCH_WORK] too much work for x: 1 work units"),
    "TOO_MUCH_WORK",
  );
  assert.equal(extractErrorCode("empty input: no prefix"), null);
  assert.equal(extractErrorCode("[lowercase] not a code"), null);
  assert.equal(extractErrorCode(""), null);
});

test("runErrorChecks catches every deliberately invalid call", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  const rows = runErrorChecks(stubWasm(), timestamps, values);
  assert.equal(rows.length, 5);
  for (const row of rows) {
    assert.equal(row.outcome, "caught", row.label);
    assert.ok(row.message.length > 0, row.label);
  }
  assert.match(rows[0].message, /empty input/);
  assert.match(rows[1].message, /duplicate timestamp/);
  assert.match(rows[2].message, /non-finite/);
  assert.match(rows[3].message, /unknown selection method/);
  assert.match(rows[4].message, /invalid horizon/);
  // Each row surfaces the stable code parsed from the message prefix.
  assert.deepEqual(
    rows.map((row) => row.code),
    [
      "EMPTY_INPUT",
      "DUPLICATE_TIMESTAMP",
      "NON_FINITE_VALUE",
      "UNKNOWN_SELECTION_METHOD",
      "INVALID_HORIZON",
    ],
  );
});

test("buildLineChartSvg draws actual, dashed forecast, split line, and year labels", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  const svg = buildLineChartSvg({
    timestamps,
    values,
    forecasts: [35, 40],
    trainCount: 1,
  });
  assert.match(svg, /^<svg /);
  assert.match(svg, /class="chart-actual"/);
  assert.match(svg, /class="chart-forecast"/);
  assert.match(svg, /class="chart-split"/);
  assert.match(svg, /train \/ test split/);
  assert.match(svg, />1970</);
  assert.match(svg, /role="img"/);
});

test("buildLineChartSvg rejects non-finite values and forecasts by input and index", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values: [10, Number.NaN, 30],
        forecasts: [35, 40],
        trainCount: 1,
      }),
    /chart values\[1\] is not finite \(NaN\)/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values: Float64Array.from([10, Infinity, 30]),
        forecasts: [35, 40],
        trainCount: 1,
      }),
    /chart values\[1\] is not finite \(Infinity\)/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [35, Number.NaN],
        trainCount: 1,
      }),
    /chart forecasts\[1\] is not finite \(NaN\)/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [-Infinity, 40],
        trainCount: 1,
      }),
    /chart forecasts\[0\] is not finite \(-Infinity\)/,
  );
});
