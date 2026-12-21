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
  formatMonth,
  formatNumber,
  formatMetric,
  parseDatasetCsv,
  runAnalysis,
  describeSesFitted,
  runErrorChecks,
  runFeatureSelection,
  runForecast,
  sesOneStepFitted,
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

test("parseDatasetCsv rejects empty fields instead of inventing samples", () => {
  // BigInt("") is 0n and Number("") is 0: an empty (or whitespace-only)
  // field must be an error, never a silently invented 0 sample.
  for (const csv of [
    "timestamp_ms,value\n,10\n",
    "timestamp_ms,value\n   ,10\n",
    "timestamp_ms,value\n0,\n",
    "timestamp_ms,value\n0,   \n",
  ]) {
    assert.throws(() => parseDatasetCsv(csv), /dataset line 2:/, csv);
  }
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n,10\n"),
    /invalid timestamp_ms/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,\n"),
    /not a finite number/,
  );
});

test("parseDatasetCsv rejects hex and other non-decimal radix forms", () => {
  // BigInt("0x10")/Number("0x10") would otherwise accept these as 16.
  for (const field of ["0x10", "0X10", "0b101", "0o17", "-0x10"]) {
    assert.throws(
      () => parseDatasetCsv(`timestamp_ms,value\n${field},10\n`),
      /dataset line 2: invalid timestamp_ms/,
      field,
    );
    assert.throws(
      () => parseDatasetCsv(`timestamp_ms,value\n0,${field}\n`),
      /dataset line 2: value .* is not a finite number/,
      field,
    );
  }
  // A decimal exponent is a value, but never a valid integer timestamp.
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n1e3,10\n"),
    /invalid timestamp_ms/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,Infinity\n"),
    /not a finite number/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,1e999\n"),
    /not a finite number/,
  );
});

test("parseDatasetCsv accepts plain decimal forms and checks the i64 range", () => {
  const { timestamps, values } = parseDatasetCsv(
    "timestamp_ms,value\n-1000,-2.5\n+2000,1e3\n3000,.5\n4000,5.\n",
  );
  assert.deepEqual([...timestamps], [-1000n, 2000n, 3000n, 4000n]);
  assert.deepEqual([...values], [-2.5, 1000, 0.5, 5]);
  // Past the i64 range a BigInt64Array would silently wrap the timestamp.
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n9223372036854775808,10\n"),
    /dataset line 2: invalid timestamp_ms/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n-9223372036854775809,10\n"),
    /dataset line 2: invalid timestamp_ms/,
  );
  const edge = parseDatasetCsv(
    "timestamp_ms,value\n-9223372036854775808,10\n9223372036854775807,20\n",
  );
  assert.deepEqual(
    [...edge.timestamps],
    [-9223372036854775808n, 9223372036854775807n],
  );
});

test("parseDatasetCsv rejects wrong column counts and a header-only dataset", () => {
  // A row with one or three comma-separated fields is not a sample,
  // and a header with no data rows must not become empty arrays the
  // split would then reject with a less useful message.
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0\n"),
    /dataset line 2: expected "timestamp_ms,value", got "0"/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n0,10,20\n"),
    /dataset line 2: expected "timestamp_ms,value", got "0,10,20"/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n"),
    /dataset has a header but no data rows/,
  );
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n\n\n"),
    /dataset has a header but no data rows/,
  );
});

test("parseDatasetCsv reports the physical line number past blank lines", () => {
  assert.throws(
    () => parseDatasetCsv("timestamp_ms,value\n\n0x10,10\n"),
    /dataset line 3: invalid timestamp_ms/,
  );
});

test("parseDatasetCsv still parses the bundled AirPassengers dataset", () => {
  const csv = readFileSync(new URL("./air_passengers.csv", import.meta.url), "utf8");
  const { timestamps, values } = parseDatasetCsv(csv);
  assert.equal(timestamps.length, 144);
  assert.equal(timestamps[0], -662688000000n);
  assert.equal(timestamps[timestamps.length - 1], -286675200000n);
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

test("format helpers pass non-finite text through; splitSeries rejects an empty train slice", () => {
  assert.equal(formatNumber(1.2345), "1.23");
  assert.equal(formatNumber(Number.NaN), "NaN");
  assert.equal(formatNumber(Infinity), "Infinity");
  // Metric cells may be null (no metrics) or undefined (absent field).
  assert.equal(formatMetric(1.2345), "1.23");
  assert.equal(formatMetric(null), "n/a");
  assert.equal(formatMetric(undefined), "n/a");
  assert.equal(formatMonth(0n), "1970-01");
  assert.equal(formatMonth(2678400000), "1970-02");
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  assert.throws(() => splitSeries(timestamps, values, 0), /train count 0/);
});

test("computeMetrics rejects non-finite scores and empty inputs", () => {
  assert.throws(
    () => computeMetrics([100, Number.NaN], [90, 90]),
    /non-finite value while scoring index 1/,
  );
  assert.throws(
    () => computeMetrics([100, 200], [90, Infinity]),
    /non-finite value while scoring index 1/,
  );
  assert.throws(
    () => computeMetrics([], []),
    /cannot score 0 forecasts against 0 actuals/,
  );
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
    augmented_dickey_fuller_series: () => [-1.0, 0.7, -3.4, -2.9, -2.6, 4],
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
      assert.equal(period, 12);
      return [...Array.from({ length: horizon }, () => 42), 1, 2, 3];
    },
    holt_winters_forecast_series: (timestamps, values, period, horizon, model) => {
      assert.equal(period, 12);
      assert.ok(
        model === "additive" || model === "multiplicative",
        `unexpected Holt-Winters model ${model}`,
      );
      return model === "additive"
        ? [...Array.from({ length: horizon }, () => 100), 5, 6, 7]
        : [...Array.from({ length: horizon }, () => 200), 8, 9, 10];
    },
    ar_forecast_series: (timestamps, values, order, horizon) => {
      assert.equal(order, 3);
      return [...Array.from({ length: horizon }, () => 90), 1, 1, 1];
    },
    simple_exponential_smoothing_forecast_series: (t, v, horizon) => [
      ...Array.from({ length: horizon }, () => 80),
      1,
      1,
      1,
    ],
    holt_forecast_options_series: (
      t,
      v,
      horizon,
      dampedTrend,
      transform,
      boxcoxLambda,
      scale,
      detrend,
      deseasonalise,
      period,
    ) => {
      assert.equal(dampedTrend, true);
      assert.equal(transform, "");
      assert.equal(scale, "");
      assert.equal(detrend, false);
      assert.equal(deseasonalise, true);
      assert.equal(period, 12);
      return [...Array.from({ length: horizon }, () => 70), 1, 1, 1];
    },
    theta_forecast_series: (t, v, period, horizon, deseasonalize) => {
      assert.equal(period, 12);
      assert.equal(deseasonalize, true);
      return [...Array.from({ length: horizon }, () => 60), 1, 2, 3];
    },
    ets_forecast_series: (t, v, period, horizon, criterion, alpha) => {
      assert.equal(period, 12);
      assert.equal(criterion, "");
      assert.equal(alpha, 0);
      // [forecasts, lower, upper, selected, aic, bic] -- no metrics.
      return [
        ...Array.from({ length: horizon }, () => 50),
        ...Array.from({ length: horizon }, () => 40),
        ...Array.from({ length: horizon }, () => 60),
        4,
        10,
        11,
      ];
    },
    arima_forecast_series: (
      t,
      v,
      p,
      d,
      q,
      bigP,
      bigD,
      bigQ,
      period,
      horizon,
    ) => {
      assert.deepEqual([p, d, q, bigP, bigD, bigQ], [0, 1, 1, 0, 1, 1]);
      assert.equal(period, 12);
      // [forecasts, mae, rmse, mape, aic, bic, p, q, P, Q].
      return [
        ...Array.from({ length: horizon }, () => 40),
        1,
        2,
        3,
        10,
        11,
        1,
        1,
        0,
        0,
      ];
    },
    ar_exog_forecast_series: (t, v, order, horizon, exog, nExog, futureExog, alpha) => {
      assert.equal(order, 3);
      assert.equal(exog.length, 0);
      assert.equal(nExog, 0);
      assert.equal(futureExog.length, 0);
      assert.equal(alpha, 0);
      return [...Array.from({ length: horizon }, () => 30), 1, 2, 3];
    },
    ar_direct_forecast_series: (t, v, order, horizon, exog, nExog, futureExog, alpha) => {
      assert.equal(order, 3);
      assert.equal(exog.length, 0);
      assert.equal(nExog, 0);
      assert.equal(futureExog.length, 0);
      assert.equal(alpha, 0);
      return [...Array.from({ length: horizon }, () => 20), 1, 2, 3];
    },
    unobserved_components_forecast_series: (
      t,
      v,
      model,
      seasonalPeriod,
      cycle,
      arOrder,
      horizon,
      alpha,
    ) => {
      assert.equal(model, "local level");
      assert.equal(seasonalPeriod, 0);
      assert.equal(cycle, false);
      assert.equal(arOrder, 0);
      assert.equal(alpha, 0);
      // [forecasts, lower, upper, loglik, aic, bic, parameters...]
      return [
        ...Array.from({ length: horizon }, () => 10),
        ...Array.from({ length: horizon }, () => 5),
        ...Array.from({ length: horizon }, () => 15),
        0,
        1,
        2,
        0.5,
        0.5,
      ];
    },
  };
}

test("runAnalysis labels the descriptive stats and ADF outputs", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  const analysis = runAnalysis(stubWasm(), timestamps, values);
  assert.equal(analysis.descriptive.length, 8);
  assert.deepEqual(analysis.descriptive[0], { label: "count", value: 4 });
  assert.equal(analysis.descriptive[4].label, "mean");
  assert.equal(analysis.adf.length, 6);
  assert.equal(analysis.adf[5].label, "used lag");
  assert.equal(analysis.adf[1].label, "p-value");
});

test("runAnalysis rejects wrong-length and non-finite WASM outputs", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  // The finiteArray guards are the page's defence against a WASM
  // export returning a flat layout other than the documented one.
  assert.throws(
    () =>
      runAnalysis(
        { ...stubWasm(), descriptive_stats_series: () => [1, 2, 3] },
        timestamps,
        values,
      ),
    /descriptive_stats_series: expected 8 outputs, got 3/,
  );
  assert.throws(
    () =>
      runAnalysis(
        {
          ...stubWasm(),
          descriptive_stats_series: () => [4, 16, Number.NaN, 10, 4, 3.5, 1, -1],
        },
        timestamps,
        values,
      ),
    /descriptive_stats_series: output 2 is not finite \(NaN\)/,
  );
  assert.throws(
    () =>
      runAnalysis(
        { ...stubWasm(), augmented_dickey_fuller_series: () => [1, 2] },
        timestamps,
        values,
      ),
    /augmented_dickey_fuller_series: expected 6 outputs, got 2/,
  );
});

function lagSeries() {
  return {
    timestamps: BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
    ),
    values: Float64Array.from(Array.from({ length: 20 }, (_, i) => i + 1)),
  };
}

test("runFeatureSelection rejects malformed lag matrices, scores, and rankings", () => {
  const { timestamps, values } = lagSeries();
  assert.throws(
    () =>
      runFeatureSelection(
        { ...stubWasm(), lag_features_series: () => [1, 2, 3] },
        timestamps,
        values,
        "pearson",
      ),
    /lag_features_series: expected a 8x12 matrix, got 3 values/,
  );
  assert.throws(
    () =>
      runFeatureSelection(
        { ...stubWasm(), feature_selection_series: () => [0.5, 0.4] },
        timestamps,
        values,
        "pearson",
      ),
    /feature_selection_series: expected scores\+ranking \(24 values\), got 2/,
  );
  const nanScores = Array.from({ length: 12 }, () => 0.5);
  nanScores[1] = Number.NaN;
  const validRanking = Array.from({ length: 12 }, (_, i) => 11 - i);
  assert.throws(
    () =>
      runFeatureSelection(
        {
          ...stubWasm(),
          feature_selection_series: () => [...nanScores, ...validRanking],
        },
        timestamps,
        values,
        "pearson",
      ),
    /feature scores: output 1 is not finite \(NaN\)/,
  );
  // The ranking must be a permutation of 0..11: duplicate, out of
  // range (high and low), and fractional entries are all rejected.
  const withRanking = (ranking) => ({
    ...stubWasm(),
    feature_selection_series: () => [
      ...Array.from({ length: 12 }, () => 0.5),
      ...ranking,
    ],
  });
  for (const ranking of [
    [0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
    [-1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  ]) {
    assert.throws(
      () => runFeatureSelection(withRanking(ranking), timestamps, values, "pearson"),
      /is not a permutation of 0\.\.11/,
      `ranking ${ranking}`,
    );
  }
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

test("runForecast dispatches every documented model to its WASM export", () => {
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
  // Each stub export returns its own sentinel forecasts/metrics, so
  // a dispatch to the wrong export (or wrong seasonal model string)
  // fails here instead of silently forecasting with another model.
  const expectations = [
    ["holt-winters-multiplicative", [200, 200], { mae: 8, rmse: 9, mape: 10 }],
    ["seasonal-naive", [42, 42], { mae: 1, rmse: 2, mape: 3 }],
    ["ar", [90, 90], { mae: 1, rmse: 1, mape: 1 }],
    ["ses", [80, 80], { mae: 1, rmse: 1, mape: 1 }],
    ["holt", [70, 70], { mae: 1, rmse: 1, mape: 1 }],
    ["theta", [60, 60], { mae: 1, rmse: 2, mape: 3 }],
    ["ets", [50, 50], null],
    ["arima", [40, 40], { mae: 1, rmse: 2, mape: 3 }],
    ["ar-exog", [30, 30], { mae: 1, rmse: 2, mape: 3 }],
    ["ar-direct", [20, 20], { mae: 1, rmse: 2, mape: 3 }],
    ["unobserved-components", [10, 10], null],
  ];
  for (const [model, forecasts, trainMetrics] of expectations) {
    const result = runForecast(
      stubWasm(),
      model,
      trainTimestamps,
      trainValues,
      testValues,
    );
    assert.equal(result.model, model);
    assert.deepEqual(result.forecasts, forecasts, model);
    assert.deepEqual(result.trainMetrics, trainMetrics, model);
    assert.match(
      result.layoutNote,
      trainMetrics === null
        ? /no shared training metrics/
        : /flat \[forecasts, mae, rmse, mape\]/,
      model,
    );
  }
  // Flat-layout guards on the forecast side, mirroring runAnalysis.
  assert.throws(
    () =>
      runForecast(
        {
          ...stubWasm(),
          holt_winters_forecast_series: () => [100],
        },
        "holt-winters-additive",
        trainTimestamps,
        trainValues,
        testValues,
      ),
    /holt-winters-additive forecasts: expected 2 outputs, got 1/,
  );
  assert.throws(
    () =>
      runForecast(
        {
          ...stubWasm(),
          holt_winters_forecast_series: () => [100, 100, 5],
        },
        "holt-winters-additive",
        trainTimestamps,
        trainValues,
        testValues,
      ),
    /holt-winters-additive training metrics: expected 3 outputs, got 1/,
  );
});

test("runForecast returns a one-step SES fitted path for SES and null for other models", () => {
  const timestamps = BigInt64Array.from(Array.from({ length: 30 }, (_, i) => BigInt(i * 1000)));
  const values = Float64Array.from(Array.from({ length: 30 }, (_, i) => 100 + i));
  const { trainTimestamps, trainValues, testValues } = splitSeries(timestamps, values, 28);

  const ses = runForecast(stubWasm(), "ses", trainTimestamps, trainValues, testValues);
  assert.ok(ses.fitted, "SES should carry a fitted path");
  assert.equal(ses.fitted.values.length, trainValues.length);
  assert.equal(ses.fitted.values[0], trainValues[0]);
  // A perfect ramp drives alpha to ~1, so the one-step fitted path is a
  // lagged (varying) curve, not the constant multi-step forecast.
  assert.ok(new Set(ses.fitted.values).size > 1, "SES fitted path should vary");
  assert.ok(Number.isFinite(ses.fitted.level));
  assert.ok(ses.fitted.alpha > 0 && ses.fitted.alpha <= 1);

  const holt = runForecast(stubWasm(), "holt", trainTimestamps, trainValues, testValues);
  assert.equal(holt.fitted, null);
});

test("sesOneStepFitted matches the hand-computed alpha = 0.5 recursion for [2, 4, 3]", () => {
  // SSE(a) = (4 - 2)^2 + (3 - (2 + 2a))^2 = 4 + (1 - 2a)^2 is minimised
  // exactly at a = 0.5, where the fitted path is [2, 2, 3] and the final
  // level is 3.
  const fit = sesOneStepFitted([2, 4, 3]);
  assert.ok(Math.abs(fit.alpha - 0.5) < 1e-9, `alpha ${fit.alpha}`);
  assert.equal(fit.values[0], 2);
  assert.ok(Math.abs(fit.values[1] - 2) < 1e-9);
  assert.ok(Math.abs(fit.values[2] - 3) < 1e-9);
  assert.ok(Math.abs(fit.level - 3) < 1e-9);
});

test("sesOneStepFitted keeps the alpha = 1 boundary on a perfect ramp", () => {
  const fit = sesOneStepFitted([1, 2, 3, 4, 5, 6, 7, 8]);
  // Only alpha = 1 gives SSE 0 on a ramp; the refinement must not drift
  // just inside the boundary.
  assert.equal(fit.alpha, 1);
  assert.equal(fit.values[7], 7);
  assert.equal(fit.level, 8);
});

test("sesOneStepFitted fits a constant series and keeps the first tied alpha", () => {
  const fit = sesOneStepFitted([7, 7, 7, 7]);
  // Every alpha has SSE 0 here, so the documented first-minimum tie-break
  // returns the grid's first value, not a refined interior one.
  assert.equal(fit.alpha, 0);
  assert.deepEqual(fit.values, [7, 7, 7, 7]);
  assert.equal(fit.level, 7);
});

test("sesOneStepFitted minimises the same SSE the WASM optimiser minimises", () => {
  const values = [10, 12, 11, 14, 13, 15, 14, 16, 15, 18];
  const sseAt = (alpha) => {
    let level = values[0];
    let total = 0;
    values.forEach((value, t) => {
      if (t > 0) total += (value - level) ** 2;
      level += alpha * (value - level);
    });
    return total;
  };
  const fit = sesOneStepFitted(values);
  for (const candidate of [0.1, 0.5, 0.9]) {
    assert.ok(
      sseAt(fit.alpha) <= sseAt(candidate) + 1e-9,
      `alpha ${fit.alpha} must beat ${candidate}`,
    );
  }
  // The returned level is the recursion's final state.
  const last = values[values.length - 1];
  const fittedLast = fit.values[fit.values.length - 1];
  assert.ok(
    Math.abs(fit.level - (fittedLast + fit.alpha * (last - fittedLast))) < 1e-10,
  );
});

test("sesOneStepFitted rejects short, non-finite, and overflowing inputs explicitly", () => {
  assert.throws(() => sesOneStepFitted([]), /at least 2 samples/);
  assert.throws(() => sesOneStepFitted([5]), /at least 2 samples/);
  assert.throws(
    () => sesOneStepFitted([5, Number.NaN, 7]),
    /non-finite value at index 1/,
  );
  // Finite inputs whose squared error overflows must error, not return a
  // non-finite level/path.
  assert.throws(
    () => sesOneStepFitted([1e308, -1e308]),
    /overflowed: squared error is not finite at index 1/,
  );
});

test("sesOneStepFitted invalidates only the overflowing alphas, not the search", () => {
  // At alpha near 1 the recursion squares the 1e154 jump twice
  // (1e308 + ~1e308 > Number.MAX_VALUE), but small alphas keep the
  // running SSE finite and alpha = 0 is the true minimiser:
  // SSE(a) = 1e308 + (a * 1e154)^2. An overflow at one grid alpha must
  // only discard that alpha instead of aborting the whole search.
  const fit = sesOneStepFitted([0, 1e154, 0]);
  assert.equal(fit.alpha, 0);
  assert.deepEqual(fit.values, [0, 0, 0]);
  assert.equal(fit.level, 0);
});

test("describeSesFitted always says the overlay is a page-side re-fit", () => {
  const interior = describeSesFitted(0.5);
  assert.match(interior, /page-side re-fit/);
  assert.match(interior, /α ≈ 0\.5/);
  assert.match(interior, /not the WASM model's parameter/);
  assert.doesNotMatch(interior, /boundary/);

  // The boundary wording follows the 3-dp value actually displayed:
  // 0.999 still shows "0.999", so it must not claim the α = 1 boundary.
  const justBelow = describeSesFitted(0.999);
  assert.match(justBelow, /α ≈ 0\.999/);
  assert.doesNotMatch(justBelow, /boundary/);

  const boundary = describeSesFitted(1);
  assert.match(boundary, /α ≈ 1/);
  assert.match(boundary, /α = 1 boundary/);
  assert.match(boundary, /tracks the observations one step behind/);
  assert.match(boundary, /not the WASM model's parameter/);

  // Rounded to 3 dp this displays as 1.000, so the boundary wording applies.
  const roundedUp = describeSesFitted(0.9996);
  assert.match(roundedUp, /α ≈ 1\.000/);
  assert.match(roundedUp, /α = 1 boundary/);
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

test("runErrorChecks reports unexpected success and stringifies non-Error throws", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  // A boundary that stops throwing must surface as an explicit
  // unexpected-success row, not silently pass as a caught error.
  const succeeding = {
    ...stubWasm(),
    descriptive_stats_series: () => [1, 2, 3, 4, 5, 6, 7, 8],
  };
  const unexpected = runErrorChecks(succeeding, timestamps, values);
  assert.equal(unexpected[0].outcome, "unexpected-success");
  assert.equal(unexpected[0].code, null);
  assert.match(unexpected[0].message, /unexpectedly succeeded/);
  // WASM errors cross as strings; a non-Error throw is stringified
  // and carries no machine-readable code.
  const throwing = {
    ...stubWasm(),
    descriptive_stats_series: () => {
      throw "plain string failure";
    },
  };
  const caught = runErrorChecks(throwing, timestamps, values);
  assert.equal(caught[0].outcome, "caught");
  assert.equal(caught[0].code, null);
  assert.equal(caught[0].message, "plain string failure");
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

test("buildLineChartSvg rejects non-finite values and forecasts by input name", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  // A NaN/Infinity would otherwise be formatted into the SVG as an
  // invalid point; the builder must name the input and index instead.
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values: [10, Number.NaN, 30],
        forecasts: [35, 40],
        trainCount: 1,
      }),
    /non-finite value in values at index 1/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values: Float64Array.from([10, Infinity, 30]),
        forecasts: [35, 40],
        trainCount: 1,
      }),
    /non-finite value in values at index 1: values\[1\] is not finite \(Infinity\)/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [35, Number.NaN],
        trainCount: 1,
      }),
    /non-finite value in forecasts at index 1/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [-Infinity, 40],
        trainCount: 1,
      }),
    /non-finite value in forecasts at index 0: forecasts\[0\] is not finite \(-Infinity\)/,
  );
});

/** SVG points attribute of the first polyline with the given class. */
function polylinePoints(svg, className) {
  const match = svg.match(
    new RegExp(`<polyline class="${className}" points="([^"]*)"/>`),
  );
  assert.ok(match, `chart is missing polyline ${className}`);
  return match[1]
    .split(" ")
    .map((pair) => pair.split(",").map(Number));
}

test("buildLineChartSvg draws the SES fitted smoothed path when provided", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  const svg = buildLineChartSvg({
    timestamps,
    values,
    forecasts: [35, 40],
    trainCount: 1,
    fitted: { values: [10], level: 30 },
  });
  assert.match(svg, /class="chart-fitted"/);
  assert.match(svg, /SES fitted/);
  assert.match(svg, /dash-dot page-side re-fit/);
  // "dashed" still describes the forecast line for every model.
  assert.match(svg, /dashed 2-month constant-level forecast/);
  // Without a fitted path (non-SES models) the smoothed line is absent.
  const plain = buildLineChartSvg({
    timestamps,
    values,
    forecasts: [35, 40],
    trainCount: 1,
  });
  assert.doesNotMatch(plain, /class="chart-fitted"/);
  assert.match(plain, /dashed 2-month forecast/);
  assert.doesNotMatch(plain, /constant-level/);
});

test("buildLineChartSvg anchors the SES forecast at the WASM forecast, not the page-side level", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  const svg = buildLineChartSvg({
    timestamps,
    values,
    forecasts: [30, 30],
    trainCount: 1,
    // The page-side re-fit's level (99) differs from the WASM forecast
    // (30): anchoring at the former would slope the first dashed segment.
    fitted: { values: [10], level: 99 },
  });
  const forecast = polylinePoints(svg, "chart-forecast");
  assert.equal(forecast.length, 3);
  const ys = new Set(forecast.map(([, y]) => y));
  assert.equal(ys.size, 1, `forecast y values must be constant: ${[...ys]}`);
});

test("buildLineChartSvg rejects mismatched or non-finite fitted values", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [35, 40],
        trainCount: 1,
        fitted: { values: [10, 20], level: 30 },
      }),
    /chart inputs disagree: 2 fitted values but train count 1/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [35, 40],
        trainCount: 1,
        fitted: { values: [Number.NaN], level: 30 },
      }),
    /non-finite value in fitted at index 0/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [35, 40],
        trainCount: 1,
        fitted: { values: [10], level: Number.POSITIVE_INFINITY },
      }),
    /non-finite final level/,
  );
});

test("buildLineChartSvg rejects mismatched inputs and non-finite timestamps", () => {
  const { timestamps, values } = parseDatasetCsv(SAMPLE_CSV);
  // Misaligned arrays would draw the forecast over the wrong months;
  // the builder refuses instead of plotting a shifted series.
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps: timestamps.slice(0, 2),
        values,
        forecasts: [35, 40],
        trainCount: 1,
      }),
    /chart inputs disagree: 2 timestamps, 3 values, 2 forecasts, train count 1/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [35],
        trainCount: 1,
      }),
    /chart inputs disagree: 3 timestamps, 3 values, 1 forecasts, train count 1/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps,
        values,
        forecasts: [],
        trainCount: 3,
      }),
    /chart inputs disagree: 3 timestamps, 3 values, 0 forecasts, train count 3/,
  );
  // A non-finite timestamp would corrupt every x coordinate and the
  // year labels derived from it.
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps: [0, Number.NaN, 5097600000],
        values,
        forecasts: [35, 40],
        trainCount: 1,
      }),
    /non-finite value in timestamps at index 1/,
  );
  assert.throws(
    () =>
      buildLineChartSvg({
        timestamps: [Infinity, 2678400000, 5097600000],
        values,
        forecasts: [35, 40],
        trainCount: 1,
      }),
    /non-finite value in timestamps at index 0: timestamps\[0\] is not finite \(Infinity\)/,
  );
});

test("buildLineChartSvg handles a constant series (zero span)", () => {
  const { timestamps } = parseDatasetCsv(SAMPLE_CSV);
  const svg = buildLineChartSvg({
    timestamps,
    values: [10, 10, 10],
    forecasts: [10, 10],
    trainCount: 1,
  });
  assert.match(svg, /class="chart-actual"/);
});
