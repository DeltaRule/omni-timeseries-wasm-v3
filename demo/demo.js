// Browser demo for the time-series-wasm-v3 exports (see demo/index.html).
//
// This file is plain dependency-free JavaScript (ES module). The browser
// glue at the bottom dynamically imports the wasm-bindgen web package
// (`./time_series_wasm_v3.js`, next to this file after demo/build.sh copies
// demo/ into the `wasm-pack --target web` output in pkg/), fetches the
// bundled AirPassengers dataset plus the .wasm bytes, displays the measured
// artefact size, and renders:
//
//   * analysis          — descriptive_stats_series + augmented_dickey_fuller_series
//   * feature selection — lag_features_series + feature_selection_series
//   * prediction        — a forecast export fitted on a 120-month training
//                         slice, scored against the held-out final 24 months
//
// The pure helpers (CSV parsing, splitting, metrics, export wrappers, and
// the inline-SVG chart builder) take the WASM module as an argument and do
// not touch the DOM, so `demo/demo.test.mjs` (Node's built-in test runner)
// exercises them without a browser. The browser glue at the bottom is
// exercised against the real `--target web` package (the copy of this
// file inside pkg/) by `demo/demo.web.test.mjs`, which drives it under
// Node with a minimal DOM and no network (see demo/web-glue-harness.mjs).
// Importing this file under Node does not load WASM or run the demo: the
// browser entry point is guarded by `typeof document !== "undefined"` at
// the bottom.
//
// Typing notes (see pkg/time_series_wasm_v3.d.ts):
// - i64 timestamps cross as BigInt64Array / bigint[] (never plain numbers).
// - f64 values cross as Float64Array / number[].
// - Fallible exports throw catchable JS errors as `[CODE] message` strings
//   with a stable machine-readable code; runErrorChecks surfaces both the
//   parsed code (extractErrorCode) and the verbatim message.

export const PERIOD_MONTHS = 12;
export const MAX_LAG = 12;
export const TRAIN_COUNT = 120;
export const HORIZON = 24;
export const AR_ORDER = 3;
export const ADF_MAX_LAG = 4;
export const ADF_REGRESSION = "c";

const DESCRIPTIVE_LABELS = [
  "count",
  "sum",
  "min",
  "max",
  "mean",
  "std (population)",
  "skewness",
  "kurtosis (excess)",
];

const ADF_LABELS = [
  "statistic",
  "p-value",
  "critical value (1%)",
  "critical value (5%)",
  "critical value (10%)",
  "used lag",
];

/** Forecast models offered by demo/index.html, keyed by the <option> value. */
export const FORECAST_MODELS = {
  "holt-winters-additive": {
    label: "Holt-Winters, additive seasonal (period 12)",
    run: (wasm, timestamps, values, horizon) =>
      wasm.holt_winters_forecast_series(
        timestamps,
        values,
        PERIOD_MONTHS,
        horizon,
        "additive",
      ),
  },
  "holt-winters-multiplicative": {
    label: "Holt-Winters, multiplicative seasonal (period 12)",
    run: (wasm, timestamps, values, horizon) =>
      wasm.holt_winters_forecast_series(
        timestamps,
        values,
        PERIOD_MONTHS,
        horizon,
        "multiplicative",
      ),
  },
  "seasonal-naive": {
    label: "Seasonal naive (period 12)",
    run: (wasm, timestamps, values, horizon) =>
      wasm.seasonal_naive_forecast_series(
        timestamps,
        values,
        PERIOD_MONTHS,
        horizon,
      ),
  },
  ar: {
    label: "AR(3) by OLS",
    run: (wasm, timestamps, values, horizon) =>
      wasm.ar_forecast_series(timestamps, values, AR_ORDER, horizon),
  },
  ses: {
    label: "Simple exponential smoothing",
    run: (wasm, timestamps, values, horizon) =>
      wasm.simple_exponential_smoothing_forecast_series(
        timestamps,
        values,
        horizon,
      ),
  },
  holt: {
    label: "Holt linear trend (damped, deseasonalised)",
    run: (wasm, timestamps, values, horizon) =>
      wasm.holt_forecast_options_series(
        timestamps,
        values,
        horizon,
        true,
        "",
        0,
        "",
        false,
        true,
        PERIOD_MONTHS,
      ),
  },
  theta: {
    label: "Theta method (period 12, deseasonalised)",
    run: (wasm, timestamps, values, horizon) =>
      wasm.theta_forecast_series(
        timestamps,
        values,
        PERIOD_MONTHS,
        horizon,
        true,
      ),
  },
  ets: {
    label: "ETS (auto-selected by AIC)",
    // Flat layout [forecasts, lower, upper, selected, aic, bic]: no
    // shared training metrics, so the prediction table shows n/a.
    metrics: false,
    run: (wasm, timestamps, values, horizon) =>
      wasm.ets_forecast_series(
        timestamps,
        values,
        PERIOD_MONTHS,
        horizon,
        "",
        0,
      ),
  },
  arima: {
    label: "SARIMA airline (0,1,1)(0,1,1,12)",
    // Flat layout [forecasts, mae, rmse, mape, aic, bic, p, q, P, Q].
    trailing: 6,
    run: (wasm, timestamps, values, horizon) =>
      wasm.arima_forecast_series(
        timestamps,
        values,
        0,
        1,
        1,
        0,
        1,
        1,
        PERIOD_MONTHS,
        horizon,
        "",
        0,
        new Float64Array(0),
        new Float64Array(0),
        0,
        0,
      ),
  },
  "ar-exog": {
    label: "AR(3) with exogenous support",
    run: (wasm, timestamps, values, horizon) =>
      wasm.ar_exog_forecast_series(
        timestamps,
        values,
        AR_ORDER,
        horizon,
        new Float64Array(0),
        0,
        new Float64Array(0),
        0,
      ),
  },
  "ar-direct": {
    label: "Direct multi-step AR(3)",
    run: (wasm, timestamps, values, horizon) =>
      wasm.ar_direct_forecast_series(
        timestamps,
        values,
        AR_ORDER,
        horizon,
        new Float64Array(0),
        0,
        new Float64Array(0),
        0,
      ),
  },
  "unobserved-components": {
    label: "Unobserved components (local level)",
    // Flat layout [forecasts, lower, upper, loglik, aic, bic, parameters…]:
    // no shared training metrics.
    metrics: false,
    run: (wasm, timestamps, values, horizon) =>
      wasm.unobserved_components_forecast_series(
        timestamps,
        values,
        "local level",
        0,
        false,
        0,
        horizon,
        0,
      ),
  },
};

// Decimal-only field shapes for the CSV parser. `BigInt("")` is `0n` and
// `Number("")` is `0`, and both `BigInt`/`Number` happily accept radix
// prefixes (`0x10`, `0b101`, `0o17`), so neither conversion alone can tell
// an empty or hex field from a real sample. The regexes below are checked
// first: a timestamp is an optional sign followed by decimal digits, and a
// value is a plain decimal number (optional sign, digits with an optional
// fractional part or a leading-dot fraction, optional exponent).
const DECIMAL_INTEGER_RE = /^[+-]?\d+$/;
const DECIMAL_NUMBER_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const I64_MIN = -(2n ** 63n);
const I64_MAX = 2n ** 63n - 1n;

/**
 * Parse the bundled `timestamp_ms,value` CSV into the typed arrays the WASM
 * boundary expects. Throws a plain Error naming the offending line on any
 * malformed row, so the browser can display it instead of crashing. Fields
 * must be non-empty decimal text: empty fields and non-decimal forms such
 * as hex (`0x10`) are rejected rather than silently becoming samples, and
 * timestamps must fit the i64 range the WASM boundary expects (a wider
 * value would wrap when stored in a `BigInt64Array`).
 */
export function parseDatasetCsv(text) {
  // Keep the physical (1-based) line number of each non-blank line so an
  // error names the line in the file even when blank lines intervene.
  const lines = [];
  text.split(/\r?\n/).forEach((line, index) => {
    if (line.trim().length > 0) {
      lines.push({ lineNumber: index + 1, text: line });
    }
  });
  if (lines.length === 0) {
    throw new Error("dataset is empty: no header or rows found");
  }
  if (lines[0].text.trim() !== "timestamp_ms,value") {
    throw new Error(
      `dataset header must be "timestamp_ms,value", got "${lines[0].text.trim()}"`,
    );
  }
  const timestamps = [];
  const values = [];
  for (let i = 1; i < lines.length; i += 1) {
    const { lineNumber, text: line } = lines[i];
    const parts = line.split(",");
    if (parts.length !== 2) {
      throw new Error(
        `dataset line ${lineNumber}: expected "timestamp_ms,value", got "${line}"`,
      );
    }
    const timestampText = parts[0].trim();
    if (!DECIMAL_INTEGER_RE.test(timestampText)) {
      throw new Error(
        `dataset line ${lineNumber}: invalid timestamp_ms "${timestampText}": ` +
          `expected a non-empty decimal integer`,
      );
    }
    const timestamp = BigInt(timestampText);
    if (timestamp < I64_MIN || timestamp > I64_MAX) {
      throw new Error(
        `dataset line ${lineNumber}: invalid timestamp_ms "${timestampText}": ` +
          `outside the i64 range [-2^63, 2^63 - 1]`,
      );
    }
    const valueText = parts[1].trim();
    if (!DECIMAL_NUMBER_RE.test(valueText)) {
      throw new Error(
        `dataset line ${lineNumber}: value "${valueText}" is not a finite number: ` +
          `expected a non-empty decimal number`,
      );
    }
    const value = Number(valueText);
    if (!Number.isFinite(value)) {
      throw new Error(
        `dataset line ${lineNumber}: value "${valueText}" is not a finite number`,
      );
    }
    if (
      timestamps.length > 0 &&
      timestamp <= timestamps[timestamps.length - 1]
    ) {
      throw new Error(
        `dataset line ${lineNumber}: timestamps must be strictly increasing`,
      );
    }
    timestamps.push(timestamp);
    values.push(value);
  }
  if (timestamps.length === 0) {
    throw new Error("dataset has a header but no data rows");
  }
  return {
    timestamps: BigInt64Array.from(timestamps),
    values: Float64Array.from(values),
  };
}

/** Format epoch-ms (number or bigint) as a UTC `YYYY-MM` month label. */
export function formatMonth(timestampMs) {
  return new Date(Number(timestampMs)).toISOString().slice(0, 7);
}

/** Format a finite number with a fixed number of decimals; pass text through. */
export function formatNumber(value, digits = 2) {
  return Number.isFinite(value) ? value.toFixed(digits) : String(value);
}

/** Table cell for a metric that an export may not report (null -> n/a). */
export function formatMetric(value, digits = 2) {
  return value === null || value === undefined ? "n/a" : formatNumber(value, digits);
}

/**
 * Split by time (never shuffled): the first `trainCount` samples train,
 * the rest are held out. Typed-array slices keep `bigint` timestamps intact.
 */
export function splitSeries(timestamps, values, trainCount) {
  if (timestamps.length !== values.length) {
    throw new Error(
      `timestamps/values length mismatch: ${timestamps.length} vs ${values.length}`,
    );
  }
  if (!(trainCount > 0) || trainCount >= timestamps.length) {
    throw new Error(
      `train count ${trainCount} must leave a non-empty train and test slice of ${timestamps.length} samples`,
    );
  }
  return {
    trainTimestamps: timestamps.slice(0, trainCount),
    trainValues: values.slice(0, trainCount),
    testTimestamps: timestamps.slice(trainCount),
    testValues: values.slice(trainCount),
  };
}

/**
 * MAE/RMSE/MAPE (percent) of forecasts against actuals, computed in this
 * page for the held-out slice. A zero actual is an error (MAPE would divide
 * by it), mirroring the WASM boundary's finite-or-error rule.
 */
export function computeMetrics(actual, forecast) {
  if (actual.length !== forecast.length || actual.length === 0) {
    throw new Error(
      `cannot score ${forecast.length} forecasts against ${actual.length} actuals`,
    );
  }
  let absolute = 0;
  let squared = 0;
  let percentage = 0;
  for (let i = 0; i < actual.length; i += 1) {
    if (!Number.isFinite(actual[i]) || !Number.isFinite(forecast[i])) {
      throw new Error(`non-finite value while scoring index ${i}`);
    }
    if (actual[i] === 0) {
      throw new Error(`zero actual at index ${i}: MAPE is undefined`);
    }
    const error = actual[i] - forecast[i];
    absolute += Math.abs(error);
    squared += error * error;
    percentage += Math.abs(error / actual[i]);
  }
  const n = actual.length;
  return {
    mae: absolute / n,
    rmse: Math.sqrt(squared / n),
    mape: (100 * percentage) / n,
  };
}

function finiteArray(raw, expectedLength, label) {
  const values = Array.from(raw);
  if (values.length !== expectedLength) {
    throw new Error(
      `${label}: expected ${expectedLength} outputs, got ${values.length}`,
    );
  }
  for (let i = 0; i < values.length; i += 1) {
    if (!Number.isFinite(values[i])) {
      throw new Error(`${label}: output ${i} is not finite (${values[i]})`);
    }
  }
  return values;
}

/**
 * Analysis exports over the full series: descriptive statistics plus the
 * ADF test with the documented lag/regression. Returns labelled rows.
 */
export function runAnalysis(wasm, timestamps, values) {
  const stats = finiteArray(
    wasm.descriptive_stats_series(timestamps, values, 0, false),
    DESCRIPTIVE_LABELS.length,
    "descriptive_stats_series",
  );
  const adf = finiteArray(
    wasm.augmented_dickey_fuller_series(
      timestamps,
      values,
      ADF_MAX_LAG,
      ADF_REGRESSION,
      "",
      [],
      0,
    ),
    ADF_LABELS.length,
    "augmented_dickey_fuller_series",
  );
  return {
    descriptive: DESCRIPTIVE_LABELS.map((label, i) => ({
      label,
      value: stats[i],
    })),
    adf: ADF_LABELS.map((label, i) => ({ label, value: adf[i] })),
  };
}

/**
 * Feature selection over past-only lags 1..MAX_LAG: build the lag matrix
 * with `lag_features_series`, align the target to the rows, then rank with
 * `feature_selection_series`. Returns best-first rows {rank, lag, score};
 * lag columns are 1-based (column 0 is lag 1, x_{t-1}).
 */
export function runFeatureSelection(wasm, timestamps, values, method) {
  const matrix = wasm.lag_features_series(timestamps, values, MAX_LAG);
  const target = values.slice(MAX_LAG);
  const rows = values.length - MAX_LAG;
  if (matrix.length !== rows * MAX_LAG) {
    throw new Error(
      `lag_features_series: expected a ${rows}x${MAX_LAG} matrix, got ${matrix.length} values`,
    );
  }
  const raw = Array.from(
    wasm.feature_selection_series(matrix, target, MAX_LAG, method),
  );
  if (raw.length !== 2 * MAX_LAG) {
    throw new Error(
      `feature_selection_series: expected scores+ranking (${2 * MAX_LAG} values), got ${raw.length}`,
    );
  }
  const scores = finiteArray(raw.slice(0, MAX_LAG), MAX_LAG, "feature scores");
  const ranking = raw.slice(MAX_LAG);
  const seen = new Set();
  for (const index of ranking) {
    if (
      !Number.isInteger(index) ||
      index < 0 ||
      index >= MAX_LAG ||
      seen.has(index)
    ) {
      throw new Error(
        `feature_selection_series: ranking [${ranking}] is not a permutation of 0..${MAX_LAG - 1}`,
      );
    }
    seen.add(index);
  }
  return ranking.map((featureIndex, rank) => ({
    rank: rank + 1,
    lag: featureIndex + 1,
    featureIndex,
    score: scores[featureIndex],
  }));
}

/**
 * Page-side re-fit of the one-step-ahead SES fitted (smoothed-level)
 * path under the WASM export's recursion (`src/forecast.rs`
 * `ses_core`/`ses_sse`): the level before the first observation is
 * `y_0`, the fitted value at `t` is the level before `t`, and the level
 * then moves `alpha` of the way to `y_t`; SSE is over `t = 1..n-1`.
 *
 * The flat WASM layout returns only `[forecasts, mae, rmse, mape]`:
 * there is no fitted-values or parameter slot, so this helper grids +
 * golden-sections the same 1-D SSE objective to reconstruct the path.
 * It is **not** the WASM model's parameter (WASM optimises alpha with
 * Nelder-Mead in logit space and can stop at a different value), so the
 * page must label the overlay as a page-side re-fit, never as the
 * model's smoothed path. Returns the fitted values (`fitted[t]` for
 * every `t`, including `t = 0`), the reconstructed `alpha`, and the
 * final `level`.
 *
 * This exists because a multi-step SES forecast is constant by
 * definition: drawn alone it reads as a broken straight line, when in
 * fact the varying part of the model is this one-step path. Plotting
 * the two together (and labelling the flat segment as the level) is the
 * fix, not altering SES mathematics.
 */
export function sesOneStepFitted(values) {
  const data = Array.from(values);
  const n = data.length;
  if (n < 2) {
    throw new Error(`SES fitted path needs at least 2 samples (got ${n})`);
  }
  for (let i = 0; i < n; i += 1) {
    if (!Number.isFinite(data[i])) {
      throw new Error(`non-finite value at index ${i} cannot be SES-fitted`);
    }
  }
  let overflowIndex = -1;
  const sseAt = (alpha) => {
    let level = data[0];
    let total = 0;
    for (let t = 0; t < n; t += 1) {
      if (t > 0) {
        const error = data[t] - level;
        total += error * error;
        if (!Number.isFinite(total)) {
          // Overflow only invalidates this alpha: the search keeps
          // looking for a finite-SSE one instead of aborting on the
          // first oversized candidate. The first offending index is
          // kept for the error raised when every alpha overflows.
          if (overflowIndex < 0) overflowIndex = t;
          return Number.POSITIVE_INFINITY;
        }
      }
      level += alpha * (data[t] - level);
    }
    return total;
  };
  // Coarse grid over [0, 1] (first minimum wins ties: a constant
  // series has SSE 0 at every alpha and any alpha fits it), then a
  // golden-section refinement inside the winning grid cell.
  let bestAlpha = 0;
  let bestSse = Number.POSITIVE_INFINITY;
  for (let k = 0; k <= 100; k += 1) {
    const alpha = k / 100;
    const sse = sseAt(alpha);
    if (sse < bestSse) {
      bestSse = sse;
      bestAlpha = alpha;
    }
  }
  if (!Number.isFinite(bestSse)) {
    throw new Error(
      `SES fitted path overflowed: squared error is not finite at index ${overflowIndex}`,
    );
  }
  let lo = Math.max(0, bestAlpha - 0.01);
  let hi = Math.min(1, bestAlpha + 0.01);
  const invPhi = (Math.sqrt(5) - 1) / 2;
  let c = hi - invPhi * (hi - lo);
  let d = lo + invPhi * (hi - lo);
  let fc = sseAt(c);
  let fd = sseAt(d);
  for (let iter = 0; iter < 60 && hi > lo; iter += 1) {
    if (fc < fd) {
      hi = d;
      d = c;
      fd = fc;
      c = hi - invPhi * (hi - lo);
      fc = sseAt(c);
    } else {
      lo = c;
      c = d;
      fc = fd;
      d = lo + invPhi * (hi - lo);
      fd = sseAt(d);
    }
  }
  const refinedAlpha = (lo + hi) / 2;
  // Keep the grid winner on ties: a constant series has SSE 0 at every
  // alpha (so the first minimum, 0, wins) and a boundary optimum must
  // stay exactly at 0 or 1 instead of drifting just inside it.
  const alpha = sseAt(refinedAlpha) < bestSse ? refinedAlpha : bestAlpha;
  const fitted = [];
  let level = data[0];
  for (let t = 0; t < n; t += 1) {
    fitted.push(level);
    level += alpha * (data[t] - level);
  }
  return { alpha, values: fitted, level };
}

/**
 * Describe the page-side SES fitted overlay for the model line: always
 * says it is a re-fit (not the WASM model's parameter), and names the
 * documented alpha = 1 boundary when the optimum sits there (on the
 * bundled AirPassengers training slice it does, so the overlay tracks
 * the observations one step behind rather than visibly smoothing them).
 */
export function describeSesFitted(alpha) {
  const shown = formatNumber(alpha, 3);
  // Decide from the displayed 3-dp value, so the "α = 1 boundary" wording
  // only appears when the caption actually shows α ≈ 1.000.
  if (Number(shown) >= 1) {
    return `page-side re-fit of the one-step SES fitted path at α ≈ ${shown} (the α = 1 boundary, so the overlay tracks the observations one step behind rather than visibly smoothing them; not the WASM model's parameter)`;
  }
  return `page-side re-fit of the one-step SES fitted path at α ≈ ${shown} (not the WASM model's parameter)`;
}

/**
 * Fit one forecast model on the training slice only. The WASM export
 * returns `[forecasts (horizon), mae, rmse, mape]` with metrics over the
 * training window; the held-out metrics are scored here against
 * `testValues`, which must not have entered the fit. For SES the result
 * also carries the varying one-step fitted path (`fitted`, see
 * `sesOneStepFitted`) because the multi-step forecasts are the constant
 * final level by definition; every other model has `fitted: null`.
 */
export function runForecast(wasm, model, trainTimestamps, trainValues, testValues) {
  const handler = FORECAST_MODELS[model];
  if (!handler) {
    throw new Error(
      `unknown forecast model "${model}": expected one of ${Object.keys(FORECAST_MODELS).join(", ")}`,
    );
  }
  const horizon = testValues.length;
  const raw = Array.from(handler.run(wasm, trainTimestamps, trainValues, horizon));
  const forecasts = finiteArray(
    raw.slice(0, horizon),
    horizon,
    `${model} forecasts`,
  );
  // Exports with a metric tail carry it after the forecasts (and any
  // interval blocks): read the three metrics from just before the
  // export-specific trailing values, never blindly after the horizon.
  // ETS / unobserved components return no shared training metrics.
  let trainMetrics = null;
  if (handler.metrics !== false) {
    const trailing = handler.trailing ?? 0;
    const metricStart = Math.max(horizon, raw.length - trailing - 3);
    const [mae, rmse, mape] = finiteArray(
      raw.slice(metricStart, metricStart + 3),
      3,
      `${model} training metrics`,
    );
    trainMetrics = { mae, rmse, mape };
  }
  return {
    model,
    label: handler.label,
    forecasts,
    fitted: model === "ses" ? sesOneStepFitted(trainValues) : null,
    trainMetrics,
    // What the export's flat tail actually is: the shared metric layout
    // only for metric-bearing models; ETS / unobserved components return
    // their own intervals/criteria, so the page must not advertise
    // training metrics for them.
    layoutNote:
      trainMetrics === null
        ? "flat export-specific layout from WASM (no shared training metrics; the training column shows n/a)"
        : "flat [forecasts, mae, rmse, mape] from WASM (training metrics)",
    testMetrics: computeMetrics(testValues, forecasts),
  };
}

/**
 * Extract the stable machine-readable code from a WASM boundary error of
 * the form `[CODE] message` (see docs/api-reference.md §1.1). Returns the
 * code (e.g. `"EMPTY_INPUT"`, `"TOO_MUCH_WORK"`), or `null` when the
 * message carries no `[CODE] ` prefix (e.g. a plain JS `Error` from the
 * page itself, or an older boundary string).
 */
export function extractErrorCode(message) {
  const match = String(message).match(/^\[([A-Z][A-Z_]*)\] /);
  return match ? match[1] : null;
}

/**
 * Deliberately invalid calls, each expected to throw a catchable error from
 * the WASM boundary. Returns one row per call (`code` is the stable
 * `[CODE]` prefix parsed from the message, `null` when absent); the page
 * keeps running after every row, which is the point of the demonstration.
 */
export function runErrorChecks(wasm, timestamps, values) {
  const cases = [
    {
      label: "descriptive_stats_series with empty input",
      run: () =>
        wasm.descriptive_stats_series(
          new BigInt64Array(0),
          new Float64Array(0),
          0,
          false,
        ),
    },
    {
      label: "rolling_mean_series with duplicate timestamps",
      run: () =>
        wasm.rolling_mean_series(
          new BigInt64Array([1000n, 1000n]),
          new Float64Array([1.0, 2.0]),
          1000n,
        ),
    },
    {
      label: "descriptive_stats_series with a NaN value",
      run: () =>
        wasm.descriptive_stats_series(
          timestamps.slice(0, 3),
          new Float64Array([1.0, Number.NaN, 3.0]),
          0,
          false,
        ),
    },
    {
      label: 'feature_selection_series with method "kendall"',
      run: () =>
        wasm.feature_selection_series(
          new Float64Array([1.0, 2.0, 3.0]),
          new Float64Array([1.0, 2.0, 3.0]),
          1,
          "kendall",
        ),
    },
    {
      label: "seasonal_naive_forecast_series with horizon 0",
      run: () =>
        wasm.seasonal_naive_forecast_series(
          timestamps.slice(0, TRAIN_COUNT),
          values.slice(0, TRAIN_COUNT),
          PERIOD_MONTHS,
          0,
        ),
    },
  ];
  return cases.map(({ label, run }) => {
    try {
      run();
      return {
        label,
        outcome: "unexpected-success",
        code: null,
        message: "call unexpectedly succeeded (no error was thrown)",
      };
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      return {
        label,
        outcome: "caught",
        code: extractErrorCode(message),
        message,
      };
    }
  });
}

function escapeXml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/**
 * Draw the actual series plus the held-out forecast as a dependency-free
 * inline SVG line chart. `forecasts` aligns with the final
 * `values.length - trainCount` observations. Actual (solid) and forecast
 * (dashed) differ by pattern as well as colour, and the train/test split is
 * a labelled dotted line, so the chart never relies on colour alone.
 *
 * When `fitted` is provided (`{ values, level }`: one fitted value per
 * training sample plus the final level), the chart also draws a page-side
 * re-fit of the one-step fitted (smoothed-level) path over the training
 * slice. This is used for SES: its multi-step forecast is the constant final
 * level by definition, so this path is the varying part (otherwise the chart
 * would show only a flat line). It is a re-fit, not the WASM model's
 * parameter, and the caption says so. The dashed forecast is anchored at
 * `forecasts[0]` (the WASM final level), never at the page-side fit's level,
 * so the whole dashed segment is flat and consistent with its other points.
 *
 * Non-finite timestamps, values, forecasts, or fitted values are rejected
 * with an error naming the offending input and index, instead of being
 * plotted (a NaN would otherwise be emitted as an invalid `NaN` SVG point).
 */
export function buildLineChartSvg({ timestamps, values, forecasts, trainCount, fitted = null }) {
  const n = values.length;
  const horizon = n - trainCount;
  const hasFitted = fitted != null;
  if (timestamps.length !== n || forecasts.length !== horizon || horizon <= 0) {
    throw new Error(
      `chart inputs disagree: ${timestamps.length} timestamps, ${n} values, ${forecasts.length} forecasts, train count ${trainCount}`,
    );
  }
  if (hasFitted && fitted.values.length !== trainCount) {
    throw new Error(
      `chart inputs disagree: ${fitted.values.length} fitted values but train count ${trainCount}`,
    );
  }
  for (let i = 0; i < timestamps.length; i += 1) {
    if (!Number.isFinite(Number(timestamps[i]))) {
      throw new Error(
        `chart timestamps must be finite: non-finite value in timestamps at index ${i}: ` +
          `timestamps[${i}] is not finite (${timestamps[i]})`,
      );
    }
  }
  for (let i = 0; i < values.length; i += 1) {
    if (!Number.isFinite(values[i])) {
      throw new Error(
        `chart values must be finite: non-finite value in values at index ${i}: ` +
          `values[${i}] is not finite (${values[i]})`,
      );
    }
  }
  for (let i = 0; i < forecasts.length; i += 1) {
    if (!Number.isFinite(forecasts[i])) {
      throw new Error(
        `chart forecasts must be finite: non-finite value in forecasts at index ${i}: ` +
          `forecasts[${i}] is not finite (${forecasts[i]})`,
      );
    }
  }
  if (hasFitted) {
    for (let i = 0; i < fitted.values.length; i += 1) {
      if (!Number.isFinite(fitted.values[i])) {
        throw new Error(
          `chart fitted values must be finite: non-finite value in fitted at index ${i}: ` +
            `fitted.values[${i}] is not finite (${fitted.values[i]})`,
        );
      }
    }
    if (!Number.isFinite(fitted.level)) {
      throw new Error(
        `chart fitted values must be finite: non-finite final level: ` +
          `fitted.level is not finite (${fitted.level})`,
      );
    }
  }
  const width = 720;
  const height = 340;
  const pad = { top: 28, right: 16, bottom: 38, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  let min = Infinity;
  let max = -Infinity;
  for (const value of [
    ...values,
    ...forecasts,
    ...(hasFitted ? fitted.values : []),
  ]) {
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  const span = max - min || 1;
  min -= span * 0.05;
  max += span * 0.05;
  const x = (index) => pad.left + (index * plotW) / (n - 1);
  const y = (value) => pad.top + ((max - value) / (max - min)) * plotH;
  const points = (pairs) =>
    pairs.map(([index, value]) => `${x(index).toFixed(1)},${y(value).toFixed(1)}`).join(" ");

  const actualPoints = points(Array.from(values, (value, i) => [i, value]));
  // Anchor the dashed segment at the WASM model's own first forecast (the
  // final level for SES), not at the page-side re-fit's level: every dashed
  // point then comes from the same fit, so the segment is flat end to end.
  // Without a fitted path, keep connecting from the last actual value.
  const forecastAnchor = hasFitted ? forecasts[0] : values[trainCount - 1];
  const forecastPairs = [[trainCount - 1, forecastAnchor]];
  forecasts.forEach((value, i) => forecastPairs.push([trainCount + i, value]));
  const forecastPoints = points(forecastPairs);
  const fittedPoints = hasFitted
    ? points(Array.from(fitted.values, (value, i) => [i, value]))
    : "";
  const splitX = (x(trainCount - 1) + x(trainCount)) / 2;

  const yTicks = [];
  for (let i = 0; i <= 4; i += 1) {
    const value = min + ((max - min) * i) / 4;
    yTicks.push(
      `<line class="chart-axis" x1="${pad.left}" y1="${y(value).toFixed(1)}" x2="${pad.left + plotW}" y2="${y(value).toFixed(1)}"/>` +
        `<text class="chart-text" x="${pad.left - 8}" y="${(y(value) + 4).toFixed(1)}" text-anchor="end">${escapeXml(formatNumber(value, 0))}</text>`,
    );
  }
  const xTicks = [];
  for (let i = 0; i < n; i += PERIOD_MONTHS) {
    const year = formatMonth(timestamps[i]).slice(0, 4);
    xTicks.push(
      `<text class="chart-text" x="${x(i).toFixed(1)}" y="${height - 12}" text-anchor="middle">${escapeXml(year)}</text>`,
    );
  }
  const firstTestYear = formatMonth(timestamps[trainCount]).slice(0, 4);
  // Keep the dash description for every model (the forecast line is always
  // dashed); SES additionally gets the dash-dot page-side fitted path described.
  const forecastAdjective = hasFitted ? "constant-level " : "";
  const fittedLabel = hasFitted
    ? ", plus a dash-dot page-side re-fit of the one-step SES fitted (smoothed-level) path over the training slice (not the WASM model's parameter)"
    : "";

  return (
    `<svg viewBox="0 0 ${width} ${height}" role="img" ` +
    `aria-label="Line chart of monthly AirPassengers values from ${formatMonth(timestamps[0])} to ${formatMonth(timestamps[n - 1])}, with a dashed ${horizon}-month ${forecastAdjective}forecast fitted on the first ${trainCount} months and drawn over the held-out months from ${firstTestYear}${fittedLabel}">` +
    `<title>AirPassengers: actual values and held-out forecast</title>` +
    yTicks.join("") +
    xTicks.join("") +
    `<line class="chart-split" x1="${splitX.toFixed(1)}" y1="${pad.top}" x2="${splitX.toFixed(1)}" y2="${pad.top + plotH}"/>` +
    `<text class="chart-text" x="${(splitX + 6).toFixed(1)}" y="${pad.top + 14}">train / test split</text>` +
    (hasFitted ? `<polyline class="chart-fitted" points="${fittedPoints}"/>` : "") +
    `<polyline class="chart-actual" points="${actualPoints}"/>` +
    `<polyline class="chart-forecast" points="${forecastPoints}"/>` +
    `</svg>`
  );
}

// --- Browser glue (exercised against the real web package by --------------
//     demo/demo.web.test.mjs; see demo/web-glue-harness.mjs) ----------------

function renderRows(tbodyId, rows) {
  const tbody = document.getElementById(tbodyId);
  tbody.replaceChildren();
  for (const row of rows) {
    const tr = document.createElement("tr");
    for (const cell of row) {
      const td = document.createElement("td");
      td.textContent = cell;
      tr.append(td);
    }
    tbody.append(tr);
  }
}

function showRunError(message) {
  const element = document.getElementById("run-error");
  element.hidden = message.length === 0;
  element.textContent = message;
}

async function fetchChecked(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`failed to load ${url}: HTTP ${response.status}`);
  }
  return response;
}

async function initBrowser() {
  const status = document.getElementById("demo-status");
  try {
    status.textContent = "Loading WebAssembly…";
    // The wasm-bindgen web package sits next to this file in pkg/ (see
    // demo/build.sh); the dataset and .wasm are fetched from the same
    // directory the page is served from.
    const wasm = await import("./time_series_wasm_v3.js");
    const [datasetResponse, wasmResponse] = await Promise.all([
      fetchChecked("./air_passengers.csv"),
      fetchChecked("./time_series_wasm_v3_bg.wasm"),
    ]);
    const csvText = await datasetResponse.text();
    const wasmBytes = await wasmResponse.arrayBuffer();

    // Artefact size (+ identity), measured from the bytes fetched above.
    const size = wasmBytes.byteLength;
    document.getElementById("artifact-size").textContent =
      `${size.toLocaleString("en-GB")} bytes (${(size / 1024).toFixed(1)} KiB)`;
    const shaElement = document.getElementById("artifact-sha");
    try {
      const subtle = globalThis.crypto?.subtle;
      if (!subtle) {
        throw new Error("SubtleCrypto is unavailable on this origin");
      }
      const digest = await subtle.digest("SHA-256", wasmBytes);
      shaElement.textContent = [...new Uint8Array(digest)]
        .map((byte) => byte.toString(16).padStart(2, "0"))
        .join("");
    } catch {
      shaElement.textContent = "unavailable on this origin (see README figure)";
    }

    await wasm.default({ module_or_path: wasmBytes });
    document.getElementById("crate-version").textContent =
      wasm.crate_version();

    const { timestamps, values } = parseDatasetCsv(csvText);
    if (values.length < TRAIN_COUNT + HORIZON) {
      throw new Error(
        `dataset has ${values.length} observations; the demo split needs at least ${TRAIN_COUNT + HORIZON}`,
      );
    }
    document.getElementById("dataset-summary").textContent =
      `${values.length} monthly observations, ${formatMonth(timestamps[0])} to ` +
      `${formatMonth(timestamps[timestamps.length - 1])}, in thousand passengers ` +
      `per month. Loaded from the bundled air_passengers.csv.`;
    const { trainTimestamps, trainValues, testValues } = splitSeries(
      timestamps,
      values,
      TRAIN_COUNT,
    );

    // Analysis is method-independent: run it once.
    const analysis = runAnalysis(wasm, timestamps, values);
    renderRows(
      "analysis-body",
      analysis.descriptive.map((row) => [
        row.label,
        formatNumber(row.value, row.label === "count" ? 0 : 2),
      ]),
    );
    renderRows(
      "adf-body",
      analysis.adf.map((row) => [row.label, formatNumber(row.value, 3)]),
    );

    const renderErrorChecks = () => {
      renderRows(
        "error-body",
        runErrorChecks(wasm, timestamps, values).map((row) => [
          row.label,
          row.code ?? "—",
          row.outcome === "caught"
            ? row.message
            : `UNEXPECTED SUCCESS: ${row.message}`,
        ]),
      );
    };
    renderErrorChecks();

    const runSelected = () => {
      showRunError("");
      const method = document.getElementById("feature-method").value;
      const model = document.getElementById("prediction-model").value;
      const features = runFeatureSelection(wasm, timestamps, values, method);
      const scoreDigits = method === "f_regression" ? 1 : 3;
      document.getElementById("feature-caption").textContent =
        `Lag features ranked by ${method}`;
      renderRows(
        "feature-body",
        features.map((row) => [
          String(row.rank),
          `lag ${row.lag} (x_t-${row.lag})`,
          formatNumber(row.score, scoreDigits),
        ]),
      );

      const forecast = runForecast(
        wasm,
        model,
        trainTimestamps,
        trainValues,
        testValues,
      );
      const sesFitted = forecast.fitted;
      document.getElementById("forecast-model-name").textContent = sesFitted
        ? `${forecast.label}: ${forecast.layoutNote}, with held-out months scored in this page. The multi-step forecast is the constant final WASM level by definition; the chart's dash-dot overlay is a ${describeSesFitted(sesFitted.alpha)}.`
        : `${forecast.label}: ${forecast.layoutNote}, with held-out months scored in this page.`;
      document.getElementById("chart").innerHTML = buildLineChartSvg({
        timestamps,
        values,
        forecasts: forecast.forecasts,
        trainCount: TRAIN_COUNT,
        fitted: sesFitted,
      });
      const caption = document.getElementById("chart-caption");
      if (caption) {
        caption.textContent = sesFitted
          ? `Solid line: observed values. Dash-dot line (training slice): a ${describeSesFitted(sesFitted.alpha)}. Dashed line: the constant multi-step SES forecast (WASM final level), fitted on the first 120 months (1949–1958) only and drawn over the held-out final 24 months (1959–1960). The vertical dotted line marks the train/test split. The chart is inline SVG drawn by this page, not a chart library.`
          : "Solid line: observed values. Dashed line: the selected model's 24-month forecast, fitted on the first 120 months (1949–1958) only and drawn over the held-out final 24 months (1959–1960) so it can be compared with the observations. The vertical dotted line marks the train/test split. The same values are in the prediction table below; the chart is inline SVG drawn by this page, not a chart library.";
      }
      renderRows("forecast-body", [
        ["MAE", formatMetric(forecast.trainMetrics?.mae), formatNumber(forecast.testMetrics.mae)],
        ["RMSE", formatMetric(forecast.trainMetrics?.rmse), formatNumber(forecast.testMetrics.rmse)],
        ["MAPE (%)", formatMetric(forecast.trainMetrics?.mape), formatNumber(forecast.testMetrics.mape)],
      ]);
    };

    const runSelectedSafely = () => {
      try {
        runSelected();
        status.textContent =
          "Ready — analysis, feature selection, and prediction computed in this browser by Rust/WebAssembly.";
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        showRunError(`Run failed (the page is still alive): ${message}`);
        status.textContent =
          "The last run failed with a caught error; choose another method or model and try again.";
        console.error(error);
      }
    };

    document
      .getElementById("demo-controls")
      .addEventListener("submit", (event) => {
        event.preventDefault();
        runSelectedSafely();
      });
    document
      .getElementById("run-invalid")
      .addEventListener("click", () => {
        renderErrorChecks();
        status.textContent =
          "Invalid-input checks re-run: every failure above was caught from WASM.";
      });

    runSelectedSafely();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    status.textContent = `Demo failed to start: ${message}`;
    showRunError(
      `The demo could not start (${message}). Serve the built pkg/ directory over HTTP (see README) instead of opening the file directly.`,
    );
    console.error(error);
  }
}

if (typeof document !== "undefined") {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      void initBrowser();
    });
  } else {
    void initBrowser();
  }
}
