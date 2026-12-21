// The drop-in analysis pipeline: raw parsed CSV -> cleaned strict
// series -> analysis, feature selection, prediction (with a held-out
// score), resampling and calendar checks. Every step uses the real
// WASM exports; a step that cannot run on the current dataset (e.g.
// frequency inference on an irregular axis, or a work budget on a very
// large file) is captured as a per-section error carrying the stable
// `[CODE]` prefix, so one bad step never kills the page — exactly the
// crate's "catchable Result, never a panic" boundary contract.
import { parseDroppedCsv, type ParsedCsv } from "./csv";
import { errorMessage, extractErrorCode } from "./format";
import type { TimeSeriesWasm } from "./wasm";

export { parseDroppedCsv };
export type { ParsedCsv };

export type Section<T> =
  | { status: "ok"; value: T }
  | { status: "error"; message: string; code: string | null };

/**
 * Stable code/message prefix for an exogenous forecast blocked because
 * future values of the selected features are unavailable. Lives here (the
 * `Section` boundary) so both the bundle and the forecast lab report the
 * same machine-readable code instead of a bare reason with `code: null`.
 */
export const FUTURE_EXOG_REQUIRED = "FUTURE_EXOG_REQUIRED";

export function attempt<T>(run: () => T): Section<T> {
  try {
    return { status: "ok", value: run() };
  } catch (error) {
    const message = errorMessage(error);
    return { status: "error", message, code: extractErrorCode(message) };
  }
}

export interface CleanSeries {
  timestamps: BigInt64Array;
  /**
   * The value column currently selected for analysis (the first
   * column by default; see `selectCleanColumn`). `values` always
   * holds the selected column.
   */
  values: Float64Array;
  /**
   * Every non-selected value column, in file order, aligned with
   * `timestamps` (they feed the multi-series showcase runners).
   */
  extraColumns: { name: string; values: Float64Array }[];
  /** Names of ALL value columns in file order (at least one). */
  columnNames: string[];
  /** Index into `columnNames` of the column held by `values`. */
  selectedColumnIndex: number;
  notes: string[];
  rawRows: number;
  duplicatesCollapsed: number;
  /**
   * Distinct missing-fill methods used across all value columns,
   * joined in first-use order (e.g. "interpolate_series(linear),
   * impute_series(zero_fill)"), or null when nothing was missing.
   */
  missingFilledBy: string | null;
  missingCount: number;
}

/** Every value column of a cleaned series, in file order. */
export function cleanColumnOptions(
  clean: CleanSeries,
): { name: string; values: Float64Array }[] {
  const options: { name: string; values: Float64Array }[] = [];
  let extraIndex = 0;
  clean.columnNames.forEach((name, index) => {
    if (index === clean.selectedColumnIndex) {
      options.push({ name, values: clean.values });
    } else {
      const extra = clean.extraColumns[extraIndex];
      extraIndex += 1;
      options.push({ name: extra?.name ?? name, values: extra?.values ?? clean.values });
    }
  });
  return options;
}

/**
 * A view of `clean` analysing value column `index` instead of the
 * current selection: `values` becomes that column and the
 * previously selected column joins `extraColumns` (file order), so
 * both the analysis bundle and the showcase (including the
 * two-series merge/align runners) run on the chosen column.
 */
export function selectCleanColumn(clean: CleanSeries, index: number): CleanSeries {
  const options = cleanColumnOptions(clean);
  const chosen = options[index];
  if (!chosen) {
    throw new Error(
      `value column index ${index} out of range (0..${options.length - 1})`,
    );
  }
  return {
    ...clean,
    values: chosen.values,
    extraColumns: options.filter((_, i) => i !== index),
    selectedColumnIndex: index,
  };
}

/** Median consecutive gap (bigint ms); 0n for fewer than two samples. */
export function medianGapMs(timestamps: readonly bigint[]): bigint {
  if (timestamps.length < 2) {
    return 0n;
  }
  const gaps: bigint[] = [];
  for (let i = 1; i < timestamps.length; i += 1) {
    gaps.push((timestamps[i] as bigint) - (timestamps[i - 1] as bigint));
  }
  gaps.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  return gaps[Math.floor(gaps.length / 2)] as bigint;
}

function dedupeMeanSkippingNaN(
  sortedTimestamps: readonly bigint[],
  sortedColumns: readonly Float64Array[],
): { timestamps: bigint[]; columns: Float64Array[] } {
  const timestamps: bigint[] = [];
  const columns: number[][] = sortedColumns.map(() => []);
  let i = 0;
  while (i < sortedTimestamps.length) {
    const ts = sortedTimestamps[i] as bigint;
    let j = i + 1;
    while (j < sortedTimestamps.length && sortedTimestamps[j] === ts) {
      j += 1;
    }
    timestamps.push(ts);
    sortedColumns.forEach((column, c) => {
      let sum = 0;
      let count = 0;
      for (let k = i; k < j; k += 1) {
        const value = column[k] as number;
        if (Number.isFinite(value)) {
          sum += value;
          count += 1;
        }
      }
      (columns[c] as number[]).push(count > 0 ? sum / count : Number.NaN);
    });
    i = j;
  }
  return {
    timestamps,
    columns: columns.map((values) => Float64Array.from(values)),
  };
}

/** Widest observed-to-observed bracket spanning a missing run (0n if none). */
function widestMissingBracket(
  timestamps: BigInt64Array,
  values: Float64Array,
): bigint {
  let widest = 0n;
  let previousObserved = -1;
  for (let i = 0; i < values.length; i += 1) {
    if (!Number.isNaN(values[i] as number)) {
      if (previousObserved >= 0 && previousObserved < i - 1) {
        const bracket =
          (timestamps[i] as bigint) - (timestamps[previousObserved] as bigint);
        if (bracket > widest) {
          widest = bracket;
        }
      }
      previousObserved = i;
    }
  }
  return widest;
}

function fillMissing(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
  values: Float64Array,
  notes: string[],
  label: string,
): { values: Float64Array; filledBy: string | null } {
  const missing = [...values].filter((v) => Number.isNaN(v)).length;
  if (missing === 0) {
    return { values, filledBy: null };
  }
  // An all-missing column has no observed sample to fill *from*:
  // interpolation rightly refuses it ([ALL_MISSING]), and falling
  // through to zero-fill would fabricate a constant-zero series
  // that is then analysed/forecast/scored as if real. That is
  // silent data invention, so refuse it loudly (the page shows it
  // as a cleaning error). The zero-fill fallback below is only for
  // columns with at least one finite observed sample (leading /
  // trailing holes around real data).
  if (![...values].some((value) => Number.isFinite(value))) {
    throw new Error(
      `${label}: no finite observed sample (all ${values.length} sample(s) are missing), ` +
        `so there is nothing to fill from; refusing to fabricate a zero-filled series`,
    );
  }
  // Prefer time-weighted interpolation; it refuses leading/trailing
  // runs, in which case explicit zero-fill is the documented fallback.
  // The gap gate must cover the bracket around each hole — wider than
  // any single observed gap by construction — so pass the widest
  // missing bracket, never the largest observed gap.
  const bracket = widestMissingBracket(timestamps, values);
  const maxGap = bracket > 0n ? bracket : wasm.largest_gap_ms(timestamps);
  try {
    const filled = wasm.interpolate_series(timestamps, values, "linear", maxGap);
    notes.push(
      `${label}: filled ${missing} missing sample(s) with interpolate_series "linear" (gap gate ${String(maxGap)}ms, the widest bracket around a hole).`,
    );
    return { values: Float64Array.from(filled), filledBy: "interpolate_series(linear)" };
  } catch (firstError) {
    void firstError;
    const filled = wasm.impute_series(timestamps, values, "zero_fill");
    notes.push(
      `${label}: interpolation could not fill every missing sample (${errorMessage(firstError)}); filled ${missing} sample(s) with impute_series "zero_fill".`,
    );
    return { values: Float64Array.from(filled), filledBy: "impute_series(zero_fill)" };
  }
}

/**
 * Turn raw parsed rows (any order, duplicates and NaN markers allowed)
 * into the strict series every export requires. Cleaning is explicit
 * WASM work, not silent JS munging: with finite values each column is
 * ordered by `sort_series` on the *original* row order (its returned
 * values are the sorted column, checked element-for-element against
 * the stable JS sort that reconstructs the axis — the documented
 * `sort_series` caller contract) and collapsed by
 * `deduplicate_series` (`"mean"`); with NaN markers present those
 * exports (correctly) refuse the input, so rows are stable-sorted and
 * mean-collapsed in JS first and the WASM missing-data exports fill
 * the gaps. Either way the cleaned axis is then verified through
 * WASM itself, element-for-element: sorting it must be the identity
 * and strict dedup (`"error"`) must reproduce the values unchanged.
 */
export function cleanSeries(
  wasm: TimeSeriesWasm,
  parsed: ParsedCsv,
): CleanSeries {
  const notes: string[] = [];
  if (parsed.ignoredColumns && parsed.ignoredColumns.length > 0) {
    notes.push(
      `Ignored non-numeric column(s) ${parsed.ignoredColumns
        .map((name) => `"${name}"`)
        .join(", ")} (text columns are not analysed).`,
    );
  }
  const order = parsed.timestamps
    .map((ts, index) => ({ ts, index }))
    .sort((a, b) => (a.ts < b.ts ? -1 : a.ts > b.ts ? 1 : a.index - b.index));
  const sortedTimestamps = order.map((entry) => entry.ts);
  const sortedColumns = parsed.columns.map((column) =>
    Float64Array.from(order.map((entry) => column[entry.index] as number)),
  );
  const primarySorted = sortedColumns[0] as Float64Array;
  const allFinite = sortedColumns.every((column) =>
    [...column].every((value) => Number.isFinite(value)),
  );

  let cleanTimestamps: bigint[];
  let cleanColumns: Float64Array[];
  let duplicatesCollapsed: number;

  if (allFinite) {
    // WASM ordering path: sort_series ascending on the ORIGINAL row
    // order, and its returned values ARE the sorted columns fed to
    // deduplicate below (it returns values only; the axis is the
    // stable-sorted timestamps reconstructed here — the export's
    // documented caller contract). The primary column's WASM result
    // is checked element-for-element against that stable sort, so a
    // misaligned sort result fails cleaning instead of silently
    // pairing values with the wrong timestamps.
    const wasmSortedColumns = parsed.columns.map((column) =>
      Float64Array.from(
        wasm.sort_series(
          BigInt64Array.from(parsed.timestamps),
          column,
          "ascending",
        ),
      ),
    );
    const wasmPrimary = wasmSortedColumns[0] as Float64Array;
    const sameAsStableSort =
      wasmPrimary.length === primarySorted.length &&
      [...wasmPrimary].every((value, i) => value === (primarySorted[i] as number));
    if (!sameAsStableSort) {
      throw new Error(
        "sort_series result does not match the stable-sorted axis; refusing to clean with a misaligned sort",
      );
    }
    const uniqueTimestamps: bigint[] = [];
    for (const ts of sortedTimestamps) {
      if (
        uniqueTimestamps.length === 0 ||
        uniqueTimestamps[uniqueTimestamps.length - 1] !== ts
      ) {
        uniqueTimestamps.push(ts);
      }
    }
    cleanColumns = wasmSortedColumns.map((column) =>
      Float64Array.from(
        wasm.deduplicate_series(
          BigInt64Array.from(sortedTimestamps),
          column,
          "mean",
        ),
      ),
    );
    cleanTimestamps = uniqueTimestamps;
    duplicatesCollapsed = sortedTimestamps.length - uniqueTimestamps.length;
    if (duplicatesCollapsed > 0) {
      notes.push(
        `Collapsed ${duplicatesCollapsed} duplicate timestamp(s) with deduplicate_series "mean".`,
      );
    }
    if (order.some((entry, i) => entry.index !== i)) {
      notes.push("Rows were not in timestamp order; ordered with sort_series ascending.");
    }
  } else {
    const deduped = dedupeMeanSkippingNaN(sortedTimestamps, sortedColumns);
    cleanTimestamps = deduped.timestamps;
    cleanColumns = deduped.columns;
    duplicatesCollapsed = sortedTimestamps.length - cleanTimestamps.length;
    notes.push(
      "Missing markers are present, so the finite-only sort/deduplicate exports cannot run yet: " +
        "rows were stable-sorted and duplicate timestamps mean-collapsed (skipping NaN) here, " +
        "and the missing samples are filled by the WASM missing-data exports below.",
    );
  }

  const timestamps = BigInt64Array.from(cleanTimestamps);
  let missingCount = 0;
  // Collect the distinct fill methods across ALL columns, in first-
  // use order: overwriting per column reported only the last
  // column's method when columns were filled differently (e.g. the
  // primary via interpolation, another via zero-fill for a leading
  // run), so the badge understated how missing values were filled.
  const missingFilledByMethods = new Set<string>();
  const filledColumns = cleanColumns.map((column, c) => {
    const label = c === 0 ? "primary column" : `column "${parsed.columnNames[c]}"`;
    const result = fillMissing(wasm, timestamps, column, notes, label);
    if (result.filledBy !== null) {
      missingCount += [...column].filter((v) => Number.isNaN(v)).length;
      missingFilledByMethods.add(result.filledBy);
    }
    return result.values;
  });
  const missingFilledBy =
    missingFilledByMethods.size > 0
      ? [...missingFilledByMethods].join(", ")
      : null;

  // Verify the cleaned axis through WASM, element-for-element (not
  // length-only): sorting it must be the identity on the values and
  // strict dedup ("error") must reproduce them unchanged. A length
  // match alone would pass a permuted or altered result.
  const primaryFilled = filledColumns[0] as Float64Array;
  const verifiedSorted = wasm.sort_series(timestamps, primaryFilled, "ascending");
  const verifiedDeduped = wasm.deduplicate_series(
    timestamps,
    primaryFilled,
    "error",
  );
  const sameValues = (candidate: ArrayLike<number>): boolean =>
    candidate.length === primaryFilled.length &&
    Array.from({ length: candidate.length }, (_, i) => candidate[i] as number).every(
      (value, i) => value === (primaryFilled[i] as number),
    );
  if (!sameValues(verifiedSorted) || !sameValues(verifiedDeduped)) {
    throw new Error("cleaned-axis verification through WASM failed");
  }

  return {
    timestamps,
    values: filledColumns[0] as Float64Array,
    extraColumns: filledColumns.slice(1).map((values, i) => ({
      name: parsed.columnNames[i + 1] ?? `value${i + 2}`,
      values,
    })),
    columnNames: parsed.columnNames.map(
      (name, i) => name || `value${i + 1}`,
    ),
    selectedColumnIndex: 0,
    notes,
    rawRows: parsed.rowCount,
    duplicatesCollapsed,
    missingFilledBy,
    missingCount,
  };
}

// --- Forecasts ----------------------------------------------------------

export const FORECAST_MODEL_KEYS = [
  "holt-winters-additive",
  "holt-winters-multiplicative",
  "seasonal-naive",
  "ar",
  "ses",
  "holt",
  "theta",
  "ets",
  "arima",
  "ar-exog",
  "ar-direct",
  "unobserved-components",
] as const;
export type ForecastModelKey = (typeof FORECAST_MODEL_KEYS)[number];

/**
 * Manual-picker models whose WASM export accepts exogenous regressors.
 * The page may only pass an exog context to these (the others ignore it),
 * and only these are blocked when exogenous features are selected but
 * their future values are unavailable.
 */
export const EXOGENOUS_FORECAST_MODELS: readonly ForecastModelKey[] = [
  "arima",
  "ar-exog",
  "ar-direct",
];

export function isExogenousForecastModel(model: ForecastModelKey): boolean {
  return EXOGENOUS_FORECAST_MODELS.includes(model);
}

export const FORECAST_MODEL_LABELS: Record<ForecastModelKey, string> = {
  "holt-winters-additive": "Holt-Winters additive (seasonal)",
  "holt-winters-multiplicative": "Holt-Winters multiplicative (seasonal)",
  "seasonal-naive": "Seasonal naive",
  ar: "AR(p) by OLS",
  ses: "Simple exponential smoothing",
  holt: "Holt linear trend (damped, seasonally adjusted)",
  theta: "Theta method (seasonal)",
  ets: "ETS (auto-selected)",
  arima: "ARIMA/SARIMA (airline on seasonal, ARIMA(1,1,1) else)",
  "ar-exog": "AR(p) with exogenous support",
  "ar-direct": "Direct multi-step AR(p)",
  "unobserved-components": "Unobserved components (local level)",
};

/**
 * The WASM export behind each manual forecast model. This is the
 * machine-checked mapping: the pre-commit `site-manual-forecast-models`
 * gate (site/scripts/check-manual-forecast-models.mjs) reads it and
 * fails when an exported forecast model in src/ffi.rs is neither
 * mapped here (and dispatched by `runForecastModel`) nor documented in
 * that script's minimal non-picker allowlist. It must stay in sync
 * with the `runForecastModel` switch and `FORECAST_MODELS` in
 * demo/demo.js.
 */
export const FORECAST_MODEL_EXPORTS: Record<ForecastModelKey, string> = {
  "holt-winters-additive": "holt_winters_forecast_series",
  "holt-winters-multiplicative": "holt_winters_forecast_series",
  "seasonal-naive": "seasonal_naive_forecast_series",
  ar: "ar_forecast_series",
  ses: "simple_exponential_smoothing_forecast_series",
  holt: "holt_forecast_options_series",
  theta: "theta_forecast_series",
  ets: "ets_forecast_series",
  arima: "arima_forecast_series",
  "ar-exog": "ar_exog_forecast_series",
  "ar-direct": "ar_direct_forecast_series",
  "unobserved-components": "unobserved_components_forecast_series",
};

/**
 * MAE/RMSE/MAPE (%)/sMAPE (%) of forecasts vs actuals (held-out scoring
 * in page).
 *
 * MAE/RMSE are well defined for zero actuals; only MAPE divides by the
 * actual. A zero actual therefore yields `mape: null` (MAPE undefined
 * at that index) instead of discarding the whole score — bundled
 * zero-containing series (sunspots) still get an MAE/RMSE score.
 * `smape` is the zero-safe scale-free alternative:
 * `100 · mean(2|e| / (|actual| + |forecast|))`, with a term of 0 when
 * both sides are zero (the error is zero there, so the limit is 0).
 */
export function computeMetrics(
  actual: readonly number[],
  forecast: readonly number[],
): { mae: number; rmse: number; mape: number | null; smape: number } {
  if (actual.length !== forecast.length || actual.length === 0) {
    throw new Error(
      `cannot score ${forecast.length} forecasts against ${actual.length} actuals`,
    );
  }
  let absolute = 0;
  let squared = 0;
  let percentage = 0;
  let symmetricPercentage = 0;
  let mapeDefined = true;
  for (let i = 0; i < actual.length; i += 1) {
    const a = actual[i] as number;
    const f = forecast[i] as number;
    if (!Number.isFinite(a) || !Number.isFinite(f)) {
      throw new Error(`non-finite value while scoring index ${i}`);
    }
    const error = a - f;
    absolute += Math.abs(error);
    squared += error * error;
    if (a === 0) {
      mapeDefined = false;
    } else {
      percentage += Math.abs(error / a);
    }
    const symmetricDenominator = Math.abs(a) + Math.abs(f);
    if (symmetricDenominator !== 0) {
      symmetricPercentage += (2 * Math.abs(error)) / symmetricDenominator;
    }
  }
  const n = actual.length;
  return {
    mae: absolute / n,
    rmse: Math.sqrt(squared / n),
    mape: mapeDefined ? (100 * percentage) / n : null,
    smape: (100 * symmetricPercentage) / n,
  };
}

/** Whether every entry is the same value (an empty series is not constant). */
export function isConstantSeries(values: ArrayLike<number>): boolean {
  if (values.length === 0) {
    return false;
  }
  const first = values[0] as number;
  for (let i = 1; i < values.length; i += 1) {
    if (values[i] !== first) {
      return false;
    }
  }
  return true;
}

/** Whether every forecast step is the same value (a flat path). */
export function isConstantForecast(forecasts: readonly number[]): boolean {
  return forecasts.length > 1 && isConstantSeries(forecasts);
}

export interface ForecastOutcome {
  /**
   * The method that produced this outcome: a picker model key, or
   * "varx" for the multivariate VAR-with-exogenous-regressors path,
   * which uses the VAR exports rather than a single-series forecast
   * export and is not part of the manual picker.
   */
  model: ForecastModelKey | "varx";
  label: string;
  /**
   * Held-out forecasts from the training-slice fit: step `i` predicts
   * sample `trainCount + i`, so `forecasts.length === horizon` and the
   * last entry predicts the final observed sample (the forecast is
   * drawn all the way to the end of the given series — see
   * `runForecastModel`). Steps beyond the end of the series are in
   * `futureForecasts`, never appended here, so scoring `forecasts`
   * against the held-out tail stays an exact length match.
   */
  forecasts: number[];
  /**
   * Forecasts for steps *beyond* the last observed sample, predicted
   * at indices `n .. n + futureForecasts.length - 1`. Produced by
   * refitting the same model specification on all `n` samples (see
   * `futureRefitOnAllSamples`); at least one step whenever the
   * held-out fit ran.
   */
  futureForecasts: number[];
  /**
   * True when `futureForecasts` came from a refit on all samples;
   * false when that refit could not run on the full series (e.g. a
   * work budget the longer series busts, or a non-positive tail
   * value for Holt-Winters multiplicative) and the future segment
   * fell back to the tail of the training-origin forecast, so a
   * beyond-the-end segment is still shown and labelled as such.
   */
  futureRefitOnAllSamples: boolean;
  /**
   * SES only: the one-step-ahead fitted (smoothed-level) path over
   * the training slice at the SSE-optimal `alpha` (see
   * `sesOneStepFitted`), plus that final `level`. This is the part
   * of SES that varies; SES *multi-step* forecasts are constant by
   * definition (every step equals the final level — statsmodels
   * parity, `docs/api-reference.md`), so a straight multi-step SES
   * line is correct behaviour, not a broken forecast. Null for
   * every other model (their fitted paths are not exposed by the
   * flat WASM layout and are never fabricated here).
   */
  sesFitted: { alpha: number; values: number[]; level: number } | null;
  /**
   * Training MAE/RMSE from the WASM flat result. `mape` is null when a
   * zero actual in the fitted window makes the WASM training MAPE
   * undefined (`[ZERO_ACTUAL_VALUE]` — see
   * `callForecastWithZeroActualShift`); MAE/RMSE are unaffected.
   * Null for exports whose flat layout carries no training metrics
   * (ETS and unobserved components return forecasts + intervals +
   * criteria instead).
   */
  trainMetrics: { mae: number; rmse: number; mape: number | null } | null;
  /**
   * Held-out metrics computed on this page. `mape` is null when a
   * held-out actual is zero; `smape` is the zero-safe alternative
   * (present whenever the held-out slice was scored).
   */
  testMetrics: {
    mae: number;
    rmse: number;
    mape: number | null;
    smape?: number;
  } | null;
  /** Held-out horizon: number of tail samples scored (`n - trainCount`). */
  horizon: number;
  trainCount: number;
  /**
   * Prediction-interval bounds for the held-out segment, aligned
   * step-for-step with `forecasts`. Present only when intervals were
   * requested (`runForecastModel`'s `intervals` option) and the export
   * returned them (ARIMA/AR-exog/AR-direct with `alpha > 0`, ETS and
   * unobserved components always); null otherwise.
   */
  lower?: number[] | null;
  upper?: number[] | null;
  /** Prediction-interval bounds for `futureForecasts` (same rules). */
  futureLower?: number[] | null;
  futureUpper?: number[] | null;
  /** AR order actually fitted (after any singular-design fallback), else null. */
  order: number | null;
  /**
   * Constant added to the training values before the WASM forecast call
   * (and subtracted from its forecasts) when the raw call failed with
   * `[ZERO_ACTUAL_VALUE]`; null when the raw call succeeded. Exact for
   * the shift-equivariant additive models — never used for
   * Holt-Winters multiplicative, which legitimately requires strictly
   * positive values.
   */
  zeroActualShift: number | null;
}

/**
 * A user-facing forecast diagnostic. `severity` is `"warning"` for a
 * path that needs attention (a degenerate constant ARIMA path, no
 * held-out score) and `"info"` for an expected limitation that must
 * still be stated (SES's by-design constant multi-step level, an
 * unavailable MAPE, a training-origin future extension).
 */
export interface ForecastDiagnostic {
  severity: "info" | "warning";
  code:
    | "SES_CONSTANT_BY_DESIGN"
    | "CONSTANT_INPUT"
    | "CONSTANT_ARIMA"
    | "CONSTANT_FORECAST"
    | "NO_HELD_OUT_SCORE"
    | "MAPE_UNAVAILABLE"
    | "TRAIN_MAPE_UNAVAILABLE"
    | "FUTURE_REFIT_FALLBACK";
  message: string;
}

/**
 * Explain the non-obvious parts of one model's outcome instead of leaving
 * them to a bare "—" or a flat line:
 *
 * - a constant multi-step path is classified: SES's final level is
 *   constant *by definition* (its varying one-step fitted path is the
 *   model's real output), a constant input explains a flat path for any
 *   model, and a flat ARIMA path on non-constant input is a warning (a
 *   degenerate fit, not a by-design level);
 * - an unavailable MAPE is named as such (zero actual) with the
 *   zero-safe alternatives (MAE/RMSE/sMAPE) that remain valid;
 * - a missing held-out score and a training-origin future extension are
 *   surfaced rather than silently rendered as "—" / an unlabelled tail.
 *
 * `values` is the series the model was trained on; the full series is
 * fine because only its first `outcome.trainCount` samples (the actual
 * training slice) are inspected. That distinction matters: a constant
 * *training* slice explains a flat forecast, while a varying training
 * slice with a flat ARIMA path is a degenerate fit.
 */
export function forecastDiagnostics(
  outcome: ForecastOutcome,
  options: { values?: ArrayLike<number> } = {},
): ForecastDiagnostic[] {
  const diagnostics: ForecastDiagnostic[] = [];
  if (isConstantForecast(outcome.forecasts)) {
    const trainingValues =
      options.values === undefined
        ? undefined
        : Array.from(options.values).slice(0, Math.max(0, outcome.trainCount));
    const constantInput =
      trainingValues !== undefined && isConstantSeries(trainingValues);
    if (outcome.model === "ses") {
      diagnostics.push({
        severity: "info",
        code: "SES_CONSTANT_BY_DESIGN",
        message:
          "Multi-step SES forecasts are the constant final level by definition; the one-step fitted path is the part of SES that varies.",
      });
    } else if (constantInput) {
      diagnostics.push({
        severity: "info",
        code: "CONSTANT_INPUT",
        message:
          "The input series is constant, so the multi-step forecast is constant too (expected, not a degenerate fit).",
      });
    } else if (outcome.model === "arima") {
      diagnostics.push({
        severity: "warning",
        code: "CONSTANT_ARIMA",
        message:
          "ARIMA's multi-step forecast is constant on this data (a degenerate flat path, not SES's by-design level output): check that enough observations remain after differencing and that the chosen order/seasonal form is identified.",
      });
    } else {
      diagnostics.push({
        severity: "info",
        code: "CONSTANT_FORECAST",
        message:
          "The multi-step forecast is constant on this data (a flat path, not a hidden error).",
      });
    }
  }
  if (outcome.testMetrics === null) {
    diagnostics.push({
      severity: "warning",
      code: "NO_HELD_OUT_SCORE",
      message:
        "Held-out score unavailable: the held-out slice could not be scored, so this model ranks on training metrics only.",
    });
  } else if (outcome.testMetrics.mape === null) {
    diagnostics.push({
      severity: "info",
      code: "MAPE_UNAVAILABLE",
      message:
        "Held-out MAPE is unavailable because a held-out actual is zero (MAPE divides by it); MAE, RMSE and sMAPE remain valid.",
    });
  }
  if (outcome.trainMetrics !== null && outcome.trainMetrics.mape === null) {
    diagnostics.push({
      severity: "info",
      code: "TRAIN_MAPE_UNAVAILABLE",
      message:
        "Training MAPE is unavailable because a training actual is zero; training MAE/RMSE are unaffected.",
    });
  }
  if (!outcome.futureRefitOnAllSamples) {
    diagnostics.push({
      severity: "info",
      code: "FUTURE_REFIT_FALLBACK",
      message:
        "The beyond-the-end segment is the training-origin extension: the full-series refit could not run on all samples.",
    });
  }
  return diagnostics;
}

/** One flat WASM forecast result, unpacked (forecasts already un-shifted). */
export interface WasmForecastFlat {
  forecasts: number[];
  /**
   * Prediction-interval bounds when the export returned them (requested
   * with `alpha > 0` on the ARIMA/AR-exog/AR-direct/ETS/UC exports),
   * aligned step-for-step with `forecasts`; null when no intervals were
   * requested. Like the forecasts, they are shifted back after a
   * `[ZERO_ACTUAL_VALUE]` retry.
   */
  lower: number[] | null;
  upper: number[] | null;
  mae: number;
  rmse: number;
  /** Null when a zero actual made the training MAPE undefined. */
  mape: number | null;
  /** Shift applied for the `[ZERO_ACTUAL_VALUE]` retry, else null. */
  shiftedBy: number | null;
  /**
   * Export-specific values after the metrics, in boundary order: the
   * selected period/order of the `*_options_series` exports, or the
   * ARIMA `aic, bic, p, q, P, Q` tail. Empty when the export appends
   * nothing.
   */
  trailing: number[];
}

/**
 * Call a forecast `fit` (which returns the flat
 * `[forecasts…, lower?, upper?, mae, rmse, mape, trailing…]` layout),
 * recovering from `[ZERO_ACTUAL_VALUE]` when a zero actual sits in the
 * training metric window.
 *
 * `trailingCount` is how many export-specific values follow the
 * metrics (see `WasmForecastFlat.trailing`): 0 for the legacy exports
 * and the SES/Holt options, 1 for the seasonal-naive/Holt-Winters/AR
 * options (selected period/order), 6 for ARIMA
 * (`aic, bic, p, q, P, Q`). With `alpha > 0` the ARIMA/AR-exog/AR-direct
 * exports insert the lower/upper interval blocks *between* the
 * forecasts and the metrics, so metrics and trailing values are always
 * read from the end of the flat result, never from `horizon` onwards.
 *
 * The WASM exports bundle training metrics with the forecasts, so a
 * zero actual (bundled sunspots contain zeros) discards the forecasts
 * too — every model errored and no score was possible. The additive
 * models (seasonal-naive, SES, Holt, Holt-Winters additive, AR with
 * intercept) are exactly equivariant under a constant shift, so the
 * retry fits `values + offset` (offset chosen so no shifted value is
 * zero: `1 - min`, valid whenever a zero is present, hence
 * `min <= 0`) and subtracts the offset from the forecasts. Training
 * MAE/RMSE are shift-invariant and kept; the shifted MAPE (computed
 * against shifted actuals) is discarded and reported as null. Any
 * other error — including Holt-Winters multiplicative's
 * `[NON_POSITIVE_VALUE]`, for which a shifted fit would be a different
 * model — propagates unchanged.
 */
export function callForecastWithZeroActualShift(
  fit: (trainValues: Float64Array) => Float64Array,
  trainValues: Float64Array,
  horizon: number,
  trailingCount = 0,
): WasmForecastFlat {
  const unpack = (
    raw: Float64Array,
    shiftedBy: number | null,
  ): WasmForecastFlat => {
    const all = [...raw];
    const withoutIntervals = horizon + 3 + trailingCount;
    const withIntervals = 3 * horizon + 3 + trailingCount;
    if (all.length !== withoutIntervals && all.length !== withIntervals) {
      throw new Error(
        `forecast export returned ${all.length} values for horizon ${horizon} and ` +
          `${trailingCount} trailing value(s); expected ${withoutIntervals} without ` +
          `intervals or ${withIntervals} with lower/upper intervals`,
      );
    }
    // Metrics (and the trailing selected values) sit at the end in both
    // layouts; the interval blocks, when present, only push them back.
    const metricStart = all.length - trailingCount - 3;
    const hasIntervals = all.length === withIntervals;
    const [mae, rmse, mape] = all.slice(metricStart, metricStart + 3) as [
      number,
      number,
      number,
    ];
    const unshift = (value: number): number =>
      shiftedBy !== null ? value - shiftedBy : value;
    return {
      forecasts: all.slice(0, horizon).map(unshift),
      lower: hasIntervals
        ? all.slice(horizon, 2 * horizon).map(unshift)
        : null,
      upper: hasIntervals
        ? all.slice(2 * horizon, 3 * horizon).map(unshift)
        : null,
      mae,
      rmse,
      mape: shiftedBy !== null ? null : mape,
      shiftedBy,
      trailing: all.slice(metricStart + 3),
    };
  };
  try {
    return unpack(fit(trainValues), null);
  } catch (error) {
    if (extractErrorCode(errorMessage(error)) !== "ZERO_ACTUAL_VALUE") {
      throw error;
    }
    let min = Number.POSITIVE_INFINITY;
    for (const value of trainValues) {
      if (value < min) min = value;
    }
    const offset = 1 - min;
    if (!Number.isFinite(offset) || offset === 0) {
      throw error;
    }
    const shifted = Float64Array.from(trainValues, (value) => value + offset);
    return unpack(fit(shifted), offset);
  }
}

/**
 * Residuals after removing a polynomial trend in observation index
 * (degree 1, 2 or 3 for the retries in `estimatePeriod`). The
 * observation index — not milliseconds — is the argument because the
 * FFT period is measured in observations; centred/scaled index keeps
 * the normal equations well conditioned. Exported for tests.
 */
export function detrendByIndex(
  values: ArrayLike<number>,
  degree: 1 | 2 | 3,
): Float64Array {
  const n = values.length;
  if (n === 0) {
    return new Float64Array(0);
  }
  const centre = (n - 1) / 2;
  const scale = Math.max(1, centre);
  const size = degree + 1;
  const basis = (i: number): number[] => {
    const u = (i - centre) / scale;
    if (degree === 1) return [1, u];
    if (degree === 2) return [1, u, u * u];
    return [1, u, u * u, u * u * u];
  };
  // Normal equations (A^T A) c = A^T y for the polynomial coefficients.
  const ata: number[][] = Array.from({ length: size }, () =>
    Array.from({ length: size }, () => 0),
  );
  const atb = Array.from({ length: size }, () => 0);
  for (let i = 0; i < n; i += 1) {
    const x = basis(i);
    const y = values[i] as number;
    for (let r = 0; r < size; r += 1) {
      atb[r] = (atb[r] as number) + (x[r] as number) * y;
      for (let c = 0; c < size; c += 1) {
        (ata[r] as number[])[c] = (ata[r] as number[])[c] + (x[r] as number) * (x[c] as number);
      }
    }
  }
  // Gauss-Jordan with partial pivoting.
  for (let col = 0; col < size; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < size; r += 1) {
      if (Math.abs((ata[r] as number[])[col] as number) > Math.abs((ata[pivot] as number[])[col] as number)) {
        pivot = r;
      }
    }
    if (pivot !== col) {
      [ata[col], ata[pivot]] = [ata[pivot] as number[], ata[col] as number[]];
      [atb[col], atb[pivot]] = [atb[pivot] as number, atb[col] as number];
    }
    const divisor = (ata[col] as number[])[col] as number;
    if (!Number.isFinite(divisor) || divisor === 0) {
      // Singular trend system (degenerate tiny input): fall back to
      // mean-centring, which at least removes the DC level.
      let sum = 0;
      for (let i = 0; i < n; i += 1) {
        sum += values[i] as number;
      }
      const mean = sum / n;
      const centred = new Float64Array(n);
      for (let i = 0; i < n; i += 1) {
        centred[i] = (values[i] as number) - mean;
      }
      return centred;
    }
    for (let r = 0; r < size; r += 1) {
      if (r === col) {
        continue;
      }
      const factor = ((ata[r] as number[])[col] as number) / divisor;
      if (factor === 0) {
        continue;
      }
      for (let c = col; c < size; c += 1) {
        (ata[r] as number[])[c] = (ata[r] as number[])[c] - factor * ((ata[col] as number[])[c] as number);
      }
      atb[r] = (atb[r] as number) - factor * (atb[col] as number);
    }
  }
  const coefficients = atb.map((value, i) => value / ((ata[i] as number[])[i] as number));
  return Float64Array.from(values, (value, i) => {
    const x = basis(i);
    let fitted = 0;
    for (let j = 0; j < size; j += 1) {
      fitted += (coefficients[j] as number) * (x[j] as number);
    }
    return value - fitted;
  });
}

interface DominantFftCandidate {
  period: number;
  /** FFT bin index when the export reports it (element 2), else null. */
  bin: number | null;
}

/**
 * Whether `residuals` still carry variation clearly above rounding
 * noise, relative to the RMS variation of the series they were
 * detrended from (`reference`). A constant series detrends to exact
 * zeros and an exact linear/quadratic/cubic/log-linear trend
 * detrends (in f64) to residuals ~1e-13× the series scale: in both
 * cases there is no seasonal signal left to measure, and running the
 * FFT over the rounding noise would invent a spurious period from
 * whichever bin the noise lands in. The 1e-9 relative threshold sits
 * orders of magnitude above that noise yet far below any seasonal
 * amplitude representable in the input text.
 */
export function hasDetectableVariation(
  residuals: ArrayLike<number>,
  reference: ArrayLike<number>,
): boolean {
  const centredRms = (xs: ArrayLike<number>): number => {
    if (xs.length === 0) {
      return 0;
    }
    let sum = 0;
    for (let i = 0; i < xs.length; i += 1) {
      sum += xs[i] as number;
    }
    const mean = sum / xs.length;
    let squares = 0;
    for (let i = 0; i < xs.length; i += 1) {
      const centred = (xs[i] as number) - mean;
      squares += centred * centred;
    }
    return Math.sqrt(squares / xs.length);
  };
  const residualRms = centredRms(residuals);
  if (!Number.isFinite(residualRms) || residualRms === 0) {
    return false;
  }
  const referenceRms = centredRms(reference);
  if (!Number.isFinite(referenceRms) || referenceRms === 0) {
    // A constant reference detrends to (numerically) constant
    // residuals: whatever tiny variation remains is detrending noise,
    // not a signal.
    return false;
  }
  return residualRms > 1e-9 * referenceRms;
}

function dominantFftCandidate(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
  values: Float64Array,
  reference: ArrayLike<number>,
): DominantFftCandidate | null {
  if (!hasDetectableVariation(values, reference)) {
    return null;
  }
  try {
    const fft = wasm.dominant_fft_series(timestamps, values);
    const period = Math.round(fft[0] as number);
    if (!Number.isFinite(period) || period < 2) {
      return null;
    }
    const power = fft[1] as number;
    if (!Number.isFinite(power) || power <= 0) {
      return null;
    }
    const binRaw = fft[2] as number;
    const bin = Number.isFinite(binRaw) ? Math.round(binRaw) : null;
    return { period, bin };
  } catch {
    // FFT unavailable for this input (work cap, …): no candidate.
    return null;
  }
}

/**
 * Hard ceiling for an estimated seasonal period (observations): a
 * daily yearly cycle. Periods above this are clamped, as is anything
 * the training slice cannot fit two cycles of (`trainCount / 2`).
 * The cadence-aware sub-daily selection never considers a candidate
 * above the ceiling, so a weekly sub-daily cycle is either chosen at
 * its true length or not at all -- never silently truncated into a
 * non-harmonic of the daily cycle.
 */
export const MAX_SEASONAL_PERIOD = 366;

/**
 * Period substituted where an export *requires* a period argument
 * (seasonal decomposition, seasonal-naive, Holt-Winters) but
 * `estimatePeriod` detected none. It is a plumbing fallback only —
 * the UI labels it as such; it is never presented as a detected
 * seasonal period.
 */
export const FALLBACK_SEASONAL_PERIOD = 2;

/**
 * A candidate "looks like trend leakage" when the winning FFT bin is
 * a low trend bin (bin <= 2) or the implied period is implausibly
 * long for the retry heuristic (> 24). The > 24 trigger no longer
 * caps the answer (see `estimatePeriod`): it only decides that a
 * stronger detrend should be tried before trusting the candidate.
 */
function looksLikeTrendLeakage(candidate: DominantFftCandidate): boolean {
  return candidate.period > 24 || (candidate.bin !== null && candidate.bin <= 2);
}

function mostFrequentPeriod(candidates: DominantFftCandidate[]): number | null {
  const counts = new Map<number, number>();
  for (const candidate of candidates) {
    counts.set(candidate.period, (counts.get(candidate.period) ?? 0) + 1);
  }
  let best: number | null = null;
  let bestCount = 0;
  for (const candidate of candidates) {
    const count = counts.get(candidate.period) ?? 0;
    if (count > bestCount) {
      best = candidate.period;
      bestCount = count;
    }
  }
  return best;
}

const DAY_MS = 86_400_000n;

/**
 * Fundamental seasonal period (in observations) of a sub-daily axis:
 * one day divided by the median sample gap (24 for hourly data, 96 for
 * 15-minute data). `null` when the axis is not sub-daily, when its
 * spacing is not regular enough for a cadence to mean anything (fewer
 * than 80% of gaps within 10% of the median), or when the series cannot
 * hold two complete daily cycles.
 *
 * This is the cadence prior the FFT alone lacks: a weather series'
 * periodogram is often won by slow synoptic variation (a period of
 * several days), which would otherwise be clamped to an arbitrary large
 * "season" instead of the physical daily cycle.
 */
export function subDailySeasonalPeriod(
  timestamps: ArrayLike<bigint>,
): number | null {
  if (timestamps.length < 4) {
    return null;
  }
  const gaps: bigint[] = [];
  for (let i = 1; i < timestamps.length; i += 1) {
    gaps.push((timestamps[i] as bigint) - (timestamps[i - 1] as bigint));
  }
  gaps.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const median = gaps[Math.floor(gaps.length / 2)] as bigint;
  if (median <= 0n || median >= DAY_MS) {
    return null;
  }
  const tolerance = Number(median) * 0.1;
  const regular = gaps.filter(
    (gap) => Math.abs(Number(gap) - Number(median)) <= tolerance,
  ).length;
  if (regular < 0.8 * gaps.length) {
    return null;
  }
  const period = Math.round(Number(DAY_MS) / Number(median));
  if (!Number.isFinite(period) || period < 2) {
    return null;
  }
  return timestamps.length >= 2 * period ? period : null;
}

/**
 * BIC of a phase-mean seasonal fit of `values` at `period` (one mean per
 * phase, `period` parameters over `n` points). Lower is better; used to
 * compare cadence-derived candidate periods without letting a long,
 * over-fitting period win merely because it has more free parameters.
 * An exact fit (`SSE = 0`) is the strongest possible evidence for a
 * period and scores `-Infinity` (mirroring the Rust
 * `information_criterion`), never `null`: dropping it would make a
 * perfectly weekly pattern lose to the shorter daily cycle.
 * `null` only when the period cannot be fitted or the SSE is non-finite.
 */
function phaseMeanBic(values: ArrayLike<number>, period: number): number | null {
  const n = values.length;
  if (period < 2 || period > Math.floor(n / 2)) {
    return null;
  }
  const sums = new Float64Array(period);
  const counts = new Uint32Array(period);
  for (let i = 0; i < n; i += 1) {
    const phase = i % period;
    sums[phase] = (sums[phase] as number) + (values[i] as number);
    counts[phase] = (counts[phase] as number) + 1;
  }
  let sse = 0;
  for (let i = 0; i < n; i += 1) {
    const phase = i % period;
    const residual =
      (values[i] as number) - (sums[phase] as number) / (counts[phase] as number);
    sse += residual * residual;
  }
  if (!Number.isFinite(sse)) {
    return null;
  }
  if (sse === 0) {
    return Number.NEGATIVE_INFINITY;
  }
  return n * Math.log(sse / n) + period * Math.log(n);
}

/**
 * Cadence-aware choice among seasonal periods for a sub-daily axis:
 * the daily cycle, its weekly multiple (when the series fits two
 * cycles) and the FFT candidate, scored by [`phaseMeanBic`] on the
 * detrended residuals. Ties keep the earlier (shorter, more
 * fundamental) candidate, and the FFT answer is kept (clamped to
 * `maxPeriod`) when no candidate can be scored.
 *
 * `maxPeriod` is the effective ceiling for the caller (`min` of
 * [`MAX_SEASONAL_PERIOD`] and `trainCount / 2`). Candidates above it
 * are not considered at all: a weekly cycle of 672 on 15-minute data
 * must lose as 672, not win and then be truncated to 366 -- a
 * non-harmonic of the 96-step day.
 */
export function selectSubDailyPeriod(
  residuals: ArrayLike<number>,
  dailyPeriod: number,
  fftPeriod: number,
  maxPeriod = MAX_SEASONAL_PERIOD,
): number {
  const n = residuals.length;
  const ceiling = Math.max(2, Math.min(maxPeriod, Math.floor(n / 2)));
  const candidates: number[] = [];
  const push = (candidate: number): void => {
    if (
      Number.isInteger(candidate) &&
      candidate >= 2 &&
      candidate <= ceiling &&
      !candidates.includes(candidate)
    ) {
      candidates.push(candidate);
    }
  };
  push(dailyPeriod);
  push(7 * dailyPeriod);
  push(fftPeriod);
  let best: { period: number; bic: number } | null = null;
  for (const candidate of candidates) {
    const bic = phaseMeanBic(residuals, candidate);
    if (bic !== null && (best === null || bic < best.bic)) {
      best = { period: candidate, bic };
    }
  }
  return best?.period ?? Math.max(2, Math.min(fftPeriod, ceiling));
}

/**
 * Estimate a seasonal period (in observations) from the dominant FFT
 * bin of the *detrended* series, clamped to a sane range and to what
 * the training slice can fit. On sub-daily axes the FFT answer is
 * re-scored against the daily cadence (see below), so the result is
 * not necessarily the dominant FFT bin.
 *
 * Detrending is load-bearing: the raw FFT of a trend-dominated series
 * (e.g. the bundled AirPassengers / Mauna Loa monthly fixtures, whose
 * period is 12) is won by bin 1 — the trend leakage — giving period
 * `n`, which then clamps to a wrong 24. Removing a linear trend in
 * observation index first surfaces the true seasonal bin (12 for
 * both fixtures). Differencing is NOT used: for AirPassengers it
 * shifts power to the 6-sample harmonic.
 *
 * If the linearly-detrended spectrum is still won by a trend bin,
 * stronger detrends are retried in turn — quadratic, then cubic (a
 * cubic trend defeats both linear and quadratic detrending: real-WASM
 * probe of `100 + 0.0008*i^3 + 15*sin(2*pi*i/12)` reported a wrong
 * period 24 before the cubic retry existed), then a linear detrend
 * of log(values) for strictly positive series (an exponential trend
 * is linear in log space). The first non-leakage candidate wins. If
 * every detrend still looks like leakage, the most frequent
 * candidate period across detrends is kept — this is what lets a
 * genuine long period (e.g. 52 for weekly data, whose every detrend
 * agrees on 52) survive instead of being clamped to 24.
 *
 * Sub-daily axes add a cadence prior (see `subDailySeasonalPeriod`):
 * the periodogram of hourly weather, for instance, is won by
 * multi-day synoptic variation, so the raw FFT answer is a long,
 * meaningless "season". The daily cycle, its weekly multiple and the
 * FFT answer are therefore re-scored by BIC of their phase-mean fits
 * (`selectSubDailyPeriod`), which prefers the fundamental daily cycle
 * unless a longer one explains substantially more.
 *
 * Returns `null` — no seasonal period was detected — when fewer than
 * three samples are available, when a detrend explains the series
 * essentially exactly so no variation remains to measure (a constant,
 * linear, quadratic, cubic or log-linear series: earlier versions of
 * this helper fell back to an invented period of 12, and the FFT over
 * f64 rounding residuals invents one too; both are spurious), or when
 * the FFT export itself is unavailable for this input. Callers that
 * must pass a period to an export substitute
 * `FALLBACK_SEASONAL_PERIOD` and label it as a fallback.
 */
export function estimatePeriod(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
  values: Float64Array,
  trainCount: number,
): number | null {
  if (values.length < 3) {
    return null;
  }
  const maxFeasible = Math.max(2, Math.floor(trainCount / 2));
  const linear = dominantFftCandidate(
    wasm,
    timestamps,
    detrendByIndex(values, 1),
    values,
  );
  if (linear === null) {
    // The FFT can be unavailable (work cap) while the cadence still
    // names a real daily cycle: keep that prior when the detrended
    // series has variation to explain, but never invent a period for a
    // constant or exact-trend series.
    const daily = subDailySeasonalPeriod(timestamps);
    if (
      daily !== null &&
      hasDetectableVariation(detrendByIndex(values, 1), values)
    ) {
      return Math.min(daily, MAX_SEASONAL_PERIOD, maxFeasible);
    }
    return null;
  }
  let period = linear.period;
  if (looksLikeTrendLeakage(linear) && values.length >= 8) {
    const candidates: DominantFftCandidate[] = [linear];
    const retries: { residuals: Float64Array; reference: ArrayLike<number> }[] = [
      { residuals: detrendByIndex(values, 2), reference: values },
    ];
    if (values.length >= 10) {
      retries.push({ residuals: detrendByIndex(values, 3), reference: values });
    }
    if ([...values].every((value) => Number.isFinite(value) && value > 0)) {
      const logs = Float64Array.from(values, (value) => Math.log(value));
      retries.push({ residuals: detrendByIndex(logs, 1), reference: logs });
    }
    let accepted: DominantFftCandidate | null = null;
    for (const retry of retries) {
      if (!hasDetectableVariation(retry.residuals, retry.reference)) {
        // This detrend explains the series essentially exactly: there
        // is no seasonal signal, whatever earlier (leakage-won)
        // candidates suggested.
        return null;
      }
      const candidate = dominantFftCandidate(
        wasm,
        timestamps,
        retry.residuals,
        retry.reference,
      );
      if (candidate === null) {
        continue;
      }
      candidates.push(candidate);
      if (!looksLikeTrendLeakage(candidate)) {
        accepted = candidate;
        break;
      }
    }
    period =
      accepted !== null
        ? accepted.period
        : (mostFrequentPeriod(candidates) ?? linear.period);
  }
  const dailyPeriod = subDailySeasonalPeriod(timestamps);
  if (dailyPeriod !== null) {
    period = selectSubDailyPeriod(
      detrendByIndex(values, 1),
      dailyPeriod,
      period,
      Math.min(MAX_SEASONAL_PERIOD, maxFeasible),
    );
  }
  period = Math.max(2, Math.min(period, MAX_SEASONAL_PERIOD));
  return Math.min(period, maxFeasible);
}

export function forecastTrainCount(n: number): number {
  return Math.max(1, Math.floor(n * 0.8));
}

/**
 * Cap on the beyond-the-end future segment (observation steps).
 * Bounds WASM forecast-loop work and chart/table size on very long
 * series while leaving a clearly visible extension on ordinary ones.
 */
export const MAX_FUTURE_FORECAST_STEPS = 500;

/**
 * Number of forecast steps drawn *beyond* the last observed sample:
 * the same 20% proportion as the held-out tail
 * (`ceil(n / 5)`, at least 1 so a forecast always extends past the
 * end of the given series, at most `MAX_FUTURE_FORECAST_STEPS`).
 * Regression: the held-out horizon used to be capped at 48 steps on
 * top of an 80% training slice, so on any series with more than 240
 * samples the drawn forecast stopped well before the end of the
 * series it was supposed to predict, and on every series it stopped
 * exactly at — never beyond — the last observation.
 */
export function futureForecastHorizon(n: number): number {
  const steps = Math.ceil(n / 5);
  if (!Number.isFinite(steps) || steps < 1) {
    return 1;
  }
  return Math.min(MAX_FUTURE_FORECAST_STEPS, steps);
}

/**
 * Timestamps for the `futureCount` observation steps beyond the last
 * observed timestamp, at the median observed gap (falling back to
 * the last observed gap, then 1ms, when the median is 0). These are
 * axis positions for the beyond-the-end forecast segment only: the
 * model steps are observation steps, and on an irregular axis the
 * extrapolated positions are the median-gap grid, labelled as such
 * wherever they are drawn.
 */
export function extrapolatedFutureTimestamps(
  timestamps: readonly bigint[],
  futureCount: number,
): bigint[] {
  if (futureCount <= 0 || timestamps.length === 0) {
    return [];
  }
  const last = timestamps[timestamps.length - 1] as bigint;
  const median = medianGapMs(timestamps);
  const lastGap =
    timestamps.length >= 2
      ? last - (timestamps[timestamps.length - 2] as bigint)
      : 0n;
  const step = median > 0n ? median : lastGap > 0n ? lastGap : 1n;
  return Array.from({ length: futureCount }, (_, i) => last + BigInt(i + 1) * step);
}

/**
 * One-step-ahead SES fitted path at the SSE-optimal smoothing
 * parameter, under exactly the Rust export's recursion
 * (`src/forecast.rs` `ses_core`/`ses_sse`): the level before the
 * first observation is `y_0`, the fitted value at `t` is the level
 * before `t`, and the level then moves `alpha` of the way to `y_t`;
 * SSE is over `t = 1..n-1`. The flat WASM layout returns only
 * `[forecasts, mae, rmse, mape]` — there is no fitted-values slot —
 * so the page computes this path itself, with a deterministic
 * coarse-grid + golden-section search over the same 1-D SSE
 * objective the WASM optimiser minimises. Returns the fitted values
 * (`fitted[t]` for every `t`, including `t = 0`), the `alpha` used,
 * and the final `level` (the constant multi-step forecast).
 *
 * This exists because a multi-step SES forecast is constant by
 * definition: drawn alone it reads as a broken straight line, when
 * in fact the model's varying output is this smoothed one-step
 * path. Plotting the two together (and labelling the flat segment
 * as the level) is the fix, not altering SES mathematics.
 */
export function sesOneStepFitted(values: readonly number[]): {
  alpha: number;
  values: number[];
  level: number;
} {
  const n = values.length;
  if (n < 2) {
    throw new Error(
      `SES fitted path needs at least 2 samples (got ${n})`,
    );
  }
  for (let i = 0; i < n; i += 1) {
    if (!Number.isFinite(values[i] as number)) {
      throw new Error(`non-finite value at index ${i} cannot be SES-fitted`);
    }
  }
  const sseAt = (alpha: number): number => {
    let level = values[0] as number;
    let total = 0;
    for (let t = 0; t < n; t += 1) {
      const value = values[t] as number;
      if (t > 0) {
        const error = value - level;
        total += error * error;
        if (!Number.isFinite(total)) {
          return Number.POSITIVE_INFINITY;
        }
      }
      level += alpha * (value - level);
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
  const alpha = (lo + hi) / 2;
  // Keep the refined alpha only when it actually beats the grid
  // winner (a boundary optimum, e.g. alpha -> 1 on a ramp, refines
  // to the bracket edge either way; this guard keeps a flat or
  // degenerate bracket from drifting to a worse value).
  if (!(sseAt(alpha) <= bestSse)) {
    // Fall through with the grid winner.
    const fittedFallback: number[] = [];
    let level = values[0] as number;
    for (let t = 0; t < n; t += 1) {
      fittedFallback.push(level);
      level += bestAlpha * ((values[t] as number) - level);
    }
    return { alpha: bestAlpha, values: fittedFallback, level };
  }
  const fitted: number[] = [];
  let level = values[0] as number;
  for (let t = 0; t < n; t += 1) {
    fitted.push(level);
    level += alpha * ((values[t] as number) - level);
  }
  return { alpha, values: fitted, level };
}

/** Preferred ADF lag length (regression "c") when the sample allows it. */
export const ADF_PREFERRED_LAG = 4;

/**
 * Deterministic columns an ADF regression adds (statsmodels
 * `regression`: `"c"` = constant, `"ct"` = constant + trend,
 * `"ctt"` = constant + trend + trend², `"n"` = none). The lag domain
 * shrinks by one observation per column.
 */
function adfDeterministicCount(regression: string): number {
  return regression === "ct" ? 2 : regression === "ctt" ? 3 : regression === "n" ? 0 : 1;
}

/**
 * Largest valid ADF lag for `n` samples under `regression` (the full
 * WASM/statsmodels domain, no preferred-lag cap).
 *
 * Two constraints bound the lag:
 * - the statsmodels/WASM domain `lag <= floor(n/2) - ntrend - 1`
 *   (`ntrend` deterministic columns, see `adfDeterministicCount`);
 * - the regression itself needs observations (`n - lag - 1`) to
 *   *exceed* parameters (`lag + 1 + ntrend`), i.e.
 *   `lag <= floor((n - ntrend - 3) / 2)`.
 *
 * They are not the same bound: with `ntrend == 0` and even `n` the
 * observation requirement is one lag tighter (at n=4, regression "n",
 * the domain allows lag 1 but it leaves observations == parameters,
 * which the export rejects with [INSUFFICIENT_OBSERVATIONS]; lag 0
 * succeeds). When even lag 0 is outside the domain this throws a clear
 * message the caller's error section can show instead of passing a
 * doomed parameter.
 */
export function adfMaxLagForLength(n: number, regression = "c"): number {
  const ntrend = adfDeterministicCount(regression);
  const domainBound = Math.floor(n / 2) - ntrend - 1;
  const observationBound = Math.floor((n - ntrend - 3) / 2);
  const maxAllowed = Math.min(domainBound, observationBound);
  if (maxAllowed < 0) {
    const minSamples = Math.max(2 * (ntrend + 1), ntrend + 3);
    throw new Error(
      `ADF (regression "${regression}") needs at least ${minSamples} samples ` +
        `(even lag 0 is outside the valid lag domain for n=${n})`,
    );
  }
  return maxAllowed;
}

/**
 * Preferred ADF lag for `n` samples under `regression`: the largest
 * valid lag capped at `ADF_PREFERRED_LAG`.
 *
 * The old site formula `min(4, n - 3)` ignored the `n/2` domain: at
 * n=8 (the bundled calendar fixture, and any small dropped CSV) it
 * passed lag 4 and the export rejected it with `[LAG_TOO_LARGE]`,
 * even though lag 2 is perfectly valid. It also assumed regression
 * `"c"`: `"ct"`/`"ctt"` have a smaller domain, so at n=8 they were
 * passed lag 2 and failed with `[LAG_TOO_LARGE]` even though lag 1
 * (ct) or lag 0 (ctt) is valid. Explicit user lags are not capped at
 * the preferred lag (see `adfMaxLagForLength` and `runAdfTest`).
 */
export function adfLagForLength(n: number, regression = "c"): number {
  return Math.min(ADF_PREFERRED_LAG, adfMaxLagForLength(n, regression));
}

export interface AdfOutcome {
  /** Lag actually used (may be below the largest valid lag, see below). */
  lag: number;
  values: number[];
}

/** Explicit ADF inputs; every field defaults to the page's original call. */
export interface AdfOptions {
  /**
   * Requested lag, a non-negative integer. A positive value is honoured
   * up to the series' valid domain (`adfMaxLagForLength`); 0/undefined
   * keeps the preferred lag (`adfLagForLength`). Fractions are rejected
   * rather than truncated: the export takes a `u32`, so 1.9 would silently
   * fit lag 1 and 0.5 would silently fall back to the preferred lag.
   */
  maxLag?: number;
  /** `"c"` (default), `"ct"`, `"ctt"` or `"n"`. */
  regression?: string;
  /** `""` (default, explicit lag) or `"AIC"`/`"BIC"`/`"t-stat"`. */
  autolag?: string;
}

/**
 * Run the ADF test at the requested lag (the preferred lag by default),
 * falling back to smaller lags when the regression design itself is
 * degenerate at that lag.
 *
 * Being inside the lag *domain* is not enough on small/deterministic
 * series: at the preferred lag the lagged-difference columns can be
 * collinear with the constant (`[SINGULAR_DESIGN]`) or the fit exact
 * (`[ZERO_RESIDUAL_VARIANCE]`) even though a smaller lag fits fine —
 * e.g. `3,5.6,7.2,5.1,...` at n=8 fails at lag 2 (zero residual) but
 * succeeds at lag 1, and a pure sinusoid at n=144 fails at lag 4 but
 * succeeds at lag 3 (both verified against the real WASM build).
 * Only those two design-degeneracy codes trigger the fallback; any
 * other error (constant series, too few samples, …) is rethrown at
 * once. The lag actually used is returned so callers label it — a
 * smaller lag is a different (still valid) ADF regression, never a
 * silent substitution. When every lag down to 0 is degenerate (an
 * exact arithmetic progression is the classic case), the lag-0 error
 * propagates as the section's caught error.
 */
export function runAdfTest(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
  values: Float64Array,
  options: AdfOptions = {},
): AdfOutcome {
  const regression = options.regression ?? "c";
  const autolag = options.autolag ?? "";
  const requestedLag = options.maxLag ?? 0;
  // The export takes max_lag as u32. Validate instead of truncating: a
  // fractional input would otherwise silently fit a different lag than
  // requested (1.9 becomes 1, and 0.5 falls back to the preferred lag).
  if (!Number.isInteger(requestedLag) || requestedLag < 0) {
    throw new Error(
      `ADF maxLag must be an integer >= 0 (got ${requestedLag})`,
    );
  }
  // The lag domain depends on the deterministic columns of the chosen
  // regression (ct/ctt allow fewer lags than c), so cap with it. An
  // explicit request is honoured across the whole domain: capping it at
  // the preferred lag silently ignored every larger (but valid) input.
  // Only an unset/zero request falls back to the preferred lag.
  const maxValidLag = adfMaxLagForLength(values.length, regression);
  const startLag =
    requestedLag > 0
      ? Math.min(requestedLag, maxValidLag)
      : adfLagForLength(values.length, regression);
  if (autolag !== "") {
    // Autolag searches the lag itself up to the same valid cap the
    // explicit path uses (the export validates max_lag against n).
    const raw = wasm.augmented_dickey_fuller_series(
      timestamps,
      values,
      startLag,
      regression,
      autolag,
      [],
      0,
    );
    const usedLag = raw[5];
    return {
      lag: Number.isFinite(usedLag) ? (usedLag as number) : startLag,
      values: [...raw],
    };
  }
  for (let lag = startLag; lag >= 0; lag -= 1) {
    try {
      const raw = wasm.augmented_dickey_fuller_series(
        timestamps,
        values,
        lag,
        regression,
        "",
        [],
        0,
      );
      return { lag, values: [...raw] };
    } catch (error) {
      const code = extractErrorCode(errorMessage(error));
      const degenerate = code === "SINGULAR_DESIGN" || code === "ZERO_RESIDUAL_VARIANCE";
      if (!degenerate || lag === 0) {
        throw error;
      }
    }
  }
  // Unreachable: the loop returns or throws at lag 0.
  throw new Error("ADF lag search exhausted");
}

/** Widest lag matrix the page ever asks for (lags 1..12 by default). */
export const MAX_FEATURE_LAG = 12;

/**
 * WASM mutual-info work budget, mirrored from
 * `MAX_MUTUAL_INFO_PAIR_VISITS` in `src/limits.rs`: one
 * `feature_selection_series(..., "mutual_info")` call may visit at
 * most this many pairs, i.e. `rows * rows * n_features` where
 * `rows = n - maxLag` and `n_features = maxLag`. Keep the two in
 * sync — the boundary tests in pipeline.test.ts pin the arithmetic
 * at both edges of the range.
 */
export const MAX_MUTUAL_INFO_PAIR_VISITS = 40_000_000;

/** Pair visits one mutual-info call on `n` samples at width `maxLag` costs. */
export function mutualInfoPairVisits(n: number, maxLag: number): number {
  const rows = n - maxLag;
  return rows > 0 && maxLag > 0 ? rows * rows * maxLag : Number.POSITIVE_INFINITY;
}

/**
 * Largest lag-matrix width for feature selection on `n` samples.
 *
 * `feature_selection_series` needs at least 3 target rows (4 for
 * `"mutual_info"`), and the lag matrix has `n - maxLag` rows. The old
 * site formula `min(12, n - 2)` always left exactly 2 rows, so every
 * dataset with fewer than 15 samples failed with
 * `[INSUFFICIENT_SAMPLES]` — including the bundled n=8 fixture.
 * Choosing `maxLag <= n - requiredRows` keeps the widest matrix that
 * still leaves a valid number of rows. Below `requiredRows + 1`
 * samples no valid width exists, so this throws a clear message.
 *
 * For `"mutual_info"` the width is additionally capped by the WASM
 * work budget: the widest width whose `rows^2 * maxLag` pair visits
 * fit `MAX_MUTUAL_INFO_PAIR_VISITS` wins. Without this cap a call at
 * the old auto threshold (n=2000, width 12, 1988 rows) needed
 * 47,425,728 visits and was *guaranteed* `[TOO_MUCH_WORK]` — the top
 * of the auto range could never succeed at full width. Shrinking
 * the width (labelled via the returned `maxLag`) keeps the call
 * runnable; only when even width 1 busts the budget (n >= 6326 at
 * the current budget) is there no valid width, and this throws a
 * message naming the budget instead of a doomed WASM call.
 */
export function featureMaxLagForLength(n: number, method: string): number {
  const isMutualInfo = method.trim() === "mutual_info";
  const requiredRows = isMutualInfo ? 4 : 3;
  let maxLag = Math.min(MAX_FEATURE_LAG, n - requiredRows);
  if (maxLag < 1) {
    throw new Error(
      `feature selection (${method}) needs at least ${requiredRows + 1} samples so the lag matrix keeps ${requiredRows} target rows (got ${n})`,
    );
  }
  if (isMutualInfo) {
    while (maxLag >= 1 && mutualInfoPairVisits(n, maxLag) > MAX_MUTUAL_INFO_PAIR_VISITS) {
      maxLag -= 1;
    }
    if (maxLag < 1) {
      throw new Error(
        `feature selection (mutual_info) needs a series small enough for its work budget ` +
          `(${MAX_MUTUAL_INFO_PAIR_VISITS} pair visits = rows^2 x lags; even 1 lag exceeds it for ${n} samples) — split or downsample the series first`,
      );
    }
  }
  return maxLag;
}

/**
 * AR order for a training slice of `trainCount` samples, capped at 3.
 *
 * AR(p) by conditional OLS needs more regression observations
 * (`trainCount - p`) than parameters (`p + 1`), i.e.
 * `p <= floor((trainCount - 2) / 2)`. Hard-coding p=3 therefore
 * rejects every training slice shorter than 8 samples; shrinking p
 * keeps small datasets forecastable. Other models have no such order.
 */
export function arOrderForTrainCount(trainCount: number): number {
  const order = Math.min(3, Math.floor((trainCount - 2) / 2));
  if (order < 1) {
    throw new Error(
      `AR needs a training slice of at least 4 samples (got ${trainCount})`,
    );
  }
  return order;
}

/**
 * Forecast at orders `maxOrder, maxOrder-1, ..., 1`, falling back only
 * on `[SINGULAR_DESIGN]`. On perfectly periodic/trending training
 * slices the lag columns of a higher-order AR are exact linear
 * combinations of each other (an alternating 40/60 series is singular
 * at p=2 and p=3 but fits exactly at p=1; a linear trend is likewise
 * singular above p=1), so the largest valid-by-count order can be
 * unfittable while a smaller order is a perfectly legitimate AR model.
 * The order actually used is returned for labelling; any other error
 * propagates unchanged.
 *
 * Shared by every AR-shaped export in the picker (`ar`, `ar-exog`,
 * `ar-direct`) so the fallback cannot apply to only one of them.
 */
export function forecastWithOrderFallback(
  maxOrder: number,
  fit: (order: number) => Float64Array,
): { order: number; raw: Float64Array } {
  for (let order = maxOrder; order >= 1; order -= 1) {
    try {
      return { order, raw: fit(order) };
    } catch (error) {
      const code = extractErrorCode(errorMessage(error));
      if (code !== "SINGULAR_DESIGN" || order === 1) {
        throw error;
      }
    }
  }
  // Unreachable: the loop returns or throws at order 1.
  throw new Error("AR order search exhausted");
}

/**
 * `ar_forecast_series` with the shared singular-design order fallback
 * (see `forecastWithOrderFallback`).
 */
export function arForecastWithFallback(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
  values: Float64Array,
  maxOrder: number,
  horizon: number,
): { order: number; raw: Float64Array } {
  return forecastWithOrderFallback(maxOrder, (order) =>
    wasm.ar_forecast_series(timestamps, values, order, horizon),
  );
}

/**
 * Display label for a forecast model. AR-shaped models report the
 * order actually fitted (after the singular-design fallback), never
 * the attempted maximum.
 */
function forecastModelLabel(
  model: ForecastModelKey,
  fittedOrder: number | null,
): string {
  if (fittedOrder === null) {
    return FORECAST_MODEL_LABELS[model];
  }
  switch (model) {
    case "ar":
      return `AR(${fittedOrder}) by OLS`;
    case "ar-exog":
      return `AR(${fittedOrder}) with exogenous support`;
    case "ar-direct":
      return `Direct AR(${fittedOrder})`;
    default:
      return FORECAST_MODEL_LABELS[model];
  }
}

/**
 * Exogenous regressors for a forecast model call, aligned to the
 * series it is fitted on.
 *
 * `exog` is the flat row-major `n x nExog` training matrix (one row per
 * observed sample, same convention as the WASM ARIMA/AR-exog exports),
 * and `futureExog` is the flat row-major `futureSteps x nExog` matrix
 * beyond the last observed sample. `runForecastModel` slices both for
 * the held-out fit (training rows, then the observed held-out rows as
 * its future exog) and for the full-series refit (all rows, then the
 * supplied future rows), so one context serves both fits.
 *
 * External features come from the CSV columns; calendar features are
 * generated from the timestamps (including future ones) with
 * `calendar_sine_series`. Future external values are required whenever
 * `nExog > 0` for the beyond-the-end segment: there is no silent
 * fallback to a univariate model.
 */
export interface ForecastExogContext {
  exog: Float64Array;
  futureExog: Float64Array;
  nExog: number;
}

/**
 * Fit one forecast model on the training slice, score it on the
 * *whole* held-out tail, and extend the prediction past the end of
 * the series.
 *
 * Held-out segment: one training-slice fit forecasting
 * `testLength` steps — every held-out sample, with no cap. (The old
 * `min(testLength, 48)` cap stopped the drawn forecast mid-series
 * on any upload with more than 240 samples.)
 *
 * Future segment: the same model specification refitted on *all*
 * samples (the seasonal `period`, and for AR the order the training
 * fit settled on, are kept; smoothing parameters/coefficients are
 * re-estimated by the export on the full series), forecasting
 * `futureForecastHorizon(n)` steps beyond the last observed sample.
 * If that refit cannot run on the full series — a work budget the
 * longer slice busts, a non-positive tail value for Holt-Winters
 * multiplicative, … — the future segment falls back to the tail of
 * the training-origin forecast (the training fit is therefore asked
 * for `testLength + futureSteps` steps in one call) and
 * `futureRefitOnAllSamples` says so. The held-out segment and its
 * score are identical either way: held-out values never enter the
 * scoring fit, and the refit starts only after scoring is defined.
 *
 * SES additionally carries its one-step fitted path over the
 * training slice (`sesFitted`, see `sesOneStepFitted`): the
 * multi-step SES segment is the constant final level by definition,
 * and the fitted path is the varying part a straight-line-only
 * chart was missing.
 *
 * `period` is the *detected* seasonal period in observations, or
 * `null` when none was detected. Exports that require a period
 * argument (seasonal-naive, Holt-Winters, theta, ETS) receive
 * `FALLBACK_SEASONAL_PERIOD` for `null`; ARIMA only takes its
 * seasonal form for an actually detected period, so the plumbing
 * fallback never silently becomes an ARIMA season (a fallback of 2
 * with seasonal differencing would otherwise be indistinguishable
 * from real seasonality).
 *
 * Every model in `FORECAST_MODEL_KEYS` dispatches here (see
 * `FORECAST_MODEL_EXPORTS`): the ETS and unobserved-components exports
 * return forecasts plus intervals/criteria instead of the shared
 * `[forecasts, mae, rmse, mape]` tail, so `trainMetrics` is null for
 * them; the held-out score is still computed against their forecasts.
 */
export function runForecastModel(
  wasm: TimeSeriesWasm,
  model: ForecastModelKey,
  timestamps: BigInt64Array,
  values: Float64Array,
  period: number | null,
  exogContext?: ForecastExogContext,
  forecastOptions?: {
    /**
     * Beyond-the-end steps drawn by the future refit. Defaults to
     * `futureForecastHorizon(values.length)`; the multivariate pipeline
     * passes its configured horizon so the exogenous rows it supplies
     * and the steps requested stay aligned.
     */
    futureSteps?: number;
    /**
     * Request prediction intervals (`alpha = 0.05` on the exports that
     * take an alpha, and the interval block of the exports that always
     * return one). Defaults to false to keep every existing call's flat
     * layout unchanged.
     */
    intervals?: boolean;
  },
): ForecastOutcome {
  const trainCount = forecastTrainCount(values.length);
  const testLength = values.length - trainCount;
  if (trainCount < 4 || testLength < 1) {
    throw new Error(
      `dataset has ${values.length} samples; the 80/20 time split needs at least 5 (got train ${trainCount}, test ${testLength})`,
    );
  }
  // Exogenous regressors: the context holds every observed row plus the
  // beyond-the-end rows, so a fit on `m` rows with horizon `h` uses rows
  // 0..m as its training exog and rows m..m+h as its future exog. That
  // is exactly the held-out fit (m = trainCount, h = test + future) and
  // the full refit (m = n, h = future), without the caller having to
  // slice twice. nExog = 0 keeps the univariate call shape unchanged.
  const nExog = exogContext?.nExog ?? 0;
  const combinedExog =
    exogContext !== undefined && nExog > 0
      ? Float64Array.from([...exogContext.exog, ...exogContext.futureExog])
      : new Float64Array(0);
  const exogRows = (startRow: number, rowCount: number): Float64Array => {
    if (nExog === 0) {
      return new Float64Array(0);
    }
    const begin = startRow * nExog;
    const end = begin + rowCount * nExog;
    if (end > combinedExog.length) {
      throw new Error(
        `exogenous regressors are misaligned: need rows ${startRow}..${startRow + rowCount - 1} ` +
          `(${rowCount} x ${nExog}) but only ${combinedExog.length / nExog} rows are available`,
      );
    }
    return combinedExog.slice(begin, end);
  };
  // Exports that require a period argument still get the labelled
  // plumbing fallback; the seasonal decision below never does.
  const seasonalPeriod = period ?? FALLBACK_SEASONAL_PERIOD;
  const horizon = testLength;
  const configuredFutureSteps = forecastOptions?.futureSteps;
  if (
    configuredFutureSteps !== undefined &&
    (!Number.isFinite(configuredFutureSteps) ||
      !Number.isInteger(configuredFutureSteps) ||
      configuredFutureSteps < 1)
  ) {
    throw new Error(
      `future forecast steps must be a positive integer (got ${String(configuredFutureSteps)})`,
    );
  }
  const futureSteps = configuredFutureSteps ?? futureForecastHorizon(values.length);
  const trainTimestamps = timestamps.slice(0, trainCount);
  const trainValues = values.slice(0, trainCount);
  let fittedOrder: number | null = null;
  // Set when ARIMA runs with exogenous regressors and therefore uses the
  // non-seasonal ARIMAX form even though a seasonal period was detected
  // (labelled on the outcome; see the ARIMA case).
  let arimaNonseasonalWithExog = false;
  const needsArOrder =
    model === "ar" || model === "ar-exog" || model === "ar-direct";
  // ETS and unobserved components return no shared training metrics:
  // [forecasts, lower, upper, criteria/parameters...] instead of
  // [forecasts, mae, rmse, mape].
  const hasTrainingMetrics =
    model !== "ets" && model !== "unobserved-components";
  // ARIMA appends aic, bic, p, q, P, Q after the metrics (no intervals
  // are requested below, alpha = 0).
  const trailingCount = model === "arima" ? 6 : 0;
  // ARIMA's seasonal form needs enough cycles to estimate, and only a
  // *detected* period counts as a season: `period` is null when
  // estimatePeriod found none, and the FALLBACK_SEASONAL_PERIOD
  // plumbing value must not turn that into a seasonal ARIMA. The
  // decision is made once from the training slice (the fit that is
  // scored) and reused by the future refit: deciding per fit length
  // let the held-out and future segments silently use different
  // specifications when the series sat near the threshold.
  const arimaSeasonal =
    period !== null && period >= 2 && trainCount > 2 * period + 4;
  // Holt has no seasonal state of its own. Damping bounds the trend
  // extrapolation, and deseasonalising at the detected period (when the
  // training slice can hold two cycles) keeps a seasonal series from
  // turning into a steep monotone forecast. Both decisions are made from
  // the training slice and shared by the held-out fit and future refit.
  const holtSeasonal =
    period !== null && period >= 2 && trainCount >= 2 * period;
  // 0 keeps the historical flat layout for the exports that take an
  // interval significance; the overlay path opts in to 95% bounds.
  const intervalAlpha = forecastOptions?.intervals ? 0.05 : 0;
  const makeFit = (
    fitTimestamps: BigInt64Array,
    fitHorizon: number,
    arMaxOrder: number,
    recordOrder: boolean,
  ) => (vals: Float64Array): Float64Array => {
    const fitRows = fitTimestamps.length;
    const fitExog = exogRows(0, fitRows);
    const fitFutureExog = exogRows(fitRows, fitHorizon);
    switch (model) {
      case "holt-winters-additive":
        return wasm.holt_winters_forecast_series(fitTimestamps, vals, seasonalPeriod, fitHorizon, "additive");
      case "holt-winters-multiplicative":
        return wasm.holt_winters_forecast_series(fitTimestamps, vals, seasonalPeriod, fitHorizon, "multiplicative");
      case "seasonal-naive":
        return wasm.seasonal_naive_forecast_series(fitTimestamps, vals, seasonalPeriod, fitHorizon);
      case "ar": {
        const fitted = arForecastWithFallback(
          wasm,
          fitTimestamps,
          vals,
          arMaxOrder,
          fitHorizon,
        );
        if (recordOrder) {
          fittedOrder = fitted.order;
        }
        return fitted.raw;
      }
      case "ses":
        return wasm.simple_exponential_smoothing_forecast_series(fitTimestamps, vals, fitHorizon);
      case "holt":
        // The damped/preprocessed variant, not the legacy undamped export:
        // an undamped trend on a seasonal series diverges over the held-out
        // horizon (weather reached -43 °C with held-out RMSE ~27). When a
        // period was detected the pipeline re-adds the seasonal component
        // to the forecasts, so the model stays valid for that period.
        return wasm.holt_forecast_options_series(
          fitTimestamps,
          vals,
          fitHorizon,
          true,
          "",
          0,
          "",
          false,
          holtSeasonal,
          holtSeasonal ? (period as number) : 0,
        );
      case "theta":
        return wasm.theta_forecast_series(fitTimestamps, vals, seasonalPeriod, fitHorizon, true);
      case "ets":
        return wasm.ets_forecast_series(fitTimestamps, vals, seasonalPeriod, fitHorizon, "", 0);
      case "arima": {
        // Never the degenerate ARIMA(0,1,1): its multi-step forecast is the
        // last level plus one MA shock, repeated for every step (a flat line
        // by construction). The airline form (0,1,1)(0,1,1,s) follows the
        // seasonal pattern on seasonal data; ARIMA(1,1,1) gives the
        // non-seasonal case a decaying ARMA path instead of a constant.
        // Seasonal differencing needs enough cycles, so fall back to the
        // non-seasonal form (an explicit, labelled choice) on short series;
        // `arimaSeasonal` is shared by the held-out fit and the future refit
        // so the specification cannot change between them. The period argument
        // is the detected period (0 when none): with no seasonal terms it is
        // unused, and passing the plumbing fallback here would blur which
        // period was actually believed.
        // With exogenous regressors the seasonal airline form is both
        // redundant (the exog calendar terms already carry the season) and
        // numerically fragile on long sub-daily series: its state-space
        // sums overflowed to [NON_FINITE_RESULT] on the 744-row hourly
        // weather fixture. Use the non-seasonal ARIMAX(1,1,1) form whenever
        // exog is present, and label that choice on the outcome; the
        // univariate case keeps the seasonal form exactly as before.
        const seasonalForFit = arimaSeasonal && nExog === 0;
        arimaNonseasonalWithExog = arimaSeasonal && nExog > 0;
        return wasm.arima_forecast_series(
          fitTimestamps,
          vals,
          seasonalForFit ? 0 : 1,
          1,
          1,
          0,
          seasonalForFit ? 1 : 0,
          seasonalForFit ? 1 : 0,
          period ?? 0,
          fitHorizon,
          "",
          0,
          fitExog,
          fitFutureExog,
          nExog,
          intervalAlpha,
        );
      }
      case "ar-exog": {
        const fitted = forecastWithOrderFallback(arMaxOrder, (order) =>
          wasm.ar_exog_forecast_series(
            fitTimestamps,
            vals,
            order,
            fitHorizon,
            fitExog,
            nExog,
            fitFutureExog,
            intervalAlpha,
          ),
        );
        if (recordOrder) {
          fittedOrder = fitted.order;
        }
        return fitted.raw;
      }
      case "ar-direct": {
        const fitted = forecastWithOrderFallback(arMaxOrder, (order) =>
          wasm.ar_direct_forecast_series(
            fitTimestamps,
            vals,
            order,
            fitHorizon,
            fitExog,
            nExog,
            fitFutureExog,
            intervalAlpha,
          ),
        );
        if (recordOrder) {
          fittedOrder = fitted.order;
        }
        return fitted.raw;
      }
      case "unobserved-components":
        return wasm.unobserved_components_forecast_series(
          fitTimestamps,
          vals,
          "local level",
          0,
          false,
          0,
          fitHorizon,
          0,
        );
      default:
        throw new Error(`unknown forecast model "${String(model)}"`);
    }
  };
  const fitForecast = (
    fit: (vals: Float64Array) => Float64Array,
    vals: Float64Array,
    steps: number,
  ): {
    forecasts: number[];
    lower: number[] | null;
    upper: number[] | null;
    mae: number | null;
    rmse: number | null;
    mape: number | null;
    shiftedBy: number | null;
  } => {
    if (!hasTrainingMetrics) {
      const all = [...fit(vals)];
      if (all.length < steps) {
        throw new Error(
          `forecast export returned ${all.length} values for horizon ${steps}`,
        );
      }
      // ETS/UC always append lower/upper after the forecasts
      // ([forecasts, lower, upper, criteria...]); keep them only when
      // the caller asked for intervals.
      return {
        forecasts: all.slice(0, steps),
        lower: forecastOptions?.intervals ? all.slice(steps, 2 * steps) : null,
        upper: forecastOptions?.intervals ? all.slice(2 * steps, 3 * steps) : null,
        mae: null,
        rmse: null,
        mape: null,
        shiftedBy: null,
      };
    }
    // A zero actual in the fitted window fails the whole WASM call
    // ([ZERO_ACTUAL_VALUE], MAPE undefined) — recover additive-capable
    // models via the exact constant-shift retry; multiplicative keeps
    // its [NON_POSITIVE_VALUE] error (see the helper's documentation).
    const flat = callForecastWithZeroActualShift(
      fit,
      vals,
      steps,
      trailingCount,
    );
    return {
      forecasts: flat.forecasts,
      lower: flat.lower,
      upper: flat.upper,
      mae: flat.mae,
      rmse: flat.rmse,
      mape: flat.mape,
      shiftedBy: flat.shiftedBy,
    };
  };
  const trainFit = makeFit(
    trainTimestamps,
    horizon + futureSteps,
    needsArOrder ? arOrderForTrainCount(trainCount) : 0,
    true,
  );
  const flat = fitForecast(trainFit, trainValues, horizon + futureSteps);
  const forecasts = flat.forecasts.slice(0, horizon);
  const trainOriginFuture = flat.forecasts.slice(horizon);
  const testValues = [...values.slice(trainCount)];

  // Future segment: refit the same specification on all samples.
  // Any failure falls back to the training-origin tail above (the
  // fit was already asked for those steps), never to no forecast.
  const fullArOrder = needsArOrder
    ? (fittedOrder ?? arOrderForTrainCount(values.length))
    : 0;
  const fullRefit = attempt(() =>
    fitForecast(
      makeFit(timestamps, futureSteps, fullArOrder, false),
      values,
      futureSteps,
    ),
  );
  const futureForecasts =
    fullRefit.status === "ok" ? fullRefit.value.forecasts : trainOriginFuture;
  const futureRefitOnAllSamples = fullRefit.status === "ok";
  // Intervals follow the same held-out/future split as the point paths:
  // the training-origin call produced both blocks, the full refit only
  // the future one (falling back to the training-origin tail when it
  // failed, exactly like futureForecasts).
  const lower = flat.lower === null ? null : flat.lower.slice(0, horizon);
  const upper = flat.upper === null ? null : flat.upper.slice(0, horizon);
  const refitLower =
    fullRefit.status === "ok" ? (fullRefit.value.lower ?? null) : null;
  const refitUpper =
    fullRefit.status === "ok" ? (fullRefit.value.upper ?? null) : null;
  const futureLower =
    refitLower ?? (flat.lower === null ? null : flat.lower.slice(horizon));
  const futureUpper =
    refitUpper ?? (flat.upper === null ? null : flat.upper.slice(horizon));
  const trainMetrics =
    flat.mae === null || flat.rmse === null
      ? null
      : { mae: flat.mae, rmse: flat.rmse, mape: flat.mape };

  return {
    model,
    label:
      arimaNonseasonalWithExog && model === "arima"
        ? `${forecastModelLabel(model, fittedOrder)} (non-seasonal ARIMAX: exogenous features carry the seasonality)`
        : forecastModelLabel(model, fittedOrder),
    forecasts,
    futureForecasts,
    futureRefitOnAllSamples,
    lower,
    upper,
    futureLower,
    futureUpper,
    sesFitted:
      model === "ses" ? sesOneStepFitted([...trainValues]) : null,
    trainMetrics,
    testMetrics: attempt(() => computeMetrics(testValues, forecasts)).status === "ok"
      ? computeMetrics(testValues, forecasts)
      : null,
    horizon,
    trainCount,
    order: fittedOrder,
    zeroActualShift: flat.shiftedBy,
  };
}

// --- Feature selection --------------------------------------------------

export interface FeatureRanking {
  method: string;
  maxLag: number;
  rows: { rank: number; feature: string; lag: number; score: number }[];
}

export function runFeatureRanking(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
  values: Float64Array,
  method: string,
): FeatureRanking {
  const widest = featureMaxLagForLength(values.length, method);
  // `f_regression` diverges (here: [NON_FINITE_RESULT]) when any lag
  // column is perfectly (anti-)correlated with its target — routine
  // on exact trend+season series, where lag `period` (and
  // `period/2`) reproduce the target up to a constant. Shrinking the
  // lag matrix below the perfectly-correlated lag is the same kind
  // of labelled fallback as the ADF lag search: the returned
  // `maxLag` is the width actually used. `[TOO_MUCH_WORK]` (the
  // mutual-info pair budget, should the mirrored budget in
  // `featureMaxLagForLength` ever drift from the WASM one) shrinks
  // the same way — fewer lags means fewer pair visits — instead of
  // failing a ranking a narrower matrix could still produce. Other
  // errors propagate.
  for (let maxLag = widest; maxLag >= 1; maxLag -= 1) {
    try {
      const matrix = wasm.lag_features_series(timestamps, values, maxLag);
      const target = values.slice(maxLag);
      const raw = [...wasm.feature_selection_series(matrix, target, maxLag, method)];
      const scores = raw.slice(0, maxLag);
      const ranking = raw.slice(maxLag);
      if (scores.length !== maxLag || ranking.length !== maxLag) {
        throw new Error(
          `feature_selection_series returned ${raw.length} values for ${maxLag} features (expected ${2 * maxLag})`,
        );
      }
      return {
        method,
        maxLag,
        rows: ranking.map((featureIndex, i) => ({
          rank: i + 1,
          feature: `lag ${featureIndex + 1}`,
          lag: featureIndex + 1,
          score: scores[featureIndex] as number,
        })),
      };
    } catch (error) {
      const code = extractErrorCode(errorMessage(error));
      const shrinkable = code === "NON_FINITE_RESULT" || code === "TOO_MUCH_WORK";
      if (!shrinkable || maxLag === 1) {
        throw error;
      }
    }
  }
  // Unreachable: the loop returns or throws at maxLag 1.
  throw new Error("feature-selection lag search exhausted");
}

/** Calendar-sine periods offered as date candidates (see below). */
export const CALENDAR_SINE_PERIODS = ["day", "week", "month", "year"] as const;
export type CalendarSinePeriod = (typeof CALENDAR_SINE_PERIODS)[number];

export type MultiCandidateKind = "column" | "calendar";

export interface MultiFeatureRow {
  rank: number;
  name: string;
  kind: MultiCandidateKind;
  /** Calendar period for sine candidates, else null. */
  period: CalendarSinePeriod | null;
  /** Original value-column index for column candidates, else null. */
  columnIndex: number | null;
  score: number;
}

export interface MultiFeatureExclusion {
  name: string;
  kind: MultiCandidateKind;
  period: CalendarSinePeriod | null;
  reason: string;
}

/**
 * Per-period outcome of one calendar-sine candidate: ranked in the
 * selection table (with its rank and score) or excluded before the
 * WASM call (with the reason, e.g. a constant sine on this axis).
 * Always one entry per period in `CALENDAR_SINE_PERIODS` order when
 * the sines are on, so day/week/month/year are all accounted for even
 * when only some of them vary on the current axis.
 */
export interface CalendarCandidateStatus {
  period: CalendarSinePeriod;
  name: string;
  status: "ranked" | "excluded";
  rank: number | null;
  score: number | null;
  reason: string | null;
}

export interface BestEntryPerTargetRow {
  targetName: string;
  targetColumnIndex: number;
  bestName: string | null;
  bestKind: MultiCandidateKind | null;
  bestPeriod: CalendarSinePeriod | null;
  score: number | null;
  /** Why no best entry exists (constant target, caught error), else null. */
  note: string | null;
}

export interface MultiFeatureSelection {
  method: string;
  targetName: string;
  targetColumnIndex: number;
  /** Zone the calendar sines were built in; null when they were excluded. */
  zone: string | null;
  rows: MultiFeatureRow[];
  excluded: MultiFeatureExclusion[];
  /**
   * One entry per calendar period (day/week/month/year) when the
   * sines are on, empty when they are off: whether that period was
   * ranked and where, or why it was excluded.
   */
  calendarCandidates: CalendarCandidateStatus[];
  bestPerTarget: BestEntryPerTargetRow[];
  bestPerTargetNote: string | null;
}

function isConstantValues(values: ArrayLike<number>): boolean {
  if (values.length === 0) {
    return true;
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i] as number;
    if (value < min) {
      min = value;
    }
    if (value > max) {
      max = value;
    }
  }
  return min === max;
}

interface MultiMatrixEntry {
  name: string;
  kind: MultiCandidateKind;
  period: CalendarSinePeriod | null;
  columnIndex: number | null;
  values: Float64Array;
}

/**
 * Parse one flat `multi_series_feature_selection_series` result
 * (`[scores (candidates), ranking (original matrix indices)]`)
 * against the matrix entries it was computed on: validates the
 * length, finite scores, and that the ranking is a permutation of
 * the candidate matrix indices (target excluded), then renders
 * best-first rows.
 */
function parseMultiSelection(
  raw: readonly number[],
  matrix: MultiMatrixEntry[],
  targetMatrixIndex: number,
): MultiFeatureRow[] {
  const candidateIndices = matrix
    .map((_, index) => index)
    .filter((index) => index !== targetMatrixIndex);
  if (raw.length !== 2 * candidateIndices.length) {
    throw new Error(
      `multi_series_feature_selection_series returned ${raw.length} values for ${candidateIndices.length} candidates (expected ${2 * candidateIndices.length})`,
    );
  }
  const scores = raw.slice(0, candidateIndices.length);
  const ranking = raw.slice(candidateIndices.length);
  if (scores.some((score) => !Number.isFinite(score))) {
    throw new Error("multi_series_feature_selection_series returned a non-finite score");
  }
  const candidateByMatrixIndex = new Map(
    candidateIndices.map((matrixIndex, position) => [matrixIndex, position]),
  );
  const seen = new Set<number>();
  return ranking.map((matrixIndexValue, rank) => {
    const matrixIndex = Math.trunc(matrixIndexValue);
    const position = candidateByMatrixIndex.get(matrixIndex);
    if (
      position === undefined ||
      matrixIndexValue !== matrixIndex ||
      seen.has(matrixIndex)
    ) {
      throw new Error(
        `multi_series_feature_selection_series ranking entry ${matrixIndexValue} at rank ${rank + 1} is not a remaining candidate`,
      );
    }
    seen.add(matrixIndex);
    const entry = matrix[matrixIndex] as MultiMatrixEntry;
    return {
      rank: rank + 1,
      name: entry.name,
      kind: entry.kind,
      period: entry.period,
      columnIndex: entry.columnIndex,
      score: scores[position] as number,
    };
  });
}

/**
 * Multi-entry feature selection: rank every other data entry
 * against the selected main column.
 *
 * Candidates are the other cleaned value columns plus, unless
 * `options.includeCalendarSines` is false, the four
 * `calendar_sine_series` date candidates (day/week/month/year in
 * `options.sineZone`, default `"UTC"` — the page passes the zone
 * its axis proved regular in, when it did). Constant candidates
 * (a stuck sensor column, or a sine sampled always on its period
 * start such as monthly midnights under `"day"`) would make the
 * whole WASM call fail with `[ZERO_VARIANCE]`, so they are left
 * out of the matrix and reported in `excluded` with the reason
 * instead; a constant *target* cannot correlate with anything and
 * throws. `bestPerTarget` repeats the ranking with each value
 * column as target over the same matrix (skipped for
 * `"mutual_info"`, whose per-call work budget the repetition
 * would multiply — the selected target's ranking above still
 * runs, and a `[TOO_MUCH_WORK]` there propagates as the section
 * error).
 */
export function runMultiFeatureSelection(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  method: string,
  options?: {
    includeCalendarSines?: boolean;
    sineZone?: string;
    /**
     * Repeat the ranking with every value column as target
     * (`bestPerTarget`, see the doc comment). Defaults to true; auto
     * mode passes false to keep a wide CSV's work bounded to the one
     * ranking it actually uses.
     */
    bestPerTarget?: boolean;
  },
): MultiFeatureSelection {
  const includeCalendarSines = options?.includeCalendarSines ?? true;
  const sineZone = options?.sineZone ?? "UTC";
  const includeBestPerTarget = options?.bestPerTarget ?? true;
  const columns = cleanColumnOptions(clean);
  const targetColumnIndex = clean.selectedColumnIndex;
  const target = columns[targetColumnIndex];
  if (!target) {
    throw new Error(
      `selected value column index ${targetColumnIndex} out of range (0..${columns.length - 1})`,
    );
  }
  if (isConstantValues(target.values)) {
    throw new Error(
      `target column "${target.name}" is constant, so no entry can correlate with it; choose another main column`,
    );
  }
  const matrix: MultiMatrixEntry[] = [];
  const excluded: MultiFeatureExclusion[] = [];
  let targetMatrixIndex = -1;
  columns.forEach((column, columnIndex) => {
    if (columnIndex === targetColumnIndex) {
      targetMatrixIndex = matrix.length;
      matrix.push({
        name: column.name,
        kind: "column",
        period: null,
        columnIndex,
        values: column.values,
      });
    } else if (isConstantValues(column.values)) {
      excluded.push({
        name: column.name,
        kind: "column",
        period: null,
        reason: "constant (no variation to correlate with the target)",
      });
    } else {
      matrix.push({
        name: column.name,
        kind: "column",
        period: null,
        columnIndex,
        values: column.values,
      });
    }
  });
  let zone: string | null = null;
  if (includeCalendarSines) {
    zone = sineZone;
    for (const period of CALENDAR_SINE_PERIODS) {
      const sine = wasm.calendar_sine_series(clean.timestamps, period, sineZone);
      if (sine.length !== clean.timestamps.length) {
        throw new Error(
          `calendar_sine_series (${period}) returned ${sine.length} values for ${clean.timestamps.length} timestamps`,
        );
      }
      const values = Float64Array.from(sine);
      const name = `date (${period} sine)`;
      if (isConstantValues(values)) {
        excluded.push({
          name,
          kind: "calendar",
          period,
          reason: `constant ${period} sine on this axis (every sample sits at the same ${period} fraction)`,
        });
      } else {
        matrix.push({ name, kind: "calendar", period, columnIndex: null, values });
      }
    }
  }
  if (matrix.length < 2) {
    throw new Error(
      `no candidate entry with variation remains to correlate with "${target.name}"` +
        (excluded.length > 0
          ? ` (excluded: ${excluded.map((entry) => `${entry.name} — ${entry.reason}`).join("; ")})`
          : " (the CSV has a single value column; enable the calendar sines to test date relevance)"),
    );
  }
  const rowsCount = clean.timestamps.length;
  const flat = new Float64Array(rowsCount * matrix.length);
  matrix.forEach((entry, columnIndex) => {
    for (let row = 0; row < rowsCount; row += 1) {
      flat[row * matrix.length + columnIndex] = entry.values[row] as number;
    }
  });
  const runForTarget = (forTargetMatrixIndex: number): MultiFeatureRow[] =>
    parseMultiSelection(
      [
        ...wasm.multi_series_feature_selection_series(
          flat,
          matrix.length,
          forTargetMatrixIndex,
          method,
        ),
      ],
      matrix,
      forTargetMatrixIndex,
    );
  const methodName = method.trim();
  const rows = runForTarget(targetMatrixIndex);
  let bestPerTargetNote: string | null = null;
  const bestPerTarget: BestEntryPerTargetRow[] = [];
  if (methodName === "mutual_info") {
    bestPerTargetNote =
      "Best entry per column is skipped for mutual_info (it would repeat the full pair-visit work per target); the ranking above covers the selected target.";
  } else if (!includeBestPerTarget) {
    bestPerTargetNote =
      "Best entry per column is skipped in this run (the auto pipeline only needs the selected target's ranking).";
  } else {
    columns.forEach((column, columnIndex) => {
      const base = {
        targetName: column.name,
        targetColumnIndex: columnIndex,
      };
      if (columnIndex === targetColumnIndex) {
        const best = rows[0];
        bestPerTarget.push({
          ...base,
          bestName: best?.name ?? null,
          bestKind: best?.kind ?? null,
          bestPeriod: best?.period ?? null,
          score: best?.score ?? null,
          note: null,
        });
        return;
      }
      const forMatrixIndex = matrix.findIndex(
        (entry) => entry.kind === "column" && entry.columnIndex === columnIndex,
      );
      if (forMatrixIndex < 0) {
        bestPerTarget.push({
          ...base,
          bestName: null,
          bestKind: null,
          bestPeriod: null,
          score: null,
          note: "constant target — nothing to correlate with",
        });
        return;
      }
      try {
        const ranked = runForTarget(forMatrixIndex);
        const best = ranked[0];
        bestPerTarget.push({
          ...base,
          bestName: best?.name ?? null,
          bestKind: best?.kind ?? null,
          bestPeriod: best?.period ?? null,
          score: best?.score ?? null,
          note: null,
        });
      } catch (error) {
        bestPerTarget.push({
          ...base,
          bestName: null,
          bestKind: null,
          bestPeriod: null,
          score: null,
          note: errorMessage(error),
        });
      }
    });
  }
  // Complete per-period view of the date candidates: a period that
  // was ranked keeps its rank/score, and a period excluded before the
  // WASM call (constant on this axis) is still listed with its reason
  // instead of silently disappearing from the day/week/month/year set.
  const calendarCandidates: CalendarCandidateStatus[] = includeCalendarSines
    ? CALENDAR_SINE_PERIODS.map((period) => {
        const name = `date (${period} sine)`;
        const ranked = rows.find((row) => row.kind === "calendar" && row.period === period);
        if (ranked) {
          return {
            period,
            name,
            status: "ranked",
            rank: ranked.rank,
            score: ranked.score,
            reason: null,
          };
        }
        const exclusion = excluded.find(
          (entry) => entry.kind === "calendar" && entry.period === period,
        );
        return {
          period,
          name,
          status: "excluded",
          rank: null,
          score: null,
          reason: exclusion?.reason ?? "excluded from the ranking",
        };
      })
    : [];
  return {
    method: methodName,
    targetName: target.name,
    targetColumnIndex,
    zone,
    rows,
    excluded,
    calendarCandidates,
    bestPerTarget,
    bestPerTargetNote,
  };
}

/**
 * Trial calendar zones in order (UTC, America/New_York, Europe/London)
 * and return the first success, with the zone that succeeded.
 *
 * An axis can be irregular in one zone yet perfectly regular in
 * another — the bundled New York business-day fixture is a business
 * (B) axis in America/New_York but `[IRREGULAR_FREQUENCY]` in UTC —
 * so a failure in UTC must not abort the trial: succeeding in a later
 * zone is a (labelled) discovery about the axis's own calendar, not
 * error masking. If every zone fails, the *first* (UTC) error is
 * thrown, so the reported failure is never a later zone's instead.
 */
export function tryZones<T>(
  call: (zone: string) => T,
): { value: T; zone: string } {
  const zones = ["UTC", "America/New_York", "Europe/London"] as const;
  let firstError: unknown = null;
  let sawError = false;
  for (const zone of zones) {
    try {
      return { value: call(zone), zone };
    } catch (error) {
      if (!sawError) {
        firstError = error;
        sawError = true;
      }
    }
  }
  throw firstError instanceof Error ? firstError : new Error(String(firstError));
}

/**
 * `has_regular_grid_series` across the trialled zones, preferring a
 * zone where the axis IS regular. Unlike the error-driven calls
 * above, this export *returns false* (not an error) for an axis that
 * is irregular in the given zone, so first-success trialling would
 * stop at UTC's false for a DST axis that is regular in its own zone.
 * Reports the first regular zone; if no zone is regular, reports
 * false in the first zone that answered; if every zone threw, throws
 * the first error.
 */
export function hasRegularGridInAnyZone(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
): { value: boolean; zone: string } {
  let firstError: unknown = null;
  let sawError = false;
  let firstFalseZone: string | null = null;
  for (const zone of ["UTC", "America/New_York", "Europe/London"] as const) {
    try {
      if (wasm.has_regular_grid_series(timestamps, zone)) {
        return { value: true, zone };
      }
      firstFalseZone ??= zone;
    } catch (error) {
      if (!sawError) {
        firstError = error;
        sawError = true;
      }
    }
  }
  if (firstFalseZone !== null) {
    return { value: false, zone: firstFalseZone };
  }
  throw firstError instanceof Error ? firstError : new Error(String(firstError));
}

/**
 * The calendar zone the page uses for date-derived features: the zone the
 * axis is regular in when one is found, else the zone `infer_frequency`
 * succeeded in, else UTC. Mirrors the bundle's
 * `regularGridZone ?? frequencyZone ?? "UTC"` so the multivariate auto
 * stage (which runs before the bundle) and the rest of the page agree on
 * one calendar. Both probes are attempted because they answer different
 * questions (grid regularity vs frequency) and either can be the first to
 * succeed; a probe that fails in every zone contributes nothing.
 */
export function detectCalendarZone(
  wasm: TimeSeriesWasm,
  timestamps: BigInt64Array,
): string {
  const grid = attempt(() => hasRegularGridInAnyZone(wasm, timestamps));
  const frequency = attempt(() =>
    tryZones((zone) => wasm.infer_frequency_series(timestamps, zone)),
  );
  return (
    (grid.status === "ok" ? grid.value.zone : null) ??
    (frequency.status === "ok" ? frequency.value.zone : null) ??
    "UTC"
  );
}

// --- Full analysis bundle ------------------------------------------------

export interface AnalysisBundle {
  clean: CleanSeries;
  /**
   * Detected seasonal period in observations, or `null` when none was
   * detected (constant/trend-only series, too few samples, FFT
   * unavailable). Sections that require a period argument use
   * `FALLBACK_SEASONAL_PERIOD` internally and say so; the UI never
   * presents the fallback as a detected period.
   */
  period: number | null;
  /**
   * ADF lag actually used: the successful lag when the test ran
   * (possibly below the largest valid lag after a singular-design
   * fallback, see `runAdfTest`), else the largest valid lag, or null
   * when n < 4.
   */
  adfLag: number | null;
  summary: Section<string>;
  placeholderMean: Section<number>;
  countInFirstWindow: Section<number>;
  largestGap: Section<bigint>;
  gapsOverMedian: Section<number>;
  descriptive: Section<number[]>;
  adf: Section<number[]>;
  frequency: Section<string>;
  regularGrid: Section<boolean>;
  /**
   * Zone each calendar section succeeded in (UTC is trialled first —
   * see `tryZones`), or null when that section failed in every zone.
   * A non-UTC zone here is how a DST axis (the bundled New York
   * fixture) is reported instead of an irregular-in-UTC error.
   */
  frequencyZone: string | null;
  regularGridZone: string | null;
  inferredGridZone: string | null;
  fft: Section<number[]>;
  acf: Section<number[]>;
  pacf: Section<number[]>;
  rollingMean: Section<number[]>;
  differenced: Section<number[]>;
  seasonal: Section<{ period: number; seasonal: number[]; trend: number[]; offset: number }>;
  downsampled: Section<{ bucketMs: bigint; bucketStarts: bigint[]; values: number[] }>;
  upsampledLinear: Section<number[]>;
  upsampledNearest: Section<number[]>;
  inferredGridResample: Section<number[]>;
  features: Section<FeatureRanking>;
  forecast: Section<ForecastOutcome>;
}

/**
 * Bucket-start timestamps for a `downsample_series` result: bucket `k`
 * covers `[startMs + k*bucketMs, ...)` and is labelled by its start (see
 * the export's documented half-open bucket rule). Downsampled aggregates
 * must be plotted against these starts, never against observation
 * indices/timestamps — bucket `k` is not observation `k`.
 */
export function bucketStartTimestamps(
  startMs: bigint,
  bucketMs: bigint,
  count: number,
): bigint[] {
  return gridStartTimestamps(startMs, bucketMs, count);
}

/**
 * Timestamps of a uniform grid `startMs + k*stepMs` for `k = 0..count-1`.
 *
 * Upsample results live on exactly this grid (the caller chose the
 * start and step), so their charts must be labelled with these times.
 * Labelling upsampled values by bare index (0, 1, 2, …) — as the
 * showcase previously did — produced a date-less axis that could not
 * be compared with the observed series at all.
 */
export function gridStartTimestamps(
  startMs: bigint,
  stepMs: bigint,
  count: number,
): bigint[] {
  const starts: bigint[] = [];
  for (let k = 0; k < count; k += 1) {
    starts.push(startMs + BigInt(k) * stepMs);
  }
  return starts;
}

const I64_MAX_MS = 2n ** 63n - 1n;

/**
 * Exclusive end just past the final observed point, for half-open
 * `[start, end)` ranges. Both upsample exports place points at
 * `grid_start + k*step < grid_end` (half-open), so passing the last
 * timestamp itself drops that endpoint: a 3-point daily series
 * upsampled onto its own median-gap grid returned only 2 points, and
 * the counts shown in the UI were off by one. `downsample_series` has
 * the same half-open range, and a range ending at `last + gap` leaves
 * a trailing empty bucket whenever the bucket size does not divide
 * it. `last + 1` includes the endpoint (points are integer ms, so
 * `< last + 1` means `<= last`). At the i64 maximum there is no
 * representable `last + 1`; clamp to i64 max instead of overflowing
 * the bigint→i64 conversion (the endpoint is then necessarily omitted
 * — no caller can name an exclusive end beyond it).
 */
export function exclusiveEndAfterMs(lastMs: bigint): bigint {
  return lastMs >= I64_MAX_MS ? I64_MAX_MS : lastMs + 1n;
}

export const DESCRIPTIVE_LABELS = [
  "count",
  "sum",
  "min",
  "max",
  "mean",
  "std (population)",
  "skewness",
  "kurtosis (excess)",
] as const;

export const ADF_LABELS = [
  "statistic",
  "p-value",
  "critical value (1%)",
  "critical value (5%)",
  "critical value (10%)",
] as const;

/**
 * Sections a previous pipeline run (auto mode) already computed on
 * exactly this cleaned series, supplied so `runAnalysisBundle` does
 * not repeat the same synchronous WASM work a second time in the
 * same render. Presence is significant: `period` may legitimately be
 * `null` (detected none), which must not trigger a re-estimate, so
 * callers set the key to reuse it (see `"period" in reuse` below).
 * Any section not supplied is computed exactly as before.
 *
 * `adfLag` follows the `AnalysisBundle.adfLag` contract even when
 * the ADF section itself is reused: it is honoured only when the
 * reused ADF ran ok (it is the lag that run actually used, possibly
 * below the largest valid lag); when the reused ADF failed — or no
 * lag was supplied with an ok result — the bundle falls back to
 * the largest valid lag for this length, or null when n < 4. A
 * failed ADF therefore labels the same lag in auto mode (via
 * reuse) and manual mode, never `--` in one and the largest valid
 * lag in the other.
 */
export interface AnalysisBundleReuse {
  period?: number | null;
  descriptive?: Section<number[]>;
  adf?: Section<number[]>;
  adfLag?: number | null;
  features?: Section<FeatureRanking>;
  forecast?: Section<ForecastOutcome>;
}

export function runAnalysisBundle(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  options: {
    method: string;
    model: ForecastModelKey;
    /**
     * Beyond-the-end steps for the manual forecast. Defaults to
     * `futureForecastHorizon(n)` exactly as before.
     */
    horizon?: number;
    /** Exogenous regressors for models that accept them (see ForecastExogContext). */
    exogContext?: ForecastExogContext;
    /** Request prediction intervals on the manual forecast. */
    intervals?: boolean;
    /**
     * Set when exogenous features are selected but their future values
     * are unavailable: an exogenous model then reports this reason
     * instead of silently running as a univariate fit.
     */
    exogBlockedReason?: string | null;
  },
  reuse?: AnalysisBundleReuse,
): AnalysisBundle {
  const { timestamps, values } = clean;
  const n = values.length;
  const medianGap = medianGapMs([...timestamps]);
  const windowMs = medianGap > 0n ? medianGap * 3n : 1n;
  const trainCount = forecastTrainCount(n);
  const period =
    reuse !== undefined && "period" in reuse
      ? (reuse.period ?? null)
      : estimatePeriod(wasm, timestamps, values, trainCount);
  const effectivePeriod = period ?? FALLBACK_SEASONAL_PERIOD;
  const first = timestamps[0] as bigint;
  const last = timestamps[n - 1] as bigint;
  const mid = timestamps[Math.floor(n / 2)] as bigint;
  const largestGapValue = attempt(() => wasm.largest_gap_ms(timestamps));
  const gapGate =
    largestGapValue.status === "ok" ? largestGapValue.value : 0n;

  const adfLagAttempt = attempt(() => adfLagForLength(n));
  const adfOutcome =
    reuse?.adf !== undefined
      ? null
      : attempt(() => runAdfTest(wasm, timestamps, values));
  const adfSection: Section<number[]> =
    reuse?.adf ??
    (adfOutcome !== null && adfOutcome.status === "ok"
      ? { status: "ok", value: adfOutcome.value.values }
      : (adfOutcome as Section<number[]>));
  const upsampleStep = medianGap > 0n ? medianGap : 1n;
  // The upsample grids are half-open (`grid_start + k*step <
  // grid_end`): passing `last` would drop the final grid point.
  // `last + 1` (i64-guarded) includes the observed endpoint.
  const upsampleGridEnd = exclusiveEndAfterMs(last);
  const upsampledLinearSection = attempt(() =>
    [
      ...wasm.upsample_series_linear(
        timestamps,
        values,
        first,
        upsampleGridEnd,
        upsampleStep,
        gapGate,
      ),
    ],
  );
  const upsampledNearestSection = attempt(() =>
    [
      ...wasm.upsample_series(
        timestamps,
        values,
        first,
        upsampleGridEnd,
        upsampleStep,
        gapGate,
        "nearest",
      ),
    ],
  );
  // Calendar sections trial zones (UTC first) instead of hardcoding
  // UTC: a DST axis is irregular in UTC but regular in its own zone,
  // and that zone is reported back (frequencyZone &c.).
  const frequencyOutcome = attempt(() =>
    tryZones((zone) => wasm.infer_frequency_series(timestamps, zone)),
  );
  const regularGridOutcome = attempt(() =>
    hasRegularGridInAnyZone(wasm, timestamps),
  );
  const inferredGridOutcome = attempt(() =>
    tryZones((zone) => [
      ...wasm.resample_onto_inferred_grid_series(
        timestamps,
        values,
        zone,
        "aggregate",
        "mean",
        0n,
      ),
    ]),
  );
  return {
    clean,
    period,
    // ADF-lag contract (see AnalysisBundle.adfLag): the lag that
    // actually ran when the ADF test succeeded — fresh (from the
    // outcome) or reused (the supplied `adfLag`) — else the largest
    // valid lag, or null when n < 4. In particular a reused *failed*
    // ADF must not force a supplied null lag: auto and manual then
    // disagree on the same failed test (auto `--`, manual largest
    // valid), which is the reuse bug this ordering fixes.
    adfLag:
      adfOutcome !== null && adfOutcome.status === "ok"
        ? adfOutcome.value.lag
        : adfSection.status === "ok" &&
            reuse !== undefined &&
            "adfLag" in reuse &&
            reuse.adfLag != null
          ? reuse.adfLag
          : adfLagAttempt.status === "ok"
            ? adfLagAttempt.value
            : null,
    summary: attempt(() => wasm.placeholder_summary(timestamps, values, "summary")),
    placeholderMean: attempt(() => wasm.placeholder_mean([...values])),
    countInFirstWindow: attempt(() =>
      wasm.placeholder_count_in_window(timestamps, first, mid),
    ),
    largestGap: attempt(() => wasm.largest_gap_ms(timestamps)),
    gapsOverMedian: attempt(() =>
      wasm.count_gaps_over_ms(timestamps, medianGap),
    ),
    descriptive:
      reuse?.descriptive ??
      attempt(() => [...wasm.descriptive_stats_series(timestamps, values, 0, false)]),
    adf: adfSection,
    frequency:
      frequencyOutcome.status === "ok"
        ? { status: "ok", value: frequencyOutcome.value.value }
        : frequencyOutcome,
    regularGrid:
      regularGridOutcome.status === "ok"
        ? { status: "ok", value: regularGridOutcome.value.value }
        : regularGridOutcome,
    frequencyZone:
      frequencyOutcome.status === "ok" ? frequencyOutcome.value.zone : null,
    regularGridZone:
      regularGridOutcome.status === "ok" ? regularGridOutcome.value.zone : null,
    fft: attempt(() => [...wasm.dominant_fft_series(timestamps, values)]),
    acf: attempt(() =>
      [...wasm.autocorrelation_series(timestamps, values, Math.min(20, Math.max(0, n - 1)), false, false, 0, true)],
    ),
    pacf: attempt(() =>
      [
        ...wasm.partial_autocorrelation_series(
          timestamps,
          values,
          Math.min(20, Math.floor(n / 2)),
          "ywadjusted",
          0,
        ),
      ],
    ),
    rollingMean: attempt(() => [...wasm.rolling_mean_series(timestamps, values, windowMs)]),
    differenced: attempt(() => [...wasm.differenced_series(timestamps, values, 1)]),
    seasonal: attempt(() => {
      const raw = [...wasm.seasonal_decompose_series(timestamps, values, effectivePeriod, "additive", true, "0", "UTC")];
      const filterLength = effectivePeriod % 2 === 0 ? effectivePeriod + 1 : effectivePeriod;
      const offset = Math.floor(filterLength / 2);
      const trendCount = n - filterLength + 1;
      return {
        period: effectivePeriod,
        seasonal: raw.slice(0, n),
        trend: raw.slice(n, n + trendCount),
        offset,
      };
    }),
    downsampled: attempt(() => {
      const bucketMs = medianGap > 0n ? medianGap * 4n : 1n;
      const end = last + (medianGap > 0n ? medianGap : 1n);
      const bucketValues = [
        ...wasm.downsample_series(timestamps, values, first, end, bucketMs, "mean"),
      ];
      return {
        bucketMs,
        bucketStarts: bucketStartTimestamps(first, bucketMs, bucketValues.length),
        values: bucketValues,
      };
    }),
    upsampledLinear: upsampledLinearSection,
    upsampledNearest: upsampledNearestSection,
    inferredGridResample:
      inferredGridOutcome.status === "ok"
        ? { status: "ok", value: inferredGridOutcome.value.value }
        : inferredGridOutcome,
    inferredGridZone:
      inferredGridOutcome.status === "ok" ? inferredGridOutcome.value.zone : null,
    features:
      reuse?.features ??
      attempt(() => runFeatureRanking(wasm, timestamps, values, options.method)),
    forecast:
      reuse?.forecast ??
      attempt(() => {
        if (
          options.exogBlockedReason != null &&
          isExogenousForecastModel(options.model)
        ) {
          throw new Error(
            `[${FUTURE_EXOG_REQUIRED}] ${options.exogBlockedReason}`,
          );
        }
        return runForecastModel(
          wasm,
          options.model,
          timestamps,
          values,
          period,
          options.exogContext,
          { futureSteps: options.horizon, intervals: options.intervals },
        );
      }),
  };
}
