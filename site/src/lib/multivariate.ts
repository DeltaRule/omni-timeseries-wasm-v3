// Multivariate auto pipeline: the target column plus the *other* CSV
// columns (external features) and calendar/date features (internal
// time features), with feature relevance decided automatically, future
// exogenous values validated before any exogenous model runs, and every
// exogenous forecast method kept for one overlay graph.
//
// Definitions kept distinct throughout this module:
//   * internal features = what the target/time axis itself provides:
//     the forecast models' own AR/MA/seasonal lags (fitted inside the
//     WASM exports) plus calendar/date features generated from the
//     timestamps;
//   * external/exogenous features = the other CSV columns, selected by
//     relevance (or by an explicit manual override list).
//
// Future values are required for every selected external feature. A
// missing future column blocks the exogenous models with an explanation
// (never a silent fallback to a univariate run); calendar features are
// generated for the future timestamps automatically, exactly like the
// observed ones.
import type { ParsedCsv } from "./csv";
import { errorMessage, formatDateMs, formatDurationMs } from "./format";
import {
  attempt,
  cleanColumnOptions,
  computeMetrics,
  extrapolatedFutureTimestamps,
  forecastTrainCount,
  futureForecastHorizon,
  medianGapMs,
  runForecastModel,
  runMultiFeatureSelection,
  type CalendarSinePeriod,
  type CleanSeries,
  type ForecastExogContext,
  type ForecastModelKey,
  type ForecastOutcome,
  type MultiFeatureExclusion,
  type Section,
} from "./pipeline";
import type { ChartSeries } from "./showcase";
import type { TimeSeriesWasm } from "./wasm";

// --- Feature selection --------------------------------------------------

/** One ranked candidate feature, in the terms the CSV user sees. */
export interface ExogFeature {
  name: string;
  kind: "column" | "calendar";
  period: CalendarSinePeriod | null;
  /** Index into `clean.columnNames` for column features, else null. */
  columnIndex: number | null;
  /** Method score (signed for correlations, so relevance uses |score|). */
  score: number;
  /** Rank the WASM selection assigned (1 = best by its own criterion). */
  rank: number;
}

export interface MultivariateSelectionOptions {
  /** Relevance method (default "pearson"). */
  method?: string;
  /** Zone for calendar/date features (default "UTC"). */
  sineZone?: string;
  includeCalendarSines?: boolean;
  /** Cap on selected features (default 6, keeping model work bounded). */
  maxFeatures?: number;
  /**
   * Minimum |score| for an automatic pick (default 0.1). A signed
   * correlation of -0.7 is as relevant as +0.7.
   */
  minAbsScore?: number;
  /**
   * Manual override: select exactly these ranked feature names.
   * Unknown names are reported in `note`, never silently dropped.
   */
  selectedFeatureNames?: string[];
  /**
   * Drop a candidate whose |correlation| with an already selected
   * feature exceeds this value (default 0.95): two near-duplicate
   * regressors (e.g. month and year sines over a one-month window) add
   * no information and make the exogenous design ill-conditioned.
   */
  maxFeatureCorrelation?: number;
}

export interface MultivariateSelection {
  method: string;
  targetName: string;
  zone: string;
  maxFeatures: number;
  minAbsScore: number;
  /** Every ranked candidate, in the WASM's best-first order. */
  ranked: ExogFeature[];
  /** Selected features, strongest |score| first. */
  selected: ExogFeature[];
  /** Candidates skipped for near-duplicating an already selected one. */
  redundant: { name: string; withName: string; correlation: number }[];
  /** Candidates excluded before ranking (constant columns/sines). */
  excluded: MultiFeatureExclusion[];
  /** Why selection is empty/partial, or what an override ignored. */
  note: string | null;
}

const DEFAULT_MAX_EXOG_FEATURES = 6;
const DEFAULT_MIN_ABS_SCORE = 0.1;

/**
 * Rank the other CSV columns and the calendar sines against the chosen
 * target column, then auto-select the most relevant ones (|score| >=
 * threshold, at most `maxFeatures`). This is the same
 * `multi_series_feature_selection_series` ranking the page's
 * multiple-entries card shows, reused as the decision procedure: a
 * failed ranking is captured in `note` (target constant, no candidate
 * with variation, work budget) instead of failing the whole auto run.
 */
export function selectMultivariateFeatures(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  options: MultivariateSelectionOptions = {},
): MultivariateSelection {
  const method = options.method ?? "pearson";
  const zone = options.sineZone ?? "UTC";
  const maxFeatures = options.maxFeatures ?? DEFAULT_MAX_EXOG_FEATURES;
  const minAbsScore = options.minAbsScore ?? DEFAULT_MIN_ABS_SCORE;
  const maxFeatureCorrelation = options.maxFeatureCorrelation ?? 0.95;
  const targetName =
    clean.columnNames[clean.selectedColumnIndex] ??
    clean.columnNames[0] ??
    "target";
  const base = {
    method,
    targetName,
    zone,
    maxFeatures,
    minAbsScore,
  };
  try {
    const multi = runMultiFeatureSelection(wasm, clean, method, {
      includeCalendarSines: options.includeCalendarSines ?? true,
      sineZone: zone,
      // The auto pipeline only needs the selected target's ranking;
      // repeating it for every column would multiply the WASM work.
      bestPerTarget: false,
    });
    const ranked: ExogFeature[] = multi.rows.map((row) => ({
      name: row.name,
      kind: row.kind,
      period: row.period,
      columnIndex: row.columnIndex,
      score: row.score,
      rank: row.rank,
    }));
    const override = options.selectedFeatureNames;
    let selected: ExogFeature[];
    const redundant: MultivariateSelection["redundant"] = [];
    let note: string | null = null;
    if (override !== undefined) {
      const byName = new Map(ranked.map((row) => [row.name, row]));
      const unknown = override.filter((name) => !byName.has(name));
      selected = override.flatMap((name) => {
        const row = byName.get(name);
        return row === undefined ? [] : [row];
      });
      if (unknown.length > 0) {
        note = `manual selection ignored unranked feature(s): ${unknown.join(", ")}`;
      }
    } else {
      const ordered = ranked
        .filter((row) => Math.abs(row.score) >= minAbsScore)
        .sort(
          (a, b) =>
            Math.abs(b.score) - Math.abs(a.score) || a.rank - b.rank,
        );
      selected = [];
      const selectedValues: { feature: ExogFeature; values: Float64Array }[] = [];
      for (const candidate of ordered) {
        if (selected.length >= maxFeatures) {
          break;
        }
        let values: Float64Array | null = null;
        try {
          values = featureValues(wasm, clean, candidate, zone);
        } catch {
          // A value that cannot be regenerated is not silently assumed
          // independent: keep the candidate (the model's own exog build
          // will surface the real export error).
        }
        const duplicate =
          values === null
            ? undefined
            : selectedValues
                .map((entry) => ({
                  entry,
                  correlation: correlationOf(entry.values, values),
                }))
                .find(
                  (scored) =>
                    Math.abs(scored.correlation) > maxFeatureCorrelation,
                );
        if (duplicate !== undefined) {
          redundant.push({
            name: candidate.name,
            withName: duplicate.entry.feature.name,
            correlation: duplicate.correlation,
          });
          continue;
        }
        selected.push(candidate);
        if (values !== null) {
          selectedValues.push({ feature: candidate, values });
        }
      }
      if (selected.length === 0) {
        note =
          ranked.length === 0
            ? "no candidate feature was ranked against the target"
            : `no candidate reached |score| >= ${minAbsScore} (best: ${
                ranked[0]?.name
              } at ${ranked[0]?.score.toFixed(3)}); lower the threshold or pick features manually`;
      }
    }
    return {
      ...base,
      ranked,
      selected,
      redundant,
      excluded: multi.excluded,
      note,
    };
  } catch (error) {
    return {
      ...base,
      ranked: [],
      selected: [],
      redundant: [],
      excluded: [],
      note: errorMessage(error),
    };
  }
}

/** Values of one ranked feature on the observed axis (for de-duplication). */
function featureValues(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  feature: ExogFeature,
  zone: string,
): Float64Array {
  if (feature.kind === "column") {
    const column = cleanColumnOptions(clean)[feature.columnIndex ?? -1];
    if (column === undefined) {
      throw new Error(`feature "${feature.name}" has no matching value column`);
    }
    return column.values;
  }
  if (feature.period === null) {
    throw new Error(`calendar feature "${feature.name}" has no period`);
  }
  return Float64Array.from(
    wasm.calendar_sine_series(clean.timestamps, feature.period, zone),
  );
}

/** Pearson correlation; 0 when either side is constant. */
function correlationOf(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) {
    return 0;
  }
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i += 1) {
    meanA += a[i] as number;
    meanB += b[i] as number;
  }
  meanA /= n;
  meanB /= n;
  let covariance = 0;
  let varianceA = 0;
  let varianceB = 0;
  for (let i = 0; i < n; i += 1) {
    const da = (a[i] as number) - meanA;
    const db = (b[i] as number) - meanB;
    covariance += da * db;
    varianceA += da * da;
    varianceB += db * db;
  }
  return varianceA === 0 || varianceB === 0
    ? 0
    : covariance / Math.sqrt(varianceA * varianceB);
}

// --- Future exogenous rows ---------------------------------------------

export interface FutureExogColumn {
  name: string;
  values: Float64Array;
}

export interface CalendarExogColumn {
  period: CalendarSinePeriod;
  name: string;
  values: Float64Array;
}

export interface FutureExogPlan {
  horizon: number;
  futureTimestamps: bigint[];
  /** True when the timestamps came from supplied future rows. */
  timestampsProvided: boolean;
  /** Future values of the selected external columns. */
  external: FutureExogColumn[];
  /** Date-derived features generated for the future timestamps. */
  calendar: CalendarExogColumn[];
  /** Selected external columns with no future values at all. */
  missingColumns: string[];
  /** Per-row/per-timestamp problems in the supplied future rows. */
  rowProblems: string[];
  ready: boolean;
  /** Null when ready; otherwise a user-facing explanation of what is missing. */
  reason: string | null;
  note: string | null;
}

export interface FutureExogOptions {
  /** Beyond-the-end horizon (default `futureForecastHorizon(n)`). */
  horizon?: number;
  zone?: string;
}

function columnByName(
  parsed: ParsedCsv,
  name: string,
): Float64Array | null {
  const index = parsed.columnNames.indexOf(name);
  return index >= 0 ? (parsed.columns[index] as Float64Array) : null;
}

/**
 * Plan the future exogenous block for the selected features.
 *
 * `futureRows` is an optional parsed CSV (paste/upload/append) with a
 * timestamp column and the external feature columns named exactly as in
 * the original upload. With no future rows, timestamps are extrapolated
 * at the observed median gap so calendar features can still be generated
 * and shown, but every selected external column is reported missing and
 * `ready` stays false: exogenous models then never run on invented
 * future values.
 */
export function planFutureExog(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  selected: readonly ExogFeature[],
  futureRows: ParsedCsv | null | undefined,
  options: FutureExogOptions = {},
): FutureExogPlan {
  const n = clean.timestamps.length;
  const horizon = options.horizon ?? futureForecastHorizon(n);
  if (!Number.isInteger(horizon) || horizon < 1) {
    throw new Error(
      `future horizon must be a positive integer (got ${String(horizon)})`,
    );
  }
  const zone = options.zone ?? "UTC";
  const lastObserved = n > 0 ? (clean.timestamps[n - 1] as bigint) : 0n;
  const step = medianGapMs([...clean.timestamps]);
  const stepMs = step > 0n ? step : 1n;
  const rowProblems: string[] = [];
  const notes: string[] = [];
  const externalFeatures = selected.filter(
    (feature) => feature.kind === "column",
  );

  let futureTimestamps: bigint[] = [];
  let timestampsProvided = false;
  const suppliedFutureRows =
    futureRows !== null &&
    futureRows !== undefined &&
    futureRows.timestamps.length > 0;
  if (suppliedFutureRows && externalFeatures.length === 0) {
    // Date-derived features are generated from the time axis, so a stale
    // or invalid pasted CSV must not block a calendar-only run.
    notes.push(
      "supplied future rows ignored: no external CSV feature is selected, so date-derived features are generated from the time axis",
    );
  }
  if (suppliedFutureRows && externalFeatures.length > 0) {
    const rows = (futureRows as ParsedCsv).timestamps;
    // Only the first `horizon` rows feed the forecast (extra rows are
    // reported as ignored below), so validate exactly those: a typo in
    // an unused trailing row must not block an otherwise valid run.
    const used = Math.min(rows.length, horizon);
    const increasing = rows
      .slice(0, used)
      .every(
        (timestamp, i) => i === 0 || timestamp > (rows[i - 1] as bigint),
      );
    const afterEnd = (rows[0] as bigint) > lastObserved;
    if (!increasing) {
      rowProblems.push(
        "future-row timestamps are not strictly increasing (one row per future step, oldest first)",
      );
    }
    if (!afterEnd) {
      rowProblems.push(
        `future rows must start after the last observed timestamp ${formatDateMs(lastObserved)} (got ${formatDateMs(rows[0] as bigint)})`,
      );
    }
    if (increasing && afterEnd) {
      timestampsProvided = true;
      futureTimestamps = rows.slice(0, horizon);
      if (rows.length < horizon) {
        rowProblems.push(
          `only ${rows.length} future row(s) supplied for a horizon of ${horizon}`,
        );
      } else if (rows.length > horizon) {
        notes.push(
          `${rows.length} future row(s) supplied; the first ${horizon} (the horizon) are used`,
        );
      }
      // Every supplied row (up to the horizon) must sit on the observed
      // grid: values are paired with forecast steps by row index, so a
      // different cadence or a missing step would silently shift them.
      const mismatched: number[] = [];
      for (let i = 0; i < used; i += 1) {
        const expected = lastObserved + BigInt(i + 1) * stepMs;
        if ((rows[i] as bigint) !== expected) {
          mismatched.push(i);
        }
      }
      if (mismatched.length > 0) {
        const first = mismatched[0] as number;
        rowProblems.push(
          `future row ${first + 1} is ${formatDateMs(rows[first] as bigint)}, expected ${formatDateMs(lastObserved + BigInt(first + 1) * stepMs)} at the observed median gap of ${formatDurationMs(stepMs)}; ${mismatched.length} of ${used} supplied future row(s) do not match the observed timestamp grid (one row per step, no gaps)`,
        );
      }
    }
  }
  if (!timestampsProvided) {
    futureTimestamps = extrapolatedFutureTimestamps([...clean.timestamps], horizon);
  }

  const external: FutureExogColumn[] = [];
  const missingColumns: string[] = [];
  for (const feature of externalFeatures) {
    const values =
      futureRows === null || futureRows === undefined
        ? null
        : columnByName(futureRows, feature.name);
    if (values === null) {
      missingColumns.push(feature.name);
      continue;
    }
    const slice = Float64Array.from(
      futureTimestamps.map((_, i) => values[i] as number),
    );
    const missingAt = [...slice].findIndex((value) => !Number.isFinite(value));
    if (missingAt >= 0) {
      rowProblems.push(
        `future column "${feature.name}" has a missing value at future row ${missingAt + 1} (${formatDateMs(futureTimestamps[missingAt] as bigint)}); fill or remove that row`,
      );
    }
    external.push({ name: feature.name, values: slice });
  }

  const calendar: CalendarExogColumn[] = [];
  for (const feature of selected) {
    if (feature.kind !== "calendar" || feature.period === null) {
      continue;
    }
    const values = Float64Array.from(
      wasm.calendar_sine_series(futureTimestamps, feature.period, zone),
    );
    if (values.length !== futureTimestamps.length) {
      rowProblems.push(
        `calendar_sine_series (${feature.period}) returned ${values.length} values for ${futureTimestamps.length} future timestamps`,
      );
    }
    calendar.push({ period: feature.period, name: feature.name, values });
  }

  const ready = missingColumns.length === 0 && rowProblems.length === 0;
  let reason: string | null = null;
  if (!ready) {
    const parts: string[] = [];
    if (missingColumns.length > 0) {
      const calendarNote =
        calendar.length > 0
          ? ` Date-derived features (${calendar
              .map((entry) => entry.period)
              .join(", ")}) are generated automatically from the future timestamps.`
          : "";
      parts.push(
        `Future values are required for exogenous column(s): ${missingColumns.join(
          ", ",
        )}. Exogenous models cannot run without them and are never silently dropped. ` +
          `Paste or upload a future-rows CSV with a timestamp column and one column per required feature, named exactly as in the uploaded CSV, covering the next ${horizon} step(s) (${formatDateMs(
            futureTimestamps[0] as bigint,
          )} … ${formatDateMs(
            futureTimestamps[futureTimestamps.length - 1] as bigint,
          )}).${calendarNote}`,
      );
    }
    if (rowProblems.length > 0) {
      parts.push(rowProblems.join("; "));
    }
    reason = parts.join(" ");
  }
  return {
    horizon,
    futureTimestamps,
    timestampsProvided,
    external,
    calendar,
    missingColumns,
    rowProblems,
    ready,
    reason,
    note: notes.length > 0 ? notes.join("; ") : null,
  };
}

/**
 * `planFutureExog` with the failure captured as a blocked plan: calendar
 * generation can throw (e.g. an unsupported zone for the export), and a
 * UI path must show the reason instead of crashing the page. The fallback
 * keeps the requested horizon and extrapolated timestamps so the card can
 * still explain what was needed.
 */
export function planFutureExogSafely(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  selected: readonly ExogFeature[],
  futureRows: ParsedCsv | null | undefined,
  options: FutureExogOptions = {},
): FutureExogPlan {
  const horizon = options.horizon ?? futureForecastHorizon(clean.timestamps.length);
  try {
    return planFutureExog(wasm, clean, selected, futureRows, {
      ...options,
      horizon,
    });
  } catch (error) {
    const message = errorMessage(error);
    return {
      horizon,
      futureTimestamps: extrapolatedFutureTimestamps(
        [...clean.timestamps],
        horizon,
      ),
      timestampsProvided: false,
      external: [],
      calendar: [],
      missingColumns: selected
        .filter((feature) => feature.kind === "column")
        .map((feature) => feature.name),
      rowProblems: [message],
      ready: false,
      reason: `future feature generation failed: ${message}`,
      note: null,
    };
  }
}

// --- Exogenous matrices ------------------------------------------------

export interface ExogMatrix {
  matrix: Float64Array;
  nExog: number;
  names: string[];
}

/**
 * Training exogenous matrix (`n x nExog`, row-major) for the selected
 * features: external CSV columns in selection order, then the calendar
 * sines. Internal AR/MA/seasonal terms are generated by the forecast
 * exports themselves, so they are deliberately not duplicated here.
 */
export function buildTrainingExog(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  selected: readonly ExogFeature[],
  zone = "UTC",
): ExogMatrix {
  if (selected.length === 0) {
    return { matrix: new Float64Array(0), nExog: 0, names: [] };
  }
  const columns = cleanColumnOptions(clean);
  const values = selected.map((feature) => {
    if (feature.kind === "column") {
      const column = columns[feature.columnIndex ?? -1];
      if (column === undefined) {
        throw new Error(
          `selected feature "${feature.name}" has no matching value column`,
        );
      }
      return column.values;
    }
    if (feature.period === null) {
      throw new Error(`selected calendar feature "${feature.name}" has no period`);
    }
    const sine = wasm.calendar_sine_series(clean.timestamps, feature.period, zone);
    if (sine.length !== clean.timestamps.length) {
      throw new Error(
        `calendar_sine_series (${feature.period}) returned ${sine.length} values for ${clean.timestamps.length} timestamps`,
      );
    }
    return Float64Array.from(sine);
  });
  const rows = clean.timestamps.length;
  const matrix = new Float64Array(rows * selected.length);
  for (let row = 0; row < rows; row += 1) {
    values.forEach((column, c) => {
      matrix[row * selected.length + c] = column[row] as number;
    });
  }
  return {
    matrix,
    nExog: selected.length,
    names: selected.map((feature) => feature.name),
  };
}

/**
 * Future exogenous matrix (`horizon x nExog`, row-major) in the same
 * feature order as `buildTrainingExog`. Throws when the plan is not
 * ready: a caller must never get a partially-filled matrix to hand to a
 * model.
 */
export function buildFutureExog(
  selected: readonly ExogFeature[],
  plan: FutureExogPlan,
): ExogMatrix {
  if (!plan.ready) {
    throw new Error(
      plan.reason ?? "future exogenous values are incomplete",
    );
  }
  if (selected.length === 0) {
    return { matrix: new Float64Array(0), nExog: 0, names: [] };
  }
  const external = new Map(plan.external.map((entry) => [entry.name, entry.values]));
  const calendar = new Map(plan.calendar.map((entry) => [entry.period, entry.values]));
  const columns = selected.map((feature) => {
    if (feature.kind === "column") {
      const values = external.get(feature.name);
      if (values === undefined) {
        throw new Error(`future values for "${feature.name}" are missing`);
      }
      return values;
    }
    const values =
      feature.period === null ? undefined : calendar.get(feature.period);
    if (values === undefined) {
      throw new Error(`future values for "${feature.name}" are missing`);
    }
    return values;
  });
  const matrix = new Float64Array(plan.horizon * selected.length);
  for (let row = 0; row < plan.horizon; row += 1) {
    columns.forEach((column, c) => {
      matrix[row * selected.length + c] = column[row] as number;
    });
  }
  return {
    matrix,
    nExog: selected.length,
    names: selected.map((feature) => feature.name),
  };
}

// --- Exogenous forecast models ----------------------------------------

export type MultivariateModelKey =
  | "ar-exog"
  | "arima"
  | "ar-direct"
  | "varx";

export const MULTIVARIATE_MODEL_KEYS: readonly MultivariateModelKey[] = [
  "ar-exog",
  "arima",
  "ar-direct",
  "varx",
];

export const MULTIVARIATE_MODEL_LABELS: Record<MultivariateModelKey, string> = {
  "ar-exog": "AR(p) with exogenous features",
  arima: "ARIMAX (ARIMA with exogenous features)",
  "ar-direct": "Direct multi-step AR with exogenous features",
  varx: "VARX (VAR order selected, exogenous features)",
};

export interface MultivariateModelOutcome {
  model: MultivariateModelKey;
  label: string;
  outcome: Section<ForecastOutcome>;
}

/** Largest VAR order the auto pipeline tries (work stays bounded). */
export const MAX_VARX_ORDER = 3;

/**
 * VAR order selection + forecast with exogenous regressors: the target is
 * the single endogenous series, the selected features are the flat
 * `exog` matrix, and `var_forecast_series` consumes the future rows.
 * The order is chosen by BIC through `var_select_order_series` on the
 * same rows the fit uses; metrics come from the held-out tail exactly as
 * for the other models.
 */
function runVarxModel(
  wasm: TimeSeriesWasm,
  values: Float64Array,
  trainingExog: ExogMatrix,
  futureExog: ExogMatrix,
  horizon: number,
): ForecastOutcome {
  const trainCount = forecastTrainCount(values.length);
  const testLength = values.length - trainCount;
  if (trainCount < 4 || testLength < 1) {
    throw new Error(
      `dataset has ${values.length} samples; the 80/20 time split needs at least 5 (got train ${trainCount}, test ${testLength})`,
    );
  }
  const nExog = trainingExog.nExog;
  const combined = Float64Array.from([
    ...trainingExog.matrix,
    ...futureExog.matrix,
  ]);
  const rowsFor = (start: number, count: number): Float64Array =>
    combined.slice(start * nExog, (start + count) * nExog);
  const maxOrder = Math.max(
    1,
    Math.min(
      MAX_VARX_ORDER,
      Math.floor((trainCount - 1 - nExog - 1) / 2),
    ),
  );
  const trainValues = values.slice(0, trainCount);
  const trainExog = rowsFor(0, trainCount);
  const selection = wasm.var_select_order_series(
    trainValues,
    1,
    trainExog,
    nExog,
    maxOrder,
  );
  if (selection.length !== maxOrder * 4 + 4) {
    throw new Error(
      `var_select_order_series returned ${selection.length} values for maxlags ${maxOrder} (expected ${maxOrder * 4 + 4})`,
    );
  }
  // The last four entries are the selected order per criterion in
  // [aic, bic, hqic, fpe] order; BIC favours a parsimonious model.
  const order = Math.max(
    1,
    Math.round(selection[selection.length - 3] as number),
  );
  const holdOutSteps = testLength + horizon;
  const holdOutFlat = wasm.var_forecast_series(
    trainValues,
    1,
    trainExog,
    nExog,
    order,
    holdOutSteps,
    rowsFor(trainCount, holdOutSteps),
  );
  if (holdOutFlat.length !== holdOutSteps) {
    throw new Error(
      `var_forecast_series returned ${holdOutFlat.length} values for ${holdOutSteps} steps`,
    );
  }
  const allRefit = attempt(() =>
    wasm.var_forecast_series(
      values,
      1,
      rowsFor(0, values.length),
      nExog,
      order,
      horizon,
      rowsFor(values.length, horizon),
    ),
  );
  // Like runForecastModel: a failed (or malformed) full-series refit
  // falls back to the training-origin tail the held-out call already
  // produced, and `futureRefitOnAllSamples` says which one the user got.
  const refitForecasts =
    allRefit.status === "ok" && allRefit.value.length === horizon
      ? [...allRefit.value]
      : null;
  const futureForecasts =
    refitForecasts ??
    [...holdOutFlat].slice(testLength, testLength + horizon);
  const forecasts = [...holdOutFlat].slice(0, testLength);
  const testValues = [...values.slice(trainCount)];
  // Like runForecastModel: a non-finite path leaves the score null
  // instead of failing the whole method.
  const metrics = attempt(() => computeMetrics(testValues, forecasts));
  return {
    model: "varx",
    label: `VARX(${order}) with ${nExog} exogenous feature(s)`,
    forecasts,
    futureForecasts,
    futureRefitOnAllSamples: refitForecasts !== null,
    sesFitted: null,
    trainMetrics: null,
    testMetrics: metrics.status === "ok" ? metrics.value : null,
    horizon: testLength,
    trainCount,
    order,
    zeroActualShift: null,
  };
}

/**
 * Run every exogenous forecast method on the same cleaned series and
 * feature matrix. A model that cannot run is captured as its own error
 * section (with the stable `[CODE]` message), so one failure never hides
 * the others; each successful one keeps the forecasts, future segment
 * and held-out metrics the overlay and diagnostics tables render.
 */
export function runMultivariateModels(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  selected: readonly ExogFeature[],
  plan: FutureExogPlan,
  options: { period?: number | null; zone?: string; models?: readonly MultivariateModelKey[] } = {},
): MultivariateModelOutcome[] {
  const training = buildTrainingExog(
    wasm,
    clean,
    selected,
    options.zone ?? "UTC",
  );
  const future = buildFutureExog(selected, plan);
  const context: ForecastExogContext = {
    exog: training.matrix,
    futureExog: future.matrix,
    nExog: training.nExog,
  };
  const keys = options.models ?? MULTIVARIATE_MODEL_KEYS;
  return keys.map((key) => {
    if (key === "varx") {
      return {
        model: key,
        label: MULTIVARIATE_MODEL_LABELS[key],
        outcome: attempt(() =>
          runVarxModel(
            wasm,
            clean.values,
            training,
            future,
            plan.horizon,
          ),
        ),
      };
    }
    const outcome = attempt(() =>
      runForecastModel(
        wasm,
        key as ForecastModelKey,
        clean.timestamps,
        clean.values,
        options.period ?? null,
        context,
        { futureSteps: plan.horizon },
      ),
    );
    return {
      model: key,
      label:
        outcome.status === "ok"
          ? outcome.value.label
          : MULTIVARIATE_MODEL_LABELS[key],
      outcome,
    };
  });
}

// --- Overlay graph -----------------------------------------------------

/**
 * One graph with every exogenous method overlaid on the same
 * held-out + future window: the observed held-out tail first, then each
 * model's held-out forecast continuing into its beyond-the-end segment
 * (labelled with the extrapolated or supplied future timestamps). Series
 * differ by dash pattern as well as colour in the chart component.
 */
export function multivariateOverlay(
  clean: CleanSeries,
  plan: FutureExogPlan,
  outcomes: readonly MultivariateModelOutcome[],
): ChartSeries[] {
  const n = clean.timestamps.length;
  const trainCount = forecastTrainCount(n);
  const labelAt = (index: number): string =>
    index < n
      ? formatDateMs(clean.timestamps[index] as bigint)
      : formatDateMs(
          plan.futureTimestamps[index - n] ?? plan.futureTimestamps[0] ?? 0n,
        );
  const series: ChartSeries[] = [
    {
      name: "observed (held-out)",
      data: Array.from({ length: n - trainCount }, (_, i) => ({
        index: trainCount + i,
        label: labelAt(trainCount + i),
        value: clean.values[trainCount + i] as number,
      })),
    },
  ];
  for (const { outcome } of outcomes) {
    if (outcome.status !== "ok") {
      continue;
    }
    const value = outcome.value;
    const data = [
      ...value.forecasts.map((forecast, i) => ({
        index: trainCount + i,
        label: labelAt(trainCount + i),
        value: forecast,
      })),
      ...value.futureForecasts.map((forecast, i) => ({
        index: n + i,
        label: labelAt(n + i),
        value: forecast,
      })),
    ];
    series.push({ name: value.label, dashed: true, data });
  }
  return series;
}

// --- Orchestrator ------------------------------------------------------

export interface MultivariatePipelineOptions extends MultivariateSelectionOptions, FutureExogOptions {
  /** Parsed future rows (paste/upload/append), if the user supplied any. */
  futureRows?: ParsedCsv | null;
  /** Detected seasonal period, shared with the main auto pipeline. */
  period?: number | null;
  /** Restrict the exogenous model set (tests/UI); default all four. */
  models?: readonly MultivariateModelKey[];
}

export type MultivariateStageStatus = "ok" | "warning" | "error" | "blocked";

export interface MultivariatePipelineResult {
  targetName: string;
  selection: MultivariateSelection;
  /** Cleaning counts retained from the shared cleaning stage. */
  cleaning: {
    rawRows: number;
    cleanedSamples: number;
    missingCount: number;
    missingFilledBy: string | null;
    duplicatesCollapsed: number;
    notes: string[];
  };
  future: FutureExogPlan;
  /** Names of the features handed to the models (selection order). */
  exogNames: string[];
  models: MultivariateModelOutcome[];
  best: MultivariateModelOutcome | null;
  overlay: ChartSeries[];
  stage: { status: MultivariateStageStatus; detail: string };
}

/**
 * Whole multivariate auto path on an already cleaned multi-column series:
 * relevance-select external/date features -> plan/validate future rows ->
 * (only when every required future value exists) train every exogenous
 * method -> overlay + per-model diagnostics.
 *
 * The cleaning counts are carried through from `clean` unchanged, so the
 * UI can always show what NaN removal did even when later stages fail.
 */
export function runMultivariatePipeline(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  options: MultivariatePipelineOptions = {},
): MultivariatePipelineResult {
  // One zone for every date-derived feature: the relevance ranking, the
  // training matrix and the future rows must all see the same local
  // calendar. `sineZone` is the selection-level spelling and wins when
  // both are given; `zone` is the FutureExogOptions spelling callers use.
  const zone = options.sineZone ?? options.zone ?? "UTC";
  const selection = selectMultivariateFeatures(wasm, clean, {
    ...options,
    sineZone: zone,
  });
  // Future feature generation can fail (e.g. an unsupported zone for the
  // calendar export): report it as a blocked plan with the reason, never
  // crash the surrounding auto pipeline.
  const future = planFutureExogSafely(
    wasm,
    clean,
    selection.selected,
    options.futureRows,
    { horizon: options.horizon, zone },
  );
  const requestedModels = options.models ?? MULTIVARIATE_MODEL_KEYS;
  const hasFeatures = selection.selected.length > 0;
  let models: MultivariateModelOutcome[] = [];
  if (future.ready && hasFeatures) {
    const run = attempt(() =>
      runMultivariateModels(wasm, clean, selection.selected, future, {
        period: options.period,
        zone,
        models: options.models,
      }),
    );
    if (run.status === "ok") {
      models = run.value;
    } else {
      models = requestedModels.map((key) => ({
        model: key,
        label: MULTIVARIATE_MODEL_LABELS[key],
        outcome: { status: "error", message: run.message, code: run.code },
      }));
    }
  }
  const ok = models.filter((entry) => entry.outcome.status === "ok");
  const scored = ok.flatMap((entry) =>
    entry.outcome.status === "ok" &&
    entry.outcome.value.testMetrics !== null &&
    Number.isFinite(entry.outcome.value.testMetrics.rmse)
      ? [{ entry, rmse: entry.outcome.value.testMetrics.rmse }]
      : [],
  );
  scored.sort((a, b) => a.rmse - b.rmse);
  const best = scored[0]?.entry ?? null;
  const failed = models.filter((entry) => entry.outcome.status === "error");
  let status: MultivariateStageStatus;
  if (!future.ready) {
    status = "blocked";
  } else if (!hasFeatures) {
    status = "error";
  } else if (models.length === 0 || ok.length === 0) {
    status = "error";
  } else if (failed.length > 0) {
    status = "warning";
  } else {
    status = "ok";
  }
  const selectedNote =
    selection.selected.length > 0
      ? `${selection.selected.length} feature(s): ${selection.selected
          .map((feature) => feature.name)
          .join(", ")}`
      : `no feature selected${selection.note !== null ? ` (${selection.note})` : ""}`;
  const detail = !future.ready
    ? `${selectedNote}; exogenous models blocked — ${future.reason ?? "future exogenous values are missing"}`
    : !hasFeatures
      ? `no relevant feature selected${selection.note !== null ? ` (${selection.note})` : ""}; exogenous models need at least one feature`
      : models.length === 0
      ? `${selectedNote}; no exogenous model was requested`
      : `${selectedNote}; ${ok.length}/${models.length} exogenous model(s) ran` +
        (best !== null && best.outcome.status === "ok"
          ? `; best ${best.outcome.value.label} (held-out RMSE ${best.outcome.value.testMetrics?.rmse.toFixed(3)})`
          : "") +
        (failed.length > 0
          ? `; failed: ${failed
              .map(
                (entry) =>
                  `${entry.model} [${entry.outcome.status === "error" ? (entry.outcome.code ?? "ERROR") : "ERROR"}]`,
              )
              .join(", ")}`
          : "");
  return {
    targetName: selection.targetName,
    selection,
    cleaning: {
      rawRows: clean.rawRows,
      cleanedSamples: clean.values.length,
      missingCount: clean.missingCount,
      missingFilledBy: clean.missingFilledBy,
      duplicatesCollapsed: clean.duplicatesCollapsed,
      notes: clean.notes,
    },
    future,
    exogNames: selection.selected.map((feature) => feature.name),
    models,
    best,
    overlay: multivariateOverlay(clean, future, models),
    stage: { status, detail },
  };
}
