// Manual forecast lab: the Analyse & Predict controls the ticket exposes to a
// non-developer, without code or config edits.
//
// It keeps the two feature families distinct:
//   * internal features = the model's own AR/MA/seasonal terms plus the
//     calendar/date sines generated from the time axis;
//   * external/exogenous features = the other CSV columns (or an explicit
//     manual override list) selected against the target.
//
// Every selected exogenous column needs future values for the horizon.
// When they are missing the exogenous models are reported as blocked with
// the reason, never silently fitted as univariate models. Multiple models
// are fitted on the same split and returned together for one overlay graph.
import type { ParsedCsv } from "./csv";
import { errorMessage, formatDateMs } from "./format";
import {
  buildFutureExog,
  buildTrainingExog,
  planFutureExogSafely,
  selectMultivariateFeatures,
  type FutureExogPlan,
  type MultivariateSelection,
} from "./multivariate";
import {
  FORECAST_MODEL_LABELS,
  FUTURE_EXOG_REQUIRED,
  attempt,
  forecastDiagnostics,
  forecastTrainCount,
  futureForecastHorizon,
  isExogenousForecastModel,
  runForecastModel,
  type CleanSeries,
  type ForecastDiagnostic,
  type ForecastExogContext,
  type ForecastModelKey,
  type ForecastOutcome,
  type Section,
} from "./pipeline";
import type { ChartSeries } from "./showcase";
import type { TimeSeriesWasm } from "./wasm";

// Re-exported for the UI/tests that already import it from this module; the
// constant itself lives in pipeline.ts so a blocked bundle forecast carries
// the same code without an import cycle.
export { FUTURE_EXOG_REQUIRED };

export interface HorizonInput {
  /** Parsed horizon, or null for "automatic" (empty input). */
  horizon: number | null;
  error: string | null;
}

/**
 * Parse the horizon control. Empty means automatic (each model keeps its
 * `futureForecastHorizon(n)` default); anything else must be a positive
 * integer, so a typo is explained instead of silently ignored.
 */
export function parseHorizonInput(text: string, max = 500): HorizonInput {
  const trimmed = text.trim();
  if (trimmed === "") {
    return { horizon: null, error: null };
  }
  const value = Number(trimmed);
  if (!Number.isFinite(value) || !Number.isInteger(value) || value < 1) {
    return {
      horizon: null,
      error: `Forecast horizon must be a positive whole number of steps (got “${trimmed}”).`,
    };
  }
  if (value > max) {
    return {
      horizon: null,
      error: `Forecast horizon is capped at ${max} steps (got ${value}).`,
    };
  }
  return { horizon: value, error: null };
}

/**
 * Toggle one exogenous feature in the manual override list. `null` means
 * "automatic": the first toggle materialises the relevance-selected names
 * so the user's click only changes that one entry, never silently drops
 * the rest.
 */
export function toggleFeatureSelection(
  current: readonly string[] | null,
  name: string,
  relevanceSelected: readonly string[],
): string[] {
  const base = current === null ? [...relevanceSelected] : [...current];
  return base.includes(name)
    ? base.filter((entry) => entry !== name)
    : [...base, name];
}

/** Toggle one model in the overlay list (order kept, duplicates removed). */
export function toggleOverlayModel(
  current: readonly ForecastModelKey[],
  key: ForecastModelKey,
): ForecastModelKey[] {
  return current.includes(key)
    ? current.filter((entry) => entry !== key)
    : [...current, key];
}

export interface ExogContextOptions {
  method?: string;
  /** Calendar zone shared by ranking, training and future date features. */
  zone?: string;
  includeCalendarSines?: boolean;
  /** Manual override: undefined = relevance selection, [] = none. */
  selectedFeatureNames?: string[];
  /** Parsed future rows (timestamp + external columns named as in the upload). */
  futureRows?: ParsedCsv | null;
  /** Beyond-the-end horizon (default `futureForecastHorizon(n)`). */
  horizon?: number;
}

export interface ExogContextPreparation {
  selection: MultivariateSelection;
  future: FutureExogPlan;
  /** Training/future matrices, null when nothing is selected or they are incomplete. */
  context: ForecastExogContext | null;
  /** Why the matrices could not be built although features are selected. */
  blockedReason: string | null;
}

/**
 * One preparation path for the manual bundle and the forecast lab: rank the
 * external columns and date sines against the target, plan/validate the
 * future rows, and build the training/future matrices only when every
 * required future value exists. `zone` is threaded through all three steps so
 * a DST axis is ranked, fitted and extended in the same calendar.
 */
export function prepareExogContext(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  options: ExogContextOptions = {},
): ExogContextPreparation {
  const zone = options.zone ?? "UTC";
  const horizon = options.horizon ?? futureForecastHorizon(clean.timestamps.length);
  const selection = selectMultivariateFeatures(wasm, clean, {
    method: options.method,
    sineZone: zone,
    includeCalendarSines: options.includeCalendarSines,
    selectedFeatureNames: options.selectedFeatureNames,
  });
  const future = planFutureExogSafely(
    wasm,
    clean,
    selection.selected,
    options.futureRows,
    { horizon, zone },
  );
  let context: ForecastExogContext | null = null;
  let blockedReason: string | null = null;
  if (selection.selected.length > 0) {
    if (future.ready) {
      try {
        const training = buildTrainingExog(wasm, clean, selection.selected, zone);
        const beyond = buildFutureExog(selection.selected, future);
        context = {
          exog: training.matrix,
          futureExog: beyond.matrix,
          nExog: training.nExog,
        };
      } catch (error) {
        blockedReason = errorMessage(error);
      }
    } else {
      blockedReason = future.reason ?? "future exogenous values are incomplete";
    }
  }
  return { selection, future, context, blockedReason };
}

export interface ForecastLabOptions {
  /** Models fitted for the overlay; the single manual picker model is included by the caller. */
  models: readonly ForecastModelKey[];
  /** Manual exog override: undefined = relevance-selected, [] = none. */
  selectedFeatureNames?: string[];
  /** Beyond-the-end horizon (default `futureForecastHorizon(n)`). */
  horizon?: number;
  /** Parsed future rows (timestamp + exogenous columns named as in the upload). */
  futureRows?: ParsedCsv | null;
  /** Detected seasonal period, shared with the analysis bundle. */
  period?: number | null;
  /** Calendar zone for date-derived features. */
  zone?: string;
  method?: string;
  includeCalendarSines?: boolean;
  /** Ask the interval-capable exports for 95% bounds. */
  intervals?: boolean;
  /**
   * Outcomes already computed elsewhere (the manual bundle's headline
   * forecast) so the primary model is not fitted twice in one render.
   */
  reuse?: Partial<Record<ForecastModelKey, Section<ForecastOutcome>>>;
}

export interface ForecastLabModelEntry {
  model: ForecastModelKey;
  label: string;
  outcome: Section<ForecastOutcome>;
  /** Non-null when an exog model was blocked before fitting. */
  blockedReason: string | null;
}

export interface ForecastLabDiagnosticEntry {
  model: ForecastModelKey;
  label: string;
  notes: ForecastDiagnostic[];
}

export interface ForecastLabResult {
  horizon: number;
  selection: MultivariateSelection;
  future: FutureExogPlan;
  /** Cleaning counts carried through from the shared cleaning stage. */
  cleaning: {
    rawRows: number;
    cleanedSamples: number;
    missingCount: number;
    missingFilledBy: string | null;
    duplicatesCollapsed: number;
    notes: string[];
  };
  exogNames: string[];
  /** Training/future exogenous matrices, null when nothing is selected or they are incomplete. */
  exogContext: ForecastExogContext | null;
  /** Why the exog matrices could not be built although features are selected. */
  exogBlockedReason: string | null;
  models: ForecastLabModelEntry[];
  /** Successful model with the lowest held-out RMSE, else null. */
  best: ForecastLabModelEntry | null;
  overlay: ChartSeries[];
  diagnostics: ForecastLabDiagnosticEntry[];
  stage: { status: "ok" | "warning" | "blocked" | "error"; detail: string };
}

/**
 * Overlay graph shared by every successful model: the observed held-out
 * tail first, then each model's held-out forecast continuing into its
 * beyond-the-end segment. Interval bounds (when requested and returned)
 * become their own labelled series so the legend/toggles can hide them.
 */
export function forecastLabOverlay(
  clean: CleanSeries,
  future: FutureExogPlan,
  models: readonly ForecastLabModelEntry[],
): ChartSeries[] {
  const n = clean.timestamps.length;
  const trainCount = forecastTrainCount(n);
  const labelAt = (index: number): string =>
    index < n
      ? formatDateMs(clean.timestamps[index] as bigint)
      : formatDateMs(
          future.futureTimestamps[index - n] ??
            future.futureTimestamps[0] ??
            0n,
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
  const usedNames = new Set<string>(["observed (held-out)"]);
  const uniqueName = (name: string, model: ForecastModelKey): string => {
    if (!usedNames.has(name)) {
      usedNames.add(name);
      return name;
    }
    const withModel = `${name} (${model})`;
    let candidate = withModel;
    let suffix = 2;
    while (usedNames.has(candidate)) {
      candidate = `${withModel} ${suffix}`;
      suffix += 1;
    }
    usedNames.add(candidate);
    return candidate;
  };
  for (const { model, outcome } of models) {
    if (outcome.status !== "ok") {
      continue;
    }
    const value = outcome.value;
    const name = uniqueName(value.label, model);
    series.push({
      name,
      dashed: true,
      data: [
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
      ],
    });
    const bounds: [string, number[] | null | undefined, number[] | null | undefined][] = [
      ["lower 95%", value.lower, value.futureLower],
      ["upper 95%", value.upper, value.futureUpper],
    ];
    for (const [suffix, heldOut, beyond] of bounds) {
      if (!heldOut || !beyond) {
        continue;
      }
      series.push({
        name: uniqueName(`${value.label} ${suffix}`, model),
        dashed: true,
        data: [
          ...heldOut.map((bound, i) => ({
            index: trainCount + i,
            label: labelAt(trainCount + i),
            value: bound,
          })),
          ...beyond.map((bound, i) => ({
            index: n + i,
            label: labelAt(n + i),
            value: bound,
          })),
        ],
      });
    }
  }
  return series;
}

/**
 * Fit every requested model on one split with the same exogenous context
 * and horizon, then return the overlay, per-model diagnostics and the
 * selection/cleaning story the UI renders.
 */
export function runForecastLab(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  options: ForecastLabOptions,
): ForecastLabResult {
  const n = clean.timestamps.length;
  const horizon = options.horizon ?? futureForecastHorizon(n);
  if (!Number.isInteger(horizon) || horizon < 1) {
    throw new Error(
      `forecast horizon must be a positive integer (got ${String(horizon)})`,
    );
  }
  const zone = options.zone ?? "UTC";
  const {
    selection,
    future,
    context: exogContext,
    blockedReason: exogBlockedReason,
  } = prepareExogContext(wasm, clean, {
    method: options.method,
    zone,
    includeCalendarSines: options.includeCalendarSines,
    selectedFeatureNames: options.selectedFeatureNames,
    futureRows: options.futureRows,
    horizon,
  });

  const requested = [...new Set(options.models)];
  const models: ForecastLabModelEntry[] = requested.map((model) => {
    const reused = options.reuse?.[model];
    if (reused !== undefined) {
      return {
        model,
        label:
          reused.status === "ok"
            ? reused.value.label
            : FORECAST_MODEL_LABELS[model],
        outcome: reused,
        blockedReason:
          reused.status === "error" && reused.code === FUTURE_EXOG_REQUIRED
            ? reused.message.replace(
                new RegExp(`^\\[${FUTURE_EXOG_REQUIRED}\\]\\s*`),
                "",
              )
            : null,
      };
    }
    if (
      isExogenousForecastModel(model) &&
      selection.selected.length > 0 &&
      exogContext === null
    ) {
      const reason =
        exogBlockedReason ??
        "future exogenous values are required for the selected features";
      return {
        model,
        label: FORECAST_MODEL_LABELS[model],
        outcome: {
          status: "error",
          message: `[${FUTURE_EXOG_REQUIRED}] ${reason}`,
          code: FUTURE_EXOG_REQUIRED,
        },
        blockedReason: reason,
      };
    }
    const outcome = attempt(() =>
      runForecastModel(
        wasm,
        model,
        clean.timestamps,
        clean.values,
        options.period ?? null,
        exogContext ?? undefined,
        { futureSteps: horizon, intervals: options.intervals },
      ),
    );
    return {
      model,
      label:
        outcome.status === "ok" ? outcome.value.label : FORECAST_MODEL_LABELS[model],
      outcome,
      blockedReason: null,
    };
  });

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
  const diagnostics: ForecastLabDiagnosticEntry[] = ok.flatMap((entry) => {
    if (entry.outcome.status !== "ok") {
      return [];
    }
    const notes = forecastDiagnostics(entry.outcome.value, {
      values: clean.values,
    });
    return notes.length === 0
      ? []
      : [{ model: entry.model, label: entry.outcome.value.label, notes }];
  });

  const exogLabel =
    selection.selected.length > 0
      ? `${selection.selected.length} exogenous feature(s): ${selection.selected
          .map((feature) => feature.name)
          .join(", ")}`
      : `no exogenous feature selected${selection.note !== null ? ` (${selection.note})` : ""}`;
  const exogModelRequested = requested.some((model) =>
    isExogenousForecastModel(model),
  );
  const exogIsBlocked =
    exogContext === null && selection.selected.length > 0 && exogModelRequested;
  const detail = `${exogLabel}; horizon ${horizon} step(s); ${ok.length}/${models.length} model(s) fitted` +
    (best !== null && best.outcome.status === "ok"
      ? `; best held-out RMSE ${best.outcome.value.testMetrics?.rmse.toFixed(3)} (${best.outcome.value.label})`
      : "") +
    (exogIsBlocked
      ? `; exogenous models blocked: ${exogBlockedReason ?? "future values missing"}`
      : "") +
    (failed.length > 0
      ? `; failed: ${failed
          .map(
            (entry) =>
              `${entry.model} [${entry.outcome.status === "error" ? (entry.outcome.code ?? "ERROR") : "ERROR"}]`,
          )
          .join(", ")}`
      : "");
  const status: ForecastLabResult["stage"]["status"] =
    models.length === 0
      ? "error"
      : exogIsBlocked
        ? "blocked"
        : ok.length === 0
          ? "error"
          : failed.length > 0
            ? "warning"
            : "ok";

  return {
    horizon,
    selection,
    future,
    cleaning: {
      rawRows: clean.rawRows,
      cleanedSamples: clean.values.length,
      missingCount: clean.missingCount,
      missingFilledBy: clean.missingFilledBy,
      duplicatesCollapsed: clean.duplicatesCollapsed,
      notes: clean.notes,
    },
    exogNames: selection.selected.map((feature) => feature.name),
    exogContext,
    exogBlockedReason,
    models,
    best,
    overlay: forecastLabOverlay(clean, future, models),
    diagnostics,
    stage: { status, detail },
  };
}
