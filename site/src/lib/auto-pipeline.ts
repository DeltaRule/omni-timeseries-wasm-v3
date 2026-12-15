// Auto mode: one dropped CSV -> NaN removal -> analyse -> feature
// selection -> prediction, in that fixed order, with the choices a
// manual user would otherwise have to make (selection method, forecast
// model) made automatically and reported, not hidden.
//
// This is *site-level* orchestration of the same explicit WASM exports
// the manual page uses (the crate itself still has no automatic
// lag/period/order/model selection inside any export — see
// docs/api-reference.md §5). Every stage is attempted independently
// and captured as a Section with its stable `[CODE]` error when it
// cannot run on this dataset, so one failing stage (e.g. every
// forecast on a 3-sample file) never kills the others; the stage list
// the UI renders as a stepper is built here, in execution order.
//
// Order is load-bearing and tested (auto-pipeline.test.ts records the
// stub call sequence): `runAutoPipelineFromParsed` runs
// `cleanSeries` (sort / de-duplicate / fill missing samples through
// `interpolate_series` / `impute_series`) *before* any
// `feature_selection_series` call, which runs before any forecast
// export. Feature selection and prediction therefore only ever see
// the cleaned, finite, strictly-increasing series.
import type { ParsedCsv } from "./csv";
import { errorMessage } from "./format";
import {
  FALLBACK_SEASONAL_PERIOD,
  FORECAST_MODEL_KEYS,
  attempt,
  cleanSeries,
  estimatePeriod,
  forecastTrainCount,
  runAdfTest,
  runFeatureRanking,
  runForecastModel,
  selectCleanColumn,
  type CleanSeries,
  type FeatureRanking,
  type ForecastModelKey,
  type ForecastOutcome,
  type Section,
} from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

export type AutoStageId = "clean" | "analyse" | "features" | "forecast";

export interface AutoStage {
  id: AutoStageId;
  label: string;
  status: "ok" | "error";
  /** One-line, human-readable outcome for the stepper. */
  detail: string;
}

export interface AutoPipelineResult {
  /** Cleaned series (all value columns), or null when cleaning failed. */
  clean: CleanSeries | null;
  /** Detected seasonal period, or null (see AnalysisBundle.period). */
  period: number | null;
  /** Stages in execution order: clean -> analyse -> features -> forecast. */
  stages: AutoStage[];
  /** Per-method feature rankings (auto methods only), best-first rows inside. */
  featureRankings: Section<FeatureRanking>[];
  /** Cross-method consensus ranking (mean rank, see consensusRanking). */
  consensus: ConsensusFeature[];
  /** Consensus winner, or null when no method produced a ranking. */
  bestLag: ConsensusFeature | null;
  /** Every forecast model attempted, in FORECAST_MODEL_KEYS order. */
  forecastCandidates: ForecastCandidate[];
  /**
   * Winning forecast: lowest held-out RMSE among successful models
   * (training RMSE breaks ties; see pickBestForecast), or null when
   * no model ran. Labelled in the UI as selected *on* the held-out
   * slice, so that score is a selection score, not an untouched
   * test score.
   */
  bestForecast: ForecastOutcome | null;
  /** Descriptive statistics (analyse stage), when it ran. */
  descriptive: Section<number[]>;
  /** ADF result + lag actually used (analyse stage), when it ran. */
  adf: Section<number[]>;
  adfLag: number | null;
}

export interface ForecastCandidate {
  model: ForecastModelKey;
  outcome: Section<ForecastOutcome>;
}

export interface ConsensusFeature {
  /** Consensus rank (1 = best). */
  rank: number;
  lag: number;
  feature: string;
  /**
   * Mean of this lag's 1-based ranks across the methods that ranked
   * it; a method whose (possibly shrunk) matrix did not include the
   * lag contributes one past its last rank.
   */
  meanRank: number;
  /** Number of auto methods that produced a ranking including this lag. */
  methodsIncluding: number;
}

/**
 * Methods auto mode always tries. `mutual_info` is O(rows^2) per
 * feature in the WASM export, so it joins only for series small
 * enough that it stays interactive (and its own work budget still
 * guards the call); on larger series it remains available in manual
 * mode. Pearson/Spearman/F are cheap and complementary (linear /
 * rank-monotone / regression effect size).
 */
export const AUTO_FEATURE_METHODS_ALWAYS = [
  "pearson",
  "spearman",
  "f_regression",
] as const;

export const AUTO_MUTUAL_INFO_MAX_SAMPLES = 2000;

export function autoFeatureMethodsForLength(n: number): string[] {
  return n <= AUTO_MUTUAL_INFO_MAX_SAMPLES
    ? [...AUTO_FEATURE_METHODS_ALWAYS, "mutual_info"]
    : [...AUTO_FEATURE_METHODS_ALWAYS];
}

/**
 * Consensus (Borda-style mean rank) over per-method rankings. Scores
 * from different methods live on different scales and must never be
 * compared directly, but ranks are commensurate: a lag every method
 * ranks near the top wins. A method that shrank its lag matrix
 * (`runFeatureRanking`'s labelled NON_FINITE_RESULT fallback) or
 * failed outright contributes `rows.length + 1` for lags it did not
 * rank — penalising lags only one method could even include — while
 * `methodsIncluding` still reports how many rankings contained it.
 * Ties break to the smaller lag (the more parsimonious feature).
 */
export function consensusRanking(
  rankings: readonly FeatureRanking[],
): ConsensusFeature[] {
  if (rankings.length === 0) {
    return [];
  }
  const globalMaxLag = rankings.reduce(
    (max, ranking) => Math.max(max, ...ranking.rows.map((row) => row.lag), 0),
    0,
  );
  const byLag = new Map<number, { rankSum: number; including: number }>();
  for (const ranking of rankings) {
    const rankByLag = new Map(ranking.rows.map((row) => [row.lag, row.rank] as const));
    for (let lag = 1; lag <= globalMaxLag; lag += 1) {
      const entry = byLag.get(lag) ?? { rankSum: 0, including: 0 };
      const rank = rankByLag.get(lag);
      if (rank !== undefined) {
        entry.rankSum += rank;
        entry.including += 1;
      } else {
        entry.rankSum += ranking.rows.length + 1;
      }
      byLag.set(lag, entry);
    }
  }
  return [...byLag.entries()]
    .map(([lag, entry]) => ({
      lag,
      feature: `lag ${lag}`,
      meanRank: entry.rankSum / rankings.length,
      methodsIncluding: entry.including,
    }))
    .sort((a, b) => a.meanRank - b.meanRank || a.lag - b.lag)
    .map((entry, i) => ({ ...entry, rank: i + 1 }));
}

/**
 * Pick the winning forecast among attempted candidates: lowest
 * held-out (test-slice) RMSE wins — that is the score a user asks
 * "which model predicted best?" — with training RMSE breaking ties
 * and FORECAST_MODEL_KEYS order as the final deterministic
 * tie-break. Candidates whose held-out scoring itself failed
 * (testMetrics null) fall back to their training RMSE so a scored
 * model is never discarded over an unscorable tail. Non-finite
 * scores are skipped (the WASM boundary already guarantees finite
 * outputs, so this is defence in depth, tested with stubs).
 */
export function pickBestForecast(
  candidates: readonly ForecastCandidate[],
): ForecastOutcome | null {
  const scored: { outcome: ForecastOutcome; heldOut: number; order: number }[] = [];
  for (const candidate of candidates) {
    if (candidate.outcome.status !== "ok") {
      continue;
    }
    const outcome = candidate.outcome.value;
    const heldOut = outcome.testMetrics?.rmse ?? outcome.trainMetrics.rmse;
    if (!Number.isFinite(heldOut) || !Number.isFinite(outcome.trainMetrics.rmse)) {
      continue;
    }
    scored.push({
      outcome,
      heldOut,
      order: FORECAST_MODEL_KEYS.indexOf(candidate.model),
    });
  }
  scored.sort(
    (a, b) =>
      a.heldOut - b.heldOut ||
      a.outcome.trainMetrics.rmse - b.outcome.trainMetrics.rmse ||
      a.order - b.order,
  );
  return scored[0]?.outcome ?? null;
}

/** Stage 1 detail from a cleaned series (what NaN removal did). */
export function cleanStageDetail(clean: CleanSeries): string {
  const fill =
    clean.missingCount > 0
      ? `${clean.missingCount} missing sample(s) removed/filled (${clean.missingFilledBy ?? "filled"})`
      : "no missing samples";
  const dupes =
    clean.duplicatesCollapsed > 0
      ? `, ${clean.duplicatesCollapsed} duplicate timestamp(s) collapsed`
      : "";
  return `${clean.rawRows} row(s) -> ${clean.values.length} cleaned sample(s); ${fill}${dupes}`;
}

function errorDetail(section: Section<unknown>): string {
  return section.status === "error" ? section.message : "";
}

function skippedStages(after: AutoStageId, reason: string): AutoStage[] {
  const order: AutoStageId[] = ["clean", "analyse", "features", "forecast"];
  const labels: Record<AutoStageId, string> = {
    clean: "NaN removal & cleaning",
    analyse: "Analyse",
    features: "Feature selection",
    forecast: "Prediction",
  };
  return order
    .filter((id) => order.indexOf(id) > order.indexOf(after))
    .map((id) => ({
      id,
      label: labels[id],
      status: "error" as const,
      detail: `skipped — ${reason}`,
    }));
}

/**
 * Run stages 2-4 on an already-cleaned series: analyse (period,
 * descriptive stats, ADF) -> feature selection (every auto method +
 * consensus) -> prediction (every model + best-model pick). Stage 1
 * (cleaning) has already happened by the time this is called; its
 * stepper entry is derived from the cleaned series' own report.
 */
export function runAutoPipeline(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
): AutoPipelineResult {
  const { timestamps, values } = clean;
  const trainCount = forecastTrainCount(values.length);
  const period = estimatePeriod(wasm, timestamps, values, trainCount);
  const effectivePeriod = period ?? FALLBACK_SEASONAL_PERIOD;

  // --- Analyse -------------------------------------------------------
  const descriptive = attempt(() => [...wasm.descriptive_stats_series(timestamps, values)]);
  const adfAttempt = attempt(() => runAdfTest(wasm, timestamps, values));
  const adf: Section<number[]> =
    adfAttempt.status === "ok"
      ? { status: "ok", value: adfAttempt.value.values }
      : adfAttempt;
  const adfLag = adfAttempt.status === "ok" ? adfAttempt.value.lag : null;
  const analyseOk = descriptive.status === "ok";
  const analyseStage: AutoStage = {
    id: "analyse",
    label: "Analyse",
    status: analyseOk ? "ok" : "error",
    detail: analyseOk
      ? `${values.length} samples; ${
          period !== null
            ? `seasonal period ≈ ${period}`
            : `no seasonal period detected (fallback ${FALLBACK_SEASONAL_PERIOD} only where an export requires one)`
        }${adf.status === "ok" ? `; ADF(p=${adfLag}) = ${formatStageNumber(adf.value[0])}` : ""}`
      : errorDetail(descriptive),
  };

  // --- Feature selection (before prediction, per the ticket order) ---
  const featureRankings = autoFeatureMethodsForLength(values.length).map((method) =>
    attempt(() => runFeatureRanking(wasm, timestamps, values, method)),
  );
  const okRankings = featureRankings.flatMap((s) => (s.status === "ok" ? [s.value] : []));
  const consensus = consensusRanking(okRankings);
  const bestLag = consensus[0] ?? null;
  const firstFeatureError = featureRankings.find((s) => s.status === "error");
  const featuresStage: AutoStage = {
    id: "features",
    label: "Feature selection",
    status: bestLag !== null ? "ok" : "error",
    detail:
      bestLag !== null
        ? `best lag ${bestLag.lag} (mean rank ${formatStageNumber(bestLag.meanRank)} across ${okRankings.length} method(s): ${okRankings.map((r) => r.method).join(", ")})`
        : firstFeatureError !== undefined
          ? errorDetail(firstFeatureError)
          : "no feature ranking produced",
  };

  // --- Prediction: every model, best by held-out RMSE ----------------
  const forecastCandidates: ForecastCandidate[] = FORECAST_MODEL_KEYS.map((model) => ({
    model,
    outcome: attempt(() => runForecastModel(wasm, model, timestamps, values, effectivePeriod)),
  }));
  const bestForecast = pickBestForecast(forecastCandidates);
  const firstForecastError = forecastCandidates.find(
    (c) => c.outcome.status === "error",
  );
  const forecastStage: AutoStage = {
    id: "forecast",
    label: "Prediction",
    status: bestForecast !== null ? "ok" : "error",
    detail:
      bestForecast !== null
        ? `best ${bestForecast.label} — held-out RMSE ${formatStageNumber(bestForecast.testMetrics?.rmse ?? bestForecast.trainMetrics.rmse)} (of ${forecastCandidates.filter((c) => c.outcome.status === "ok").length}/${forecastCandidates.length} models that ran)`
        : firstForecastError?.outcome.status === "error"
          ? errorDetail(firstForecastError.outcome)
          : "no forecast model ran",
  };

  return {
    clean,
    period,
    stages: [
      {
        id: "clean",
        label: "NaN removal & cleaning",
        status: "ok",
        detail: cleanStageDetail(clean),
      },
      analyseStage,
      featuresStage,
      forecastStage,
    ],
    featureRankings,
    consensus,
    bestLag,
    forecastCandidates,
    bestForecast,
    descriptive,
    adf,
    adfLag,
  };
}

function formatStageNumber(value: number | undefined): string {
  return value !== undefined && Number.isFinite(value) ? value.toFixed(3) : "—";
}

/**
 * The full auto pipeline from a freshly dropped CSV, in strict
 * ticket order: (1) NaN removal & cleaning via `cleanSeries`,
 * (2) analyse, (3) feature selection, (4) prediction. When cleaning
 * itself fails (e.g. an all-missing column — refusing to fabricate
 * zeros), later stages are reported as skipped instead of running
 * on invented data, and `clean` is null.
 */
export function runAutoPipelineFromParsed(
  wasm: TimeSeriesWasm,
  parsed: ParsedCsv,
  columnIndex = 0,
): AutoPipelineResult {
  let clean: CleanSeries;
  try {
    clean = selectCleanColumn(cleanSeries(wasm, parsed), columnIndex);
  } catch (error) {
    const message = errorMessage(error);
    return {
      clean: null,
      period: null,
      stages: [
        {
          id: "clean",
          label: "NaN removal & cleaning",
          status: "error",
          detail: message,
        },
        ...skippedStages("clean", "cleaning failed"),
      ],
      featureRankings: [],
      consensus: [],
      bestLag: null,
      forecastCandidates: [],
      bestForecast: null,
      descriptive: { status: "error", message, code: null },
      adf: { status: "error", message, code: null },
      adfLag: null,
    };
  }
  return runAutoPipeline(wasm, clean);
}
