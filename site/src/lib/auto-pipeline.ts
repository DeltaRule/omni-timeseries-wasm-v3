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
import { errorMessage, formatInt } from "./format";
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
  type AnalysisBundle,
  type AnalysisBundleReuse,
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

export type ForecastMetricValues = NonNullable<ForecastOutcome["testMetrics"]>;

/**
 * How the auto winner was ranked. `"held-out"`: every ranked pool
 * member had a held-out RMSE and the winner minimises it (that score
 * is therefore a *selection* score). `"training"`: no model produced
 * a held-out score, so the winner minimises training RMSE instead —
 * the UI must say so and must never present that number as held-out.
 * The two pools are never compared against each other: a training
 * RMSE and a held-out RMSE measure different slices and are not
 * commensurate ranking keys.
 */
export type ForecastSelectionBasis = "held-out" | "training";

export interface ForecastPick {
  outcome: ForecastOutcome;
  basis: ForecastSelectionBasis;
  /** RMSE that ranked this outcome (held-out slice, or training slice when basis is "training"). */
  score: number;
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
   * Winning forecast pick, or null when no model produced a usable
   * score. `basis` says which slice ranked it (see
   * ForecastSelectionBasis); when it is "held-out" the score is a
   * selection score, labelled as such in the UI.
   */
  bestForecast: ForecastPick | null;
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

export interface RankedForecastCandidate {
  candidate: ForecastCandidate;
  /**
   * Ranking pool: held-out-scored models first, then models with only
   * a training score, then failed/unscorable attempts. Pools are
   * never interleaved — see ForecastSelectionBasis.
   */
  basis: ForecastSelectionBasis | "unscorable";
  /** Ranking RMSE within its pool (null when failed/unscorable). */
  score: number | null;
  /** Index in FORECAST_MODEL_KEYS (final deterministic tie-break). */
  order: number;
}

const FORECAST_POOL_ORDER: Record<RankedForecastCandidate["basis"], number> = {
  "held-out": 0,
  training: 1,
  unscorable: 2,
};

function finiteOrInfinity(value: number): number {
  return Number.isFinite(value) ? value : Number.POSITIVE_INFINITY;
}

/**
 * Order every attempted forecast candidate the way the leaderboard
 * must show it, faithful to `pickBestForecast`'s rules:
 *
 * 1. Held-out pool (finite held-out RMSE): ascending held-out RMSE,
 *    then ascending training RMSE, then FORECAST_MODEL_KEYS order.
 * 2. Training-only pool (ran, but no usable held-out score):
 *    ascending training RMSE, then model order. Every member ranks
 *    below every held-out-pool member regardless of the numbers —
 *    held-out and training RMSEs are never compared directly.
 * 3. Failed/unscorable attempts: model order, last.
 *
 * The comparator is total and explicit (every tie-break is a key),
 * so the table order never depends on sort stability.
 */
export function rankForecastCandidates(
  candidates: readonly ForecastCandidate[],
): RankedForecastCandidate[] {
  const ranked: RankedForecastCandidate[] = candidates.map((candidate, index) => {
    const keyIndex = FORECAST_MODEL_KEYS.indexOf(candidate.model);
    const order = keyIndex >= 0 ? keyIndex : FORECAST_MODEL_KEYS.length + index;
    if (candidate.outcome.status !== "ok") {
      return { candidate, basis: "unscorable" as const, score: null, order };
    }
    const outcome = candidate.outcome.value;
    const heldOutRmse = outcome.testMetrics?.rmse;
    if (heldOutRmse !== undefined && Number.isFinite(heldOutRmse)) {
      return { candidate, basis: "held-out" as const, score: heldOutRmse, order };
    }
    if (Number.isFinite(outcome.trainMetrics.rmse)) {
      return {
        candidate,
        basis: "training" as const,
        score: outcome.trainMetrics.rmse,
        order,
      };
    }
    return { candidate, basis: "unscorable" as const, score: null, order };
  });
  const trainTieBreak = (entry: RankedForecastCandidate): number =>
    entry.candidate.outcome.status === "ok"
      ? finiteOrInfinity(entry.candidate.outcome.value.trainMetrics.rmse)
      : Number.POSITIVE_INFINITY;
  return ranked.sort((a, b) => {
    const pool = FORECAST_POOL_ORDER[a.basis] - FORECAST_POOL_ORDER[b.basis];
    if (pool !== 0) {
      return pool;
    }
    if (a.basis === "held-out") {
      return (
        (a.score as number) - (b.score as number) ||
        trainTieBreak(a) - trainTieBreak(b) ||
        a.order - b.order
      );
    }
    if (a.basis === "training") {
      return (a.score as number) - (b.score as number) || a.order - b.order;
    }
    return a.order - b.order;
  });
}

/**
 * Pick the winning forecast among attempted candidates, on a single
 * declared basis: if any candidate has a finite held-out RMSE, the
 * winner is the held-out pool's best (lowest held-out RMSE, then
 * lowest training RMSE, then FORECAST_MODEL_KEYS order) — candidates
 * without a held-out score are *not* ranked against it on their
 * training RMSE. Only when no candidate has a held-out score does
 * the pick fall back to the training pool, and then `basis` says
 * `"training"` so callers label it as such. Null when nothing ran
 * with a finite score. Non-finite scores are skipped (the WASM
 * boundary already guarantees finite outputs, so this is defence in
 * depth, tested with stubs).
 */
export function pickBestForecast(
  candidates: readonly ForecastCandidate[],
): ForecastPick | null {
  const [first] = rankForecastCandidates(candidates);
  if (first === undefined || first.basis === "unscorable" || first.score === null) {
    return null;
  }
  if (first.candidate.outcome.status !== "ok") {
    return null;
  }
  return {
    outcome: first.candidate.outcome.value,
    basis: first.basis,
    score: first.score,
  };
}

/**
 * The bundle sections an auto run already computed on this series,
 * for `runAnalysisBundle(..., reuse)` in auto mode: reusing them
 * means the synchronous period estimate, descriptive stats, ADF,
 * the manual method's ranking, and the manual model's forecast run
 * once (inside the auto pipeline), not twice (auto + bundle). A
 * manual method auto mode did not attempt (mutual_info on a large
 * series) is simply absent, and the bundle computes just that one.
 */
export function analysisBundleReuseFromAuto(
  auto: AutoPipelineResult,
  method: string,
  model: ForecastModelKey,
  sampleCount: number,
): AnalysisBundleReuse {
  const reuse: AnalysisBundleReuse = {
    period: auto.period,
    descriptive: auto.descriptive,
    adf: auto.adf,
    adfLag: auto.adfLag,
  };
  const methodIndex = autoFeatureMethodsForLength(sampleCount).indexOf(method);
  const ranking =
    methodIndex >= 0 ? auto.featureRankings[methodIndex] : undefined;
  if (ranking !== undefined) {
    reuse.features = ranking;
  }
  const candidate = auto.forecastCandidates.find((c) => c.model === model);
  if (candidate !== undefined) {
    reuse.forecast = candidate.outcome;
  }
  return reuse;
}

export interface HeadlineForecast {
  outcome: ForecastOutcome | null;
  source: "auto" | "manual" | null;
  /** Auto ranking basis; null in manual mode (the user picked the model). */
  selectionBasis: ForecastSelectionBasis | null;
  /** Genuine held-out metrics (auto held-out pick, or a manual model's slice it was not selected on); null for a training-basis pick/none. */
  heldOutMetrics: ForecastMetricValues | null;
  /** Metrics to headline: held-out when available, else the training metrics that selected an auto training-basis pick. */
  headlineMetrics: ForecastMetricValues | null;
}

/**
 * Headline forecast for the active mode — strictly mode-exclusive:
 * in auto mode the headline is the auto pick (or nothing when auto
 * produced none); the manual model's metrics are never substituted.
 * In manual mode the headline is the manually selected model's
 * outcome and the auto pick (which does not run) is ignored.
 */
export function resolveHeadlineForecast(
  mode: "auto" | "manual",
  autoPick: ForecastPick | null,
  manualForecast: Section<ForecastOutcome> | null | undefined,
): HeadlineForecast {
  if (mode === "auto") {
    if (autoPick === null) {
      return {
        outcome: null,
        source: null,
        selectionBasis: null,
        heldOutMetrics: null,
        headlineMetrics: null,
      };
    }
    const heldOutMetrics =
      autoPick.basis === "held-out" ? (autoPick.outcome.testMetrics ?? null) : null;
    return {
      outcome: autoPick.outcome,
      source: "auto",
      selectionBasis: autoPick.basis,
      heldOutMetrics,
      headlineMetrics: heldOutMetrics ?? autoPick.outcome.trainMetrics,
    };
  }
  const outcome =
    manualForecast?.status === "ok" ? manualForecast.value : null;
  const heldOutMetrics = outcome?.testMetrics ?? null;
  return {
    outcome,
    source: outcome !== null ? "manual" : null,
    selectionBasis: null,
    heldOutMetrics,
    headlineMetrics: heldOutMetrics,
  };
}

export interface HeadlineBestLag {
  lag: number;
  score: number;
  source: "auto" | "manual";
  /** Auto consensus mean rank (auto only). */
  meanRank: number | null;
  /** Manual method that produced the ranking (manual only). */
  method: string | null;
}

/**
 * Headline best lag for the active mode — strictly mode-exclusive
 * (see `resolveHeadlineForecast`): auto shows the consensus winner
 * or nothing, manual shows the selected method's top row or nothing.
 */
export function resolveHeadlineBestLag(
  mode: "auto" | "manual",
  autoBestLag: ConsensusFeature | null,
  manualFeatures: Section<FeatureRanking> | null | undefined,
): HeadlineBestLag | null {
  if (mode === "auto") {
    return autoBestLag === null
      ? null
      : {
          lag: autoBestLag.lag,
          score: autoBestLag.meanRank,
          source: "auto",
          meanRank: autoBestLag.meanRank,
          method: null,
        };
  }
  const top =
    manualFeatures?.status === "ok" ? manualFeatures.value.rows[0] : undefined;
  return top === undefined
    ? null
    : {
        lag: top.lag,
        score: top.score,
        source: "manual",
        meanRank: null,
        method:
          manualFeatures?.status === "ok" ? manualFeatures.value.method : null,
      };
}

export interface HeadlineAdf {
  lag: number | null;
  /** ADF p-value (index 1) when the active mode's ADF ran, else undefined. */
  pValue: number | undefined;
  source: "auto" | "manual" | null;
}

/** Headline ADF p-value/lag for the active mode (never the other mode's). */
export function resolveHeadlineAdf(
  mode: "auto" | "manual",
  autoAdf: { adf: Section<number[]>; adfLag: number | null } | null,
  manualAdf: { adf: Section<number[]>; adfLag: number | null } | null,
): HeadlineAdf {
  const active = mode === "auto" ? autoAdf : manualAdf;
  if (active === null) {
    return { lag: null, pValue: undefined, source: null };
  }
  return {
    lag: active.adfLag,
    pValue: active.adf.status === "ok" ? (active.adf.value[1] as number) : undefined,
    source: mode,
  };
}

export interface PipelineStep {
  label: string;
  status: "done" | "error" | "waiting";
  detail: string;
}

export interface PipelineStepsInput {
  parsed: ParsedCsv | null;
  /** Display name for the uploaded/bundled dataset (step 1 detail). */
  datasetLabel: string;
  cleanError: string | null;
  activeClean: CleanSeries | null;
  mode: "auto" | "manual";
  autoResult: AutoPipelineResult | null;
  bundle: AnalysisBundle | null;
  /** Manual feature-selection method (manual-mode step details). */
  manualMethod: string;
}

/**
 * The five-step stepper derivation, faithful to the active mode:
 * auto steps 3–5 come only from the auto pipeline's own stage list
 * (which itself requires every analyse sub-step to have run — see
 * `runAutoPipeline`), manual steps only from the bundle sections,
 * and neither mode borrows the other's results. Manual "analyse"
 * needs both descriptive stats *and* ADF ok, naming whichever failed.
 */
export function buildPipelineSteps(input: PipelineStepsInput): PipelineStep[] {
  const { parsed, datasetLabel, cleanError, activeClean, mode, autoResult, bundle } =
    input;
  const autoStage = (id: AutoStageId) =>
    mode === "auto" ? autoResult?.stages.find((stage) => stage.id === id) : undefined;
  const stageStep = (
    label: string,
    id: AutoStageId,
    manualOk: boolean | null,
    manualDetail: string,
    waitingDetail = "Waiting for cleaning.",
  ): PipelineStep => {
    if (!activeClean) {
      return { label, status: "waiting", detail: waitingDetail };
    }
    const auto = autoStage(id);
    if (mode === "auto") {
      return auto !== undefined
        ? { label, status: auto.status === "ok" ? "done" : "error", detail: auto.detail }
        : { label, status: "waiting", detail: "Waiting for automatic analysis." };
    }
    return manualOk === null
      ? { label, status: "waiting", detail: "Waiting for analysis." }
      : {
          label,
          status: manualOk ? "done" : "error",
          detail: manualDetail,
        };
  };
  const manualAnalyseDetail = (): { ok: boolean | null; detail: string } => {
    if (bundle === null) {
      return { ok: null, detail: "Waiting for analysis." };
    }
    const failures: string[] = [];
    if (bundle.descriptive.status === "error") {
      failures.push(`descriptive stats: ${bundle.descriptive.message}`);
    }
    if (bundle.adf.status === "error") {
      failures.push(`ADF: ${bundle.adf.message}`);
    }
    return failures.length > 0
      ? { ok: false, detail: failures.join("; ") }
      : {
          ok: true,
          detail: `${activeClean?.values.length ?? 0} samples described; ADF(p=${bundle.adfLag ?? "—"}) = ${formatStageNumber(bundle.adf.status === "ok" ? bundle.adf.value[0] : undefined)}.`,
        };
  };
  const analyse = manualAnalyseDetail();
  return [
    {
      label: "1 · Upload one CSV",
      status: parsed ? "done" : "waiting",
      detail: parsed
        ? `${datasetLabel} · ${formatInt(parsed.rowCount)} rows · value column(s): ${parsed.columnNames.join(", ")}`
        : "Drop or choose a CSV above (timestamp column + value column(s)) — everything else runs automatically.",
    },
    {
      label: "2 · NaN removal & cleaning",
      status: cleanError !== null ? "error" : activeClean ? "done" : "waiting",
      detail:
        cleanError ??
        (activeClean
          ? cleanStageDetail(activeClean)
          : "Runs first, before any analysis: sort, de-duplicate, fill missing samples explicitly."),
    },
    stageStep("3 · Analyse", "analyse", analyse.ok, analyse.detail),
    stageStep(
      "4 · Feature selection",
      "features",
      bundle === null ? null : bundle.features.status === "ok",
      bundle?.features.status === "ok"
        ? `best lag ${bundle.features.value.rows[0]?.lag ?? "—"} by ${input.manualMethod}`
        : (bundle?.features.message ?? "—"),
    ),
    stageStep(
      "5 · Prediction",
      "forecast",
      bundle === null ? null : bundle.forecast.status === "ok",
      bundle?.forecast.status === "ok"
        ? `${bundle.forecast.value.label} selected manually.`
        : (bundle?.forecast.message ?? "—"),
    ),
  ];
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
  // Faithful to *both* sub-steps: descriptive stats ok alone does not
  // make the stage "ok" when ADF failed (or vice versa); the detail
  // names every failing sub-step with its caught message.
  const descriptive = attempt(() => [...wasm.descriptive_stats_series(timestamps, values)]);
  const adfAttempt = attempt(() => runAdfTest(wasm, timestamps, values));
  const adf: Section<number[]> =
    adfAttempt.status === "ok"
      ? { status: "ok", value: adfAttempt.value.values }
      : adfAttempt;
  const adfLag = adfAttempt.status === "ok" ? adfAttempt.value.lag : null;
  const analyseFailures: string[] = [];
  if (descriptive.status === "error") {
    analyseFailures.push(`descriptive stats: ${descriptive.message}`);
  }
  if (adf.status === "error") {
    analyseFailures.push(`ADF: ${adf.message}`);
  }
  const analyseOk = analyseFailures.length === 0;
  const periodDetail =
    period !== null
      ? `seasonal period ≈ ${period}`
      : `no seasonal period detected (fallback ${FALLBACK_SEASONAL_PERIOD} only where an export requires one)`;
  const analyseStage: AutoStage = {
    id: "analyse",
    label: "Analyse",
    status: analyseOk ? "ok" : "error",
    detail: analyseOk
      ? `${values.length} samples; ${periodDetail}; ADF(p=${adfLag}) = ${formatStageNumber(adf.status === "ok" ? adf.value[0] : undefined)}`
      : `${analyseFailures.join("; ")} (${periodDetail})`,
  };

  // --- Feature selection (before prediction, per the ticket order) ---
  const featureRankings = autoFeatureMethodsForLength(values.length).map((method) =>
    attempt(() => runFeatureRanking(wasm, timestamps, values, method)),
  );
  const okRankings = featureRankings.flatMap((s) => (s.status === "ok" ? [s.value] : []));
  const consensus = consensusRanking(okRankings);
  const bestLag = consensus[0] ?? null;
  const failedRankings = featureRankings.filter((s) => s.status === "error");
  const firstFeatureError = failedRankings[0];
  const featuresStage: AutoStage = {
    id: "features",
    label: "Feature selection",
    status: bestLag !== null ? "ok" : "error",
    detail:
      bestLag !== null
        ? `best lag ${bestLag.lag} (mean rank ${formatStageNumber(bestLag.meanRank)} across ${okRankings.length} method(s): ${okRankings.map((r) => r.method).join(", ")})${
            failedRankings.length > 0 && firstFeatureError?.status === "error"
              ? `; ${failedRankings.length} method(s) failed (${firstFeatureError.message})`
              : ""
          }`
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
  const ranCount = forecastCandidates.filter((c) => c.outcome.status === "ok").length;
  const firstForecastError = forecastCandidates.find(
    (c) => c.outcome.status === "error",
  );
  const forecastStage: AutoStage = {
    id: "forecast",
    label: "Prediction",
    status: bestForecast !== null ? "ok" : "error",
    detail:
      bestForecast !== null
        ? bestForecast.basis === "held-out"
          ? `best ${bestForecast.outcome.label} — held-out RMSE ${formatStageNumber(bestForecast.score)} (selection score; of ${ranCount}/${forecastCandidates.length} models that ran)`
          : `best ${bestForecast.outcome.label} — training RMSE ${formatStageNumber(bestForecast.score)} selected it because no model had a held-out score (not a held-out score; of ${ranCount}/${forecastCandidates.length} models that ran)`
        : firstForecastError?.outcome.status === "error"
          ? errorDetail(firstForecastError.outcome)
          : "no forecast model ran with a usable score",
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
