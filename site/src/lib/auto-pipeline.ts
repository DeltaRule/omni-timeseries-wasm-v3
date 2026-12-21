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
import {
  ComputeCancelledError,
  type CancelCheck,
} from "./compute-progress";
import { errorMessage, formatInt } from "./format";
import {
  runMultivariatePipeline,
  type MultivariatePipelineOptions,
  type MultivariatePipelineResult,
} from "./multivariate";
import {
  FALLBACK_SEASONAL_PERIOD,
  FORECAST_MODEL_KEYS,
  MAX_FEATURE_LAG,
  MAX_MUTUAL_INFO_PAIR_VISITS,
  adfLagForLength,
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
  /**
   * `"skipped"` when an earlier stage failed so this stage never
   * ran (currently only after a cleaning failure) — distinct from
   * `"error"` (ran and failed) so the stepper never presents a
   * never-attempted stage as merely pending. `"warning"` means the
   * stage produced a usable result but part of its work failed (e.g.
   * some forecast models errored while a best model was still picked):
   * it must never render as a plain Done.
   */
  status: "ok" | "warning" | "error" | "skipped";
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
  /**
   * Auto feature-selection methods attempted on this series, aligned
   * by index with `featureRankings`. Recorded explicitly (rather
   * than re-derived from the ok sections) so a failed attempt is
   * still named — error sections carry no method, and a UI that
   * only lists the methods with an ok ranking silently hides an
   * attempted-and-failed method (the old mutual_info budget failure).
   */
  featureMethodsAttempted: string[];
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
  /** ADF result (analyse stage), when it ran. */
  adf: Section<number[]>;
  /**
   * ADF lag under the same contract as `AnalysisBundle.adfLag`:
   * the successful lag when the test ran (possibly below the
   * largest valid lag after a singular-design fallback), else the
   * largest valid lag for this series length, or null when n < 4
   * (or cleaning failed and no series exists). Auto and manual
   * therefore label the same failed ADF with the same lag.
   */
  adfLag: number | null;
  /**
   * Multivariate path for multi-column CSVs: relevance-selected
   * external/date features, future-exogenous requirement, and exogenous
   * model overlay. Null for a single-column series (nothing external to
   * use) or when cleaning failed.
   */
  multivariate: MultivariatePipelineResult | null;
}

/** Optional inputs for the auto pipeline beyond the cleaned series. */
export interface RunAutoPipelineOptions {
  /**
   * Parsed future rows (timestamp + exogenous columns named as in the
   * upload) used for the beyond-the-end exogenous segment. Without them
   * the exogenous models are blocked with an explanation, never run on
   * invented future values.
   */
  futureRows?: ParsedCsv | null;
  /** Overrides for the multivariate stage (selection method/threshold/zone, horizon, model subset). */
  multivariate?: Omit<MultivariatePipelineOptions, "futureRows" | "period">;
  /**
   * Optional progress hook for the worker runtime: called at stage and
   * per-method/per-model boundaries with a fraction in [0, 1].
   */
  onProgress?: (progress: AutoPipelineProgress) => void;
  /** Optional cooperative cancellation check, called at the same boundaries. */
  shouldCancel?: CancelCheck;
}

/** One progress checkpoint inside the auto pipeline. */
export interface AutoPipelineProgress {
  stage: AutoStageId;
  /** Completion of the auto pipeline in [0, 1]. */
  fraction: number;
  detail: string;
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
 * enough that the *full-width* (12-lag) matrix fits its work
 * budget — keeping every auto method ranking the same lags, so the
 * consensus compares like with like; on larger series it remains
 * available in manual mode, where `featureMaxLagForLength` shrinks
 * the width to fit the budget (labelled via the returned `maxLag`).
 * Pearson/Spearman/F are cheap and complementary (linear /
 * rank-monotone / regression effect size).
 */
export const AUTO_FEATURE_METHODS_ALWAYS = [
  "pearson",
  "spearman",
  "f_regression",
] as const;

/**
 * Largest series length whose full-width (`MAX_FEATURE_LAG` lags)
 * mutual-info matrix fits the WASM pair-visit budget, derived from
 * that budget rather than a round number: the widest affordable
 * row count is `floor(sqrt(floor(budget / lags)))` (1825 at the
 * current 40,000,000 / 12), and `n = rows + lags` gives 1837. The
 * old hand-picked 2000 guaranteed `[TOO_MUCH_WORK]` at the top of
 * its range (1988^2 x 12 = 47,425,728 > 40,000,000) — every series
 * in (1837, 2000] attempted mutual_info and was certain to fail it.
 * Boundary tests pin both sides (1837 fits at full width, 1838 is
 * not attempted in auto and would need width 11 in manual).
 */
export const AUTO_MUTUAL_INFO_MAX_SAMPLES =
  Math.floor(
    Math.sqrt(Math.floor(MAX_MUTUAL_INFO_PAIR_VISITS / MAX_FEATURE_LAG)),
  ) + MAX_FEATURE_LAG;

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
    if (
      outcome.trainMetrics !== null &&
      Number.isFinite(outcome.trainMetrics.rmse)
    ) {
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
      ? finiteOrInfinity(
          entry.candidate.outcome.value.trainMetrics?.rmse ??
            Number.POSITIVE_INFINITY,
        )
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
  };
  // Supply the lag actually used only when the ADF ran ok. On
  // failure the key is omitted (not set to null): the bundle then
  // applies the shared fallback in runAnalysisBundle — largest
  // valid lag for this length, or null when n < 4 — exactly as the
  // manual path does, instead of forcing null. runAutoPipeline
  // already computes that same fallback in `auto.adfLag`, so the
  // two routes agree; omitting also keeps a hand-built/stale
  // failed-ADF result (adfLag null) from reintroducing the split.
  if (auto.adf.status === "ok" && auto.adfLag !== null) {
    reuse.adfLag = auto.adfLag;
  }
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
  /**
   * `"not-started"` means no result exists yet for this step (an input is
   * missing, or the worker job has not reached it). The in-progress state
   * is rendered separately by the progress panel, which names the export
   * currently running and offers cancellation.
   * `"skipped"` is a cleaning failure's downstream steps: they
   * never ran and never will for this dataset, so reporting them
   * as pending forever was wrong. `"warning"` is a partially
   * successful step (a usable result plus failed sub-work) and is
   * rendered as needing attention, never as Done.
   */
  status: "done" | "warning" | "error" | "skipped" | "not-started";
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
 *
 * Terminal states stay terminal: when cleaning failed, steps 3–5
 * are `"skipped"` (naming the cleaning error) in *both* modes —
 * the old derivation returned `"waiting"` whenever there was no
 * cleaned series, so after a cleaning failure (where `activeClean`
 * is null by construction) later steps claimed to be pending
 * forever. And because a step with inputs but no result is simply not
 * started yet, the details say so without promising a background state
 * that the stepper cannot represent.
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
  ): PipelineStep => {
    const auto = autoStage(id);
    if (auto !== undefined) {
      // The auto pipeline's own verdict — including its skipped
      // stages after a cleaning failure. Enrich a skipped detail
      // with the concrete cleaning error when the caller has it
      // (App's autoResult is null on a cleaning failure, so this
      // mainly serves direct runAutoPipelineFromParsed callers).
      const detail =
        auto.status === "skipped" && cleanError !== null
          ? `Skipped — cleaning failed: ${cleanError}`
          : auto.detail;
      return {
        label,
        status: auto.status === "ok" ? "done" : auto.status,
        detail,
      };
    }
    if (cleanError !== null) {
      return {
        label,
        status: "skipped",
        detail: `Skipped — cleaning failed: ${cleanError}`,
      };
    }
    if (!activeClean) {
      return {
        label,
        status: "not-started",
        detail: "Not started — needs a cleaned series from step 2.",
      };
    }
    if (mode === "auto") {
      return {
        label,
        status: "not-started",
        detail:
          "Not started — automatic analysis has not run for this cleaned series yet.",
      };
    }
    return manualOk === null
      ? {
          label,
          status: "not-started",
          detail:
            "Not started — analysis has not run for this cleaned series yet.",
        }
      : {
          label,
          status: manualOk ? "done" : "error",
          detail: manualDetail,
        };
  };
  const manualAnalyseDetail = (): { ok: boolean | null; detail: string } => {
    if (bundle === null) {
      return { ok: null, detail: "Not started — analysis has not run." };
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
      status: parsed ? "done" : "not-started",
      detail: parsed
        ? `${datasetLabel} · ${formatInt(parsed.rowCount)} rows · value column(s): ${parsed.columnNames.join(", ")}`
        : "Not started — drop or choose a CSV above (timestamp column + value column(s)); every later step then runs in the compute worker.",
    },
    {
      label: "2 · NaN removal & cleaning",
      status: cleanError !== null ? "error" : activeClean ? "done" : "not-started",
      detail:
        cleanError ??
        (activeClean
          ? cleanStageDetail(activeClean)
          : "Not started — runs first, in the compute worker, once a CSV is parsed and WASM is ready: sort, de-duplicate, fill missing samples explicitly."),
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

/**
 * One-line list of the forecast models that failed and their stable
 * error codes (`model [CODE]`), for the prediction stage detail and the
 * page's winner paragraph. The full message stays on the leaderboard
 * row; this names every failure so a best-model summary never hides
 * them.
 */
export function forecastFailureSummary(
  candidates: readonly ForecastCandidate[],
): string {
  return candidates
    .flatMap(({ model, outcome }) =>
      outcome.status === "error"
        ? [`${model} [${outcome.code ?? "ERROR"}]`]
        : [],
    )
    .join(", ");
}

/**
 * One-line, actionable explanation for a failed forecast model's stable
 * error code. The full WASM message is always shown too; the hint says
 * what to change, so `[INSUFFICIENT_OBSERVATIONS]` is not just jargon on
 * the card. Unknown codes get no hint rather than a guessed one.
 */
export function forecastFailureHint(code: string | null): string | null {
  switch (code) {
    case "INSUFFICIENT_OBSERVATIONS":
      return "not enough observations for this model's order after differencing; try a lower order or a simpler model";
    case "TOO_MUCH_WORK":
      return "this model exceeded its deterministic work budget on this series; shorten or downsample it, or reduce the order/period";
    case "NON_POSITIVE_VALUE":
      return "multiplicative seasonality needs strictly positive values";
    case "ZERO_VARIANCE":
      return "the series has no variation for this model to fit";
    case "INVALID_PERIOD":
      return "the seasonal period is not valid for this model and series length";
    case "INSUFFICIENT_SAMPLES":
      return "the series is too short for this model's training window";
    default:
      return null;
  }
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
      status: "skipped" as const,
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
  options: RunAutoPipelineOptions = {},
): AutoPipelineResult {
  const { timestamps, values } = clean;
  const report = (stage: AutoStageId, fraction: number, detail: string): void => {
    options.onProgress?.({ stage, fraction, detail });
    if (options.shouldCancel?.()) {
      throw new ComputeCancelledError();
    }
  };
  report("analyse", 0, "Estimating the seasonal period");
  const trainCount = forecastTrainCount(values.length);
  const period = estimatePeriod(wasm, timestamps, values, trainCount);
  report(
    "analyse",
    0.08,
    period !== null ? `Seasonal period ≈ ${period}` : "No seasonal period detected",
  );

  // --- Analyse -------------------------------------------------------
  // Faithful to *both* sub-steps: descriptive stats ok alone does not
  // make the stage "ok" when ADF failed (or vice versa); the detail
  // names every failing sub-step with its caught message.
  const descriptive = attempt(() => [...wasm.descriptive_stats_series(timestamps, values, 0, false)]);
  report("analyse", 0.12, "Descriptive statistics computed");
  const adfAttempt = attempt(() => runAdfTest(wasm, timestamps, values));
  report("analyse", 0.16, "ADF test finished");
  const adf: Section<number[]> =
    adfAttempt.status === "ok"
      ? { status: "ok", value: adfAttempt.value.values }
      : adfAttempt;
  // Same lag contract as the manual bundle (AnalysisBundle.adfLag):
  // successful lag when the test ran, else the largest valid lag
  // for this length — never null merely because the ADF failed
  // (null only when n < 4 has no valid lag). Without this fallback
  // auto labelled a failed ADF `--` while manual showed the
  // largest valid lag for the identical test.
  const adfLagFallback = attempt(() => adfLagForLength(values.length));
  const adfLag =
    adfAttempt.status === "ok"
      ? adfAttempt.value.lag
      : adfLagFallback.status === "ok"
        ? adfLagFallback.value
        : null;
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
  const featureMethodsAttempted = autoFeatureMethodsForLength(values.length);
  report(
    "features",
    0.18,
    `Ranking lag features with ${featureMethodsAttempted.length} method(s)`,
  );
  const featureRankings = featureMethodsAttempted.map((method, index) => {
    const section = attempt(() => runFeatureRanking(wasm, timestamps, values, method));
    report(
      "features",
      0.18 + (0.24 * (index + 1)) / featureMethodsAttempted.length,
      `Ranked features with ${method}`,
    );
    return section;
  });
  const okRankings = featureRankings.flatMap((s) => (s.status === "ok" ? [s.value] : []));
  const consensus = consensusRanking(okRankings);
  const bestLag = consensus[0] ?? null;
  // Name every failed method (error sections carry no method of
  // their own): a failure message alone — e.g. a budget error —
  // must never be the only place an attempted method is mentioned.
  const failedRankings = featureMethodsAttempted.flatMap((method, i) => {
    const section = featureRankings[i];
    return section?.status === "error" ? [{ method, message: section.message }] : [];
  });
  const failedDetail = failedRankings
    .map((f) => `${f.method}: ${f.message}`)
    .join("; ");
  const featuresStage: AutoStage = {
    id: "features",
    label: "Feature selection",
    status: bestLag !== null ? "ok" : "error",
    detail:
      bestLag !== null
        ? `best lag ${bestLag.lag} (mean rank ${formatStageNumber(bestLag.meanRank)} across ${okRankings.length} method(s): ${okRankings.map((r) => r.method).join(", ")})${
            failedRankings.length > 0 ? `; ${failedRankings.length} method(s) failed (${failedDetail})` : ""
          }`
        : failedDetail !== ""
          ? failedDetail
          : "no feature ranking produced",
  };

  // --- Prediction: every model, best by held-out RMSE ----------------
  report(
    "forecast",
    0.44,
    `Fitting ${FORECAST_MODEL_KEYS.length} forecast model(s)`,
  );
  const forecastCandidates: ForecastCandidate[] = FORECAST_MODEL_KEYS.map(
    (model, index) => {
      const outcome = attempt(() =>
        runForecastModel(wasm, model, timestamps, values, period),
      );
      report(
        "forecast",
        0.44 + (0.46 * (index + 1)) / FORECAST_MODEL_KEYS.length,
        `Fitted ${model}`,
      );
      return { model, outcome };
    },
  );
  const bestForecast = pickBestForecast(forecastCandidates);
  const ranCount = forecastCandidates.filter((c) => c.outcome.status === "ok").length;
  const failedCount = forecastCandidates.length - ranCount;
  const firstForecastError = forecastCandidates.find(
    (c) => c.outcome.status === "error",
  );
  const failureSummary = forecastFailureSummary(forecastCandidates);
  const failedSuffix =
    failureSummary !== "" ? `; failed: ${failureSummary}` : "";
  const forecastStage: AutoStage = {
    id: "forecast",
    label: "Prediction",
    // A usable winner with some models failed is a partial success:
    // "warning", never plain "ok"/Done, so the stepper and the card
    // agree that this step needs attention (the manual mode precedent).
    status:
      bestForecast !== null ? (failedCount > 0 ? "warning" : "ok") : "error",
    detail:
      bestForecast !== null
        ? bestForecast.basis === "held-out"
          ? `best ${bestForecast.outcome.label} — held-out RMSE ${formatStageNumber(bestForecast.score)} (selection score; ${ranCount}/${forecastCandidates.length} models ran${failedSuffix})`
          : `best ${bestForecast.outcome.label} — training RMSE ${formatStageNumber(bestForecast.score)} selected it because no model had a held-out score (not a held-out score; ${ranCount}/${forecastCandidates.length} models ran${failedSuffix})`
        : firstForecastError?.outcome.status === "error"
          ? `${errorDetail(firstForecastError.outcome)}${failedSuffix}`
          : "no forecast model ran with a usable score",
  };

  // --- Multivariate path (multi-column CSVs only) -------------------
  // External features are the other CSV columns; date features come from
  // the calendar sines. The stage is independent of the univariate one:
  // its failure/block never removes the existing models or exports, and
  // its cleaning counts are carried through unchanged.
  report("forecast", 0.91, "Running the multivariate stage");
  const multivariate =
    clean.extraColumns.length > 0
      ? runMultivariatePipeline(wasm, clean, {
          ...options.multivariate,
          futureRows: options.futureRows ?? null,
          period,
        })
      : null;
  report("forecast", 1, "Auto pipeline complete");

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
    featureMethodsAttempted: [...featureMethodsAttempted],
    featureRankings,
    consensus,
    bestLag,
    forecastCandidates,
    bestForecast,
    descriptive,
    adf,
    adfLag,
    multivariate,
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
  options: RunAutoPipelineOptions = {},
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
      featureMethodsAttempted: [],
      featureRankings: [],
      consensus: [],
      bestLag: null,
      forecastCandidates: [],
      bestForecast: null,
      descriptive: { status: "error", message, code: null },
      adf: { status: "error", message, code: null },
      adfLag: null,
      multivariate: null,
    };
  }
  return runAutoPipeline(wasm, clean, options);
}
