// The "what ran" trace: one inspectable record of the current run's inputs,
// pipeline steps, WASM exports and errors. Built purely from state the page
// already has (parsed CSV, cleaned series, pipeline steps, analysis bundle,
// showcase results), so it cannot claim a step ran that the stepper shows as
// skipped or not started.
import type { AutoPipelineResult, PipelineStep } from "./auto-pipeline";
import type {
  AnalysisBundle,
  CleanSeries,
  ForecastOutcome,
  MultiFeatureSelection,
  Section,
} from "./pipeline";
import type { ShowcaseResult } from "./showcase";

export type TraceStatus =
  | "done"
  | "warning"
  | "error"
  | "skipped"
  | "running"
  | "cancelled"
  | "not-started";

export interface TraceEntry {
  id: string;
  label: string;
  status: TraceStatus;
  /** What the step consumed. */
  input?: string;
  /** What it produced (short, human-readable). */
  output?: string;
  /** The caught [CODE] error, when it failed. */
  error?: string;
  durationMs?: number;
}

export interface TraceGroup {
  id: string;
  title: string;
  description?: string;
  entries: TraceEntry[];
}

export interface RunTraceInput {
  datasetLabel: string;
  parsed: { rowCount: number; columnNames: string[] } | null;
  clean: CleanSeries | null;
  selectedColumn: string | null;
  valueColumnCount: number;
  mode: "auto" | "manual";
  method: string;
  model: string;
  includeCalendarSines: boolean;
  /**
   * The future-rows text the analysis job was last run with. This is the
   * applied text, not the editor draft: editing after Apply does not change
   * what the pipeline used.
   */
  futureRowsAppliedText: string;
  /** Parse error of that applied text; the pipeline then received none. */
  futureRowsParseError?: string | null;
  steps: PipelineStep[];
  analysisStatus: "idle" | "running" | "done" | "cancelled" | "error";
  analysisError: string | null;
  bundle: AnalysisBundle | null;
  /** Auto-mode pipeline detail (stages, methods, candidates, multivariate). */
  autoResult?: AutoPipelineResult | null;
  /** Multiple-entries ranking against the target column. */
  multiSelection?: Section<MultiFeatureSelection> | null;
  showcaseStatus: "idle" | "running" | "done" | "cancelled" | "error";
  showcaseError: string | null;
  showcaseResults: ShowcaseResult[];
}

export interface TraceCounts {
  total: number;
  done: number;
  warnings: number;
  errors: number;
  skipped: number;
  pending: number;
}

export type FutureRowsTraceStatus = "none" | "applied" | "invalid" | "unused";

export interface FutureRowsTrace {
  status: FutureRowsTraceStatus;
  detail: string;
  error?: string;
}

/**
 * What the trace may say about future rows. The editor's Apply button uses
 * draft === applied (`futureRowsApplied`), but the trace describes the
 * applied text the analysis job actually ran with: editing the draft
 * afterwards does not unapply it. A parse error means the pipeline received
 * none, and Manual mode never runs the multivariate stage that consumes them.
 */
export function futureRowsTrace(
  appliedText: string,
  mode: "auto" | "manual",
  parseError?: string | null,
): FutureRowsTrace {
  if (appliedText.trim() === "") {
    return { status: "none", detail: "No future rows applied." };
  }
  if (parseError) {
    return {
      status: "invalid",
      detail:
        "Not applied: the future-rows text did not parse, so the pipeline received none.",
      error: parseError,
    };
  }
  if (mode === "manual") {
    return {
      status: "unused",
      detail:
        "Parsed, but unused: Manual mode does not run the multivariate stage that consumes future rows.",
    };
  }
  return {
    status: "applied",
    detail: "Applied to the pipeline for the beyond-the-end segment.",
  };
}

/** Short, type-aware rendering of a section value (never a giant dump). */
export function summarizeSectionValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "ok";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number" || typeof value === "bigint" || typeof value === "boolean") {
    return String(value);
  }
  if (Array.isArray(value)) {
    return `${value.length} value(s)`;
  }
  if (typeof value === "object") {
    const record = value as Record<string, unknown>;
    if (typeof record.label === "string") {
      return record.label;
    }
    return `${Object.keys(record).length} field(s)`;
  }
  return String(value);
}

function sectionEntry(
  id: string,
  label: string,
  section: Section<unknown>,
  input: string,
): TraceEntry {
  return section.status === "ok"
    ? {
        id,
        label,
        status: "done",
        input,
        output: summarizeSectionValue(section.value),
      }
    : {
        id,
        label,
        status: "error",
        input,
        error: section.message,
      };
}

/** Every export the analysis bundle ran, in the order the bundle holds them. */
export function bundleTraceEntries(bundle: AnalysisBundle): TraceEntry[] {
  const cleaned = `${bundle.clean.values.length} cleaned sample(s)`;
  const period =
    bundle.period === null ? "period: none detected" : `period: ${bundle.period}`;
  return [
    sectionEntry("export-descriptive", "descriptive_stats_series", bundle.descriptive, cleaned),
    sectionEntry(
      "export-adf",
      `augmented_dickey_fuller_series (lag ${bundle.adfLag ?? "—"})`,
      bundle.adf,
      cleaned,
    ),
    sectionEntry("export-acf", "autocorrelation_series", bundle.acf, cleaned),
    sectionEntry("export-pacf", "partial_autocorrelation_series", bundle.pacf, cleaned),
    sectionEntry(
      "export-seasonal",
      "seasonal_decompose_series",
      bundle.seasonal,
      `${cleaned} · ${period}`,
    ),
    sectionEntry("export-rolling-mean", "rolling_mean_series", bundle.rollingMean, cleaned),
    sectionEntry("export-downsample", "downsample_series", bundle.downsampled, cleaned),
    sectionEntry("export-upsample-linear", "upsample_series_linear", bundle.upsampledLinear, cleaned),
    sectionEntry("export-upsample-nearest", "upsample_series", bundle.upsampledNearest, cleaned),
    sectionEntry(
      "export-inferred-grid",
      "resample_onto_inferred_grid_series",
      bundle.inferredGridResample,
      cleaned,
    ),
    sectionEntry("export-frequency", "infer_frequency_series", bundle.frequency, cleaned),
    sectionEntry("export-regular-grid", "has_regular_grid_series", bundle.regularGrid, cleaned),
    sectionEntry("export-fft", "dominant_fft_series", bundle.fft, cleaned),
    sectionEntry("export-differenced", "differenced_series", bundle.differenced, cleaned),
    sectionEntry("export-summary", "placeholder_summary", bundle.summary, cleaned),
    sectionEntry("export-placeholder-mean", "placeholder_mean", bundle.placeholderMean, cleaned),
    sectionEntry(
      "export-count-window",
      "placeholder_count_in_window",
      bundle.countInFirstWindow,
      cleaned,
    ),
    sectionEntry("export-largest-gap", "largest_gap_ms", bundle.largestGap, cleaned),
    sectionEntry("export-gaps-over-median", "count_gaps_over_ms", bundle.gapsOverMedian, cleaned),
    sectionEntry(
      "export-features",
      "feature_selection_series",
      bundle.features,
      cleaned,
    ),
    sectionEntry("export-forecast", "forecast model", bundle.forecast, cleaned),
  ];
}

const ANALYSIS_STATUS: Readonly<
  Record<RunTraceInput["analysisStatus"], TraceStatus>
> = {
  idle: "not-started",
  running: "running",
  done: "done",
  cancelled: "cancelled",
  error: "error",
};

function forecastMetricSuffix(outcome: ForecastOutcome): string {
  const rmse = outcome.testMetrics?.rmse;
  return rmse !== undefined && Number.isFinite(rmse)
    ? ` · held-out RMSE ${rmse.toFixed(3)}`
    : "";
}

/**
 * Everything the Auto pipeline did beyond the five stepper steps: each stage,
 * every feature method attempted (ok or failed), every forecast candidate,
 * the consensus/winner picks and the multivariate selection + exogenous
 * models. Built only from the recorded auto result, so a failed method or
 * model is named with its caught [CODE] error instead of being omitted.
 */
export function autoTraceEntries(autoResult: AutoPipelineResult): TraceEntry[] {
  const entries: TraceEntry[] = [];
  for (const stage of autoResult.stages) {
    entries.push({
      id: `auto-stage-${stage.id}`,
      label: `Auto stage: ${stage.label}`,
      status: stage.status === "ok" ? "done" : stage.status,
      output: stage.detail,
      error: stage.status === "error" ? stage.detail : undefined,
    });
  }
  autoResult.featureMethodsAttempted.forEach((method, index) => {
    const section = autoResult.featureRankings[index];
    const ranking = section?.status === "ok" ? section.value : null;
    entries.push({
      id: `auto-method-${method}`,
      label: `Feature method: ${method}`,
      status:
        section === undefined
          ? "not-started"
          : ranking
            ? "done"
            : "error",
      input: "lag matrix against the target",
      output: ranking ? `${ranking.rows.length} ranked feature(s)` : undefined,
      error: section?.status === "error" ? section.message : undefined,
    });
  });
  // meanRank divides the rank sum (penalties included) by every successful
  // ranking, so report that denominator and the methods that ranked the lag
  // separately instead of implying methodsIncluding is the divisor.
  const successfulRankings = autoResult.featureRankings.filter(
    (section) => section.status === "ok",
  ).length;
  entries.push(
    autoResult.bestLag
      ? {
          id: "auto-consensus",
          label: "Consensus lag winner",
          status: "done",
          output: `lag ${autoResult.bestLag.lag} · mean rank ${autoResult.bestLag.meanRank.toFixed(2)} over ${successfulRankings} method(s) · ranked by ${autoResult.bestLag.methodsIncluding}`,
        }
      : {
          id: "auto-consensus",
          label: "Consensus lag winner",
          status: "not-started",
          output: "No method produced a ranking.",
        },
  );
  for (const candidate of autoResult.forecastCandidates) {
    entries.push({
      id: `auto-forecast-${candidate.model}`,
      label: `Forecast candidate: ${candidate.model}`,
      status: candidate.outcome.status === "ok" ? "done" : "error",
      output:
        candidate.outcome.status === "ok"
          ? `${candidate.outcome.value.label}${forecastMetricSuffix(candidate.outcome.value)}`
          : undefined,
      error:
        candidate.outcome.status === "error"
          ? candidate.outcome.message
          : undefined,
    });
  }
  if (autoResult.bestForecast) {
    entries.push({
      id: "auto-forecast-winner",
      label: "Auto forecast winner",
      status: "done",
      output: `${autoResult.bestForecast.outcome.label} · ${autoResult.bestForecast.basis} RMSE ${autoResult.bestForecast.score.toFixed(3)}`,
    });
  }
  const multivariate = autoResult.multivariate;
  if (multivariate) {
    entries.push({
      id: "auto-multivariate-stage",
      label: "Multivariate stage",
      status:
        multivariate.stage.status === "ok"
          ? "done"
          : multivariate.stage.status === "error"
            ? "error"
            : "warning",
      input: `${multivariate.selection.ranked.length} candidate feature(s)`,
      output: multivariate.stage.detail,
      error:
        multivariate.stage.status === "error"
          ? multivariate.stage.detail
          : undefined,
    });
    entries.push({
      id: "auto-multivariate-selection",
      label: "Multivariate feature selection",
      status: "done",
      output: `${multivariate.selection.selected.length} selected · target ${multivariate.selection.targetName} · |score| ≥ ${multivariate.selection.minAbsScore}`,
    });
    entries.push({
      id: "auto-multivariate-future",
      label: "Future exogenous plan",
      status: multivariate.future.ready ? "done" : "warning",
      output: multivariate.future.ready
        ? `${multivariate.future.horizon} step(s) ready`
        : `Blocked: ${multivariate.future.reason ?? "future exogenous values required"}`,
    });
    for (const model of multivariate.models) {
      entries.push({
        id: `auto-multivariate-${model.model}`,
        label: `Exogenous model: ${model.label}`,
        status: model.outcome.status === "ok" ? "done" : "error",
        output:
          model.outcome.status === "ok"
            ? `${model.outcome.value.label}${forecastMetricSuffix(model.outcome.value)}`
            : undefined,
        error:
          model.outcome.status === "error" ? model.outcome.message : undefined,
      });
    }
    if (multivariate.best) {
      entries.push({
        id: "auto-multivariate-best",
        label: "Best exogenous model",
        status: "done",
        output: multivariate.best.label,
      });
    }
  }
  return entries;
}

function multiSelectionEntry(
  section: Section<MultiFeatureSelection>,
): TraceEntry {
  return section.status === "ok"
    ? {
        id: "export-multi-selection",
        label: "multi_series_feature_selection_series (multiple entries)",
        status: "done",
        input: "other value columns + calendar sines against the target",
        output: `${section.value.rows.length} candidate(s) ranked against ${section.value.targetName} · method ${section.value.method}`,
      }
    : {
        id: "export-multi-selection",
        label: "multi_series_feature_selection_series (multiple entries)",
        status: "error",
        input: "other value columns + calendar sines against the target",
        error: section.message,
      };
}

const SHOWCASE_STATUS: Readonly<
  Record<RunTraceInput["showcaseStatus"], TraceStatus>
> = {
  idle: "not-started",
  running: "running",
  done: "done",
  cancelled: "cancelled",
  error: "error",
};

/**
 * Build the grouped trace for the current run. Groups are stable (always in
 * the same order) so the panel renders predictably; groups with no entries
 * other than their worker status still explain why.
 */
export function buildRunTrace(input: RunTraceInput): TraceGroup[] {
  const futureRows = futureRowsTrace(
    input.futureRowsAppliedText,
    input.mode,
    input.futureRowsParseError,
  );
  const futureRowsStatus: TraceStatus =
    futureRows.status === "applied"
      ? "done"
      : futureRows.status === "invalid"
        ? "error"
        : futureRows.status === "unused"
          ? "skipped"
          : "not-started";
  const inputs: TraceEntry[] = [
    input.parsed
      ? {
          id: "input-dataset",
          label: "Dataset",
          status: "done",
          input: "file drop / bundled selector",
          output: `${input.datasetLabel} · ${input.parsed.rowCount} row(s) · columns: ${input.parsed.columnNames.join(", ")}`,
        }
      : {
          id: "input-dataset",
          label: "Dataset",
          status: "not-started",
          output: "No CSV parsed yet.",
        },
    input.clean
      ? {
          id: "input-clean",
          label: "Cleaned series",
          status: "done",
          input: `${input.clean.rawRows} raw row(s)`,
          output: `${input.clean.values.length} sample(s) · ${input.clean.missingCount} missing filled${input.clean.missingFilledBy ? ` by ${input.clean.missingFilledBy}` : ""} · ${input.clean.duplicatesCollapsed} duplicate(s) collapsed`,
        }
      : {
          id: "input-clean",
          label: "Cleaned series",
          status: "not-started",
          output: "Nothing cleaned yet.",
        },
    {
      id: "input-column",
      label: "Value column",
      status: input.selectedColumn ? "done" : "not-started",
      output: input.selectedColumn
        ? `${input.selectedColumn} (${input.valueColumnCount} column(s) available)`
        : "No columns available.",
    },
    {
      id: "input-settings",
      label: "Settings",
      status: futureRows.status === "invalid" ? "warning" : "done",
      output: [
        input.mode === "auto" ? "Auto mode" : `Manual mode · ${input.method} · ${input.model}`,
        `calendar sines ${input.includeCalendarSines ? "on" : "off"}`,
        futureRows.detail,
      ].join(" · "),
    },
    {
      id: "input-future-rows",
      label: "Future rows",
      status: futureRowsStatus,
      output: futureRows.detail,
      error: futureRows.error,
    },
  ];

  const pipeline: TraceEntry[] = input.steps.map((step, index) => ({
    id: `step-${index + 1}`,
    label: step.label,
    status: step.status,
    output: step.detail,
    error: step.status === "error" ? step.detail : undefined,
  }));

  const auto: TraceEntry[] = input.autoResult
    ? autoTraceEntries(input.autoResult)
    : [
        {
          id: "auto-not-run",
          label: "Auto pipeline",
          status: input.mode === "auto" ? "not-started" : "skipped",
          output:
            input.mode === "auto"
              ? "No auto result was recorded for this run."
              : "Manual mode: the auto pipeline did not run.",
        },
      ];

  const analysis: TraceEntry[] = [
    {
      id: "analysis-worker",
      label: "Analysis worker job",
      status: ANALYSIS_STATUS[input.analysisStatus],
      input: "cleaned series + settings",
      output:
        input.analysisStatus === "done"
          ? "Finished; bundle and auto results returned."
          : input.analysisStatus === "running"
            ? "Running in a Web Worker (cancellable)."
            : input.analysisStatus === "cancelled"
              ? "Cancelled by the user."
              : input.analysisStatus === "error"
                ? "Failed."
                : "Waiting for a parsed dataset.",
      error: input.analysisError ?? undefined,
    },
    ...(input.bundle ? bundleTraceEntries(input.bundle) : []),
    ...(input.multiSelection
      ? [multiSelectionEntry(input.multiSelection)]
      : []),
  ];

  const showcase: TraceEntry[] = [
    {
      id: "showcase-worker",
      label: "Function showcase worker job",
      status: SHOWCASE_STATUS[input.showcaseStatus],
      input: "cleaned series + per-function inputs",
      output:
        input.showcaseStatus === "done"
          ? `${input.showcaseResults.length} function(s) ran.`
          : input.showcaseStatus === "running"
            ? "Running in a Web Worker (cancellable)."
            : input.showcaseStatus === "cancelled"
              ? "Cancelled by the user."
              : input.showcaseStatus === "error"
                ? "Failed."
                : "Waiting for a cleaned series.",
      error: input.showcaseError ?? undefined,
    },
    ...input.showcaseResults.map<TraceEntry>((result) => ({
      id: `showcase-${result.name}`,
      label: result.name,
      status: result.status === "ok" ? "done" : "error",
      input: result.params.length > 0 ? "custom/default inputs" : "no inputs",
      output: result.status === "ok" ? result.summary : undefined,
      error: result.status === "error" ? `${result.code ? `[${result.code}] ` : ""}${result.summary}` : undefined,
      durationMs: result.durationMs,
    })),
  ];

  return [
    {
      id: "inputs",
      title: "Inputs",
      description: "What you supplied for this run.",
      entries: inputs,
    },
    {
      id: "pipeline",
      title: "Pipeline steps",
      description: "The five-step order, faithful to the active mode.",
      entries: pipeline,
    },
    {
      id: "auto",
      title: "Auto pipeline",
      description:
        "Stages, every feature method and forecast candidate, and the multivariate path.",
      entries: auto,
    },
    {
      id: "analysis",
      title: "Analysis exports",
      description: "The worker job and every export the bundle ran.",
      entries: analysis,
    },
    {
      id: "showcase",
      title: "Showcase exports",
      description: "Every function card that ran on this dataset, with its timing.",
      entries: showcase,
    },
  ];
}

export function traceCounts(groups: readonly TraceGroup[]): TraceCounts {
  const counts: TraceCounts = {
    total: 0,
    done: 0,
    warnings: 0,
    errors: 0,
    skipped: 0,
    pending: 0,
  };
  for (const group of groups) {
    for (const entry of group.entries) {
      counts.total += 1;
      switch (entry.status) {
        case "done":
          counts.done += 1;
          break;
        case "warning":
          counts.warnings += 1;
          break;
        case "error":
          counts.errors += 1;
          break;
        case "skipped":
        case "cancelled":
          counts.skipped += 1;
          break;
        default:
          counts.pending += 1;
      }
    }
  }
  return counts;
}

export const TRACE_STATUS_LABELS: Readonly<Record<TraceStatus, string>> = {
  done: "Done",
  warning: "Partial",
  error: "Needs attention",
  skipped: "Skipped",
  running: "Running",
  cancelled: "Cancelled",
  "not-started": "Not started",
};
