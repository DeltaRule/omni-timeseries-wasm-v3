// The "analysis" worker operation: clean the parsed CSV, pick the value
// column, run auto mode (analyse -> feature selection -> prediction) and
// the manual analysis bundle, then the multiple-entries feature ranking.
//
// It is the same code the page used to run synchronously in render
// useMemos, moved behind the worker protocol so it can report progress and
// be cancelled without freezing the UI. The result is plain structured-
// cloneable data (typed arrays, objects, arrays) so it crosses
// postMessage unchanged.
import {
  analysisBundleReuseFromAuto,
  runAutoPipeline,
  type AutoPipelineResult,
} from "../auto-pipeline";
import { scaledReporter, throwIfCancelled } from "../compute-progress";
import type { ParsedCsv } from "../csv";
import {
  attempt,
  cleanSeries,
  detectCalendarZone,
  runAnalysisBundle,
  runMultiFeatureSelection,
  selectCleanColumn,
  type AnalysisBundle,
  type CleanSeries,
  type ForecastModelKey,
  type MultiFeatureSelection,
  type Section,
} from "../pipeline";
import type { TimeSeriesWasm } from "../wasm";
import type { OperationContext } from "./protocol";

export interface AnalysisJobPayload {
  parsed: ParsedCsv;
  /** Value column to analyse (falls back to the first on an invalid index). */
  columnIndex: number;
  mode: "auto" | "manual";
  method: string;
  model: ForecastModelKey;
  futureRows: ParsedCsv | null;
  includeCalendarSines: boolean;
}

export interface AnalysisJobResult {
  clean: CleanSeries;
  activeClean: CleanSeries;
  calendarZone: string;
  autoResult: AutoPipelineResult | null;
  bundle: AnalysisBundle;
  multiSelection: Section<MultiFeatureSelection>;
}

const AUTO_START = 0.12;
const AUTO_END = 0.6;

export function runAnalysisJob(
  payload: AnalysisJobPayload,
  context: OperationContext,
  wasm: TimeSeriesWasm,
): AnalysisJobResult {
  context.report({
    fraction: 0.02,
    phase: "clean",
    detail: "Sorting, de-duplicating and filling missing samples",
  });
  const clean = cleanSeries(wasm, payload.parsed);
  throwIfCancelled(context.shouldCancel);
  context.report({
    fraction: 0.08,
    phase: "clean",
    detail: `${clean.values.length} cleaned sample(s) in ${clean.columnNames.length} value column(s)`,
  });

  let activeClean: CleanSeries;
  try {
    activeClean = selectCleanColumn(clean, payload.columnIndex);
  } catch {
    activeClean = clean;
  }
  throwIfCancelled(context.shouldCancel);

  // Same shared calendar zone the page used: only the multivariate auto
  // stage needs it, and it is probed once here instead of in render.
  const calendarZone =
    payload.mode === "auto" && activeClean.extraColumns.length > 0
      ? detectCalendarZone(wasm, activeClean.timestamps)
      : "UTC";
  context.report({
    fraction: 0.1,
    phase: "calendar",
    detail:
      activeClean.extraColumns.length > 0
        ? `Calendar zone for date features: ${calendarZone}`
        : "Single value column: no calendar zone probe needed",
  });
  throwIfCancelled(context.shouldCancel);

  let autoResult: AutoPipelineResult | null = null;
  if (payload.mode === "auto") {
    const autoReport = scaledReporter(context.report, AUTO_START, AUTO_END, "auto");
    autoResult = runAutoPipeline(wasm, activeClean, {
      futureRows: payload.futureRows,
      multivariate: { zone: calendarZone },
      shouldCancel: context.shouldCancel,
      onProgress: (progress) => {
        autoReport({
          fraction: progress.fraction,
          phase: progress.stage,
          detail: progress.detail,
        });
      },
    });
    throwIfCancelled(context.shouldCancel);
  }

  context.report({
    fraction: 0.62,
    phase: "bundle",
    detail: "Running the analysis bundle (statistics, tests, features, forecast)",
  });
  const bundle = runAnalysisBundle(
    wasm,
    activeClean,
    { method: payload.method, model: payload.model },
    autoResult === null
      ? undefined
      : analysisBundleReuseFromAuto(
          autoResult,
          payload.method,
          payload.model,
          activeClean.values.length,
        ),
  );
  throwIfCancelled(context.shouldCancel);

  context.report({
    fraction: 0.9,
    phase: "multi-selection",
    detail: "Ranking the other columns and calendar sines against the main column",
  });
  const multiMethod = payload.mode === "auto" ? "pearson" : payload.method;
  const multiSelection = attempt(() =>
    runMultiFeatureSelection(wasm, activeClean, multiMethod, {
      includeCalendarSines: payload.includeCalendarSines,
      sineZone: bundle.regularGridZone ?? bundle.frequencyZone ?? "UTC",
    }),
  );
  context.report({ fraction: 1, phase: "done", detail: "Analysis complete" });

  return {
    clean,
    activeClean,
    calendarZone,
    autoResult,
    bundle,
    multiSelection,
  };
}
