import { describe, expect, it } from "vitest";

import type { AutoPipelineResult, PipelineStep } from "./auto-pipeline";
import type {
  AnalysisBundle,
  CleanSeries,
  MultiFeatureSelection,
  Section,
} from "./pipeline";
import type { MultivariatePipelineResult } from "./multivariate";
import type { ShowcaseResult } from "./showcase";
import {
  buildRunTrace,
  bundleTraceEntries,
  summarizeSectionValue,
  traceCounts,
  type RunTraceInput,
} from "./run-trace";

function ok<T>(value: T): Section<T> {
  return { status: "ok", value };
}

function err(message: string, code: string | null = "NO_DATA"): Section<never> {
  return { status: "error", message, code };
}

const CLEAN: CleanSeries = {
  timestamps: BigInt64Array.from([0n, 1n, 2n]),
  values: Float64Array.from([1, 2, 3]),
  extraColumns: [],
  columnNames: ["value"],
  selectedColumnIndex: 0,
  notes: [],
  rawRows: 4,
  duplicatesCollapsed: 1,
  missingFilledBy: "interpolate_series(linear)",
  missingCount: 1,
};

function makeBundle(overrides: Partial<AnalysisBundle> = {}): AnalysisBundle {
  return {
    clean: CLEAN,
    period: 2,
    adfLag: 1,
    summary: ok("summary"),
    placeholderMean: ok(2),
    countInFirstWindow: ok(2),
    largestGap: ok(10n),
    gapsOverMedian: ok(0),
    descriptive: ok([3, 6, 1, 3, 2, 0.8, 0, -1.5]),
    adf: ok([-2, 0.1, -3, -2.8, -2.5]),
    frequency: ok("D"),
    regularGrid: ok(true),
    frequencyZone: "UTC",
    regularGridZone: "UTC",
    inferredGridZone: null,
    fft: ok([2, 1, 0, 0.5]),
    acf: ok([1, 0.5]),
    pacf: ok([1, 0.2]),
    rollingMean: ok([1, 2, 3]),
    differenced: ok([1, 1]),
    seasonal: ok({ period: 2, seasonal: [1, -1], trend: [0, 0, 0], offset: 0 }),
    downsampled: ok({ bucketMs: 2n, bucketStarts: [0n], values: [2] }),
    upsampledLinear: ok([1, 1.5, 2]),
    upsampledNearest: ok([1, 1, 2]),
    inferredGridResample: ok([2]),
    features: ok({
      method: "pearson",
      maxLag: 1,
      rows: [{ rank: 1, feature: "lag 1", lag: 1, score: 0.9 }],
      targetName: "value",
    }),
    forecast: ok({ label: "Holt linear trend" } as never),
    ...overrides,
  };
}

function showcase(
  name: string,
  status: "ok" | "error",
  durationMs = 2,
): ShowcaseResult {
  return {
    name,
    family: "Forecasts",
    blurb: "blurb",
    status,
    summary: status === "ok" ? "ran fine" : "[NO_DATA] not enough samples",
    code: status === "ok" ? null : "NO_DATA",
    durationMs,
    params: [],
  };
}

const STEPS: PipelineStep[] = [
  { label: "1 · Upload one CSV", status: "done", detail: "data.csv · 4 rows" },
  { label: "2 · NaN removal & cleaning", status: "done", detail: "3 cleaned" },
  { label: "3 · Analyse", status: "warning", detail: "partial" },
  { label: "4 · Feature selection", status: "error", detail: "[NO_DATA] boom" },
  { label: "5 · Prediction", status: "skipped", detail: "Skipped" },
];

function makeMultivariate(
  overrides: Partial<MultivariatePipelineResult> = {},
): MultivariatePipelineResult {
  return {
    targetName: "temperature",
    selection: {
      method: "pearson",
      targetName: "temperature",
      zone: "UTC",
      maxFeatures: 6,
      minAbsScore: 0.1,
      ranked: [],
      selected: [],
      redundant: [],
      excluded: [],
      note: null,
    },
    cleaning: {
      rawRows: 4,
      cleanedSamples: 3,
      missingCount: 1,
      missingFilledBy: "interpolate_series(linear)",
      duplicatesCollapsed: 0,
      notes: [],
    },
    future: {
      horizon: 3,
      futureTimestamps: [],
      timestampsProvided: false,
      external: [],
      calendar: [],
      missingColumns: ["humidity"],
      rowProblems: [],
      ready: false,
      reason: "future values for humidity are required",
      note: null,
    },
    exogNames: [],
    models: [],
    best: null,
    overlay: [],
    stage: { status: "blocked", detail: "Blocked on future rows" },
    ...overrides,
  };
}

function makeAutoResult(
  overrides: Partial<AutoPipelineResult> = {},
): AutoPipelineResult {
  return {
    clean: CLEAN,
    period: 2,
    stages: [
      { id: "clean", label: "Clean", status: "ok", detail: "3 samples" },
      { id: "analyse", label: "Analyse", status: "warning", detail: "ADF failed" },
      { id: "features", label: "Features", status: "ok", detail: "lag 1" },
      { id: "forecast", label: "Forecast", status: "error", detail: "[NO_DATA] no model" },
    ],
    featureMethodsAttempted: ["pearson", "mutual_info"],
    featureRankings: [
      ok({
        method: "pearson",
        maxLag: 1,
        rows: [{ rank: 1, feature: "lag 1", lag: 1, score: 0.9 }],
        targetName: "value",
      }),
      err("[INSUFFICIENT_DATA] mutual information needs more samples"),
    ],
    consensus: [],
    bestLag: {
      rank: 1,
      lag: 1,
      feature: "lag 1",
      meanRank: 1.5,
      methodsIncluding: 1,
    },
    forecastCandidates: [
      {
        model: "holt",
        outcome: ok({ label: "Holt linear" } as never),
      },
      {
        model: "arima",
        outcome: err("[NO_DATA] ARIMA needs more samples"),
      },
    ],
    bestForecast: {
      outcome: { label: "Holt linear" } as never,
      basis: "held-out",
      score: 1.25,
    },
    descriptive: ok([3, 6, 1, 3, 2, 0.8, 0, -1.5]),
    adf: err("[NO_DATA] ADF needs more samples"),
    adfLag: 1,
    multivariate: null,
    ...overrides,
  };
}

function makeInput(overrides: Partial<RunTraceInput> = {}): RunTraceInput {
  return {
    datasetLabel: "AirPassengers",
    parsed: { rowCount: 4, columnNames: ["value"] },
    clean: CLEAN,
    selectedColumn: "value",
    valueColumnCount: 1,
    mode: "auto",
    method: "pearson",
    model: "holt-winters-additive",
    includeCalendarSines: true,
    futureRowsAppliedText: "",
    steps: STEPS,
    analysisStatus: "done",
    analysisError: null,
    bundle: makeBundle(),
    showcaseStatus: "done",
    showcaseError: null,
    showcaseResults: [showcase("crate_version", "ok", 5), showcase("ar_forecast_series", "error", 7)],
    ...overrides,
  };
}

function group(groups: ReturnType<typeof buildRunTrace>, id: string) {
  return groups.find((entry) => entry.id === id);
}

describe("buildRunTrace", () => {
  it("keeps stable group order and records the supplied inputs", () => {
    const groups = buildRunTrace(makeInput());
    expect(groups.map((entry) => entry.id)).toEqual([
      "inputs",
      "pipeline",
      "auto",
      "analysis",
      "showcase",
    ]);
    const inputs = group(groups, "inputs")?.entries ?? [];
    expect(inputs.find((entry) => entry.id === "input-dataset")?.output).toContain(
      "AirPassengers",
    );
    expect(inputs.find((entry) => entry.id === "input-clean")?.output).toContain(
      "interpolate_series(linear)",
    );
    expect(inputs.find((entry) => entry.id === "input-column")?.output).toContain(
      "value",
    );
    expect(inputs.find((entry) => entry.id === "input-settings")?.output).toContain(
      "Auto mode",
    );
  });

  it("mirrors pipeline step statuses instead of inventing a run", () => {
    const groups = buildRunTrace(makeInput());
    const pipeline = group(groups, "pipeline")?.entries ?? [];
    expect(pipeline).toHaveLength(STEPS.length);
    expect(pipeline.map((entry) => entry.status)).toEqual([
      "done",
      "done",
      "warning",
      "error",
      "skipped",
    ]);
    expect(pipeline[3]?.error).toBe("[NO_DATA] boom");
    expect(pipeline[4]?.error).toBeUndefined();
  });

  it("records each analysis export with ok/error and the worker status", () => {
    const bundle = makeBundle({
      adf: err("[INSUFFICIENT_DATA] ADF needs more samples"),
    });
    const groups = buildRunTrace(makeInput({ bundle }));
    const analysis = group(groups, "analysis")?.entries ?? [];
    expect(analysis[0]?.id).toBe("analysis-worker");
    expect(analysis[0]?.status).toBe("done");
    const adf = analysis.find((entry) => entry.id === "export-adf");
    expect(adf?.status).toBe("error");
    expect(adf?.error).toContain("ADF needs more samples");
    expect(analysis.some((entry) => entry.id === "export-forecast")).toBe(true);
  });

  it("shows no bundle exports when the analysis produced none", () => {
    const groups = buildRunTrace(
      makeInput({
        bundle: null,
        analysisStatus: "cancelled",
        steps: STEPS.map((step) => ({ ...step, status: "not-started" as const })),
      }),
    );
    const analysis = group(groups, "analysis")?.entries ?? [];
    expect(analysis).toHaveLength(1);
    expect(analysis[0]?.status).toBe("cancelled");
    expect(analysis[0]?.output).toContain("Cancelled");
  });

  it("records showcase results with durations and errors", () => {
    const groups = buildRunTrace(makeInput());
    const entries = group(groups, "showcase")?.entries ?? [];
    expect(entries[0]?.id).toBe("showcase-worker");
    const crate = entries.find((entry) => entry.id === "showcase-crate_version");
    expect(crate?.status).toBe("done");
    expect(crate?.durationMs).toBe(5);
    const failed = entries.find(
      (entry) => entry.id === "showcase-ar_forecast_series",
    );
    expect(failed?.status).toBe("error");
    expect(failed?.error).toContain("[NO_DATA]");
    expect(failed?.durationMs).toBe(7);
  });

  it("surfaces worker errors verbatim", () => {
    const groups = buildRunTrace(
      makeInput({
        analysisStatus: "error",
        analysisError: "[INTERNAL] boom",
        showcaseStatus: "error",
        showcaseError: "worker crashed",
      }),
    );
    expect(group(groups, "analysis")?.entries[0]?.error).toBe("[INTERNAL] boom");
    expect(group(groups, "showcase")?.entries[0]?.error).toBe("worker crashed");
  });

  it("keeps the failing analysis and its error in the trace when no bundle exists", () => {
    // The page renders this panel on failures too; a null bundle must not
    // drop the worker error from the record.
    const groups = buildRunTrace(
      makeInput({
        bundle: null,
        analysisStatus: "error",
        analysisError: "[ALL_MISSING] no finite observed sample",
        multiSelection: null,
      }),
    );
    const analysis = group(groups, "analysis")?.entries ?? [];
    expect(analysis[0]?.status).toBe("error");
    expect(analysis[0]?.error).toBe("[ALL_MISSING] no finite observed sample");
  });

  it("records auto stages, methods, candidates and the multivariate path", () => {
    const groups = buildRunTrace(
      makeInput({
        autoResult: makeAutoResult({
          multivariate: makeMultivariate({
            models: [
              {
                model: "ar-exog",
                label: "AR(p) with exogenous features",
                outcome: err("[NO_DATA] not enough exog rows"),
              },
            ],
            best: null,
          }),
        }),
      }),
    );
    const auto = group(groups, "auto")?.entries ?? [];
    const byId = (id: string) => auto.find((entry) => entry.id === id);
    expect(byId("auto-stage-clean")?.status).toBe("done");
    expect(byId("auto-stage-analyse")?.status).toBe("warning");
    expect(byId("auto-stage-forecast")?.status).toBe("error");
    expect(byId("auto-stage-forecast")?.error).toBe("[NO_DATA] no model");
    expect(byId("auto-method-pearson")?.status).toBe("done");
    expect(byId("auto-method-mutual_info")?.status).toBe("error");
    expect(byId("auto-method-mutual_info")?.error).toContain("INSUFFICIENT_DATA");
    expect(byId("auto-consensus")?.output).toContain("lag 1");
    expect(byId("auto-forecast-arima")?.status).toBe("error");
    expect(byId("auto-forecast-arima")?.error).toBe("[NO_DATA] ARIMA needs more samples");
    expect(byId("auto-forecast-winner")?.output).toContain("held-out RMSE 1.250");
    expect(byId("auto-multivariate-stage")?.status).toBe("warning");
    expect(byId("auto-multivariate-future")?.status).toBe("warning");
    expect(byId("auto-multivariate-future")?.output).toContain("humidity");
    expect(byId("auto-multivariate-ar-exog")?.status).toBe("error");
    expect(byId("auto-multivariate-ar-exog")?.error).toContain("not enough exog rows");
  });

  it("reports the mean-rank denominator separately from methods that ranked the lag", () => {
    const groups = buildRunTrace(
      makeInput({
        autoResult: makeAutoResult({
          featureRankings: [
            ok({
              method: "pearson",
              maxLag: 2,
              rows: [
                { rank: 1, feature: "lag 1", lag: 1, score: 0.9 },
                { rank: 2, feature: "lag 2", lag: 2, score: 0.4 },
              ],
              targetName: "value",
            }),
            ok({
              method: "spearman",
              maxLag: 2,
              rows: [
                { rank: 1, feature: "lag 1", lag: 1, score: 0.8 },
                { rank: 2, feature: "lag 2", lag: 2, score: 0.3 },
              ],
              targetName: "value",
            }),
          ],
          bestLag: {
            rank: 1,
            lag: 2,
            feature: "lag 2",
            meanRank: 2.5,
            methodsIncluding: 1,
          },
        }),
      }),
    );
    const consensus = group(groups, "auto")?.entries.find(
      (entry) => entry.id === "auto-consensus",
    );
    // meanRank is the rank sum (with missing-method penalties) over every
    // successful ranking, so the line must not claim it spans only the one
    // method that ranked this lag.
    expect(consensus?.output).toContain("mean rank 2.50");
    expect(consensus?.output).toContain("over 2 method(s)");
    expect(consensus?.output).toContain("ranked by 1");
    expect(consensus?.output).not.toContain("across 1 method(s)");
  });

  it("says the auto pipeline did not run in manual mode", () => {
    const auto = group(buildRunTrace(makeInput({ mode: "manual" })), "auto")
      ?.entries ?? [];
    expect(auto).toHaveLength(1);
    expect(auto[0]?.status).toBe("skipped");
    expect(auto[0]?.output).toContain("Manual mode");
  });

  it("records the multiple-entries selection and its error", () => {
    const selection: MultiFeatureSelection = {
      method: "pearson",
      targetName: "value",
      targetColumnIndex: 0,
      zone: "UTC",
      rows: [],
      excluded: [],
      calendarCandidates: [],
      bestPerTarget: [],
      bestPerTargetNote: null,
    };
    const okGroups = buildRunTrace(
      makeInput({ multiSelection: ok(selection) }),
    );
    const okEntry = group(okGroups, "analysis")?.entries.find(
      (entry) => entry.id === "export-multi-selection",
    );
    expect(okEntry?.status).toBe("done");
    expect(okEntry?.output).toContain("value");
    const errGroups = buildRunTrace(
      makeInput({ multiSelection: err("[NO_DATA] constant target") }),
    );
    const errEntry = group(errGroups, "analysis")?.entries.find(
      (entry) => entry.id === "export-multi-selection",
    );
    expect(errEntry?.status).toBe("error");
    expect(errEntry?.error).toContain("constant target");
  });

  it("never claims future rows were applied when their parse failed", () => {
    const groups = buildRunTrace(
      makeInput({
        futureRowsAppliedText: "2024-01-01T00:00,1,2",
        futureRowsParseError: "row 2 has 1 field, expected 3",
      }),
    );
    const inputs = group(groups, "inputs")?.entries ?? [];
    const settings = inputs.find((entry) => entry.id === "input-settings");
    expect(settings?.status).toBe("warning");
    expect(settings?.output).toContain("Not applied");
    expect(settings?.output).not.toContain("Applied to the pipeline");
    const futureRows = inputs.find((entry) => entry.id === "input-future-rows");
    expect(futureRows?.status).toBe("error");
    expect(futureRows?.error).toContain("expected 3");
  });

  it("reports the applied future rows even after the draft is edited", () => {
    // The editor may hold a different draft, but the job ran with the
    // applied text: the trace must describe that, not "nothing applied".
    const groups = buildRunTrace(
      makeInput({ futureRowsAppliedText: "2024-01-01T00:00,1,2" }),
    );
    const inputs = group(groups, "inputs")?.entries ?? [];
    const futureRows = inputs.find((entry) => entry.id === "input-future-rows");
    expect(futureRows?.status).toBe("done");
    expect(futureRows?.output).toContain("Applied to the pipeline");
    expect(
      inputs.find((entry) => entry.id === "input-settings")?.output,
    ).toContain("Applied to the pipeline");
  });

  it("marks future rows unused in Manual mode", () => {
    const groups = buildRunTrace(
      makeInput({
        mode: "manual",
        futureRowsAppliedText: "2024-01-01T00:00,1,2",
      }),
    );
    const inputs = group(groups, "inputs")?.entries ?? [];
    const futureRows = inputs.find((entry) => entry.id === "input-future-rows");
    expect(futureRows?.status).toBe("skipped");
    expect(futureRows?.output).toContain("unused");
    expect(futureRows?.output).not.toContain("Applied to the pipeline");
  });

  it("counts statuses across every group", () => {
    const counts = traceCounts(buildRunTrace(makeInput()));
    expect(counts.errors).toBeGreaterThanOrEqual(2);
    expect(counts.warnings).toBe(1);
    expect(counts.skipped).toBe(1);
    expect(counts.done).toBeGreaterThan(10);
    expect(counts.total).toBe(
      counts.done +
        counts.warnings +
        counts.errors +
        counts.skipped +
        counts.pending,
    );
  });
});

describe("bundleTraceEntries", () => {
  it("names every export it records", () => {
    const entries = bundleTraceEntries(makeBundle());
    const labels = entries.map((entry) => entry.label).join("\n");
    for (const name of [
      "descriptive_stats_series",
      "augmented_dickey_fuller_series",
      "autocorrelation_series",
      "partial_autocorrelation_series",
      "seasonal_decompose_series",
      "feature_selection_series",
    ]) {
      expect(labels).toContain(name);
    }
    expect(entries.every((entry) => entry.input?.includes("cleaned"))).toBe(true);
  });
});

describe("summarizeSectionValue", () => {
  it("stays short for every value shape", () => {
    expect(summarizeSectionValue(null)).toBe("ok");
    expect(summarizeSectionValue("D")).toBe("D");
    expect(summarizeSectionValue(42)).toBe("42");
    expect(summarizeSectionValue(10n)).toBe("10");
    expect(summarizeSectionValue([1, 2, 3])).toBe("3 value(s)");
    expect(summarizeSectionValue({ label: "Holt", anything: 1 })).toBe("Holt");
    expect(summarizeSectionValue({ a: 1, b: 2 })).toBe("2 field(s)");
  });});
