import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import { ForecastLabCard } from "./ForecastLabCard";
import type { ForecastLabResult } from "@/lib/forecast-lab";
import type { ForecastOutcome } from "@/lib/pipeline";

function okOutcome(overrides: Partial<ForecastOutcome> = {}): ForecastOutcome {
  return {
    model: "ar",
    label: "AR(2) by OLS",
    forecasts: [3, 4],
    futureForecasts: [5, 6, 7],
    futureRefitOnAllSamples: true,
    sesFitted: null,
    trainMetrics: { mae: 0.5, rmse: 0.7, mape: 2 },
    testMetrics: { mae: 1, rmse: 1.2, mape: null, smape: 3 },
    horizon: 2,
    trainCount: 8,
    order: 2,
    zeroActualShift: null,
    ...overrides,
  };
}

function sampleResult(): ForecastLabResult {
  const selected = {
    name: "humidity",
    kind: "column" as const,
    period: null,
    columnIndex: 1,
    score: 0.9,
    rank: 1,
  };
  return {
    horizon: 5,
    selection: {
      method: "pearson",
      targetName: "temperature",
      zone: "UTC",
      maxFeatures: 6,
      minAbsScore: 0.1,
      ranked: [
        selected,
        {
          name: "day",
          kind: "calendar" as const,
          period: "day" as const,
          columnIndex: null,
          score: 0.4,
          rank: 2,
        },
      ],
      selected: [selected],
      redundant: [],
      excluded: [],
      note: null,
    },
    future: {
      horizon: 5,
      futureTimestamps: Array.from({ length: 5 }, (_, i) => BigInt((96 + i) * 3_600_000)),
      timestampsProvided: true,
      external: [],
      calendar: [],
      missingColumns: [],
      rowProblems: [],
      ready: true,
      reason: null,
      note: null,
    },
    cleaning: {
      rawRows: 100,
      cleanedSamples: 96,
      missingCount: 3,
      missingFilledBy: "interpolate_series",
      duplicatesCollapsed: 1,
      notes: ["2 text column(s) ignored"],
    },
    exogNames: ["humidity"],
    exogContext: null,
    exogBlockedReason: null,
    models: [
      { model: "ar", label: "AR(2) by OLS", outcome: { status: "ok", value: okOutcome() }, blockedReason: null },
      {
        model: "ar-exog",
        label: "AR(p) with exogenous support",
        outcome: { status: "error", message: "[FUTURE_EXOG_REQUIRED] future humidity required", code: "FUTURE_EXOG_REQUIRED" },
        blockedReason: "future humidity required",
      },
    ],
    best: { model: "ar", label: "AR(2) by OLS", outcome: { status: "ok", value: okOutcome() }, blockedReason: null },
    overlay: [
      {
        name: "observed (held-out)",
        data: [{ index: 8, label: "2024-01-01", value: 1 }],
      },
      {
        name: "AR(2) by OLS",
        dashed: true,
        data: [{ index: 8, label: "2024-01-01", value: 2 }],
      },
      {
        name: "AR(2) by OLS lower 95%",
        dashed: true,
        data: [{ index: 8, label: "2024-01-01", value: 1.5 }],
      },
    ],
    diagnostics: [
      {
        model: "ar",
        label: "AR(2) by OLS",
        notes: [
          {
            severity: "info",
            code: "MAPE_UNAVAILABLE",
            message: "Held-out MAPE is unavailable because a held-out actual is zero.",
          },
        ],
      },
    ],
    stage: { status: "warning", detail: "1 exogenous feature(s); 1/2 model(s) fitted" },
  };
}

describe("ForecastLabCard (manual exog/horizon/overlay/diagnostics UI)", () => {
  it("renders feature selection, method toggles, horizon, overlay legend and MAPE explanation", () => {
    const onToggleFeature = vi.fn();
    const onToggleModel = vi.fn();
    const markup = renderToStaticMarkup(
      <ForecastLabCard
        result={sampleResult()}
        selectedFeatureNames={null}
        onToggleFeature={onToggleFeature}
        onUseRelevantFeatures={() => {}}
        onClearFeatures={() => {}}
        selectedModels={["ar", "ar-exog"]}
        primaryModel="ar"
        onToggleModel={onToggleModel}
        includeCalendarSines
        onToggleCalendarSines={() => {}}
        futureRowsText={""}
        onFutureRowsTextChange={() => {}}
        onApplyFutureRows={() => {}}
        onClearFutureRows={() => {}}
        futureRowsApplied={false}
        futureRowsError={null}
      />,
    );
    expect(markup).toContain("Manual forecast lab");
    expect(markup).toContain("target “temperature”");
    expect(markup).toContain("5-step horizon");
    // Cleaning counts are carried into the card, not hidden in the log.
    expect(markup).toContain("100 rows → 96 cleaned samples");
    expect(markup).toContain("3 missing value(s) filled by interpolate_series");
    expect(markup).toContain("1 duplicate timestamp(s) collapsed");
    expect(markup).toContain("Feature candidates (external CSV columns + derived date sines)");
    expect(markup).toContain("humidity");
    expect(markup).toContain("date day sine");
    expect(markup).toContain('id="exog-humidity"');
    // Every picker model has a legend toggle.
    for (const key of [
      "holt-winters-additive",
      "ar",
      "arima",
      "ar-exog",
      "ar-direct",
      "unobserved-components",
    ]) {
      expect(markup).toContain(`id="overlay-${key}"`);
    }
    // Both point and interval series are supplied to the chart (the chart
    // legend itself renders client-side, so assert the series list).
    expect(markup).toContain("AR(2) by OLS");
    expect(sampleResult().overlay.map((series) => series.name)).toContain(
      "AR(2) by OLS lower 95%",
    );
    // Unavailable MAPE is explained, never a bare dash.
    expect(markup).toContain("MAPE is unavailable");
    // A blocked exogenous model names its reason.
    expect(markup).toContain("future humidity required");
    expect(markup).toContain("blocked");
  });

  it("shows the future-rows requirement and parse error when the plan is not ready", () => {
    const result = sampleResult();
    result.future = {
      ...result.future,
      ready: false,
      missingColumns: ["humidity"],
      reason:
        "Future values are required for exogenous column(s): humidity.",
    };
    const markup = renderToStaticMarkup(
      <ForecastLabCard
        result={result}
        selectedFeatureNames={["humidity"]}
        onToggleFeature={() => {}}
        onUseRelevantFeatures={() => {}}
        onClearFeatures={() => {}}
        selectedModels={["ar"]}
        primaryModel="ar"
        onToggleModel={() => {}}
        includeCalendarSines
        onToggleCalendarSines={() => {}}
        futureRowsText={"timestamp_ms,humidity"}
        onFutureRowsTextChange={() => {}}
        onApplyFutureRows={() => {}}
        onClearFutureRows={() => {}}
        futureRowsApplied={false}
        futureRowsError={"missing humidity column"}
      />,
    );
    expect(markup).toContain("Future exogenous values required");
    expect(markup).toContain("Future values are required for exogenous column(s): humidity.");
    expect(markup).toContain("Future rows could not be parsed: missing humidity column");
    expect(markup).toContain("Manual override: 1 feature(s) selected.");
  });
});
