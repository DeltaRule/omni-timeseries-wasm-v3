import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import {
  MultivariateAutoCard,
  futureRowsHeaderTemplate,
  multivariateStageLabel,
} from "./MultivariateAutoCard";
import type {
  MultivariatePipelineResult,
  MultivariateSelection,
} from "@/lib/multivariate";
import type { ForecastOutcome } from "@/lib/pipeline";

const selection: MultivariateSelection = {
  method: "pearson",
  targetName: "temperature_2m",
  zone: "UTC",
  maxFeatures: 6,
  minAbsScore: 0.1,
  ranked: [
    {
      name: "wind_speed_10m",
      kind: "column",
      period: null,
      columnIndex: 2,
      score: 0.58,
      rank: 1,
    },
    {
      name: "relative_humidity_2m",
      kind: "column",
      period: null,
      columnIndex: 1,
      score: -0.15,
      rank: 5,
    },
    {
      name: "date (day sine)",
      kind: "calendar",
      period: "day",
      columnIndex: null,
      score: 0.18,
      rank: 3,
    },
  ],
  selected: [
    {
      name: "wind_speed_10m",
      kind: "column",
      period: null,
      columnIndex: 2,
      score: 0.58,
      rank: 1,
    },
    {
      name: "relative_humidity_2m",
      kind: "column",
      period: null,
      columnIndex: 1,
      score: -0.15,
      rank: 5,
    },
    {
      name: "date (day sine)",
      kind: "calendar",
      period: "day",
      columnIndex: null,
      score: 0.18,
      rank: 3,
    },
  ],
  redundant: [],
  excluded: [],
  note: null,
};

const outcome: ForecastOutcome = {
  model: "ar-exog",
  label: "AR(2) with exogenous features",
  forecasts: [1, 2, 3],
  futureForecasts: [4, 5],
  futureRefitOnAllSamples: true,
  sesFitted: null,
  trainMetrics: { mae: 0.5, rmse: 0.7, mape: 1 },
  testMetrics: { mae: 0.4, rmse: 0.6, mape: 1.1, smape: 1.2 },
  horizon: 3,
  trainCount: 10,
  order: 2,
  zeroActualShift: null,
};

function result(
  overrides: Partial<MultivariatePipelineResult> = {},
): MultivariatePipelineResult {
  return {
    targetName: "temperature_2m",
    selection,
    cleaning: {
      rawRows: 744,
      cleanedSamples: 744,
      missingCount: 3,
      missingFilledBy: "interpolate_series(linear)",
      duplicatesCollapsed: 1,
      notes: ["Collapsed 1 duplicate timestamp(s)."],
    },
    future: {
      horizon: 149,
      futureTimestamps: Array.from({ length: 149 }, (_, i) => BigInt(i) * 3_600_000n),
      timestampsProvided: false,
      external: [],
      calendar: [
        {
          period: "day",
          name: "date (day sine)",
          values: Float64Array.from({ length: 149 }, () => 0),
        },
      ],
      missingColumns: ["relative_humidity_2m", "wind_speed_10m"],
      rowProblems: [],
      ready: false,
      reason:
        "Future values are required for exogenous column(s): relative_humidity_2m, wind_speed_10m. Exogenous models cannot run without them and are never silently dropped.",
      note: null,
    },
    exogNames: selection.selected.map((feature) => feature.name),
    models: [],
    best: null,
    overlay: [{ name: "observed (held-out)", data: [{ index: 1, label: "a", value: 1 }] }],
    stage: {
      status: "blocked",
      detail: "3 feature(s); exogenous models blocked",
    },
    ...overrides,
  };
}

describe("multivariateStageLabel", () => {
  it("never renders a blocked or partial stage as plain Done", () => {
    expect(multivariateStageLabel("ok")).toBe("Done");
    expect(multivariateStageLabel("blocked")).toContain("Blocked");
    expect(multivariateStageLabel("warning")).toContain("Partial");
    expect(multivariateStageLabel("error")).toContain("Needs attention");
  });
});

describe("MultivariateAutoCard", () => {
  it("names the required future columns and offers the paste box", () => {
    const markup = renderToStaticMarkup(
      <MultivariateAutoCard
        result={result()}
        futureRowsText=""
        onFutureRowsTextChange={() => {}}
        onApplyFutureRows={() => {}}
        onClearFutureRows={() => {}}
        futureRowsApplied={false}
        futureRowsError={null}
      />,
    );
    expect(markup).toContain("Multivariate auto pipeline");
    expect(markup).toContain("744 cleaned samples");
    expect(markup).toContain("3 missing value(s) filled");
    expect(markup).toContain("1 duplicate timestamp(s) collapsed");
    expect(markup).toContain("Future exogenous values required");
    expect(markup).toContain("never silently dropped");
    expect(markup).toContain("time,wind_speed_10m,relative_humidity_2m");
    expect(markup).toContain("<textarea");
    // The negative humidity score is shown as a relevance score, not hidden.
    expect(markup).toContain("-0.15");
  });

  it("keeps a future-rows parse error visible", () => {
    const markup = renderToStaticMarkup(
      <MultivariateAutoCard
        result={result()}
        futureRowsText="not a csv"
        onFutureRowsTextChange={() => {}}
        onApplyFutureRows={() => {}}
        onClearFutureRows={() => {}}
        futureRowsApplied
        futureRowsError="CSV line 1: timestamp is neither decimal nor ISO"
      />,
    );
    expect(markup).toContain("Future rows could not be parsed");
    expect(markup).toContain("CSV line 1");
  });

  it("renders the overlay and metrics table once models ran", () => {
    const ready = result({
      future: {
        ...result().future,
        external: [
          {
            name: "relative_humidity_2m",
            values: Float64Array.from({ length: 149 }, () => 50),
          },
        ],
        missingColumns: [],
        ready: true,
        reason: null,
      },
      models: [
        { model: "ar-exog", label: outcome.label, outcome: { status: "ok", value: outcome } },
      ],
      best: {
        model: "ar-exog",
        label: outcome.label,
        outcome: { status: "ok", value: outcome },
      },
      overlay: [
        { name: "observed (held-out)", data: [{ index: 1, label: "a", value: 1 }] },
        {
          name: outcome.label,
          dashed: true,
          data: [{ index: 1, label: "a", value: 2 }],
        },
      ],
      stage: { status: "ok", detail: "1/1 exogenous model(s) ran" },
    });
    const markup = renderToStaticMarkup(
      <MultivariateAutoCard
        result={ready}
        futureRowsText=""
        onFutureRowsTextChange={() => {}}
        onApplyFutureRows={() => {}}
        onClearFutureRows={() => {}}
        futureRowsApplied={false}
        futureRowsError={null}
      />,
    );
    expect(markup).toContain("1 exogenous method(s) on one graph");
    expect(markup).toContain("AR(2) with exogenous features");
    expect(markup).toContain("Future exogenous values ready");
    expect(markup).toContain("★ best");
    // The editor stays available after the plan is ready, not only while
    // it is blocked, so rows can still be edited or cleared.
    expect(markup).toContain("<textarea");
    expect(markup).toContain("Clear future rows");
    expect(markup).toContain("Upload future rows CSV");
    // Recharts renders its responsive container in the SSR markup.
    expect(markup).toContain("recharts-responsive-container");
  });

  it("keeps the future-rows editor and clear control after rows are applied", () => {
    const markup = renderToStaticMarkup(
      <MultivariateAutoCard
        result={result()}
        futureRowsText="time,wind_speed_10m,relative_humidity_2m"
        onFutureRowsTextChange={() => {}}
        onApplyFutureRows={() => {}}
        onClearFutureRows={() => {}}
        futureRowsApplied
        futureRowsError={null}
      />,
    );
    expect(markup).toContain("<textarea");
    expect(markup).toContain("The pipeline is using this text");
    expect(markup).toContain("Clear future rows");
    expect(markup).toContain("Upload future rows CSV");
  });

  it("explains near-duplicate features dropped from the selection", () => {
    const markup = renderToStaticMarkup(
      <MultivariateAutoCard
        result={result({
          selection: {
            ...selection,
            redundant: [
              {
                name: "relative_humidity_2m",
                withName: "date (day sine)",
                correlation: -0.99,
              },
            ],
          },
        })}
        futureRowsText=""
        onFutureRowsTextChange={() => {}}
        onApplyFutureRows={() => {}}
        onClearFutureRows={() => {}}
        futureRowsApplied={false}
        futureRowsError={null}
      />,
    );
    expect(markup).toContain("Dropped as near-duplicates");
    expect(markup).toContain("relative_humidity_2m duplicates date (day sine)");
    expect(markup).toContain("-0.990");
  });
});

describe("futureRowsHeaderTemplate", () => {
  it("lists only external selected columns, exactly as named in the upload", () => {
    expect(futureRowsHeaderTemplate(result())).toBe(
      "time,wind_speed_10m,relative_humidity_2m",
    );
    expect(
      futureRowsHeaderTemplate(
        result({
          selection: {
            ...selection,
            selected: selection.selected.filter(
              (feature) => feature.kind === "calendar",
            ),
          },
        }),
      ),
    ).toBe("");
  });
});
