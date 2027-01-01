import { describe, expect, it } from "vitest";

import { createLocalExecutor } from "./executors";
import type { GraphNode, NodeManifest } from "./types";
import { getManifest } from "./catalog";

function node(kind: string, params: Record<string, unknown> = {}): GraphNode {
  return { id: "n1", kind, params: params as any, position: { x: 0, y: 0 } };
}
function ctx(kind: string) {
  const manifest = getManifest(kind) as NodeManifest;
  return { manifest, signal: new AbortController().signal, log: () => {} };
}
const exec = createLocalExecutor({});

const series = {
  kind: "TimeSeriesSet",
  series: [{ name: "s1", timestamps_ms: [1, 2, 3, 4, 5, 6], values: [1, 2, 3, 4, 5, 6] }],
};

describe("analysis/output node executors", () => {
  it("Analyze/Stats emits summary table + analysis payload", async () => {
    const out = await exec(node("analyze.stats", { stats: ["mean","count","quantiles"], quantiles: [0.5] }), { data: series }, ctx("analyze.stats"));
    const summary: any = (out as any).summary;
    const analysis: any = (out as any).analysis;
    expect(summary.kind).toBe("Table");
    // Canonical columnar Table shape (consistent with Node runtime).
    expect(summary.row_count).toBeGreaterThan(0);
    expect(summary.columns.map((c: any) => c.name)).toEqual(["seriesKey", "column", "stat", "value"]);
    const rows = Array.from({ length: summary.row_count }, (_: unknown, i: number) => {
      const r: any = {};
      for (const c of summary.columns) r[c.name] = c.values[i];
      return r;
    });
    expect(rows.some((r: any) => r.stat === "mean")).toBe(true);
    expect(rows.some((r: any) => r.stat === "q0.5")).toBe(true);
    expect(analysis.kind).toBe("Analysis");
    expect(Array.isArray(analysis.perSeries)).toBe(true);
    expect(analysis.perSeries[0].history.mean).toBe(3.5);
    expect(analysis.perSeries[0].history.lastValue).toBe(6);
    expect(typeof analysis.perSeries[0].trend.slope).toBe("number");
  });

  it("Analyze/Stats raises STATS_UNSUPPORTED for unknown stat/column", async () => {
    await expect(
      exec(node("analyze.stats", { stats: ["nope"] }), { data: series }, ctx("analyze.stats"))
    ).rejects.toMatchObject({ code: "STATS_UNSUPPORTED" });
    await expect(
      exec(node("analyze.stats", { columns: ["bogus"] }), { data: series }, ctx("analyze.stats"))
    ).rejects.toMatchObject({ code: "STATS_UNSUPPORTED" });
  });

  it("Evaluate/Backtest computes metrics/residuals and honors columns/single-dataset case", async () => {
    const actual = { kind: "TimeSeriesSet", series: [{ name: "actual", timestamps_ms: [1,2,3,4], values: [1,2,3,4] }] };
    const pred = { kind: "TimeSeriesSet", series: [{ name: "predicted", timestamps_ms: [1,2,3,4], values: [1,2,2,5] }] };
    const out: any = await exec(node("evaluate.backtest", { actualColumn: "actual", predictedColumn: "predicted", metrics: ["mae","rmse","mape","smape","bias","r2"] }), { actual, predicted: pred }, ctx("evaluate.backtest"));
    expect(out.metrics.kind).toBe("Metrics");
    expect(out.metrics.values.mae).toBeCloseTo(0.5);
    // Residuals: shape + content (actual - predicted)
    expect(out.residuals.kind).toBe("Residuals");
    expect(out.residuals.values).toHaveLength(4);
    expect(out.residuals.values).toEqual([0, 0, 1, -1]);
    expect(out.residuals.actual).toEqual([1, 2, 3, 4]);
    expect(out.residuals.predicted).toEqual([1, 2, 2, 5]);

    // single-dataset case (two series, one input)
    const combined = { kind: "TimeSeriesSet", series: [actual.series[0], pred.series[0]] };
    const out2: any = await exec(node("evaluate.backtest", { actualColumn: "actual", predictedColumn: "predicted" }), { actual: combined }, ctx("evaluate.backtest"));
    expect(out2.metrics.values.mae).toBeCloseTo(0.5);
    expect(out2.residuals.kind).toBe("Residuals");
    expect(out2.residuals.values).toEqual([0, 0, 1, -1]);
    expect(out2.residuals.actual).toEqual([1, 2, 3, 4]);
    expect(out2.residuals.predicted).toEqual([1, 2, 2, 5]);
  });

  it("Evaluate/Backtest raises BACKTEST_MISMATCH on length mismatch / missing selection", async () => {
    const actual = { kind: "TimeSeriesSet", series: [{ name: "a", timestamps_ms: [1,2,3], values: [1,2,3] }] };
    const pred = { kind: "TimeSeriesSet", series: [{ name: "p", timestamps_ms: [1,2], values: [1,2] }] };
    await expect(
      exec(node("evaluate.backtest", {}), { actual, predicted: pred }, ctx("evaluate.backtest"))
    ).rejects.toMatchObject({ code: "BACKTEST_MISMATCH" });
    // single dataset but cannot determine columns
    const one = { kind: "TimeSeriesSet", series: [{ name: "only", timestamps_ms: [1,2], values: [1,2] }] };
    await expect(
      exec(node("evaluate.backtest", {}), { actual: one }, ctx("evaluate.backtest"))
    ).rejects.toMatchObject({ code: "BACKTEST_MISMATCH" });
  });

  it("Evaluate/Backtest rejects same-ref when identical series is wired to both inputs", async () => {
    const same = { kind: "TimeSeriesSet", series: [{ name: "actual", timestamps_ms: [1,2,3], values: [1,2,3] }] };
    await expect(
      exec(node("evaluate.backtest", {}), { actual: same, predicted: same }, ctx("evaluate.backtest"))
    ).rejects.toMatchObject({ code: "BACKTEST_MISMATCH" });
  });

  it("Evaluate/Backtest rejects misspelled/missing column names on single-series inputs", async () => {
    const actual = { kind: "TimeSeriesSet", series: [{ name: "actual", timestamps_ms: [1,2,3,4], values: [1,2,3,4] }] };
    const pred = { kind: "TimeSeriesSet", series: [{ name: "predicted", timestamps_ms: [1,2,3,4], values: [1,2,2,5] }] };
    // misspelled actualColumn in two-input case (single series each)
    await expect(
      exec(node("evaluate.backtest", { actualColumn: "actuall", predictedColumn: "predicted" }), { actual, predicted: pred }, ctx("evaluate.backtest"))
    ).rejects.toMatchObject({ code: "BACKTEST_MISMATCH" });
    // misspelled predictedColumn in two-input case
    await expect(
      exec(node("evaluate.backtest", { actualColumn: "actual", predictedColumn: "predicte" }), { actual, predicted: pred }, ctx("evaluate.backtest"))
    ).rejects.toMatchObject({ code: "BACKTEST_MISMATCH" });
    // misspelled column in single-dataset case (two series, one input)
    const combined = { kind: "TimeSeriesSet", series: [actual.series[0], pred.series[0]] };
    await expect(
      exec(node("evaluate.backtest", { actualColumn: "actual", predictedColumn: "nope" }), { actual: combined }, ctx("evaluate.backtest"))
    ).rejects.toMatchObject({ code: "BACKTEST_MISMATCH" });
  });

  it("Evaluate/Backtest returns null MAPE/sMAPE on zero actual with warning", async () => {
    const actual = { kind: "TimeSeriesSet", series: [{ name: "actual", timestamps_ms: [1,2], values: [0, 2] }] };
    const pred = { kind: "TimeSeriesSet", series: [{ name: "predicted", timestamps_ms: [1,2], values: [1, 2] }] };
    const out: any = await exec(node("evaluate.backtest", { actualColumn: "actual", predictedColumn: "predicted", metrics: ["mape","smape"] }), { actual, predicted: pred }, ctx("evaluate.backtest"));
    expect(out.metrics.values.mape).toBeNull();
    expect(Array.isArray(out.metrics.warnings)).toBe(true);
    expect(out.metrics.warnings.some((w: string) => /MAPE/i.test(String(w)) && /zero/i.test(String(w)))).toBe(true);
    // sMAPE is defined here because |0|+|1| != 0
    expect(typeof out.metrics.values.smape).toBe("number");
    // Residuals shape/content still produced.
    expect(out.residuals.kind).toBe("Residuals");
    expect(out.residuals.actual).toEqual([0, 2]);
    expect(out.residuals.predicted).toEqual([1, 2]);
    expect(out.residuals.values).toEqual([-1, 0]);
  });

  it("Evaluate/Backtest returns null sMAPE with warning when |actual|+|predicted| is zero", async () => {
    const actual = { kind: "TimeSeriesSet", series: [{ name: "actual", timestamps_ms: [1,2], values: [0, 1] }] };
    const pred = { kind: "TimeSeriesSet", series: [{ name: "predicted", timestamps_ms: [1,2], values: [0, 2] }] };
    const out: any = await exec(node("evaluate.backtest", { actualColumn: "actual", predictedColumn: "predicted", metrics: ["mape","smape"] }), { actual, predicted: pred }, ctx("evaluate.backtest"));
    expect(out.metrics.values.mape).toBeNull();
    expect(out.metrics.values.smape).toBeNull();
    expect(out.metrics.warnings.some((w: string) => /MAPE/i.test(String(w)))).toBe(true);
    expect(out.metrics.warnings.some((w: string) => /sMAPE/i.test(String(w)))).toBe(true);
    expect(out.residuals.kind).toBe("Residuals");
    expect(out.residuals.actual).toEqual([0, 1]);
    expect(out.residuals.predicted).toEqual([0, 2]);
    expect(out.residuals.values).toEqual([0, -1]);
  });

  it("Decompose adds trend/seasonal/residual columns and validates period", async () => {
    const data = { kind: "TimeSeriesSet", series: [{ name: "s", timestamps_ms: [1,2,3,4,5,6,7,8], values: [1,2,3,4,1,2,3,4] }] };
    const out: any = await exec(node("transform.decompose", { period: 4, method: "additive", model: "classical", targetColumn: "value" }), { data }, ctx("transform.decompose"));
    expect(out.data.kind).toBe("TimeSeriesSet");
    const s = out.data.series[0];
    expect(Array.isArray(s.date_features?.value_trend)).toBe(true);
    expect(Array.isArray(s.date_features?.value_seasonal)).toBe(true);
    expect(Array.isArray(s.date_features?.value_residual)).toBe(true);
    expect(s.date_features.value_trend).toHaveLength(8);
    await expect(
      exec(node("transform.decompose", { period: 1 }), { data }, ctx("transform.decompose"))
    ).rejects.toMatchObject({ code: "DECOMPOSE_INVALID_PERIOD" });
  });

  it("Anomaly detects flag/score columns and validates threshold", async () => {
    const data = { kind: "TimeSeriesSet", series: [{ name: "s", timestamps_ms: [1,2,3,4,5], values: [1,1,1,10,1] }] };
    const out: any = await exec(node("transform.anomaly", { method: "zscore", threshold: 1.5, targetColumn: "value" }), { data }, ctx("transform.anomaly"));
    const s = out.data.series[0];
    expect(Array.isArray(s.date_features?.value_anomaly)).toBe(true);
    expect(Array.isArray(s.date_features?.value_anomaly_score)).toBe(true);
    expect(s.date_features.value_anomaly.some((v: any) => v === 1)).toBe(true);

    await expect(
      exec(node("transform.anomaly", { threshold: 0 }), { data }, ctx("transform.anomaly"))
    ).rejects.toMatchObject({ code: "ANOMALY_THRESHOLD_INVALID" });
  });

  it("Chart builds spec and raises CHART_COLUMN_MISSING", async () => {
    const data = { kind: "TimeSeriesSet", series: [{ name: "s", timestamps_ms: [1,2,3], values: [1,2,3] }] };
    const out: any = await exec(node("output.chart", { chartType: "line", xColumn: "time", yColumns: ["value"] }), { data }, ctx("output.chart"));
    expect(out.chart.kind).toBe("Chart");
    expect(out.chart.chartType).toBe("line");
    expect(out.chart.rows.length).toBe(3);

    await expect(
      exec(node("output.chart", { yColumns: ["nope"] }), { data }, ctx("output.chart"))
    ).rejects.toMatchObject({ code: "CHART_COLUMN_MISSING" });
  });

  it("Chart rejects lower/upper columns that are not present on a forecast payload", async () => {
    const forecast = { kind: "Forecast", timestamps: [1,2,3], mean: [10,20,30] };
    await expect(
      exec(node("output.chart", { chartType: "area-band", yColumns: ["mean"], lowerColumn: "lower", upperColumn: "upper" }), { data: forecast }, ctx("output.chart"))
    ).rejects.toMatchObject({ code: "CHART_COLUMN_MISSING" });
  });

  it("Download builds payload and validates format", async () => {
    const table = { kind: "Table", columns: ["a"], rows: [{ a: 1 }, { a: 2 }] };
    const out: any = await exec(node("download", { format: "csv", fileName: "out" }), { data: table }, ctx("download"));
    expect(out.download.kind).toBe("Download");
    expect(out.download.format).toBe("csv");
    expect(out.download.content).toContain("a");

    await expect(
      exec(node("download", { format: "xlsx" }), { data: table }, ctx("download"))
    ).rejects.toMatchObject({ code: "DOWNLOAD_FORMAT_INVALID" });
  });

  it("Assert/Validate/Log passes through and fails with ASSERTION_FAILED", async () => {
    const table = { kind: "Table", rows: [{ a: 1 }, { a: 2 }] };
    const out: any = await exec(node("meta.assert", { assertions: [{ column: "a", operator: "min", value: 1 }] }), { data: table }, ctx("meta.assert"));
    expect(out.status.passed).toBe(true);
    expect(out.data).toEqual(table);

    await expect(
      exec(node("meta.assert", { assertions: [{ column: "a", operator: "min", value: 5 }] }), { data: table }, ctx("meta.assert"))
    ).rejects.toMatchObject({ code: "ASSERTION_FAILED" });
  });
});
