import { describe, expect, it } from "vitest";

import { getManifest } from "./catalog";
import {
  createLocalExecutor,
  MAX_AR_OBSERVATIONS,
  MAX_AR_ORDER,
  MAX_FORECAST_HORIZON,
  rawArgument,
  rawOutput,
  type SampleSeries,
} from "./executors";
import type { ExecutorContext } from "./runtime";
import type { GraphNode, NodeManifest } from "./types";
import type { TimeSeriesWasm } from "../wasm";

const SAMPLE: SampleSeries = {
  label: "sample",
  timestamps: [1n, 2n, 3n],
  values: [10, 20, 30],
};

const SERIES = {
  kind: "TimeSeriesSet",
  series: [{ timestamps_ms: [1n, 2n, 3n], values: [10, 20, 30] }],
};

function context(manifest: NodeManifest): ExecutorContext {
  return {
    manifest,
    signal: new AbortController().signal,
    log: () => {},
  };
}

function node(kind: string, params: GraphNode["params"] = {}): GraphNode {
  return { id: "node-1", kind, params, position: { x: 0, y: 0 } };
}

describe("raw WASM argument mapping", () => {
  it("maps ports onto the concrete Rust shapes", () => {
    expect(rawArgument("&[i64]", SERIES, "timestamps_ms", false)).toEqual(
      BigInt64Array.from([1n, 2n, 3n]),
    );
    expect(rawArgument("Vec<f64>", SERIES, "values", false)).toEqual(
      Float64Array.from([10, 20, 30]),
    );
    expect(rawArgument("i64", 5, "window", false)).toBe(5n);
    expect(rawArgument("f64", 5, "alpha", false)).toBe(5);
    expect(rawArgument("&str", "text", "options", false)).toBe("text");
    expect(rawArgument("bool", true, "flag", false)).toBe(true);
    expect(rawArgument("JsValue", { a: 1 }, "options", false)).toEqual({ a: 1 });
    // A TimeSeriesSet is representational-widening compatible with Table:
    // flatten its series values instead of silently passing an empty array.
    expect(rawArgument("&[u32]", SERIES, "counts", false)).toEqual(
      Uint32Array.from([10, 20, 30]),
    );
    expect(rawArgument("&[bool]", SERIES, "flags", false)).toEqual([
      true,
      true,
      true,
    ]);
    expect(() =>
      rawArgument("&[u32]", { kind: "Dataset" }, "counts", false),
    ).toThrow(/Table, TimeSeriesSet or Dataset/);
    expect(rawArgument("&[f64]", undefined, "values", true)).toBeUndefined();
    expect(() => rawArgument("&[f64]", undefined, "values", false)).toThrow(
      /missing required raw WASM argument "values"/,
    );
  });

  it("wraps raw return values into the declared output port", () => {
    const wrapped = rawOutput(
      "TimeSeriesSet",
      "Result<Vec<f64>, JsValue>",
      Float64Array.from([1, 2]),
    );
    expect(wrapped).toEqual({
      output: {
        kind: "TimeSeriesSet",
        series: [{ timestamps_ms: [0, 1], values: [1, 2] }],
      },
    });
    // A BigInt64Array (i64 timestamp vector) must not be duplicated as both
    // timestamps and values — timestamps carry the data, values are indices.
    expect(
      rawOutput("TimeSeriesSet", "Result<Vec<i64>, JsValue>", BigInt64Array.from([7n, 8n])),
    ).toEqual({
      output: {
        kind: "TimeSeriesSet",
        series: [{ timestamps_ms: [7, 8], values: [0, 1] }],
      },
    });
    expect(
      rawOutput("TimeSeriesSet", "Result<Vec<f64>, JsValue>", [4, 5]),
    ).toEqual({
      output: {
        kind: "TimeSeriesSet",
        series: [{ timestamps_ms: [0, 1], values: [4, 5] }],
      },
    });
    // A TimeSeriesSet with unequal timestamp/value lengths is rejected
    // instead of being silently truncated or emptied downstream.
    expect(() =>
      rawArgument(
        "&[f64]",
        {
          kind: "TimeSeriesSet",
          series: [{ timestamps_ms: [1n], values: [1, 2] }],
        },
        "values",
        false,
      ),
    ).toThrow(/equal length/);
    expect(rawOutput("Number", "Result<f64, JsValue>", 3)).toEqual({ output: 3 });
    expect(rawOutput("String", "()", undefined)).toEqual({});
  });
});

describe("local executor", () => {
  it("dispatches a raw node by export name through the loaded wasm", async () => {
    const calls: unknown[][] = [];
    const wasm = {
      rolling_mean_series: (...args: unknown[]) => {
        calls.push(args);
        return Float64Array.from([1, 2, 3]);
      },
    } as unknown as TimeSeriesWasm;
    const manifest: NodeManifest = {
      name: "rolling_mean_series",
      category: "Advanced",
      description: "",
      inputs: [
        { name: "timestamps_ms", type: "TimeSeriesSet", optional: false, description: "" },
        { name: "values", type: "TimeSeriesSet", optional: false, description: "" },
        { name: "window_ms", type: "Number", optional: false, description: "" },
      ],
      outputs: [
        { name: "output", type: "TimeSeriesSet", optional: false, description: "" },
      ],
      params: [],
      source: { kind: "RawWasm", export: "rolling_mean_series" },
      raw: {
        params: [
          { name: "timestamps_ms", rustType: "&[i64]", optional: false },
          { name: "values", rustType: "&[f64]", optional: false },
          { name: "window_ms", rustType: "i64", optional: false },
        ],
        returnType: "Result<Vec<f64>, JsValue>",
      },
    };
    const executor = createLocalExecutor({ wasm });
    const result = await executor(
      node("rolling_mean_series"),
      {
        timestamps_ms: SERIES,
        values: SERIES,
        window_ms: 2,
      },
      context(manifest),
    );
    expect(calls).toHaveLength(1);
    expect(calls[0][0]).toEqual(BigInt64Array.from([1n, 2n, 3n]));
    expect(calls[0][1]).toEqual(Float64Array.from([10, 20, 30]));
    expect(calls[0][2]).toBe(2n);
    expect(result).toEqual({
      output: {
        kind: "TimeSeriesSet",
        series: [{ timestamps_ms: [0, 1, 2], values: [1, 2, 3] }],
      },
    });
  });

  it("fails a raw node with a readable error when wasm is missing", async () => {
    const manifest = getManifest("largest_gap_ms");
    expect(manifest).toBeDefined();
    const executor = createLocalExecutor({ wasm: null });
    await expect(
      executor(
        node("largest_gap_ms"),
        { timestamps_ms: SERIES },
        context(manifest as NodeManifest),
      ),
    ).rejects.toThrow(/WASM module is not loaded/);
  });

  it("runs curated transforms, conversions and meta nodes", async () => {
    const executor = createLocalExecutor({ sampleSeries: SAMPLE });
    const difference = getManifest("transform.difference") as NodeManifest;
    const differenced = await executor(
      node("transform.difference", { order: 1 }),
      { series: SERIES },
      context(difference),
    );
    expect(differenced).toEqual({
      series: {
        kind: "TimeSeriesSet",
        series: [{ timestamps_ms: [2n, 3n], values: [10, 10] }],
      },
    });

    const rolling = await executor(
      node("transform.rolling_mean", { window_ms: 2, min_periods: 1 }),
      { series: SERIES },
      context(getManifest("transform.rolling_mean") as NodeManifest),
    );
    expect((rolling.series as { series: { values: number[] }[] }).series[0].values).toEqual([
      10, 15, 25,
    ]);

    const sorted = await executor(
      node("transform.sort", { direction: "descending" }),
      {
        series: {
          kind: "TimeSeriesSet",
          series: [{ timestamps_ms: [1n, 3n, 2n], values: [1, 3, 2] }],
        },
      },
      context(getManifest("transform.sort") as NodeManifest),
    );
    expect(
      (sorted.series as { series: { timestamps_ms: bigint[] }[] }).series[0].timestamps_ms,
    ).toEqual([3n, 2n, 1n]);

    const table = await executor(
      node("convert.timeseries_to_table"),
      { series: SERIES },
      context(getManifest("convert.timeseries_to_table") as NodeManifest),
    );
    const t = table.table as any;
    const rowCount = t.row_count ?? t.rows?.length ?? 0;
    expect(rowCount).toBe(3);
    // Canonical columnar table shape
    expect(Array.isArray(t.columns)).toBe(true);
    expect(t.columns.map((c: any) => c.name)).toEqual(["timestamp", "series_id", "value"]);

    const key = await executor(
      node("meta.series_key", { labels: { b: "2", a: "1" } }),
      {},
      context(getManifest("meta.series_key") as NodeManifest),
    );
    expect(key).toEqual({ key: "a=1|b=2" });
  });

  it("feeds the sample series through the input node", async () => {
    const executor = createLocalExecutor({ sampleSeries: SAMPLE });
    const result = await executor(
      node("input.timeseries"),
      {},
      context(getManifest("input.timeseries") as NodeManifest),
    );
    expect(result).toEqual({
      series: {
        kind: "TimeSeriesSet",
        series: [
          { name: "sample", timestamps_ms: [1n, 2n, 3n], values: [10, 20, 30] },
        ],
      },
    });
  });

  it("fits and forecasts an AR model", async () => {
    const executor = createLocalExecutor({});
    const series = {
      kind: "TimeSeriesSet",
      series: [
        {
          timestamps_ms: [1n, 2n, 3n, 4n, 5n, 6n, 7n, 8n],
          values: [1, 2, 3, 4, 5, 6, 7, 8],
        },
      ],
    };
    const model = await executor(
      node("model.ar", { order: 1 }),
      { series },
      context(getManifest("model.ar") as NodeManifest),
    );
    expect((model.model as { kind: string }).kind).toBe("ARModel");
    const forecast = await executor(
      node("forecast.ar", { horizon: 2 }),
      { series, model: model.model },
      context(getManifest("forecast.ar") as NodeManifest),
    );
    expect(
      (forecast.forecast as { mean: number[] }).mean,
    ).toHaveLength(2);
    expect(forecast.metrics).toBeDefined();
  });

  it("scores a forecast with evaluate.mae", async () => {
    const executor = createLocalExecutor({});
    const series = {
      kind: "TimeSeriesSet",
      series: [
        {
          timestamps_ms: [1n, 2n, 3n, 4n, 5n, 6n, 7n, 8n],
          values: [1, 2, 3, 4, 5, 6, 7, 8],
        },
      ],
    };
    const model = await executor(
      node("model.ar", { order: 1 }),
      { series },
      context(getManifest("model.ar") as NodeManifest),
    );
    const forecast = await executor(
      node("forecast.ar", { horizon: 2 }),
      { series, model: model.model },
      context(getManifest("forecast.ar") as NodeManifest),
    );
    const scored = await executor(
      node("evaluate.mae", {}),
      { forecast: forecast.forecast },
      context(getManifest("evaluate.mae") as NodeManifest),
    );
    expect((scored.metrics as { kind: string }).kind).toBe("Metrics");
    expect((scored.metrics as any).values).toBeDefined();
    expect(typeof (scored.metrics as any).values.mae).toBe("number");
  });

  it("summarises a metrics record with metrics.summary", async () => {
    const executor = createLocalExecutor({});
    const metrics = { kind: "Metrics", values: { mae: 1.5, rmse: 2, mape: 10 } };
    const summary = await executor(
      node("metrics.summary", {}),
      { metrics },
      context(getManifest("metrics.summary") as NodeManifest),
    );
    expect(summary).toEqual({ summary: { mae: 1.5, rmse: 2, mape: 10 } });
  });

  it("feeds column-oriented raw Table outputs into convert.table_to_json", async () => {
    const executor = createLocalExecutor({});
    const result = await executor(
      node("convert.table_to_json"),
      {
        table: {
          kind: "Table",
          columns: [
            { name: "index", values: [1, 2] },
            { name: "value", values: [10, 20] },
          ],
        },
      },
      context(getManifest("convert.table_to_json") as NodeManifest),
    );
    expect(result).toEqual({
      json: [
        { index: 1, value: 10 },
        { index: 2, value: 20 },
      ],
    });
  });

  it("bounds loop-driving integer parameters", async () => {
    const executor = createLocalExecutor({});
    const difference = await executor(
      node("transform.difference", { order: 1e308 }),
      { series: SERIES },
      context(getManifest("transform.difference") as NodeManifest),
    );
    // The order is capped, so a huge stored value terminates instead of
    // freezing the tab. Three input points cannot support even one digit
    // after 100 differences.
    expect(
      (difference.series as { series: { values: unknown[] }[] }).series[0].values,
    ).toEqual([]);

    const model = await executor(
      node("model.ar", { order: 1 }),
      { series: SERIES },
      context(getManifest("model.ar") as NodeManifest),
    );
    const forecast = await executor(
      node("forecast.ar", { horizon: 1e308 }),
      { series: SERIES, model: model.model },
      context(getManifest("forecast.ar") as NodeManifest),
    );
    expect((forecast.forecast as { mean: number[] }).mean).toHaveLength(
      MAX_FORECAST_HORIZON,
    );
  });

  it("bounds the AR order so a huge stored value cannot freeze the fit", async () => {
    const executor = createLocalExecutor({});
    // Enough observations that the capped order still fits. The values are a
    // deterministic pseudo-random sequence so the normal equations are not
    // singular.
    const values = Array.from({ length: 400 }, (_, index) => {
      const noise = Math.sin(index * 12.9898) * 43758.5453;
      return noise - Math.floor(noise);
    });
    const series = {
      kind: "TimeSeriesSet",
      series: [
        {
          timestamps_ms: values.map((_, index) => BigInt(index)),
          values,
        },
      ],
    };
    const result = await executor(
      node("model.ar", { order: 1e308 }),
      { series },
      context(getManifest("model.ar") as NodeManifest),
    );
    expect((result.model as { order: number }).order).toBe(MAX_AR_ORDER);
  });

  it("bounds the observations used by the AR fit on a long series", async () => {
    const executor = createLocalExecutor({});
    const length = 50_000;
    const values = Array.from({ length }, (_, index) => {
      const noise = Math.sin(index * 12.9898) * 43758.5453;
      return noise - Math.floor(noise);
    });
    const series = {
      kind: "TimeSeriesSet",
      series: [
        {
          timestamps_ms: values.map((_, index) => BigInt(index)),
          values,
        },
      ],
    };
    const result = await executor(
      node("model.ar", { order: 100 }),
      { series },
      context(getManifest("model.ar") as NodeManifest),
    );
    const model = result.model as {
      order: number;
      observations: number;
      truncated: boolean;
      actual: number[];
    };
    // The order cap alone still left an O(n * order^2) fit over the whole
    // series; only the most recent observations may reach the normal
    // equations, so a huge series cannot block the tab.
    expect(model.order).toBe(100);
    expect(model.observations).toBe(MAX_AR_OBSERVATIONS);
    expect(model.truncated).toBe(true);
    expect(model.actual).toHaveLength(MAX_AR_OBSERVATIONS - 100);
  });
});
