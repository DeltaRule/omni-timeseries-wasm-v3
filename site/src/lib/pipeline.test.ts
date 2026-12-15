import { describe, expect, it } from "vitest";

import { parseDroppedCsv } from "./csv";
import {
  bucketStartTimestamps,
  cleanSeries,
  computeMetrics,
  estimatePeriod,
  forecastTrainCount,
  medianGapMs,
  runForecastModel,
} from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

// Minimal WASM stub speaking the documented flat layouts, recording
// which exports the pipeline actually called.
function stubWasm() {
  const calls: string[] = [];
  const sortValues = (ts: readonly bigint[], vals: readonly number[]) => {
    const order = vals
      .map((_, i) => i)
      .sort((a, b) => {
        const ta = ts[a] as bigint;
        const tb = ts[b] as bigint;
        return ta < tb ? -1 : ta > tb ? 1 : a - b;
      });
    return Float64Array.from(order.map((i) => vals[i] as number));
  };
  const dedupe = (
    ts: readonly bigint[],
    vals: readonly number[],
    policy: string,
  ) => {
    const groups = new Map<bigint, number[]>();
    ts.forEach((t, i) => {
      const group = groups.get(t) ?? [];
      group.push(vals[i] as number);
      groups.set(t, group);
    });
    if (policy === "error" && [...groups.values()].some((g) => g.length > 1)) {
      throw new Error("[DUPLICATE_TIMESTAMP] duplicate timestamp");
    }
    return Float64Array.from(
      [...groups.values()].map((g) => g.reduce((a, b) => a + b, 0) / g.length),
    );
  };
  const forecast = (horizon: number, fill: number) =>
    Float64Array.from([
      ...Array.from({ length: horizon }, () => fill),
      1,
      2,
      3,
    ]);
  const wasm = {
    sort_series: (ts: readonly bigint[], vals: readonly number[]) => {
      calls.push("sort_series");
      return sortValues(ts, vals);
    },
    deduplicate_series: (
      ts: readonly bigint[],
      vals: readonly number[],
      policy: string,
    ) => {
      calls.push("deduplicate_series");
      return dedupe(ts, vals, policy);
    },
    largest_gap_ms: (ts: readonly bigint[]) => {
      calls.push("largest_gap_ms");
      let max = 0n;
      for (let i = 1; i < ts.length; i += 1) {
        const gap = (ts[i] as bigint) - (ts[i - 1] as bigint);
        if (gap > max) max = gap;
      }
      return max;
    },
    interpolate_series: (
      ts: readonly bigint[],
      vals: readonly number[],
      _kind: string,
      maxGap: bigint,
    ) => {
      calls.push("interpolate_series");
      const out = [...vals];
      for (let i = 0; i < vals.length; i += 1) {
        if (!Number.isNaN(vals[i] as number)) {
          continue;
        }
        let prev = i - 1;
        while (prev >= 0 && Number.isNaN(vals[prev] as number)) prev -= 1;
        let next = i + 1;
        while (next < vals.length && Number.isNaN(vals[next] as number)) next += 1;
        if (prev < 0 || next >= vals.length) {
          throw new Error("[UNRESOLVED_MISSING] leading/trailing missing run");
        }
        const bracket = (ts[next] as bigint) - (ts[prev] as bigint);
        if (bracket > maxGap) {
          throw new Error("[GAP_TOO_LARGE] bracketing gap over gate");
        }
        const span = Number(bracket);
        const frac = span === 0 ? 0 : Number((ts[i] as bigint) - (ts[prev] as bigint)) / span;
        out[i] = (vals[prev] as number) + ((vals[next] as number) - (vals[prev] as number)) * frac;
      }
      return Float64Array.from(out);
    },
    impute_series: (
      _ts: readonly bigint[],
      vals: readonly number[],
      _method: string,
    ) => {
      calls.push("impute_series");
      return Float64Array.from(
        vals.map((v) => (Number.isNaN(v) ? 0 : v)),
      );
    },
    dominant_fft_series: () => {
      calls.push("dominant_fft_series");
      return Float64Array.from([36.4, 10, 3, 0.1]);
    },
    seasonal_naive_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      _period: number,
      horizon: number,
    ) => forecast(horizon, 42),
    simple_exponential_smoothing_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      horizon: number,
    ) => forecast(horizon, 80),
    holt_forecast_series: (_ts: unknown, _vals: unknown, horizon: number) =>
      forecast(horizon, 70),
    holt_winters_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      _period: number,
      horizon: number,
      model: string,
    ) => forecast(horizon, model === "additive" ? 100 : 200),
    ar_forecast_series: (_ts: unknown, _vals: unknown, _order: number, horizon: number) =>
      forecast(horizon, 90),
  };
  return { wasm: wasm as unknown as TimeSeriesWasm, calls };
}

describe("cleanSeries", () => {
  it("sorts and mean-deduplicates finite dropped rows through WASM", () => {
    const { wasm, calls } = stubWasm();
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n2000,20\n1000,10\n2000,40\n3000,30\n",
    );
    const clean = cleanSeries(wasm, parsed);
    expect([...clean.timestamps]).toEqual([1000n, 2000n, 3000n]);
    expect([...clean.values]).toEqual([10, 30, 30]);
    expect(clean.duplicatesCollapsed).toBe(1);
    expect(calls).toContain("sort_series");
    expect(calls).toContain("deduplicate_series");
    expect(clean.notes.join(" ")).toMatch(/not in timestamp order|duplicate/);
  });

  it("fills leading missing samples with explicit zero-fill when interpolation refuses", () => {
    const { wasm, calls } = stubWasm();
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n0,\n1000,10\n2000,\n3000,30\n",
    );
    const clean = cleanSeries(wasm, parsed);
    // Leading NaN breaks interpolation in the stub, so the zero_fill
    // fallback filled every missing sample with 0.
    expect([...clean.values]).toEqual([0, 10, 0, 30]);
    expect([...clean.values].some((v) => Number.isNaN(v))).toBe(false);
    expect(calls).toContain("impute_series");
    expect(clean.missingFilledBy).toContain("zero_fill");
    expect(clean.missingCount).toBe(2);
  });

  it("interpolates interior holes when the gate covers the bracket (2 gaps wide)", () => {
    const { wasm } = stubWasm();
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n0,10\n1000,\n2000,30\n3000,40\n",
    );
    const clean = cleanSeries(wasm, parsed);
    // The hole's bracket (0..2000) is wider than the largest observed
    // gap (1000): cleaning must pass a gate of at least the bracket.
    expect([...clean.values]).toEqual([10, 20, 30, 40]);
    expect(clean.missingFilledBy).toContain("interpolate_series");
  });

  it("keeps extra columns aligned through cleaning", () => {
    const { wasm } = stubWasm();
    const parsed = parseDroppedCsv(
      "timestamp_ms,a,b\n2000,2,20\n1000,1,10\n1000,3,30\n",
    );
    const clean = cleanSeries(wasm, parsed);
    expect(clean.extraColumns).toHaveLength(1);
    expect(clean.extraColumns[0]?.name).toBe("b");
    // ts=1000 collapses b values 10 and 30 to their mean, 20.
    expect([...(clean.extraColumns[0]?.values ?? [])]).toEqual([20, 20]);
  });
});

describe("bucketStartTimestamps", () => {
  it("labels bucket k by first + k*bucketMs, not by observation k", () => {
    expect(bucketStartTimestamps(1000n, 4000n, 3)).toEqual([1000n, 5000n, 9000n]);
    expect(bucketStartTimestamps(0n, 1n, 0)).toEqual([]);
    expect(bucketStartTimestamps(1700000000000n, 86400000n, 1)).toEqual([
      1700000000000n,
    ]);
  });
});

describe("forecast helpers", () => {
  it("computeMetrics matches hand-computed MAE/RMSE/MAPE", () => {
    const metrics = computeMetrics([100, 200], [110, 190]);
    expect(metrics.mae).toBe(10);
    expect(metrics.rmse).toBe(10);
    expect(metrics.mape).toBeCloseTo(7.5, 10);
    expect(() => computeMetrics([0], [1])).toThrow(/zero actual/);
  });

  it("medianGapMs and forecastTrainCount follow the documented rules", () => {
    expect(medianGapMs([0n, 1000n, 3000n, 6000n])).toBe(2000n);
    expect(forecastTrainCount(20)).toBe(16);
  });

  it("estimatePeriod clamps the FFT period to [2, 24] and to the train slice", () => {
    const { wasm } = stubWasm();
    const ts = BigInt64Array.from([0n, 1n, 2n]);
    const vals = Float64Array.from([1, 2, 3]);
    expect(estimatePeriod(wasm, ts, vals, 100)).toBe(24);
    expect(estimatePeriod(wasm, ts, vals, 10)).toBe(5);
  });

  it("runForecastModel fits on the train slice and scores the held-out tail", () => {
    const { wasm } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 20 }, (_, i) => 100 + i),
    );
    const outcome = runForecastModel(wasm, "seasonal-naive", timestamps, values, 12);
    expect(outcome.trainCount).toBe(16);
    expect(outcome.horizon).toBe(4);
    expect(outcome.forecasts).toEqual([42, 42, 42, 42]);
    expect(outcome.trainMetrics).toEqual({ mae: 1, rmse: 2, mape: 3 });
    // Held-out actuals are 116..119 against forecasts of 42.
    expect(outcome.testMetrics?.mae).toBeCloseTo(75.5, 10);
    const hw = runForecastModel(wasm, "holt-winters-multiplicative", timestamps, values, 12);
    expect(hw.forecasts[0]).toBe(200);
  });
});
