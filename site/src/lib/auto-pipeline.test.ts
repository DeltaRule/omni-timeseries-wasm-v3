import { describe, expect, it } from "vitest";

import {
  autoFeatureMethodsForLength,
  consensusRanking,
  pickBestForecast,
  runAutoPipelineFromParsed,
  type ForecastCandidate,
} from "./auto-pipeline";
import { parseDroppedCsv } from "./csv";
import type { FeatureRanking, ForecastModelKey } from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

// Stub WASM with the documented flat layouts. Forecast fills differ
// per model so the held-out winner is deterministic; feature
// rankings differ per method so the consensus is non-trivial.
function stubWasm() {
  const calls: string[] = [];
  const sortValues = (ts: readonly bigint[], vals: readonly number[]) => {
    const order = vals
      .map((_, i) => i)
      .sort((a, b) => (ts[a]! < ts[b]! ? -1 : ts[a]! > ts[b]! ? 1 : a - b));
    return Float64Array.from(order.map((i) => vals[i] as number));
  };
  const dedupe = (ts: readonly bigint[], vals: readonly number[], policy: string) => {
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
    Float64Array.from([...Array.from({ length: horizon }, () => fill), 1, 2, 3]);
  // 0-based feature indices (lag-1) in best-first order, per method.
  const orders: Record<string, number[]> = {
    pearson: [1, 0, 2, 3],
    spearman: [0, 1, 2, 3],
    f_regression: [0, 2, 1, 3],
    mutual_info: [1, 2, 0, 3],
  };
  const wasm = {
    sort_series: (ts: readonly bigint[], vals: readonly number[]) => {
      calls.push("sort_series");
      return sortValues(ts, vals);
    },
    deduplicate_series: (ts: readonly bigint[], vals: readonly number[], policy: string) => {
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
        if (!Number.isNaN(vals[i] as number)) continue;
        let prev = i - 1;
        while (prev >= 0 && Number.isNaN(vals[prev] as number)) prev -= 1;
        let next = i + 1;
        while (next < vals.length && Number.isNaN(vals[next] as number)) next += 1;
        if (prev < 0 || next >= vals.length) {
          throw new Error("[UNRESOLVED_MISSING] leading/trailing missing run");
        }
        const bracket = (ts[next] as bigint) - (ts[prev] as bigint);
        if (bracket > maxGap) throw new Error("[GAP_TOO_LARGE] bracketing gap over gate");
        const frac = Number(bracket) === 0 ? 0 : Number((ts[i] as bigint) - (ts[prev] as bigint)) / Number(bracket);
        out[i] = (vals[prev] as number) + ((vals[next] as number) - (vals[prev] as number)) * frac;
      }
      return Float64Array.from(out);
    },
    impute_series: (_ts: readonly bigint[], vals: readonly number[]) => {
      calls.push("impute_series");
      return Float64Array.from(vals.map((v) => (Number.isNaN(v) ? 0 : v)));
    },
    dominant_fft_series: () => {
      calls.push("dominant_fft_series");
      return Float64Array.from([4, 10, 5, 0.25]);
    },
    descriptive_stats_series: (_ts: unknown, vals: readonly number[]) => {
      calls.push("descriptive_stats_series");
      return Float64Array.from([vals.length, 0, 0, 0, 0, 1, 0, 0]);
    },
    augmented_dickey_fuller_series: (_ts: unknown, vals: readonly number[], lag: number) => {
      calls.push("augmented_dickey_fuller_series");
      if (lag > Math.floor(vals.length / 2) - 2) {
        throw new Error("[LAG_TOO_LARGE] lag too large");
      }
      return Float64Array.from([-2, 0.04, -3, -2, -1]);
    },
    lag_features_series: (_ts: unknown, vals: readonly number[], maxLag: number) => {
      calls.push("lag_features_series");
      const rows: number[] = [];
      for (let t = maxLag; t < vals.length; t += 1) {
        for (let k = 1; k <= maxLag; k += 1) rows.push(vals[t - k] as number);
      }
      return Float64Array.from(rows);
    },
    feature_selection_series: (
      _f: unknown,
      target: readonly number[],
      nFeatures: number,
      method: string,
    ) => {
      calls.push(`feature_selection_series:${method}`);
      const required = method === "mutual_info" ? 4 : 3;
      if (target.length < required) throw new Error("[INSUFFICIENT_SAMPLES] too few rows");
      const head = (orders[method] ?? []).filter((i) => i < nFeatures);
      const rest = Array.from({ length: nFeatures }, (_, i) => i).filter((i) => !head.includes(i));
      const ranking = [...head, ...rest];
      const scores = Array.from({ length: nFeatures }, (_, i) => {
        const rank = ranking.indexOf(i);
        return 1 - rank / (nFeatures + 1);
      });
      return Float64Array.from([...scores, ...ranking]);
    },
    seasonal_naive_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number) => {
      calls.push("seasonal_naive_forecast_series");
      return forecast(h, 42);
    },
    simple_exponential_smoothing_forecast_series: (_t: unknown, _v: unknown, h: number) => {
      calls.push("simple_exponential_smoothing_forecast_series");
      return forecast(h, 120);
    },
    holt_forecast_series: (_t: unknown, _v: unknown, h: number) => {
      calls.push("holt_forecast_series");
      return forecast(h, 60);
    },
    holt_winters_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number, model: string) => {
      calls.push(`holt_winters_forecast_series:${model}`);
      return forecast(h, model === "additive" ? 90 : 200);
    },
    ar_forecast_series: (_t: unknown, _v: unknown, _o: number, h: number) => {
      calls.push("ar_forecast_series");
      return forecast(h, 80);
    },
  };
  return { wasm: wasm as unknown as TimeSeriesWasm, calls };
}

function csvWithHole(): string {
  // Unsorted on purpose, one interior missing value (i=10).
  const rows = Array.from({ length: 20 }, (_, i) => i).reverse();
  return [
    "timestamp_ms,value",
    ...rows.map((i) => `${i * 86400000},${i === 10 ? "" : 100 + i + (i % 4) * 2}`),
  ].join("\n");
}

describe("auto pipeline stage order (NaN removal -> features -> prediction)", () => {
  it("cleans/fills missing first, then feature-selects, then forecasts", () => {
    const { wasm, calls } = stubWasm();
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    expect(result.clean?.missingCount).toBe(1);
    expect(result.clean?.missingFilledBy).toContain("interpolate_series");
    expect([...(result.clean?.values ?? [])].some((v) => Number.isNaN(v))).toBe(false);
    expect(result.stages.map((s) => s.id)).toEqual(["clean", "analyse", "features", "forecast"]);
    expect(result.stages.every((s) => s.status === "ok")).toBe(true);
    expect(result.stages[0]?.detail).toMatch(/1 missing sample/);

    const fillAt = calls.indexOf("interpolate_series");
    const featureAt = calls.findIndex((c) => c.startsWith("feature_selection_series"));
    const forecastAt = calls.findIndex((c) => c.includes("_forecast_series"));
    expect(fillAt).toBeGreaterThanOrEqual(0);
    expect(featureAt).toBeGreaterThan(fillAt);
    expect(forecastAt).toBeGreaterThan(featureAt);
  });

  it("picks the consensus lag and the best held-out model automatically", () => {
    const { wasm } = stubWasm();
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    // lag1 mean rank (2+1+1+3)/4 = lag2 mean rank (1+2+3+1)/4 = 1.75;
    // the tie breaks to the smaller lag.
    expect(result.bestLag?.lag).toBe(1);
    expect(result.bestLag?.meanRank).toBeCloseTo(1.75, 10);
    expect(result.consensus.map((c) => c.lag).slice(0, 2)).toEqual([1, 2]);
    // Held-out actuals are 116,119,122,125; SES fills 120 -> the winner.
    expect(result.bestForecast?.model).toBe("ses");
    expect(result.forecastCandidates).toHaveLength(6);
    expect(result.forecastCandidates.every((c) => c.outcome.status === "ok")).toBe(true);
    expect(result.stages[3]?.detail).toMatch(/best Simple exponential smoothing/);
  });

  it("tolerates a model that cannot run (multiplicative on non-positive values)", () => {
    const { wasm, calls } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.holt_winters_forecast_series = (
      _t: unknown,
      _v: unknown,
      _p: number,
      _h: number,
      model: string,
    ) => {
      calls.push(`holt_winters_forecast_series:${model}`);
      if (model === "multiplicative") {
        throw new Error("[NON_POSITIVE_VALUE] multiplicative seasonality requires strictly positive values");
      }
      return Float64Array.from([90, 90, 1, 2, 3]);
    };
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const mult = result.forecastCandidates.find((c) => c.model === "holt-winters-multiplicative");
    expect(mult?.outcome.status).toBe("error");
    if (mult?.outcome.status === "error") {
      expect(mult.outcome.code).toBe("NON_POSITIVE_VALUE");
    }
    expect(result.bestForecast?.model).toBe("ses");
    expect(result.stages[3]?.status).toBe("ok");
  });

  it("reports an all-missing column as a cleaning error and skips later stages", () => {
    const { wasm, calls } = stubWasm();
    const parsed = parseDroppedCsv("timestamp_ms,value\n0,NA\n86400000,\n172800000,NaN\n");
    const result = runAutoPipelineFromParsed(wasm, parsed);
    expect(result.clean).toBeNull();
    expect(result.bestForecast).toBeNull();
    expect(result.consensus).toEqual([]);
    expect(result.stages.map((s) => s.status)).toEqual(["error", "error", "error", "error"]);
    expect(result.stages[0]?.detail).toMatch(/no finite observed sample/);
    expect(result.stages[1]?.detail).toMatch(/skipped — cleaning failed/);
    expect(calls.some((c) => c.startsWith("feature_selection_series"))).toBe(false);
    expect(calls.some((c) => c.includes("_forecast_series"))).toBe(false);
  });
});

describe("auto helpers", () => {
  it("autoFeatureMethodsForLength adds mutual_info only for small series", () => {
    expect(autoFeatureMethodsForLength(2000)).toContain("mutual_info");
    expect(autoFeatureMethodsForLength(2001)).not.toContain("mutual_info");
    expect(autoFeatureMethodsForLength(5000)).toEqual(["pearson", "spearman", "f_regression"]);
  });

  it("consensusRanking penalises lags a method did not rank", () => {
    const ranking = (method: string, lags: number[]): FeatureRanking => ({
      method,
      maxLag: lags.length,
      rows: lags.map((lag, i) => ({ rank: i + 1, feature: `lag ${lag}`, lag, score: 1 - i / 10 })),
    });
    const consensus = consensusRanking([ranking("pearson", [2, 1]), ranking("spearman", [1, 2, 3])]);
    // lag1: (2+1)/2=1.5; lag2: (1+2)/2=1.5 (tie -> lag1 first);
    // lag3: missing in pearson -> (3+3)/2=3.
    expect(consensus.map((c) => [c.lag, c.meanRank, c.methodsIncluding])).toEqual([
      [1, 1.5, 2],
      [2, 1.5, 2],
      [3, 3, 1],
    ]);
    expect(consensusRanking([])).toEqual([]);
  });

  it("pickBestForecast prefers held-out RMSE, then training RMSE, then model order", () => {
    const candidate = (
      model: ForecastModelKey,
      trainRmse: number,
      testRmse: number | null,
    ): ForecastCandidate => ({
      model,
      outcome: {
        status: "ok",
        value: {
          model,
          label: model,
          forecasts: [0],
          trainMetrics: { mae: trainRmse, rmse: trainRmse, mape: 1 },
          testMetrics:
            testRmse === null ? null : { mae: testRmse, rmse: testRmse, mape: 1 },
          horizon: 1,
          trainCount: 4,
          order: null,
          zeroActualShift: null,
        },
      },
    });
    // Lower held-out wins even with worse training RMSE.
    expect(
      pickBestForecast([candidate("ses", 1, 9), candidate("holt", 5, 3)])?.model,
    ).toBe("holt");
    // Equal held-out -> training RMSE breaks the tie.
    expect(
      pickBestForecast([candidate("ses", 5, 3), candidate("holt", 1, 3)])?.model,
    ).toBe("holt");
    // Equal both -> FORECAST_MODEL_KEYS order (seasonal-naive before ses).
    expect(
      pickBestForecast([candidate("ses", 1, 3), candidate("seasonal-naive", 1, 3)])?.model,
    ).toBe("seasonal-naive");
    // No held-out score -> training RMSE still ranks the candidate.
    expect(pickBestForecast([candidate("ar", 2, null)])?.model).toBe("ar");
    expect(pickBestForecast([])).toBeNull();
    expect(
      pickBestForecast([
        { model: "ses", outcome: { status: "error", message: "boom", code: "X" } },
      ]),
    ).toBeNull();
  });
});
