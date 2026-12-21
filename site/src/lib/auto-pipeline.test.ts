import { describe, expect, it } from "vitest";

import {
  AUTO_MUTUAL_INFO_MAX_SAMPLES,
  analysisBundleReuseFromAuto,
  autoFeatureMethodsForLength,
  buildPipelineSteps,
  consensusRanking,
  forecastFailureHint,
  pickBestForecast,
  rankForecastCandidates,
  resolveHeadlineAdf,
  resolveHeadlineBestLag,
  resolveHeadlineForecast,
  runAutoPipelineFromParsed,
  type ForecastCandidate,
  type ForecastPick,
} from "./auto-pipeline";
import { parseDroppedCsv } from "./csv";
import {
  FORECAST_MODEL_EXPORTS,
  FORECAST_MODEL_KEYS,
  MAX_FEATURE_LAG,
  MAX_MUTUAL_INFO_PAIR_VISITS,
  adfLagForLength,
  forecastTrainCount,
  mutualInfoPairVisits,
  runAnalysisBundle,
  type AnalysisBundle,
  type CleanSeries,
  type FeatureRanking,
  type ForecastModelKey,
  type ForecastOutcome,
  type Section,
} from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

// Stub WASM with the documented flat layouts. Forecast fills differ
// per model so the held-out winner is deterministic; feature
// rankings differ per method so the consensus is non-trivial.
function stubWasm() {
  const calls: string[] = [];
  const forecastHorizons: number[] = [];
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
  const forecast = (horizon: number, fill: number) => {
    forecastHorizons.push(horizon);
    return Float64Array.from([
      ...Array.from({ length: horizon }, () => fill),
      1,
      2,
      3,
    ]);
  };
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
    calendar_sine_series: (ts: readonly bigint[], period: string) => {
      calls.push(`calendar_sine_series:${period}`);
      const spans: Record<string, number> = {
        day: 86_400_000,
        week: 7 * 86_400_000,
        month: 30 * 86_400_000,
        year: 365 * 86_400_000,
      };
      const span = spans[period];
      if (span === undefined) throw new Error(`[INVALID_PERIOD] unknown period ${period}`);
      return Float64Array.from(ts, (timestamp) =>
        Math.sin((2 * Math.PI * Number(timestamp)) / span),
      );
    },
    multi_series_feature_selection_series: (
      flat: readonly number[],
      nSeries: number,
      targetIndex: number,
      method: string,
    ) => {
      calls.push(`multi_series_feature_selection_series:${nSeries}:${targetIndex}:${method}`);
      const rows = flat.length / nSeries;
      const column = (c: number): number[] =>
        Array.from({ length: rows }, (_, r) => flat[r * nSeries + c] as number);
      const target = column(targetIndex);
      const candidates = Array.from({ length: nSeries }, (_, i) => i).filter(
        (i) => i !== targetIndex,
      );
      const scores = candidates.map((i) => {
        const other = column(i);
        const meanTarget = target.reduce((a, b) => a + b, 0) / rows;
        const meanOther = other.reduce((a, b) => a + b, 0) / rows;
        let cov = 0;
        let varTarget = 0;
        let varOther = 0;
        for (let r = 0; r < rows; r += 1) {
          const dt = (target[r] as number) - meanTarget;
          const dO = (other[r] as number) - meanOther;
          cov += dt * dO;
          varTarget += dt * dt;
          varOther += dO * dO;
        }
        return cov / Math.sqrt(varTarget * varOther);
      });
      const ranking = candidates
        .map((index, position) => ({ index, score: scores[position] as number }))
        .sort((a, b) => b.score - a.score || a.index - b.index)
        .map((entry) => entry.index);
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
    holt_forecast_options_series: (
      _t: unknown,
      _v: unknown,
      h: number,
      _damped: boolean,
      _transform: string,
      _lambda: number,
      _scale: string,
      _detrend: boolean,
      _deseasonalise: boolean,
      _period: number,
    ) => {
      calls.push("holt_forecast_options_series");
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
    theta_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number) => {
      calls.push("theta_forecast_series");
      return forecast(h, 300);
    },
    ets_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number) => {
      calls.push("ets_forecast_series");
      // [forecasts, lower, upper, selected, aic, bic] -- no metrics.
      return Float64Array.from([
        ...Array.from({ length: h }, () => 300),
        ...Array.from({ length: h }, () => 290),
        ...Array.from({ length: h }, () => 310),
        4,
        10,
        11,
      ]);
    },
    arima_forecast_series: (_t: unknown, _v: unknown, ...rest: unknown[]) => {
      calls.push("arima_forecast_series");
      const h = rest[7] as number;
      // [forecasts, mae, rmse, mape, aic, bic, p, q, P, Q].
      return Float64Array.from([
        ...Array.from({ length: h }, () => 300),
        1,
        2,
        3,
        10,
        11,
        1,
        1,
        0,
        0,
      ]);
    },
    ar_exog_forecast_series: (_t: unknown, _v: unknown, _o: number, h: number) => {
      calls.push("ar_exog_forecast_series");
      return forecast(h, 300);
    },
    ar_direct_forecast_series: (_t: unknown, _v: unknown, _o: number, h: number) => {
      calls.push("ar_direct_forecast_series");
      return forecast(h, 300);
    },
    unobserved_components_forecast_series: (
      _t: unknown,
      _v: unknown,
      _m: string,
      _sp: number,
      _c: boolean,
      _ao: number,
      h: number,
    ) => {
      calls.push("unobserved_components_forecast_series");
      // [forecasts, lower, upper, loglik, aic, bic, parameters...]
      return Float64Array.from([
        ...Array.from({ length: h }, () => 300),
        ...Array.from({ length: h }, () => 290),
        ...Array.from({ length: h }, () => 310),
        0,
        1,
        2,
        0.5,
        0.5,
      ]);
    },
  };
  return { wasm: wasm as unknown as TimeSeriesWasm, calls, forecastHorizons };
}

function csvWithHole(): string {
  // Unsorted on purpose, one interior missing value (i=10).
  const rows = Array.from({ length: 20 }, (_, i) => i).reverse();
  return [
    "timestamp_ms,value",
    ...rows.map((i) => `${i * 86400000},${i === 10 ? "" : 100 + i + (i % 4) * 2}`),
  ].join("\n");
}

const MULTI_HOUR_MS = 3_600_000n;

function multiColumnCsv(): string {
  const lines = ["timestamp_ms,temperature_2m,relative_humidity_2m,wind_speed_10m"];
  for (let i = 0; i < 40; i += 1) {
    const cycle = Math.sin((2 * Math.PI * i) / 24);
    const temperature = 15 + 10 * cycle;
    lines.push(
      `${BigInt(i) * MULTI_HOUR_MS},${temperature},${80 - 2 * temperature},${5 + 3 * Math.cos((2 * Math.PI * i) / 24)}`,
    );
  }
  return lines.join("\n");
}

function multiColumnFutureCsv(): string {
  const lines = ["timestamp_ms,relative_humidity_2m,wind_speed_10m"];
  for (let i = 0; i < 8; i += 1) {
    lines.push(`${BigInt(40 + i) * MULTI_HOUR_MS},50,5`);
  }
  return lines.join("\n");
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

  it("passes the configured forecast horizon to every model (auto prediction)", () => {
    const { wasm, forecastHorizons } = stubWasm();
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()), 0, {
      horizon: 12,
    });
    const n = result.clean?.values.length ?? 0;
    const testLength = n - forecastTrainCount(n);
    expect(forecastHorizons.length).toBeGreaterThan(0);
    // Held-out fit asks for the whole held-out tail plus the horizon…
    expect(forecastHorizons).toContain(testLength + 12);
    // …and the beyond-the-end refit asks for exactly the horizon.
    expect(forecastHorizons).toContain(12);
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
    expect(result.bestForecast?.outcome.model).toBe("ses");
    expect(result.bestForecast?.basis).toBe("held-out");
    expect(result.forecastCandidates).toHaveLength(FORECAST_MODEL_KEYS.length);
    expect(result.forecastCandidates.every((c) => c.outcome.status === "ok")).toBe(true);
    expect(result.stages[3]?.detail).toMatch(/best Simple exponential smoothing/);
  });

  it("marks prediction as partial, not Done, when a model cannot run (multiplicative on non-positive values)", () => {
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
    expect(result.bestForecast?.outcome.model).toBe("ses");
    // Playwright regression: the step said plain "Done" while one model
    // had failed. A usable winner plus a failure is a partial success.
    expect(result.stages[3]?.status).toBe("warning");
    expect(result.stages[3]?.detail).toContain(
      "holt-winters-multiplicative [NON_POSITIVE_VALUE]",
    );
  });

  it("marks prediction as failed, not partial, when every model fails", () => {
    // Playwright regression: with zero successful models the card still
    // said "Prediction is partial" and promised a best model.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    for (const exportName of Object.values(FORECAST_MODEL_EXPORTS)) {
      stub[exportName] = () => {
        throw new Error("[ZERO_VARIANCE] the series has no variation");
      };
    }
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    expect(result.bestForecast).toBeNull();
    expect(result.stages[3]?.status).toBe("error");
    expect(result.stages[3]?.detail).toContain("ZERO_VARIANCE");
    expect(result.stages[3]?.detail).not.toMatch(/models ran/);
  });

  it("names failed forecast models in the prediction stage detail instead of hiding them", () => {
    // Playwright regression: the step card said "of 10/12 models that ran"
    // while the two failures were only visible in the table below it.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.ets_forecast_series = () => {
      throw new Error("[TOO_MUCH_WORK] too much work for ets_forecast_series: 15965887804 work units requested, limit is 400000000");
    };
    stub.arima_forecast_series = () => {
      throw new Error("[INSUFFICIENT_OBSERVATIONS] insufficient observations: 0 regression observations for 2 parameters");
    };
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const detail = result.stages[3]?.detail ?? "";
    expect(detail).toContain("failed: ets [TOO_MUCH_WORK], arima [INSUFFICIENT_OBSERVATIONS]");
    expect(result.bestForecast).not.toBeNull();
    // The card pairs each full message with an actionable hint.
    expect(forecastFailureHint("INSUFFICIENT_OBSERVATIONS")).toContain(
      "lower order",
    );
    expect(forecastFailureHint("TOO_MUCH_WORK")).toContain("work budget");
    expect(forecastFailureHint("SOMETHING_NEW")).toBeNull();
  });

  it("reports an all-missing column as a cleaning error and skips later stages", () => {
    const { wasm, calls } = stubWasm();
    const parsed = parseDroppedCsv("timestamp_ms,value\n0,NA\n86400000,\n172800000,NaN\n");
    const result = runAutoPipelineFromParsed(wasm, parsed);
    expect(result.clean).toBeNull();
    expect(result.bestForecast).toBeNull();
    expect(result.consensus).toEqual([]);
    expect(result.stages.map((s) => s.status)).toEqual([
      "error",
      "skipped",
      "skipped",
      "skipped",
    ]);
    expect(result.featureMethodsAttempted).toEqual([]);
    expect(result.stages[0]?.detail).toMatch(/no finite observed sample/);
    expect(result.stages[1]?.detail).toMatch(/skipped — cleaning failed/);
    expect(calls.some((c) => c.startsWith("feature_selection_series"))).toBe(false);
    expect(calls.some((c) => c.includes("_forecast_series"))).toBe(false);
  });
});

describe("multivariate stage in auto mode", () => {
  it("selects relevant external/date features on a multi-column CSV and explains missing future exog", () => {
    const { wasm } = stubWasm();
    const result = runAutoPipelineFromParsed(
      wasm,
      parseDroppedCsv(multiColumnCsv()),
      0,
      { multivariate: { maxFeatureCorrelation: 1.1 } },
    );
    // The existing four stages and every forecast model are preserved.
    expect(result.stages.map((stage) => stage.id)).toEqual([
      "clean",
      "analyse",
      "features",
      "forecast",
    ]);
    expect(result.forecastCandidates).toHaveLength(FORECAST_MODEL_KEYS.length);
    expect(result.multivariate).not.toBeNull();
    const multi = result.multivariate;
    if (multi === null) {
      return;
    }
    expect(multi.selection.selected.length).toBeGreaterThan(0);
    expect(
      multi.selection.selected.some((feature) => feature.kind === "calendar"),
    ).toBe(true);
    // A run cannot proceed without future external values: the stage is
    // blocked and says why, instead of silently running univariate.
    expect(multi.stage.status).toBe("blocked");
    expect(multi.future.reason).toContain("Future values are required");
    expect(multi.models).toEqual([]);
    // Cleaning counts are retained and surfaced.
    expect(multi.cleaning.rawRows).toBe(40);
    expect(multi.cleaning.cleanedSamples).toBe(40);
  });

  it("threads the zone option into the multivariate stage", () => {
    const { wasm } = stubWasm();
    const result = runAutoPipelineFromParsed(
      wasm,
      parseDroppedCsv(multiColumnCsv()),
      0,
      {
        multivariate: {
          zone: "America/New_York",
          maxFeatureCorrelation: 1.1,
        },
      },
    );
    // The multivariate selection reports the requested zone, so its
    // calendar features are generated in the same zone as the rest of
    // the page (App passes detectCalendarZone here).
    expect(result.multivariate?.selection.zone).toBe("America/New_York");
  });

  it("threads the horizon into the multivariate future plan", () => {
    const { wasm } = stubWasm();
    const result = runAutoPipelineFromParsed(
      wasm,
      parseDroppedCsv(multiColumnCsv()),
      0,
      {
        horizon: 5,
        futureRows: parseDroppedCsv(multiColumnFutureCsv()),
        multivariate: {
          models: ["ar-exog"],
          maxFeatures: 2,
          minAbsScore: 0.5,
          maxFeatureCorrelation: 1.1,
        },
      },
    );
    expect(result.multivariate?.future.horizon).toBe(5);
    expect(result.multivariate?.future.timestampsProvided).toBe(true);
    expect(result.multivariate?.future.ready).toBe(true);
  });

  it("runs the exogenous model once future rows are supplied", () => {
    const { wasm } = stubWasm();
    const result = runAutoPipelineFromParsed(
      wasm,
      parseDroppedCsv(multiColumnCsv()),
      0,
      {
        futureRows: parseDroppedCsv(multiColumnFutureCsv()),
        multivariate: {
          models: ["ar-exog"],
          maxFeatures: 2,
          minAbsScore: 0.5,
          maxFeatureCorrelation: 1.1,
        },
      },
    );
    const multi = result.multivariate;
    expect(multi).not.toBeNull();
    if (multi === null) {
      return;
    }
    expect(multi.future.ready).toBe(true);
    expect(multi.future.external.length).toBeGreaterThan(0);
    expect(multi.stage.status).toBe("ok");
    expect(multi.models).toHaveLength(1);
    expect(multi.models[0]?.outcome.status).toBe("ok");
    // Observed held-out + the one exogenous method on the same graph.
    expect(multi.overlay.length).toBe(2);
  });
});

describe("auto helpers", () => {
  it("autoFeatureMethodsForLength adds mutual_info only for small series", () => {
    // Boundary is derived from the WASM pair budget, not a round
    // number: full width (12 lags) fits at n=1837
    // (1825^2 x 12 = 39,967,500 <= 40,000,000) and busts it at
    // n=1838 (1826^2 x 12 = 40,011,312). The old 2000 threshold
    // attempted mutual_info across (1837, 2000] where failure was
    // guaranteed.
    expect(AUTO_MUTUAL_INFO_MAX_SAMPLES).toBe(1837);
    expect(
      mutualInfoPairVisits(AUTO_MUTUAL_INFO_MAX_SAMPLES, MAX_FEATURE_LAG),
    ).toBeLessThanOrEqual(MAX_MUTUAL_INFO_PAIR_VISITS);
    expect(
      mutualInfoPairVisits(AUTO_MUTUAL_INFO_MAX_SAMPLES + 1, MAX_FEATURE_LAG),
    ).toBeGreaterThan(MAX_MUTUAL_INFO_PAIR_VISITS);
    expect(autoFeatureMethodsForLength(1837)).toContain("mutual_info");
    expect(autoFeatureMethodsForLength(1838)).not.toContain("mutual_info");
    expect(autoFeatureMethodsForLength(2000)).not.toContain("mutual_info");
    expect(autoFeatureMethodsForLength(5000)).toEqual(["pearson", "spearman", "f_regression"]);
  });

  it("records attempted feature methods aligned with the ranking sections", () => {
    const { wasm } = stubWasm();
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    expect(result.clean).not.toBeNull();
    expect(result.featureMethodsAttempted).toEqual(
      autoFeatureMethodsForLength(result.clean?.values.length ?? 0),
    );
    expect(result.featureMethodsAttempted).toHaveLength(result.featureRankings.length);
    expect(result.featureMethodsAttempted).toContain("mutual_info");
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
          futureForecasts: [0],
          futureRefitOnAllSamples: true,
          sesFitted: null,
        },
      },
    });
    // Lower held-out wins even with worse training RMSE.
    const heldOutWin = pickBestForecast([
      candidate("ses", 1, 9),
      candidate("holt", 5, 3),
    ]);
    expect(heldOutWin?.outcome.model).toBe("holt");
    expect(heldOutWin?.basis).toBe("held-out");
    expect(heldOutWin?.score).toBe(3);
    // Equal held-out -> training RMSE breaks the tie.
    expect(
      pickBestForecast([candidate("ses", 5, 3), candidate("holt", 1, 3)])?.outcome
        .model,
    ).toBe("holt");
    // Equal both -> FORECAST_MODEL_KEYS order (seasonal-naive before ses).
    expect(
      pickBestForecast([candidate("ses", 1, 3), candidate("seasonal-naive", 1, 3)])
        ?.outcome.model,
    ).toBe("seasonal-naive");
    // No held-out score anywhere -> training pool ranks, labelled training.
    const trainingWin = pickBestForecast([
      candidate("ses", 5, null),
      candidate("ar", 2, null),
    ]);
    expect(trainingWin?.outcome.model).toBe("ar");
    expect(trainingWin?.basis).toBe("training");
    expect(trainingWin?.score).toBe(2);
    expect(pickBestForecast([])).toBeNull();
    expect(
      pickBestForecast([
        { model: "ses", outcome: { status: "error", message: "boom", code: "X" } },
      ]),
    ).toBeNull();
  });

  it("never ranks training RMSE against held-out RMSE (separate pools)", () => {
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
          futureForecasts: [0],
          futureRefitOnAllSamples: true,
          sesFitted: null,
        },
      },
    });
    // Regression: the old code ranked `testMetrics?.rmse ?? trainRmse`
    // in one pool, so the training-only candidate (train 0.5) beat the
    // held-out-scored one (held-out 9) by comparing unlike slices.
    const pick = pickBestForecast([
      candidate("ar", 0.5, null),
      candidate("ses", 1, 9),
    ]);
    expect(pick?.outcome.model).toBe("ses");
    expect(pick?.basis).toBe("held-out");
    expect(pick?.score).toBe(9);
  });

  it("rankForecastCandidates orders held-out pool, then training pool, then failures, with explicit tie-breaks", () => {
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
          futureForecasts: [0],
          futureRefitOnAllSamples: true,
          sesFitted: null,
        },
      },
    });
    const failed: ForecastCandidate = {
      model: "holt",
      outcome: { status: "error", message: "boom", code: "X" },
    };
    // Input deliberately scrambled; FORECAST_MODEL_KEYS order is
    // [hw-add, hw-mult, seasonal-naive, ar, ses, holt, theta, ets,
    //  arima, ar-exog, ar-direct, unobserved-components].
    const ranked = rankForecastCandidates([
      failed,
      candidate("ar", 0.1, null), // training-only: best train number, still below held-out pool
      candidate("ses", 5, 3), // held-out 3, train 5 (loses tie to holt-winters-additive below)
      candidate("holt-winters-additive", 1, 3), // held-out 3, train 1 -> train tie-break wins pool
      candidate("seasonal-naive", 1, 3), // held-out+train tie with hw-add -> model order decides
    ]);
    expect(ranked.map((r) => r.candidate.model)).toEqual([
      "holt-winters-additive",
      "seasonal-naive",
      "ses",
      "ar",
      "holt",
    ]);
    expect(ranked.map((r) => r.basis)).toEqual([
      "held-out",
      "held-out",
      "held-out",
      "training",
      "unscorable",
    ]);
    expect(ranked.map((r) => r.score)).toEqual([3, 3, 3, 0.1, null]);
    expect(pickBestForecast([
      failed,
      candidate("ar", 0.1, null),
      candidate("ses", 5, 3),
    ])?.outcome.model).toBe("ses");
  });
});

describe("auto analyse stage faithfulness", () => {
  it("reports analyse as error naming ADF when descriptive ok but ADF fails", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.augmented_dickey_fuller_series = () => {
      throw new Error("[SINGULAR_DESIGN] adf design singular");
    };
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    expect(result.descriptive.status).toBe("ok");
    expect(result.adf.status).toBe("error");
    const analyse = result.stages.find((s) => s.id === "analyse");
    expect(analyse?.status).toBe("error");
    expect(analyse?.detail).toContain("ADF:");
    expect(analyse?.detail).toContain("[SINGULAR_DESIGN] adf design singular");
  });

  it("reports analyse as error naming descriptive stats when it fails but ADF runs", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.descriptive_stats_series = () => {
      throw new Error("[NON_FINITE_VALUE] descriptive blew up");
    };
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    expect(result.adf.status).toBe("ok");
    const analyse = result.stages.find((s) => s.id === "analyse");
    expect(analyse?.status).toBe("error");
    expect(analyse?.detail).toContain("descriptive stats:");
    expect(analyse?.detail).toContain("[NON_FINITE_VALUE] descriptive blew up");
    expect(analyse?.detail).not.toContain("ADF:");
  });

  it("notes partial feature-method failures in the features stage detail", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const original = (stub.feature_selection_series as (
      ...args: unknown[]
    ) => Float64Array);
    stub.feature_selection_series = (
      matrix: unknown,
      target: readonly number[],
      nFeatures: number,
      method: string,
    ) => {
      if (method === "spearman") {
        throw new Error("[NON_FINITE_RESULT] spearman diverged");
      }
      return original(matrix, target, nFeatures, method);
    };
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const features = result.stages.find((s) => s.id === "features");
    // Consensus still exists from the surviving methods...
    expect(result.bestLag).not.toBeNull();
    expect(features?.status).toBe("ok");
    // ...but the failure is named, not hidden behind the ok status.
    expect(features?.detail).toContain("1 method(s) failed");
    expect(features?.detail).toContain("[NON_FINITE_RESULT] spearman diverged");
    // The attempted method is named explicitly (error sections
    // carry no method), and stays in the attempted list the UI
    // renders from — a failed method is never silently dropped.
    expect(features?.detail).toContain("spearman: [NON_FINITE_RESULT]");
    expect(result.featureMethodsAttempted).toContain("spearman");
    expect(result.featureRankings).toHaveLength(result.featureMethodsAttempted.length);
  });

  it("names every attempted method when all feature rankings fail", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.feature_selection_series = (
      _f: unknown,
      _t: unknown,
      _nFeatures: number,
      method: string,
    ) => {
      throw new Error(`[ZERO_VARIANCE] ${method} cannot run`);
    };
    const result = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const features = result.stages.find((s) => s.id === "features");
    expect(result.bestLag).toBeNull();
    expect(features?.status).toBe("error");
    for (const method of result.featureMethodsAttempted) {
      expect(features?.detail, method).toContain(`${method}: [ZERO_VARIANCE]`);
    }
  });
});

describe("headline resolvers are mode-exclusive (no cross-mode fallback)", () => {
  const outcome = (
    model: ForecastModelKey,
    trainRmse: number,
    testRmse: number | null,
  ): ForecastOutcome => ({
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
    futureForecasts: [0],
    futureRefitOnAllSamples: true,
    sesFitted: null,
  });
  const manualSection = (
    value: ForecastOutcome | null,
  ): Section<ForecastOutcome> =>
    value === null
      ? { status: "error", message: "manual boom", code: "X" }
      : { status: "ok", value };

  it("auto headline shows nothing when auto picked none, ignoring a manual model", () => {
    const headline = resolveHeadlineForecast(
      "auto",
      null,
      manualSection(outcome("holt", 1, 2)),
    );
    expect(headline.outcome).toBeNull();
    expect(headline.heldOutMetrics).toBeNull();
    expect(headline.headlineMetrics).toBeNull();
    expect(headline.source).toBeNull();
  });

  it("auto training-basis pick headlines training metrics, never held-out", () => {
    const pick: ForecastPick = {
      outcome: outcome("ar", 7, null),
      basis: "training",
      score: 7,
    };
    const headline = resolveHeadlineForecast("auto", pick, manualSection(outcome("holt", 1, 2)));
    expect(headline.outcome?.model).toBe("ar");
    expect(headline.selectionBasis).toBe("training");
    expect(headline.heldOutMetrics).toBeNull();
    expect(headline.headlineMetrics?.rmse).toBe(7);
  });

  it("manual headline ignores any auto pick and uses the manual held-out slice", () => {
    const pick: ForecastPick = {
      outcome: outcome("ses", 1, 3),
      basis: "held-out",
      score: 3,
    };
    const headline = resolveHeadlineForecast(
      "manual",
      pick,
      manualSection(outcome("holt", 9, 8)),
    );
    expect(headline.outcome?.model).toBe("holt");
    expect(headline.source).toBe("manual");
    expect(headline.selectionBasis).toBeNull();
    expect(headline.heldOutMetrics?.rmse).toBe(8);
  });

  it("best-lag and ADF headlines likewise never cross modes", () => {
    const manualFeatures: Section<FeatureRanking> = {
      status: "ok",
      value: {
        method: "pearson",
        maxLag: 2,
        rows: [{ rank: 1, feature: "lag 2", lag: 2, score: 0.5 }],
      },
    };
    // Auto with no consensus lag: no manual fallback.
    expect(resolveHeadlineBestLag("auto", null, manualFeatures)).toBeNull();
    // Manual: the auto consensus lag is ignored.
    expect(
      resolveHeadlineBestLag(
        "manual",
        { rank: 1, lag: 5, feature: "lag 5", meanRank: 1.25, methodsIncluding: 4 },
        manualFeatures,
      ),
    ).toMatchObject({ lag: 2, source: "manual", method: "pearson" });
    // ADF: auto mode takes auto's (failed) ADF, not the manual ok one.
    const manualAdf = resolveHeadlineAdf(
      "auto",
      {
        adf: { status: "error", message: "adf boom", code: "SINGULAR_DESIGN" },
        adfLag: null,
      },
      { adf: { status: "ok", value: [-2, 0.04, -3, -2, -1] }, adfLag: 4 },
    );
    expect(manualAdf.pValue).toBeUndefined();
    expect(manualAdf.source).toBe("auto");
    const manualModeAdf = resolveHeadlineAdf(
      "manual",
      { adf: { status: "ok", value: [-2, 0.04, -3, -2, -1] }, adfLag: 4 },
      {
        adf: { status: "error", message: "adf boom", code: "SINGULAR_DESIGN" },
        adfLag: 2,
      },
    );
    expect(manualModeAdf.pValue).toBeUndefined();
    expect(manualModeAdf.lag).toBe(2);
  });
});

describe("buildPipelineSteps faithfulness", () => {
  const cleanStub: CleanSeries = {
    timestamps: BigInt64Array.from([0n, 86400000n]),
    values: Float64Array.from([1, 2]),
    extraColumns: [],
    columnNames: ["value"],
    selectedColumnIndex: 0,
    notes: [],
    rawRows: 2,
    duplicatesCollapsed: 0,
    missingFilledBy: null,
    missingCount: 0,
  };
  const parsedStub = parseDroppedCsv("timestamp_ms,value\n0,1\n86400000,2\n");

  const bundleStub = (
    overrides: Partial<AnalysisBundle>,
  ): AnalysisBundle =>
    ({
      clean: cleanStub,
      period: null,
      adfLag: 0,
      summary: { status: "ok", value: "summary" },
      placeholderMean: { status: "ok", value: 1 },
      countInFirstWindow: { status: "ok", value: 1 },
      largestGap: { status: "ok", value: 86400000n },
      gapsOverMedian: { status: "ok", value: 0 },
      descriptive: { status: "ok", value: [2, 3, 1, 2, 1.5, 0.5, 0, 0] },
      adf: { status: "ok", value: [-2, 0.04, -3, -2, -1] },
      frequency: { status: "ok", value: "D" },
      regularGrid: { status: "ok", value: true },
      frequencyZone: "UTC",
      regularGridZone: "UTC",
      inferredGridZone: "UTC",
      fft: { status: "ok", value: [2, 1, 1, 0.5] },
      acf: { status: "ok", value: [1, 0] },
      pacf: { status: "ok", value: [1, 0] },
      rollingMean: { status: "ok", value: [1, 2] },
      differenced: { status: "ok", value: [1] },
      seasonal: {
        status: "ok",
        value: { period: 2, seasonal: [0, 0], trend: [1], offset: 0 },
      },
      downsampled: {
        status: "ok",
        value: { bucketMs: 1n, bucketStarts: [0n], values: [1] },
      },
      upsampledLinear: { status: "ok", value: [1, 2] },
      upsampledNearest: { status: "ok", value: [1, 2] },
      inferredGridResample: { status: "ok", value: [1] },
      features: {
        status: "ok",
        value: {
          method: "pearson",
          maxLag: 1,
          rows: [{ rank: 1, feature: "lag 1", lag: 1, score: 0.9 }],
        },
      },
      forecast: {
        status: "ok",
        value: {
          model: "holt",
          label: "Holt",
          forecasts: [3],
          trainMetrics: { mae: 1, rmse: 1, mape: 1 },
          testMetrics: { mae: 2, rmse: 2, mape: 2 },
          horizon: 1,
          trainCount: 1,
          order: null,
          zeroActualShift: null,
          futureForecasts: [0],
          futureRefitOnAllSamples: true,
          sesFitted: null,
        },
      },
      ...overrides,
    }) as AnalysisBundle;

  it("auto steps mirror the auto stages even when the bundle would say ok", () => {
    const { wasm } = stubWasm();
    const auto = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    // Force the bundle to disagree (everything ok) — auto steps must
    // still report auto's own analyse failure, not borrow the bundle.
    const stub = wasm as unknown as Record<string, unknown>;
    void stub;
    const steps = buildPipelineSteps({
      parsed: parsedStub,
      datasetLabel: "custom CSV",
      cleanError: null,
      activeClean: auto.clean,
      mode: "auto",
      autoResult: {
        ...auto,
        stages: auto.stages.map((s) =>
          s.id === "analyse"
            ? { ...s, status: "error" as const, detail: "ADF: [X] boom" }
            : s,
        ),
      },
      bundle: bundleStub({}),
      manualMethod: "pearson",
    });
    expect(steps.map((s) => s.label)).toEqual([
      "1 · Upload one CSV",
      "2 · NaN removal & cleaning",
      "3 · Analyse",
      "4 · Feature selection",
      "5 · Prediction",
    ]);
    expect(steps[2]).toMatchObject({ status: "error", detail: "ADF: [X] boom" });
    expect(steps[3]?.status).toBe("done");
  });

  it("a partially failed auto prediction renders as warning, never plain done", () => {
    // Playwright regression: the prediction step said "Done" while ETS
    // and Holt-Winters multiplicative had failed; manual mode said
    // "Needs attention" for the same shape.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.ets_forecast_series = () => {
      throw new Error("[TOO_MUCH_WORK] too much work for ets_forecast_series");
    };
    const auto = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const steps = buildPipelineSteps({
      parsed: parsedStub,
      datasetLabel: "custom CSV",
      cleanError: null,
      activeClean: auto.clean,
      mode: "auto",
      autoResult: auto,
      bundle: null,
      manualMethod: "pearson",
    });
    expect(steps[4]?.status).toBe("warning");
    expect(steps[4]?.detail).toContain("ets [TOO_MUCH_WORK]");
    expect(steps[4]?.detail).toContain("models ran");
  });

  it("manual analyse step needs descriptive AND ADF, naming the failure", () => {
    const steps = buildPipelineSteps({
      parsed: parsedStub,
      datasetLabel: "custom CSV",
      cleanError: null,
      activeClean: cleanStub,
      mode: "manual",
      autoResult: null,
      bundle: bundleStub({
        adf: { status: "error", message: "[SINGULAR_DESIGN] adf boom", code: "SINGULAR_DESIGN" },
      }),
      manualMethod: "pearson",
    });
    expect(steps[2]?.status).toBe("error");
    expect(steps[2]?.detail).toContain("ADF:");
    expect(steps[2]?.detail).toContain("[SINGULAR_DESIGN] adf boom");
    expect(steps[4]).toMatchObject({ status: "done" });
  });

  it("not-started steps before any upload/cleaning (no waiting/progress claim)", () => {
    // The pipeline is synchronous: before a dataset exists nothing
    // is running in the background, so steps are "not-started",
    // never "waiting".
    const steps = buildPipelineSteps({
      parsed: null,
      datasetLabel: "custom CSV",
      cleanError: null,
      activeClean: null,
      mode: "auto",
      autoResult: null,
      bundle: null,
      manualMethod: "pearson",
    });
    expect(steps.every((s) => s.status === "not-started")).toBe(true);
    expect(steps.every((s) => !/waiting/i.test(s.detail))).toBe(true);
  });

  it("cleaning failure marks later steps skipped in both modes (never waiting forever)", () => {
    // Regression: stageStep returned "waiting" whenever
    // activeClean was null — which a cleaning failure guarantees —
    // so steps 3-5 claimed to be pending for a dataset that could
    // never produce a cleaned series. App shape: cleanError set,
    // activeClean/autoResult/bundle all null.
    for (const mode of ["auto", "manual"] as const) {
      const steps = buildPipelineSteps({
        parsed: parsedStub,
        datasetLabel: "all-missing CSV",
        cleanError: "[ALL_MISSING] no finite observed sample",
        activeClean: null,
        mode,
        autoResult: null,
        bundle: null,
        manualMethod: "pearson",
      });
      expect(steps.map((s) => s.status), mode).toEqual([
        "done",
        "error",
        "skipped",
        "skipped",
        "skipped",
      ]);
      for (const step of steps.slice(2)) {
        expect(step.detail, `${mode} ${step.label}`).toContain("Skipped — cleaning failed");
        expect(step.detail, `${mode} ${step.label}`).toContain(
          "[ALL_MISSING] no finite observed sample",
        );
      }
    }
  });

  it("cleaning failure via runAutoPipelineFromParsed flows into the stepper as skipped", () => {
    // Direct-pipeline shape: autoResult carries skipped stages and
    // no cleanError string at the stepper boundary.
    const { wasm } = stubWasm();
    const parsed = parseDroppedCsv("timestamp_ms,value\n0,NA\n86400000,\n172800000,NaN\n");
    const auto = runAutoPipelineFromParsed(wasm, parsed);
    const steps = buildPipelineSteps({
      parsed,
      datasetLabel: "all-missing CSV",
      cleanError: null,
      activeClean: null,
      mode: "auto",
      autoResult: auto,
      bundle: null,
      manualMethod: "pearson",
    });
    expect(steps.slice(2).every((s) => s.status === "skipped")).toBe(true);
    expect(steps[2]?.detail).toContain("skipped — cleaning failed");
    // With the cleaning error also supplied, the skipped detail names it.
    const enriched = buildPipelineSteps({
      parsed,
      datasetLabel: "all-missing CSV",
      cleanError: auto.stages[0]?.detail ?? "boom",
      activeClean: null,
      mode: "auto",
      autoResult: auto,
      bundle: null,
      manualMethod: "pearson",
    });
    expect(enriched[2]?.status).toBe("skipped");
    expect(enriched[2]?.detail).toContain("Skipped — cleaning failed:");
    expect(enriched[2]?.detail).toContain("no finite observed sample");
  });

  it("a cleaned series with no stage/bundle yet is not-started, synchronously worded", () => {
    for (const mode of ["auto", "manual"] as const) {
      const steps = buildPipelineSteps({
        parsed: parsedStub,
        datasetLabel: "custom CSV",
        cleanError: null,
        activeClean: cleanStub,
        mode,
        autoResult: null,
        bundle: null,
        manualMethod: "pearson",
      });
      for (const step of steps.slice(2)) {
        expect(step.status, `${mode} ${step.label}`).toBe("not-started");
        expect(step.detail, `${mode} ${step.label}`).toContain("Not started");
        expect(step.detail, `${mode} ${step.label}`).not.toMatch(/waiting/i);
      }
    }
  });
});

describe("auto+bundle de-duplication (analysisBundleReuseFromAuto)", () => {
  it("runs descriptive/ADF/period-estimate/pearson once and HW-additive as auto's train+refit pair across auto+bundle", () => {
    const { wasm, calls } = stubWasm();
    const parsed = parseDroppedCsv(csvWithHole());
    const auto = runAutoPipelineFromParsed(wasm, parsed);
    expect(auto.clean).not.toBeNull();
    const clean = auto.clean as CleanSeries;
    const bundle = runAnalysisBundle(
      wasm,
      clean,
      { method: "pearson", model: "holt-winters-additive" },
      analysisBundleReuseFromAuto(auto, "pearson", "holt-winters-additive", clean.values.length),
    );
    const count = (name: string) =>
      calls.filter((c) => c === name || c.startsWith(`${name}:`)).length;
    // Auto already ran each of these once; the reused bundle adds none.
    // Holt-Winters additive runs twice *inside* auto by design: the
    // training-slice fit scored on the held-out tail, plus a refit on
    // all samples for the beyond-the-end future segment
    // (runForecastModel). The bundle reuse must add neither call.
    expect(count("descriptive_stats_series")).toBe(1);
    expect(count("augmented_dickey_fuller_series")).toBe(1);
    expect(count("feature_selection_series:pearson")).toBe(1);
    expect(count("holt_winters_forecast_series:additive")).toBe(2);
    // dominant_fft: auto's period estimate (1) + the bundle's raw FFT
    // section (1) = 2. Without period reuse the bundle's estimate
    // would make it 3.
    expect(count("dominant_fft_series")).toBe(2);
    // And the sections really are the auto ones (same objects).
    expect(bundle.descriptive).toBe(auto.descriptive);
    expect(bundle.adf).toBe(auto.adf);
    expect(bundle.adfLag).toBe(auto.adfLag);
    expect(bundle.period).toBe(auto.period);
    if (bundle.features.status === "ok" && auto.featureRankings[0]?.status === "ok") {
      expect(bundle.features.value).toBe(auto.featureRankings[0].value);
    }
  });

  it("labels a failed ADF with the largest valid lag in auto, headline, reuse and bundle alike", () => {
    // Regression: auto set adfLag null on ADF failure and the
    // reuse always supplied that null, so the ADF card/headline
    // showed `--` in auto but the largest valid lag in manual for
    // the identical failed test (e.g. a constant series, n >= 4).
    const { wasm, calls } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.augmented_dickey_fuller_series = () => {
      calls.push("augmented_dickey_fuller_series");
      throw new Error("[ZERO_VARIANCE] series is constant");
    };
    const auto = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const clean = auto.clean as CleanSeries;
    const expectedLag = adfLagForLength(clean.values.length);
    expect(expectedLag).toBe(4); // n=20: largest valid lag
    expect(auto.adf.status).toBe("error");
    if (auto.adf.status === "error") {
      expect(auto.adf.code).toBe("ZERO_VARIANCE");
    }
    // Auto itself (not just the bundle) carries the fallback lag,
    // and the auto headline ADF surfaces it with no p-value.
    expect(auto.adfLag).toBe(expectedLag);
    expect(resolveHeadlineAdf("auto", auto, null)).toEqual({
      lag: expectedLag,
      pValue: undefined,
      source: "auto",
    });
    // Reuse omits adfLag on failure (never supplies null), so the
    // bundle applies the shared fallback.
    const reuse = analysisBundleReuseFromAuto(
      auto,
      "pearson",
      "ses",
      clean.values.length,
    );
    expect("adfLag" in reuse).toBe(false);
    const bundle = runAnalysisBundle(
      wasm,
      clean,
      { method: "pearson", model: "ses" },
      reuse,
    );
    expect(bundle.adf).toBe(auto.adf);
    expect(bundle.adfLag).toBe(expectedLag);
    // ADF ran once (in auto); reuse prevented a second attempt.
    expect(
      calls.filter((c) => c === "augmented_dickey_fuller_series"),
    ).toHaveLength(1);
    // Manual (no reuse) labels the same failed ADF identically.
    const manualBundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "ses",
    });
    expect(manualBundle.adf.status).toBe("error");
    expect(manualBundle.adfLag).toBe(expectedLag);
  });

  it("an ok ADF reuse supplies the lag actually used", () => {
    const { wasm } = stubWasm();
    const auto = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const clean = auto.clean as CleanSeries;
    const reuse = analysisBundleReuseFromAuto(
      auto,
      "pearson",
      "ses",
      clean.values.length,
    );
    expect(auto.adf.status).toBe("ok");
    expect(reuse.adfLag).toBe(auto.adfLag);
    expect(reuse.adfLag).toBe(adfLagForLength(clean.values.length));
  });

  it("a manual method auto did not attempt is not reused (bundle computes it once)", () => {
    const { wasm, calls } = stubWasm();
    const auto = runAutoPipelineFromParsed(wasm, parseDroppedCsv(csvWithHole()));
    const clean = auto.clean as CleanSeries;
    // mutual_info IS attempted for this length, so use a bogus-free
    // check instead: a large-series mutual_info request must be absent.
    const reuse = analysisBundleReuseFromAuto(auto, "mutual_info", "ses", 5000);
    expect(reuse.features).toBeUndefined();
    expect(reuse.period).toBe(auto.period);
    expect(reuse.forecast?.status).toBe("ok");
    void calls;
    void clean;
  });
});
