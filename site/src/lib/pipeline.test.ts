import { describe, expect, it } from "vitest";

import { parseDroppedCsv } from "./csv";
import {
  adfLagForLength,
  arForecastWithFallback,
  arOrderForTrainCount,
  bucketStartTimestamps,
  cleanColumnOptions,
  cleanSeries,
  computeMetrics,
  detrendByIndex,
  estimatePeriod,
  featureMaxLagForLength,
  forecastTrainCount,
  gridStartTimestamps,
  medianGapMs,
  runAdfTest,
  runAnalysisBundle,
  runFeatureRanking,
  runForecastModel,
  selectCleanColumn,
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
    augmented_dickey_fuller_series: (
      _ts: unknown,
      vals: readonly number[],
      lag: number,
    ) => {
      calls.push(`augmented_dickey_fuller_series:${lag}`);
      // Mirror the real export's parameter domain so a too-large lag
      // fails the test exactly as it fails against WASM.
      const maxAllowed = Math.floor(vals.length / 2) - 2;
      if (lag > maxAllowed) {
        throw new Error(
          `[LAG_TOO_LARGE] lag ${lag} exceeds the maximum allowed lag ${maxAllowed} for this series`,
        );
      }
      return Float64Array.from([-1, 0.5, -3, -2, -1]);
    },
    lag_features_series: (
      _ts: unknown,
      vals: readonly number[],
      maxLag: number,
    ) => {
      calls.push(`lag_features_series:${maxLag}`);
      const rows: number[] = [];
      for (let t = maxLag; t < vals.length; t += 1) {
        for (let k = 1; k <= maxLag; k += 1) {
          rows.push(vals[t - k] as number);
        }
      }
      return Float64Array.from(rows);
    },
    feature_selection_series: (
      _features: unknown,
      target: readonly number[],
      nFeatures: number,
      method: string,
    ) => {
      calls.push(`feature_selection_series:${nFeatures}:${method}`);
      const required = method === "mutual_info" ? 4 : 3;
      if (target.length < required) {
        throw new Error(
          `[INSUFFICIENT_SAMPLES] insufficient samples: ${target.length} provided, at least ${required} required`,
        );
      }
      // Deterministic scores (lag1 best) + ranking, flat layout.
      return Float64Array.from([
        ...Array.from({ length: nFeatures }, (_, i) => 1 - i / (nFeatures + 1)),
        ...Array.from({ length: nFeatures }, (_, i) => i),
      ]);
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
    ar_forecast_series: (_ts: unknown, _vals: unknown, order: number, horizon: number) => {
      calls.push(`ar_forecast_series:${order}`);
      return forecast(horizon, 90);
    },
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
    expect(clean.columnNames).toEqual(["a", "b"]);
    expect(clean.selectedColumnIndex).toBe(0);
  });

  it("selectCleanColumn analyses the chosen column and keeps the rest as extras", () => {
    const { wasm } = stubWasm();
    const parsed = parseDroppedCsv(
      "timestamp_ms,a,b,c\n0,1,100,7\n1000,2,200,8\n2000,3,300,9\n3000,4,400,10\n",
    );
    const clean = cleanSeries(wasm, parsed);
    expect(cleanColumnOptions(clean).map((o) => o.name)).toEqual(["a", "b", "c"]);

    const selected = selectCleanColumn(clean, 1);
    expect(selected.selectedColumnIndex).toBe(1);
    expect([...selected.values]).toEqual([100, 200, 300, 400]);
    // Remaining columns stay available, in file order.
    expect(selected.extraColumns.map((c) => c.name)).toEqual(["a", "c"]);
    expect([...(selected.extraColumns[0]?.values ?? [])]).toEqual([1, 2, 3, 4]);
    // Options still reconstruct the full file order.
    expect(cleanColumnOptions(selected).map((o) => o.name)).toEqual(["a", "b", "c"]);
    expect([...cleanColumnOptions(selected)[1]!.values]).toEqual([100, 200, 300, 400]);
    // Selecting the last column, then back to the first, round-trips.
    const last = selectCleanColumn(selected, 2);
    expect([...last.values]).toEqual([7, 8, 9, 10]);
    expect(last.extraColumns.map((c) => c.name)).toEqual(["a", "b"]);
    const back = selectCleanColumn(last, 0);
    expect([...back.values]).toEqual([1, 2, 3, 4]);
    expect(back.extraColumns.map((c) => c.name)).toEqual(["b", "c"]);

    expect(() => selectCleanColumn(clean, 3)).toThrow(/out of range/);
    expect(() => selectCleanColumn(clean, -1)).toThrow(/out of range/);

    // The analysis bundle runs on the selected column, not always
    // the first: placeholder_mean is distinct per column here.
    const stub = wasm as unknown as Record<string, unknown>;
    stub.placeholder_mean = (vals: readonly number[]) =>
      vals.reduce((a, b) => a + b, 0) / vals.length;
    const bundleB = runAnalysisBundle(wasm, selected, {
      method: "pearson",
      model: "holt",
    });
    expect(bundleB.placeholderMean).toEqual({ status: "ok", value: 250 });
    const bundleA = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "holt",
    });
    expect(bundleA.placeholderMean).toEqual({ status: "ok", value: 2.5 });
  });
});

describe("small-dataset parameter helpers", () => {
  it("adfLagForLength stays inside the statsmodels/WASM lag domain", () => {
    // Domain: lag <= floor(n/2) - 2 for regression "c", capped at 4.
    expect(adfLagForLength(4)).toBe(0);
    expect(adfLagForLength(5)).toBe(0);
    expect(adfLagForLength(6)).toBe(1);
    expect(adfLagForLength(8)).toBe(2); // bundled calendar fixture size
    expect(adfLagForLength(10)).toBe(3);
    expect(adfLagForLength(12)).toBe(4);
    expect(adfLagForLength(468)).toBe(4);
    for (const n of [0, 1, 2, 3]) {
      expect(() => adfLagForLength(n), `n=${n}`).toThrow(/at least 4 samples/);
    }
  });

  it("featureMaxLagForLength leaves a valid number of target rows", () => {
    // Pearson/Spearman/F need >= 3 rows; mutual_info needs >= 4.
    expect(featureMaxLagForLength(4, "pearson")).toBe(1);
    expect(featureMaxLagForLength(8, "pearson")).toBe(5);
    expect(featureMaxLagForLength(8, "mutual_info")).toBe(4);
    expect(featureMaxLagForLength(15, "pearson")).toBe(12);
    expect(featureMaxLagForLength(16, "mutual_info")).toBe(12);
    expect(featureMaxLagForLength(100, "pearson")).toBe(12);
    expect(() => featureMaxLagForLength(3, "pearson")).toThrow(/at least 4 samples/);
    expect(() => featureMaxLagForLength(4, "mutual_info")).toThrow(/at least 5 samples/);
  });

  it("arOrderForTrainCount keeps observations above parameters", () => {
    expect(arOrderForTrainCount(4)).toBe(1);
    expect(arOrderForTrainCount(6)).toBe(2);
    expect(arOrderForTrainCount(8)).toBe(3);
    expect(arOrderForTrainCount(100)).toBe(3);
    expect(() => arOrderForTrainCount(3)).toThrow(/at least 4/);
  });

  it("runFeatureRanking runs on a small series instead of leaving 2 rows", () => {
    const { wasm, calls } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from([3, 5, 4, 7, 6, 8, 9, 11]);
    const ranking = runFeatureRanking(wasm, timestamps, values, "pearson");
    expect(ranking.maxLag).toBe(5);
    expect(ranking.rows).toHaveLength(5);
    expect(ranking.rows[0]?.lag).toBe(1);
    expect(calls).toContain("feature_selection_series:5:pearson");
    const mi = runFeatureRanking(wasm, timestamps, values, "mutual_info");
    expect(mi.maxLag).toBe(4);
    expect(mi.rows).toHaveLength(4);
  });

  it("runFeatureRanking shrinks maxLag past a perfectly-correlated lag column", () => {
    // f_regression is [NON_FINITE_RESULT] when a lag column is
    // perfectly correlated with the target (exact trend+season
    // series: lag `period` reproduces the target up to a constant).
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.feature_selection_series = (
      _f: unknown,
      _t: unknown,
      nFeatures: number,
    ) => {
      if (nFeatures > 5) {
        throw new Error("[NON_FINITE_RESULT] non-finite result: sum overflowed");
      }
      return Float64Array.from([
        ...Array.from({ length: nFeatures }, (_, i) => 1 - i / (nFeatures + 1)),
        ...Array.from({ length: nFeatures }, (_, i) => i),
      ]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 20 }, (_, i) => 100 + 2 * i + 15 * Math.sin((2 * Math.PI * i) / 12)),
    );
    const ranking = runFeatureRanking(wasm, timestamps, values, "f_regression");
    expect(ranking.maxLag).toBe(5);
    expect(ranking.rows).toHaveLength(5);
  });

  it("runAnalysisBundle uses a valid ADF lag on an 8-sample dataset", () => {
    const { wasm, calls } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from([3, 5, 4, 7, 6, 8, 9, 11]);
    const csvText = [
      "timestamp_ms,value",
      ...Array.from(timestamps, (ts, i) => `${ts},${values[i]}`),
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csvText));
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "holt",
    });
    expect(bundle.adfLag).toBe(2);
    expect(bundle.adf.status).toBe("ok");
    expect(calls).toContain("augmented_dickey_fuller_series:2");
    expect(bundle.features.status).toBe("ok");
    if (bundle.features.status === "ok") {
      expect(bundle.features.value.maxLag).toBe(5);
    }
  });

  it("runForecastModel shrinks the AR order on a small training slice", () => {
    const { wasm, calls } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from([10, 12, 11, 14, 13, 15, 14, 16]);
    runForecastModel(wasm, "ar", timestamps, values, 2);
    expect(calls).toContain("ar_forecast_series:2"); // train=6 -> p=2, not 3
  });

  it("runAdfTest falls back to a smaller lag when the design is singular there", () => {
    // Real-WASM regression: at n=8 the largest valid lag (2) can be
    // [SINGULAR_DESIGN]/[ZERO_RESIDUAL_VARIANCE] while lag 1 fits.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seen: number[] = [];
    stub.augmented_dickey_fuller_series = (
      _t: unknown,
      _v: unknown,
      lag: number,
    ) => {
      seen.push(lag);
      if (lag >= 2) throw new Error("[SINGULAR_DESIGN] singular design");
      return Float64Array.from([-1, 0.5, -3, -2, -1]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from([3, 5, 4, 7, 6, 8, 9, 11]);
    const outcome = runAdfTest(wasm, timestamps, values);
    expect(outcome.lag).toBe(1);
    expect(outcome.values).toEqual([-1, 0.5, -3, -2, -1]);
    expect(seen).toEqual([2, 1]);
  });

  it("runAdfTest falls back past a zero-residual fit and rethrows other errors at once", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from([3, 5, 7, 5, 7, 9, 7, 9]);
    stub.augmented_dickey_fuller_series = (_t: unknown, _v: unknown, lag: number) => {
      if (lag === 2) throw new Error("[ZERO_RESIDUAL_VARIANCE] zero residual variance");
      return Float64Array.from([0, 0.5, -3, -2, -1]);
    };
    expect(runAdfTest(wasm, timestamps, values).lag).toBe(1);

    let calls = 0;
    stub.augmented_dickey_fuller_series = () => {
      calls += 1;
      throw new Error("[ZERO_VARIANCE] series is constant");
    };
    expect(() => runAdfTest(wasm, timestamps, values)).toThrow(/ZERO_VARIANCE/);
    expect(calls).toBe(1); // not a design-degeneracy: no retry storm
  });

  it("runAnalysisBundle labels the ADF lag actually used after fallback", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.augmented_dickey_fuller_series = (_t: unknown, _v: unknown, lag: number) => {
      if (lag >= 2) throw new Error("[SINGULAR_DESIGN] singular design");
      return Float64Array.from([-1, 0.5, -3, -2, -1]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from([3, 5, 4, 7, 6, 8, 9, 11]);
    const csvText = [
      "timestamp_ms,value",
      ...Array.from(timestamps, (ts, i) => `${ts},${values[i]}`),
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csvText));
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "holt",
    });
    expect(bundle.adf.status).toBe("ok");
    expect(bundle.adfLag).toBe(1);
  });

  it("arForecastWithFallback shrinks the order past a singular design", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seen: number[] = [];
    stub.ar_forecast_series = (
      _t: unknown,
      _v: unknown,
      order: number,
      horizon: number,
    ) => {
      seen.push(order);
      if (order >= 2) throw new Error("[SINGULAR_DESIGN] singular design");
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 5),
        1,
        2,
        3,
      ]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 24 }, (_, i) => BigInt(i * 1000)),
    );
    const fitted = arForecastWithFallback(wasm, timestamps, new Float64Array(24), 3, 4);
    expect(fitted.order).toBe(1);
    expect(seen).toEqual([3, 2, 1]);

    // runForecastModel records the fitted order too.
    const values = Float64Array.from(Array.from({ length: 20 }, (_, i) => 40 + (i % 2) * 20));
    const outcome = runForecastModel(wasm, "ar", timestamps.slice(0, 20), values, 2);
    expect(outcome.order).toBe(1);
    expect(outcome.label).toBe("AR(1) by OLS");
  });

  it("runAnalysisBundle carries no dead, unrendered computations", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.upsample_series_linear = () => Float64Array.from([1, 2, 3, 4]);
    stub.upsample_series = () => Float64Array.from([5, 6, 7]);
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from([3, 5, 4, 7, 6, 8, 9, 11]);
    const csvText = [
      "timestamp_ms,value",
      ...Array.from(timestamps, (ts, i) => `${ts},${values[i]}`),
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csvText));
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "holt",
    });
    expect(bundle.upsampledLinear.status).toBe("ok");
    // The bundle only carries what the page renders: rolling-std /
    // rolling-features / seasonal-residual / upsample-grid fields
    // were computed on every interaction and never displayed (the
    // first two still run live in the showcase tab).
    expect(bundle).not.toHaveProperty("rollingStd");
    expect(bundle).not.toHaveProperty("rollingFeaturesHead");
    expect(bundle).not.toHaveProperty("upsampledLinearTimestamps");
    expect(bundle).not.toHaveProperty("upsampledNearestTimestamps");
    if (bundle.seasonal.status === "ok") {
      expect(bundle.seasonal.value).not.toHaveProperty("resid");
    }
  });
});

// A stub whose dominant_fft_series really computes the dominant
// periodogram bin (O(n^2) DFT) of whatever series it is handed, so
// these tests prove estimatePeriod detrends *before* calling it.
function dftStubWasm(seen: Float64Array[]) {
  const { wasm } = stubWasm();
  const stub = wasm as unknown as Record<string, unknown>;
  stub.dominant_fft_series = (_ts: unknown, vals: readonly number[]) => {
    seen.push(Float64Array.from(vals));
    const n = vals.length;
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    let bestBin = 1;
    let bestPower = -1;
    for (let k = 1; k <= Math.floor(n / 2); k += 1) {
      let re = 0;
      let im = 0;
      for (let t = 0; t < n; t += 1) {
        const angle = (2 * Math.PI * k * t) / n;
        re += ((vals[t] as number) - mean) * Math.cos(angle);
        im -= ((vals[t] as number) - mean) * Math.sin(angle);
      }
      const power = re * re + im * im;
      if (power > bestPower) {
        bestPower = power;
        bestBin = k;
      }
    }
    if (bestPower === 0) {
      throw new Error("[ZERO_VARIANCE] constant series");
    }
    return Float64Array.from([n / bestBin, bestPower, bestBin, bestBin / n]);
  };
  return wasm;
}

describe("trend-dominated seasonal period estimation", () => {
  it("detrendByIndex removes a linear trend (residuals keep the season)", () => {
    const values = Array.from({ length: 24 }, (_, i) => 50 + 3 * i + (i % 4));
    const residuals = detrendByIndex(values, 1);
    // The seasonal wiggle survives; the slope does not.
    expect(residuals[4]).toBeCloseTo(residuals[0] as number, 0);
    expect(residuals[5]).toBeCloseTo(residuals[1] as number, 0);
  });

  it("finds period 12 for a strongly trending monthly-style series", () => {
    // AirPassengers shape: huge trend + 12-step season. The RAW FFT
    // bin 1 (period n) would clamp to a wrong 24; detrended it is 12.
    const seen: Float64Array[] = [];
    const wasm = dftStubWasm(seen);
    const n = 144;
    const values = Float64Array.from(
      Array.from({ length: n }, (_, i) => 100 + 2 * i + 15 * Math.sin((2 * Math.PI * i) / 12)),
    );
    const timestamps = BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i) * 2678400000n),
    );
    expect(estimatePeriod(wasm, timestamps, values, 115)).toBe(12);
    // The FFT was called on the detrended series, not the raw values:
    // its first/last residual gap no longer carries the +2/step trend.
    const handed = seen[0] as Float64Array;
    expect((handed[n - 1] as number) - (handed[0] as number)).toBeLessThan(40);
    expect((values[n - 1] as number) - (values[0] as number)).toBeGreaterThan(250);
  });

  it("retries with quadratic detrending when a curved trend wins bin 1", () => {
    const seen: Float64Array[] = [];
    const wasm = dftStubWasm(seen);
    const n = 84;
    const pattern = [0, 6, 10, 6, 0, -6, -10]; // period-7 season
    const values = Float64Array.from(
      Array.from({ length: n }, (_, i) => 20 + 0.08 * i * i + (pattern[i % 7] as number)),
    );
    const timestamps = BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i * 86400000)),
    );
    expect(estimatePeriod(wasm, timestamps, values, 67)).toBe(7);
    expect(seen.length).toBeGreaterThan(1); // quadratic retry happened
  });

  it("retries with cubic detrending when a cubic trend defeats linear and quadratic", () => {
    // Regression (real-WASM probe): `100 + 0.0008*i^3 + 15*sin(2*pi*i/12)`
    // reported period 24 — linear and quadratic detrends both leave a
    // bin-1 trend winner, and the old fallback kept the clamped lie.
    const seen: Float64Array[] = [];
    const wasm = dftStubWasm(seen);
    const n = 144;
    const values = Float64Array.from(
      Array.from(
        { length: n },
        (_, i) => 100 + 0.0008 * i * i * i + 15 * Math.sin((2 * Math.PI * i) / 12),
      ),
    );
    const timestamps = BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i) * 2678400000n),
    );
    expect(estimatePeriod(wasm, timestamps, values, 115)).toBe(12);
    expect(seen.length).toBeGreaterThanOrEqual(3); // linear, quadratic, cubic
  });

  it("finds an exponential-trend period 12 (multiplicative season)", () => {
    const seen: Float64Array[] = [];
    const wasm = dftStubWasm(seen);
    const n = 144;
    const values = Float64Array.from(
      Array.from(
        { length: n },
        (_, i) =>
          50 * Math.exp(0.03 * i) * (1 + 0.25 * Math.sin((2 * Math.PI * i) / 12)),
      ),
    );
    const timestamps = BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i) * 2678400000n),
    );
    expect(estimatePeriod(wasm, timestamps, values, 115)).toBe(12);
  });

  it("keeps a genuine 52-period (weekly) instead of clamping to 24", () => {
    // Every detrend agrees on 52 (bin 10 at n=520); the >24 retry
    // trigger fires but no candidate is <=24, so the consensus
    // period must survive up to the 366 hard cap / train bound.
    const seen: Float64Array[] = [];
    const wasm = dftStubWasm(seen);
    const n = 520;
    const values = Float64Array.from(
      Array.from(
        { length: n },
        (_, i) => 100 + 0.3 * i + 10 * Math.sin((2 * Math.PI * i) / 52),
      ),
    );
    const timestamps = BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i) * 604800000n),
    );
    expect(estimatePeriod(wasm, timestamps, values, 416)).toBe(52);
  });

  it("reports no period for a constant series instead of inventing one", () => {
    // Regression: a constant series detrends to zeros, the FFT export
    // rejects it, and the estimator used to fall back to a fabricated
    // period of 12. There is no seasonal signal to detect.
    const seen: Float64Array[] = [];
    const wasm = dftStubWasm(seen);
    const timestamps = BigInt64Array.from(
      Array.from({ length: 48 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from({ length: 48 }, () => 7.5);
    expect(estimatePeriod(wasm, timestamps, values, 38)).toBeNull();
    expect(seen).toHaveLength(0); // FFT never run over zero residuals
  });

  it("reports no period for an exact linear series", () => {
    // Linear detrending leaves only f64 rounding noise (~1e-13
    // relative): FFT-ing that noise would invent a period from
    // whichever bin it lands in.
    const seen: Float64Array[] = [];
    const wasm = dftStubWasm(seen);
    const timestamps = BigInt64Array.from(
      Array.from({ length: 48 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 48 }, (_, i) => 10 + 2 * i),
    );
    expect(estimatePeriod(wasm, timestamps, values, 38)).toBeNull();
    expect(seen).toHaveLength(0);
  });

  it("reports no period for exact quadratic and exponential trends", () => {
    const timestamps = BigInt64Array.from(
      Array.from({ length: 84 }, (_, i) => BigInt(i * 86400000)),
    );
    const quadratic = dftStubWasm([]);
    const quadValues = Float64Array.from(
      Array.from({ length: 84 }, (_, i) => 20 + 0.08 * i * i),
    );
    expect(estimatePeriod(quadratic, timestamps, quadValues, 67)).toBeNull();

    const exponential = dftStubWasm([]);
    const expValues = Float64Array.from(
      Array.from({ length: 84 }, (_, i) => 50 * Math.exp(0.03 * i)),
    );
    expect(estimatePeriod(exponential, timestamps, expValues, 67)).toBeNull();
  });

  it("reports no period for fewer than three samples", () => {
    const { wasm } = stubWasm();
    const ts = BigInt64Array.from([0n, 1000n]);
    expect(estimatePeriod(wasm, ts, Float64Array.from([1, 9]), 1)).toBeNull();
  });
});

describe("gridStartTimestamps", () => {
  it("labels uniform-grid point k by start + k*step", () => {
    expect(gridStartTimestamps(1000n, 250n, 4)).toEqual([1000n, 1250n, 1500n, 1750n]);
    expect(gridStartTimestamps(0n, 1n, 0)).toEqual([]);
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

  it("estimatePeriod clamps the FFT period to [2, 366] and to the train slice", () => {
    // The stub's dominant period is 36.4 (bin 3): formerly clamped to
    // a hard 24, now kept (<=366) unless the train slice cannot fit
    // two cycles of it. (Values must carry variation after detrending:
    // an exact [1, 2, 3] line now correctly reports no period, below.)
    const { wasm } = stubWasm();
    const ts = BigInt64Array.from([0n, 1n, 2n]);
    const vals = Float64Array.from([1, 5, 2]);
    expect(estimatePeriod(wasm, ts, vals, 100)).toBe(36);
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
