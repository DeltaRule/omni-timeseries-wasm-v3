import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { parseDroppedCsv } from "./csv";
import {
  FORECAST_MODEL_EXPORTS,
  FORECAST_MODEL_KEYS,
  FUTURE_EXOG_REQUIRED,
  FALLBACK_SEASONAL_PERIOD,
  MAX_FEATURE_LAG,
  MAX_MUTUAL_INFO_PAIR_VISITS,
  MAX_SEASONAL_PERIOD,
  adfLagForLength,
  adfMaxLagForLength,
  arForecastWithFallback,
  arOrderForTrainCount,
  bucketStartTimestamps,
  callForecastWithZeroActualShift,
  cleanColumnOptions,
  cleanSeries,
  computeMetrics,
  detrendByIndex,
  detectCalendarZone,
  estimatePeriod,
  exclusiveEndAfterMs,
  extrapolatedFutureTimestamps,
  featureMaxLagForLength,
  forecastDiagnostics,
  forecastTrainCount,
  futureForecastHorizon,
  MAX_FUTURE_FORECAST_STEPS,
  gridStartTimestamps,
  isConstantForecast,
  isConstantSeries,
  medianGapMs,
  mutualInfoPairVisits,
  runAdfTest,
  runAnalysisBundle,
  runFeatureRanking,
  runForecastModel,
  runMultiFeatureSelection,
  selectCleanColumn,
  selectSubDailyPeriod,
  sesOneStepFitted,
  subDailySeasonalPeriod,
  type ForecastOutcome,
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
    // Pearson multi-entry selection over the flat row-major matrix
    // (real correlation arithmetic; other methods get descending
    // canned scores). Calendar sines: "week" is deliberately
    // constant so exclusion paths run; the rest share a day-like
    // pattern by row index.
    multi_series_feature_selection_series: (
      flat: readonly number[],
      nSeries: number,
      targetIndex: number,
      method: string,
    ) => {
      calls.push(`multi_series_feature_selection_series:${nSeries}:${targetIndex}:${method}`);
      const rows = Math.floor(flat.length / nSeries);
      const column = (c: number) =>
        Array.from({ length: rows }, (_, r) => flat[r * nSeries + c] as number);
      const pearson = (x: number[], y: number[]) => {
        const mx = x.reduce((a, b) => a + b, 0) / x.length;
        const my = y.reduce((a, b) => a + b, 0) / y.length;
        let sxy = 0;
        let sxx = 0;
        let syy = 0;
        x.forEach((value, i) => {
          sxy += (value - mx) * ((y[i] as number) - my);
          sxx += (value - mx) ** 2;
          syy += ((y[i] as number) - my) ** 2;
        });
        return sxy / Math.sqrt(sxx * syy);
      };
      const target = column(targetIndex);
      const candidates = Array.from({ length: nSeries }, (_, c) => c).filter(
        (c) => c !== targetIndex,
      );
      const scores =
        method === "pearson" || method === "spearman"
          ? candidates.map((c) => pearson(column(c), target))
          : candidates.map((_, i) => candidates.length - i);
      const criterion = scores.map((s) => Math.abs(s));
      const ranking = [...candidates].sort(
        (a, b) =>
          criterion[candidates.indexOf(b)] - criterion[candidates.indexOf(a)] ||
          a - b,
      );
      return Float64Array.from([...scores, ...ranking]);
    },
    calendar_sine_series: (ts: readonly bigint[], period: string, zone: string) => {
      calls.push(`calendar_sine_series:${period}:${zone}`);
      if (period === "week") {
        return Float64Array.from({ length: ts.length }, () => 0.5);
      }
      return Float64Array.from(
        Array.from({ length: ts.length }, (_, i) =>
          Math.sin(Math.PI * ((i % 24) / 24)),
        ),
      );
    },
    seasonal_naive_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      _period: number,
      horizon: number,
    ) => {
      calls.push("seasonal_naive_forecast_series");
      return forecast(horizon, 42);
    },
    simple_exponential_smoothing_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      horizon: number,
    ) => {
      calls.push("simple_exponential_smoothing_forecast_series");
      return forecast(horizon, 80);
    },
    holt_forecast_options_series: (
      _ts: unknown,
      _vals: unknown,
      horizon: number,
      _damped: boolean,
      _transform: string,
      _lambda: number,
      _scale: string,
      _detrend: boolean,
      _deseasonalise: boolean,
      _period: number,
    ) => {
      calls.push("holt_forecast_options_series");
      return forecast(horizon, 70);
    },
    holt_winters_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      _period: number,
      horizon: number,
      model: string,
    ) => {
      calls.push(`holt_winters_forecast_series:${model}`);
      return forecast(horizon, model === "additive" ? 100 : 200);
    },
    ar_forecast_series: (_ts: unknown, _vals: unknown, order: number, horizon: number) => {
      calls.push(`ar_forecast_series:${order}`);
      return forecast(horizon, 90);
    },
    theta_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      _period: number,
      horizon: number,
      _deseasonalize: boolean,
    ) => {
      calls.push("theta_forecast_series");
      return forecast(horizon, 60);
    },
    ets_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      _period: number,
      horizon: number,
      _criterion: string,
      _alpha: number,
    ) => {
      calls.push("ets_forecast_series");
      // [forecasts, lower, upper, selected, aic, bic] -- no metrics.
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 50),
        ...Array.from({ length: horizon }, () => 40),
        ...Array.from({ length: horizon }, () => 60),
        4,
        10,
        11,
      ]);
    },
    arima_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      p: number,
      d: number,
      q: number,
      bigP: number,
      bigD: number,
      bigQ: number,
      period: number,
      horizon: number,
      _criterion: string,
      _maxOrder: number,
      _exog: unknown,
      _futureExog: unknown,
      _nExog: number,
      _alpha: number,
    ) => {
      calls.push(`arima_forecast_series:${p},${d},${q},${bigP},${bigD},${bigQ},${period}`);
      // [forecasts, mae, rmse, mape, aic, bic, p, q, P, Q].
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 40),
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
    ar_exog_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      order: number,
      horizon: number,
      _exog: unknown,
      _nExog: number,
      _futureExog: unknown,
      _alpha: number,
    ) => {
      calls.push(`ar_exog_forecast_series:${order}`);
      return forecast(horizon, 30);
    },
    ar_direct_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      order: number,
      horizon: number,
      _exog: unknown,
      _nExog: number,
      _futureExog: unknown,
      _alpha: number,
    ) => {
      calls.push(`ar_direct_forecast_series:${order}`);
      return forecast(horizon, 20);
    },
    unobserved_components_forecast_series: (
      _ts: unknown,
      _vals: unknown,
      _model: string,
      _seasonalPeriod: number,
      _cycle: boolean,
      _arOrder: number,
      horizon: number,
      _alpha: number,
    ) => {
      calls.push("unobserved_components_forecast_series");
      // [forecasts, lower, upper, loglik, aic, bic, parameters...]
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 10),
        ...Array.from({ length: horizon }, () => 5),
        ...Array.from({ length: horizon }, () => 15),
        0,
        1,
        2,
        0.5,
        0.5,
      ]);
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

  it("cleanSeries orders through sort_series on the original rows and uses its result", () => {
    // Regression: cleanSeries used to call sort_series on the already
    // JS-sorted axis and discard (`void`) its result, doing the real
    // ordering in JS. It must now feed the original row order to
    // sort_series and build the cleaned columns from its output.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const originalSort = stub.sort_series as (
      ts: readonly bigint[],
      vals: readonly number[],
      dir: string,
    ) => Float64Array;
    const seenAxes: bigint[][] = [];
    stub.sort_series = (ts: readonly bigint[], vals: readonly number[], dir: string) => {
      seenAxes.push([...ts]);
      return originalSort(ts, vals, dir);
    };
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n2000,20\n1000,10\n2000,40\n3000,30\n",
    );
    const clean = cleanSeries(wasm, parsed);
    // First sort call receives the original (unsorted) row order.
    expect(seenAxes[0]).toEqual([2000n, 1000n, 2000n, 3000n]);
    expect([...clean.values]).toEqual([10, 30, 30]);
  });

  it("cleanSeries rejects a sort_series result that disagrees with the stable-sorted axis", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.sort_series = () => Float64Array.from([999, 999, 999, 999]);
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n2000,20\n1000,10\n2000,40\n3000,30\n",
    );
    expect(() => cleanSeries(wasm, parsed)).toThrow(/stable-sorted axis/);
  });

  it("cleanSeries verification is element-for-element, not length-only", () => {
    // Regression: verification only compared lengths, so a permuted/
    // altered sort of the cleaned axis passed. A same-length but
    // wrong-valued verification sort must now fail cleaning.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const originalSort = stub.sort_series as (
      ts: readonly bigint[],
      vals: readonly number[],
      dir: string,
    ) => Float64Array;
    stub.sort_series = (ts: readonly bigint[], vals: readonly number[], dir: string) => {
      const strictlyIncreasing = ts.every(
        (t, i) => i === 0 || t > (ts[i - 1] as bigint),
      );
      // The final verification call sorts the already-clean axis:
      // lie with same-length wrong values.
      if (strictlyIncreasing && ts.length > 0 && vals.length === ts.length && ts.length === 3) {
        return Float64Array.from(vals.map(() => 999));
      }
      return originalSort(ts, vals, dir);
    };
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n2000,20\n1000,10\n2000,40\n3000,30\n",
    );
    expect(() => cleanSeries(wasm, parsed)).toThrow(/verification/);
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

  it("reports every distinct missing-fill method across columns, not just the last column's", () => {
    // Regression: missingFilledBy was overwritten per column, so a
    // multi-column CSV filled by different methods (primary via
    // interpolation, another via zero-fill for a leading run)
    // reported only the last column's method in the badge.
    const { wasm } = stubWasm();
    const parsed = parseDroppedCsv(
      "timestamp_ms,a,b\n0,10,\n1000,,20\n2000,30,30\n3000,40,40\n",
    );
    const clean = cleanSeries(wasm, parsed);
    // a interpolates its interior hole; b zero-fills its leading hole.
    expect([...clean.values]).toEqual([10, 20, 30, 40]);
    expect([...(clean.extraColumns[0]?.values ?? [])]).toEqual([0, 20, 30, 40]);
    expect(clean.missingFilledBy).toBe(
      "interpolate_series(linear), impute_series(zero_fill)",
    );
    expect(clean.missingCount).toBe(2);

    // The same method used by several columns is listed once.
    const both = cleanSeries(
      wasm,
      parseDroppedCsv("timestamp_ms,a,b\n0,10,100\n1000,,\n2000,30,300\n3000,40,400\n"),
    );
    expect(both.missingFilledBy).toBe("interpolate_series(linear)");
    expect(both.missingCount).toBe(2);
  });

  it("refuses an all-missing column instead of fabricating a zero series", () => {
    // Regression (real WASM): fillMissing fell back to zero_fill
    // for ANY interpolation failure, including [ALL_MISSING], so
    // an all-NA sole column became [0,0,0,0] and was analysed /
    // forecast / scored as a real constant-zero series. A column
    // with no finite observed sample must throw instead; zero-fill
    // stays only for holes around observed data.
    const { wasm, calls } = stubWasm();
    const parsed = parseDroppedCsv("timestamp_ms,value\n0,NA\n1000,\n2000,NaN\n3000,NA\n");
    expect(() => cleanSeries(wasm, parsed)).toThrow(/no finite observed sample/);
    expect(() => cleanSeries(wasm, parsed)).toThrow(/primary column/);
    expect(calls).not.toContain("impute_series");
    expect(calls).not.toContain("interpolate_series");

    // The same holds per-column in a multi-column file, naming it.
    const multi = parseDroppedCsv(
      "timestamp_ms,a,b\n0,10,NA\n1000,20,\n2000,30,NA\n3000,40,NaN\n",
    );
    expect(() => cleanSeries(wasm, multi)).toThrow(/column "b".*no finite observed sample/);

    // A single observed sample is enough for the documented
    // leading/trailing zero-fill fallback to remain available.
    const sparse = cleanSeries(
      wasm,
      parseDroppedCsv("timestamp_ms,value\n0,\n1000,9\n2000,\n"),
    );
    expect([...sparse.values]).toEqual([0, 9, 0]);
    expect(sparse.missingCount).toBe(2);
  });

  it("passes last+1 as the exclusive upsample grid end so the endpoint is included", () => {
    // Regression (real WASM): the upsample grids are half-open
    // (`grid_start + k*step < grid_end`), so passing `last` dropped
    // the final point — a 3-point daily series upsampled to only
    // 2 points and the UI counts were off by one.
    expect(exclusiveEndAfterMs(172800000n)).toBe(172800001n);
    expect(exclusiveEndAfterMs(0n)).toBe(1n);
    expect(exclusiveEndAfterMs(-1000n)).toBe(-999n);
    // i64-max guard: no representable last+1, clamp instead of
    // overflowing the bigint->i64 conversion.
    const i64Max = 2n ** 63n - 1n;
    expect(exclusiveEndAfterMs(i64Max)).toBe(i64Max);
    expect(exclusiveEndAfterMs(i64Max - 1n)).toBe(i64Max);

    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seenEnds: bigint[] = [];
    const halfOpenGrid = (
      _ts: readonly bigint[],
      vals: readonly number[],
      first: bigint,
      end: bigint,
      step: bigint,
    ) => {
      seenEnds.push(end);
      const out: number[] = [];
      for (let t = first, k = 0; t < end; t += step, k += 1) {
        out.push(vals[k] as number);
        if (k > 100) break;
      }
      return Float64Array.from(out);
    };
    stub.upsample_series_linear = halfOpenGrid;
    stub.upsample_series = halfOpenGrid;
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(
        "timestamp_ms,value\n0,10\n86400000,20\n172800000,30\n",
      ),
    );
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "holt",
    });
    expect(seenEnds).toEqual([172800001n, 172800001n]);
    expect(bundle.upsampledLinear).toEqual({ status: "ok", value: [10, 20, 30] });
    expect(bundle.upsampledNearest).toEqual({ status: "ok", value: [10, 20, 30] });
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
    // Domain: lag <= floor(n/2) - ntrend - 1, capped at 4.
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
    // The deterministic columns of the regression shrink the domain:
    // ct at n=8 allows lag 1 (not the "c" cap 2), ctt allows 0, and
    // "n" (no deterministic terms) allows one more than "c": 2, not 3,
    // because lag 3 would leave observations == parameters (see the
    // observation-requirement test below).
    expect(adfLagForLength(8, "ct")).toBe(1);
    expect(adfLagForLength(8, "ctt")).toBe(0);
    expect(adfLagForLength(8, "n")).toBe(2);
    expect(adfLagForLength(468, "ct")).toBe(4);
    expect(() => adfLagForLength(5, "ct")).toThrow(/at least 6 samples/);
    expect(() => adfLagForLength(7, "ctt")).toThrow(/at least 8 samples/);
    expect(() => adfLagForLength(1, "n")).toThrow(/at least 3 samples/);
    // The preferred-lag cap applies only to the default helper; the full
    // domain stays available so explicit user lags are not capped at 4.
    expect(adfMaxLagForLength(8)).toBe(2);
    expect(adfMaxLagForLength(12)).toBe(4);
    expect(adfMaxLagForLength(468)).toBe(232);
    expect(adfMaxLagForLength(468, "ct")).toBe(231);
    expect(() => adfMaxLagForLength(3)).toThrow(/at least 4 samples/);
  });

  it("adfMaxLagForLength also respects the regression's observation requirement", () => {
    // Regression: the statsmodels n/2 domain and the observation
    // requirement (n - lag - 1 > lag + 1 + ntrend) coincide for ntrend > 0
    // but not for regression "n" on even n. At n=4 the domain allowed lag 1,
    // which leaves observations == parameters (2 == 2) and the real export
    // throws [INSUFFICIENT_OBSERVATIONS]; lag 0 is valid.
    expect(adfMaxLagForLength(4, "n")).toBe(0);
    expect(adfLagForLength(4, "n")).toBe(0);
    // Odd n keeps the domain bound: n=5, lag 1 leaves 3 observations
    // against 2 parameters.
    expect(adfMaxLagForLength(5, "n")).toBe(1);
    // The other regressions are unchanged at these sizes.
    expect(adfMaxLagForLength(4)).toBe(0);
    expect(adfMaxLagForLength(8, "ct")).toBe(1);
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

  it("featureMaxLagForLength caps mutual_info at the WASM pair-visit budget (both edges)", () => {
    // Budget (src/limits.rs): rows^2 * lags <= 40,000,000 with
    // rows = n - lags. At full width (12) the largest affordable
    // rows is 1825 (1825^2*12 = 39,967,500), so n=1837 fits at
    // width 12 and n=1838 must shrink to 11 — the old uncapped
    // formula returned 12 for both, guaranteeing [TOO_MUCH_WORK]
    // for every n >= 1838 (at the old auto threshold n=2000 it
    // needed 47,425,728 visits).
    expect(MAX_MUTUAL_INFO_PAIR_VISITS).toBe(40_000_000);
    expect(mutualInfoPairVisits(1837, 12)).toBe(39_967_500);
    expect(mutualInfoPairVisits(1837, 12)).toBeLessThanOrEqual(
      MAX_MUTUAL_INFO_PAIR_VISITS,
    );
    expect(mutualInfoPairVisits(1838, 12)).toBeGreaterThan(
      MAX_MUTUAL_INFO_PAIR_VISITS,
    );
    expect(featureMaxLagForLength(1837, "mutual_info")).toBe(MAX_FEATURE_LAG);
    expect(featureMaxLagForLength(1838, "mutual_info")).toBe(11);
    // The old auto threshold: width shrinks (2000 -> 10 lags,
    // 1990^2*10 = 39,601,000) instead of a guaranteed failure.
    expect(mutualInfoPairVisits(2000, 10)).toBeLessThanOrEqual(
      MAX_MUTUAL_INFO_PAIR_VISITS,
    );
    expect(featureMaxLagForLength(2000, "mutual_info")).toBe(10);
    // Non-mutual-info methods have no pair budget: width stays 12.
    expect(featureMaxLagForLength(2000, "pearson")).toBe(12);
    // Largest n affordable even at width 1: rows 6324
    // (6324^2 = 39,992,976 <= budget), so n=6325 fits at width 1
    // and n=6326 has no valid width at all.
    expect(featureMaxLagForLength(6325, "mutual_info")).toBe(1);
    expect(mutualInfoPairVisits(6325, 1)).toBeLessThanOrEqual(
      MAX_MUTUAL_INFO_PAIR_VISITS,
    );
    expect(mutualInfoPairVisits(6326, 1)).toBeGreaterThan(
      MAX_MUTUAL_INFO_PAIR_VISITS,
    );
    expect(() => featureMaxLagForLength(6326, "mutual_info")).toThrow(/work budget/);
    // The chosen width fits the budget at every sampled length.
    for (const n of [16, 100, 1837, 1838, 2000, 5000, 6325]) {
      const width = featureMaxLagForLength(n, "mutual_info");
      expect(
        mutualInfoPairVisits(n, width),
        `n=${n} width=${width}`,
      ).toBeLessThanOrEqual(MAX_MUTUAL_INFO_PAIR_VISITS);
    }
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

  it("runFeatureRanking shrinks maxLag on [TOO_MUCH_WORK] instead of failing", () => {
    // Defence in depth behind the budget cap in
    // featureMaxLagForLength: if the WASM budget ever rejects the
    // chosen width, a narrower matrix (fewer pair visits) is tried
    // and the width actually used is returned — a mutual_info
    // ranking must not fail outright at a width a smaller matrix
    // would have satisfied. A non-shrinkable error still propagates.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.feature_selection_series = (
      _f: unknown,
      _t: unknown,
      nFeatures: number,
    ) => {
      if (nFeatures > 3) {
        throw new Error(
          "[TOO_MUCH_WORK] too much work for feature_selection_series (mutual_info)",
        );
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
      Array.from({ length: 20 }, (_, i) => 100 + i + (i % 4)),
    );
    const ranking = runFeatureRanking(wasm, timestamps, values, "mutual_info");
    expect(ranking.maxLag).toBe(3);
    expect(ranking.rows).toHaveLength(3);
    // And at width 1 the budget error propagates (nothing narrower).
    stub.feature_selection_series = () => {
      throw new Error("[TOO_MUCH_WORK] too much work");
    };
    expect(() => runFeatureRanking(wasm, timestamps, values, "mutual_info")).toThrow(
      /TOO_MUCH_WORK/,
    );
  });

  it("runMultiFeatureSelection ranks the other entries against the chosen main column", () => {
    // Ticket shape: temperature main, wind r=0.8, humidity r=-1.
    const { wasm, calls } = stubWasm();
    const csv = [
      "timestamp_ms,temperature,wind,humidity",
      "1705276800000,10,10,50",
      "1705280400000,20,30,40",
      "1705284000000,30,20,30",
      "1705287600000,40,50,20",
      "1705291200000,50,40,10",
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csv));
    const selection = runMultiFeatureSelection(wasm, clean, "pearson", {
      includeCalendarSines: false,
    });
    expect(selection.targetName).toBe("temperature");
    expect(selection.zone).toBeNull();
    // Sines off: no per-period date view to report.
    expect(selection.calendarCandidates).toEqual([]);
    expect(selection.rows.map((row) => row.name)).toEqual(["humidity", "wind"]);
    expect(selection.rows[0]?.score).toBeCloseTo(-1, 12);
    expect(selection.rows[1]?.score).toBeCloseTo(0.8, 12);
    expect(selection.rows[0]?.kind).toBe("column");
    // Best correlate per column over the same matrix.
    expect(selection.bestPerTarget.map((row) => row.bestName)).toEqual([
      "humidity",
      "temperature",
      "temperature",
    ]);
    expect(calls).toContain("multi_series_feature_selection_series:3:0:pearson");
  });

  it("runMultiFeatureSelection ranks calendar sines alongside the columns and excludes constant ones", () => {
    const { wasm, calls } = stubWasm();
    const csv = [
      "timestamp_ms,temperature,wind,humidity",
      "1705276800000,10,10,50",
      "1705280400000,20,30,40",
      "1705284000000,30,20,30",
      "1705287600000,40,50,20",
      "1705291200000,50,40,10",
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csv));
    const selection = runMultiFeatureSelection(wasm, clean, "pearson", {
      sineZone: "America/New_York",
    });
    expect(selection.zone).toBe("America/New_York");
    expect(calls).toContain("calendar_sine_series:day:America/New_York");
    // The stub's week sine is constant: excluded with the reason,
    // while day/month/year sines rank as calendar candidates.
    expect(selection.excluded.map((entry) => entry.name)).toEqual([
      "date (week sine)",
    ]);
    const sineRows = selection.rows.filter((row) => row.kind === "calendar");
    expect(sineRows.map((row) => row.period)).toEqual(["day", "month", "year"]);
    expect(selection.rows[0]?.name).toBe("humidity");
    expect(selection.rows[selection.rows.length - 1]?.name).toBe("wind");
    // Every period of the day/week/month/year set is accounted for:
    // ranked ones keep their place, the constant week sine stays
    // listed with its reason instead of vanishing from the date view.
    expect(
      selection.calendarCandidates.map((candidate) => [
        candidate.period,
        candidate.status,
      ]),
    ).toEqual([
      ["day", "ranked"],
      ["week", "excluded"],
      ["month", "ranked"],
      ["year", "ranked"],
    ]);
    expect(selection.calendarCandidates[1]?.reason).toMatch(/constant week sine/);
    expect(selection.calendarCandidates[0]?.rank).toBeGreaterThan(0);
    expect(selection.calendarCandidates[0]?.score).toBe(
      sineRows.find((row) => row.period === "day")?.score,
    );
    // A constant candidate column is excluded the same way.
    const constantCsv = [
      "timestamp_ms,temperature,wind,humidity",
      "1705276800000,10,10,7",
      "1705280400000,20,30,7",
      "1705284000000,30,20,7",
      "1705287600000,40,50,7",
      "1705291200000,50,40,7",
    ].join("\n");
    const constantClean = cleanSeries(wasm, parseDroppedCsv(constantCsv));
    const constantSelection = runMultiFeatureSelection(
      wasm,
      constantClean,
      "pearson",
      { includeCalendarSines: false },
    );
    expect(constantSelection.excluded.map((entry) => entry.name)).toEqual([
      "humidity",
    ]);
    expect(constantSelection.rows.map((row) => row.name)).toEqual(["wind"]);
    expect(constantSelection.bestPerTarget[2]?.bestName).toBeNull();
    expect(constantSelection.bestPerTarget[2]?.note).toMatch(/constant target/);
  });

  it("runMultiFeatureSelection can make the day sine the best correlate, not only year and week", () => {
    const { wasm } = stubWasm();
    // Sub-daily axis: the day sine varies, and a target following the
    // stub's day pattern makes it the top-ranked entry. Previously the
    // bundled monthly dataset (midnight samples) only ever surfaced the
    // week/year sines because the day sine was constant there.
    const lines = ["timestamp_ms,temperature"];
    for (let i = 0; i < 24; i += 1) {
      const value = Math.sin(Math.PI * ((i % 24) / 24));
      lines.push(`${1_705_276_800_000 + i * 3_600_000},${value}`);
    }
    const clean = cleanSeries(wasm, parseDroppedCsv(lines.join("\n")));
    const selection = runMultiFeatureSelection(wasm, clean, "pearson");
    expect(selection.rows[0]?.name).toBe("date (day sine)");
    expect(selection.rows[0]?.period).toBe("day");
    expect(selection.bestPerTarget[0]?.bestPeriod).toBe("day");
    expect(
      selection.calendarCandidates
        .filter((candidate) => candidate.status === "ranked")
        .map((candidate) => candidate.period),
    ).toEqual(["day", "month", "year"]);
  });

  it("runMultiFeatureSelection rejects a constant target and a candidate-free selection", () => {
    const { wasm } = stubWasm();
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(
        "timestamp_ms,a,b\n0,7,1\n3600000,7,2\n7200000,7,3\n10800000,7,4\n",
      ),
    );
    expect(() =>
      runMultiFeatureSelection(wasm, clean, "pearson", {
        includeCalendarSines: false,
      }),
    ).toThrow(/target column "a" is constant/);
    // Single value column with sines off: nothing to correlate.
    const single = cleanSeries(
      wasm,
      parseDroppedCsv("timestamp_ms,a\n0,1\n3600000,2\n7200000,3\n10800000,4\n"),
    );
    expect(() =>
      runMultiFeatureSelection(wasm, single, "pearson", {
        includeCalendarSines: false,
      }),
    ).toThrow(/no candidate entry/);
    // ...but with the sines on, the date candidates remain.
    const withSines = runMultiFeatureSelection(wasm, single, "pearson");
    expect(withSines.rows.length).toBeGreaterThan(0);
    expect(withSines.rows.every((row) => row.kind === "calendar")).toBe(true);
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

  it("runAnalysisBundle does not turn the fallback period into an ARIMA season", () => {
    // A perfectly linear series has no detectable season, so estimatePeriod
    // returns null. ARIMA must then take its non-seasonal (1,1,1) form even
    // though the bundle's period-requiring sections still receive the
    // labelled fallback. Regression: the bundle used to pass the fallback as
    // if it were detected, making the non-seasonal ARIMA branch unreachable.
    const { wasm, calls } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 60 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Array.from({ length: 60 }, (_, i) => 10 + 0.5 * i);
    const csvText = [
      "timestamp_ms,value",
      ...Array.from(timestamps, (ts, i) => `${ts},${values[i]}`),
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csvText));
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "arima",
    });
    expect(bundle.period).toBeNull();
    expect(calls).toContain("arima_forecast_series:1,1,1,0,0,0,0");
    expect(
      calls.some((call) => call.startsWith("arima_forecast_series:0,1,1,0,1,1,")),
    ).toBe(false);
  });

  it("runAnalysisBundle hands the selected exog context, horizon and interval request to AR-exog", () => {
    const { wasm } = stubWasm();
    const seen: {
      exog: number;
      nExog: number;
      future: number;
      alpha: number;
    }[] = [];
    const stub = wasm as unknown as Record<string, unknown>;
    stub.ar_exog_forecast_series = (
      _ts: unknown,
      _vals: unknown,
      _order: number,
      horizon: number,
      exog: readonly number[],
      nExog: number,
      futureExog: readonly number[],
      alpha: number,
    ) => {
      seen.push({
        exog: exog.length,
        nExog,
        future: futureExog.length,
        alpha,
      });
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 1),
        1,
        2,
        3,
      ]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 60 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from(Array.from({ length: 60 }, (_, i) => 10 + (i % 7)));
    const csvText = [
      "timestamp_ms,value",
      ...Array.from(timestamps, (ts, i) => `${ts},${values[i]}`),
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csvText));
    const n = clean.values.length;
    const trainCount = forecastTrainCount(n);
    const testLength = n - trainCount;
    const horizon = 9;
    const nExog = 2;
    const exog = Float64Array.from({ length: n * nExog }, (_, i) => (i % 5) - 2);
    const futureExog = Float64Array.from(
      { length: horizon * nExog },
      (_, i) => (i % 3) - 1,
    );
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "ar-exog",
      horizon,
      exogContext: { exog, futureExog, nExog },
      intervals: true,
    });
    expect(bundle.forecast.status).toBe("ok");
    // Two fits: the held-out origin (test + horizon steps) and the
    // full-series refit (exactly the horizon).
    expect(seen.length).toBe(2);
    expect(seen.every((call) => call.nExog === nExog)).toBe(true);
    expect(seen.map((call) => call.future).sort((a, b) => a - b)).toEqual(
      [horizon * nExog, (testLength + horizon) * nExog].sort((a, b) => a - b),
    );
    expect(seen.every((call) => call.exog % nExog === 0)).toBe(true);
    // Intervals were really requested from the export.
    expect(seen.every((call) => call.alpha === 0.05)).toBe(true);
  });

  it("runAnalysisBundle reports a blocked exogenous model instead of silently fitting it univariate", () => {
    const { wasm } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 60 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from(Array.from({ length: 60 }, (_, i) => 10 + (i % 7)));
    const csvText = [
      "timestamp_ms,value",
      ...Array.from(timestamps, (ts, i) => `${ts},${values[i]}`),
    ].join("\n");
    const clean = cleanSeries(wasm, parseDroppedCsv(csvText));
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "ar-exog",
      exogBlockedReason: "Future values are required for exogenous column(s): humidity.",
    });
    expect(bundle.forecast.status).toBe("error");
    if (bundle.forecast.status === "error") {
      // The lab reuses this outcome, so the code must survive the boundary
      // instead of a bare reason rendering as a generic [ERROR]/no label.
      expect(bundle.forecast.code).toBe(FUTURE_EXOG_REQUIRED);
      expect(bundle.forecast.message).toContain(`[${FUTURE_EXOG_REQUIRED}]`);
      expect(bundle.forecast.message).toContain("humidity");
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

  it("runAdfTest forwards regression, a capped explicit max lag and autolag", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seen: string[] = [];
    stub.augmented_dickey_fuller_series = (
      _t: unknown,
      _v: unknown,
      lag: number,
      regression: string,
      autolag: string,
    ) => {
      seen.push(`${lag}:${regression}:${autolag}`);
      return Float64Array.from([0, 0.5, -3, -2, -1, lag]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from([3, 5, 4, 7, 6, 8, 9, 11]);
    // n=8 admits lag 2 at most under "c", but only lag 1 under "ct"
    // (two deterministic columns), so an explicit 99 is capped to the
    // regression's own domain, and the regression choice is forwarded.
    expect(
      runAdfTest(wasm, timestamps, values, { maxLag: 99, regression: "ct" }).lag,
    ).toBe(1);
    expect(seen[0]).toBe("1:ct:");
    // A fractional lag is rejected rather than truncated: the export takes
    // a u32, so 1.9 would silently fit lag 1 and 0.5 would silently fall
    // back to the preferred lag 4.
    expect(() => runAdfTest(wasm, timestamps, values, { maxLag: 1.9 })).toThrow(
      /maxLag must be an integer/,
    );
    expect(() => runAdfTest(wasm, timestamps, values, { maxLag: 0.5 })).toThrow(
      /maxLag must be an integer/,
    );
    expect(() => runAdfTest(wasm, timestamps, values, { maxLag: -1 })).toThrow(
      /maxLag must be an integer/,
    );
    // Autolag is one export call; the used lag comes from the flat result.
    expect(runAdfTest(wasm, timestamps, values, { autolag: "AIC" })).toEqual({
      lag: 2,
      values: [0, 0.5, -3, -2, -1, 2],
    });
    expect(seen[1]).toBe("2:c:AIC");
  });

  it("runAdfTest honours an explicit max lag above the preferred lag", () => {
    // Regression: every explicit lag was capped at ADF_PREFERRED_LAG (4),
    // so the showcase's max-lag input silently did nothing above 4 even
    // when the series' domain allowed it (n=100 allows 48 under "c").
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seen: number[] = [];
    stub.augmented_dickey_fuller_series = (
      _t: unknown,
      _v: unknown,
      lag: number,
    ) => {
      seen.push(lag);
      return Float64Array.from([0, 0.5, -3, -2, -1, lag]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 100 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from(
      { length: 100 },
      (_, i) => Math.sin(i) + i / 10,
    );
    expect(runAdfTest(wasm, timestamps, values, { maxLag: 10 }).lag).toBe(10);
    expect(seen).toEqual([10]);
    // Beyond the domain the request is still capped to the largest valid
    // lag (never passed to the export and rejected there).
    expect(runAdfTest(wasm, timestamps, values, { maxLag: 999 }).lag).toBe(48);
    expect(seen[1]).toBe(48);
    // 0 keeps the preferred default rather than the domain maximum.
    expect(runAdfTest(wasm, timestamps, values, { maxLag: 0 }).lag).toBe(4);
    expect(seen[2]).toBe(4);
  });

  it("runAdfTest never requests a lag whose regression has too few observations", () => {
    // Regression (real domain): at n=4 with regression "n" the statsmodels
    // n/2 domain allows lag 1, but lag 1 leaves observations == parameters
    // (2 == 2) and the export throws [INSUFFICIENT_OBSERVATIONS] while lag 0
    // succeeds. The stub enforces the export's own observation rule, so this
    // fails if the requested lag exceeds the real domain again.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seen: number[] = [];
    stub.augmented_dickey_fuller_series = (
      _t: unknown,
      values: readonly number[],
      lag: number,
      regression: string,
    ) => {
      seen.push(lag);
      const ntrend =
        regression === "ct" ? 2 : regression === "ctt" ? 3 : regression === "n" ? 0 : 1;
      if (values.length - lag - 1 <= lag + 1 + ntrend) {
        throw new Error("[INSUFFICIENT_OBSERVATIONS] not enough rows");
      }
      return Float64Array.from([0, 0.5, -3, -2, -1, lag]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 4 }, (_, i) => BigInt(i * 86400000)),
    );
    const values = Float64Array.from([3, 5, 4, 7]);
    const outcome = runAdfTest(wasm, timestamps, values, { regression: "n" });
    expect(outcome.lag).toBe(0);
    expect(seen).toEqual([0]);
    // An explicit request above the real domain is capped to it.
    const explicit = runAdfTest(wasm, timestamps, values, {
      regression: "n",
      maxLag: 1,
    });
    expect(explicit.lag).toBe(0);
    expect(seen).toEqual([0, 0]);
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

  it("runAnalysisBundle falls back to the largest valid ADF lag for a reused failed ADF", () => {
    // Regression (auto+bundle reuse): a reused failed ADF supplied
    // with adfLag null used to force bundle.adfLag null, while the
    // manual path labelled the same failure with the largest valid
    // lag (adfLagForLength). The reuse branch must apply the same
    // fallback instead of honouring that null.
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
    const failedAdf = {
      status: "error",
      message: "[ZERO_VARIANCE] series is constant",
      code: "ZERO_VARIANCE",
    } as const;
    const bundle = runAnalysisBundle(
      wasm,
      clean,
      { method: "pearson", model: "holt" },
      { adf: failedAdf, adfLag: null },
    );
    expect(bundle.adf).toBe(failedAdf);
    expect(bundle.adfLag).toBe(adfLagForLength(8)); // 2, not null
    // The reused ADF section is not recomputed.
    expect(
      calls.some((c) => c.startsWith("augmented_dickey_fuller_series")),
    ).toBe(false);
  });

  it("runAnalysisBundle honours a reused ok ADF lag below the largest valid lag", () => {
    // The other half of the contract: when the reused ADF ran ok
    // at a smaller (fallback) lag, that lag — not the largest
    // valid one — is the bundle's adfLag.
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
    const okAdf: { status: "ok"; value: number[] } = {
      status: "ok",
      value: [-1, 0.5, -3, -2, -1],
    };
    const bundle = runAnalysisBundle(
      wasm,
      clean,
      { method: "pearson", model: "holt" },
      { adf: okAdf, adfLag: 1 },
    );
    expect(bundle.adf).toBe(okAdf);
    expect(bundle.adfLag).toBe(1); // supplied lag, not adfLagForLength(8) === 2
    expect(
      calls.some((c) => c.startsWith("augmented_dickey_fuller_series")),
    ).toBe(false);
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

    // The other AR-shaped picker entries share the same fallback: a
    // singular design at the maximum order must shrink, not fail.
    for (const [model, exportName, label] of [
      ["ar-exog", "ar_exog_forecast_series", "AR(1) with exogenous support"],
      ["ar-direct", "ar_direct_forecast_series", "Direct AR(1)"],
    ] as const) {
      const seenVariant: number[] = [];
      stub[exportName] = (_t: unknown, _v: unknown, order: number, horizon: number) => {
        seenVariant.push(order);
        if (order >= 2) throw new Error("[SINGULAR_DESIGN] singular design");
        return Float64Array.from([
          ...Array.from({ length: horizon }, () => 5),
          1,
          2,
          3,
        ]);
      };
      const variant = runForecastModel(
        wasm,
        model,
        timestamps.slice(0, 20),
        values,
        2,
      );
      // Training fit shrinks 3 -> 2 -> 1; the future refit then reuses
      // the fitted order 1.
      expect(seenVariant).toEqual([3, 2, 1, 1]);
      expect(variant.order).toBe(1);
      expect(variant.label).toBe(label);
    }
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

const HOUR_MS = 3_600_000n;

/** Read `site/src/lib/fixtures/weather.csv` into aligned columns. */
function weatherColumn(column: string): {
  timestamps: BigInt64Array;
  values: Float64Array;
} {
  const lines = readFileSync(
    new URL("./fixtures/weather.csv", import.meta.url),
    "utf8",
  )
    .trim()
    .split(/\r?\n/);
  const header = (lines[0] as string).split(",");
  const timeIndex = header.indexOf("time");
  const valueIndex = header.indexOf(column);
  expect(timeIndex).toBeGreaterThanOrEqual(0);
  expect(valueIndex).toBeGreaterThanOrEqual(0);
  const timestamps: bigint[] = [];
  const values: number[] = [];
  for (const line of lines.slice(1)) {
    const cells = line.split(",");
    timestamps.push(BigInt(Date.parse(`${cells[timeIndex] as string}Z`)));
    values.push(Number(cells[valueIndex]));
  }
  return {
    timestamps: BigInt64Array.from(timestamps),
    values: Float64Array.from(values),
  };
}

/** Read the bundled monthly AirPassengers fixture (timestamp_ms,value). */
function airPassengers(): {
  timestamps: BigInt64Array;
  values: Float64Array;
} {
  const lines = readFileSync(
    new URL("../../../verification/fixtures/air_passengers.csv", import.meta.url),
    "utf8",
  )
    .trim()
    .split(/\r?\n/);
  const timestamps: bigint[] = [];
  const values: number[] = [];
  for (const line of lines.slice(1)) {
    const [timestamp, value] = line.split(",");
    timestamps.push(BigInt(timestamp as string));
    values.push(Number(value));
  }
  return {
    timestamps: BigInt64Array.from(timestamps),
    values: Float64Array.from(values),
  };
}

describe("cadence-aware seasonal period estimation", () => {
  it("identifies the 24-hour daily cycle on hourly weather data, not the multi-day FFT leak", () => {
    // Playwright regression: hourly weather reported ~297 (the raw FFT's
    // slow synoptic bin clamped to the training slice), so ETS/ARIMA/
    // Holt-Winters were fed a 297-period season and blew their budgets
    // or degenerated. The daily cadence is the physical fundamental.
    for (const column of [
      "temperature_2m",
      "relative_humidity_2m",
      "wind_speed_10m",
    ]) {
      const { timestamps, values } = weatherColumn(column);
      expect(values.length, column).toBe(744);
      expect(subDailySeasonalPeriod(timestamps), column).toBe(24);
      const wasm = dftStubWasm([]);
      const rawFftPeriod = (
        wasm as unknown as {
          dominant_fft_series: (ts: unknown, vals: unknown) => Float64Array;
        }
      ).dominant_fft_series(timestamps, values)[0] as number;
      // The raw periodogram really does leak past the daily cycle: the
      // regression only means something if the FFT answer differs.
      expect(rawFftPeriod, column).toBeGreaterThan(24);
      expect(
        estimatePeriod(
          wasm,
          timestamps,
          values,
          forecastTrainCount(values.length),
        ),
        column,
      ).toBe(24);
    }
  });

  it("keeps AirPassengers' monthly period 12", () => {
    const { timestamps, values } = airPassengers();
    expect(values.length).toBe(144);
    // Monthly spacing is not sub-daily, so the cadence prior is inert
    // and the detrended FFT's 12 stands.
    expect(subDailySeasonalPeriod(timestamps)).toBeNull();
    expect(
      estimatePeriod(
        dftStubWasm([]),
        timestamps,
        values,
        forecastTrainCount(values.length),
      ),
    ).toBe(12);
  });

  it("selectSubDailyPeriod keeps the fundamental daily cycle over a longer FFT leak", () => {
    const n = 744;
    const values = Float64Array.from(
      Array.from(
        { length: n },
        (_, i) =>
          10 +
          0.02 * i +
          3 * Math.sin((2 * Math.PI * i) / 24) +
          8 * Math.sin((2 * Math.PI * i) / (24 * 12)),
      ),
    );
    expect(selectSubDailyPeriod(detrendByIndex(values, 1), 24, 372)).toBe(24);
  });

  it("selectSubDailyPeriod keeps a genuine weekly cycle when it wins", () => {
    const n = 744;
    const values = Float64Array.from(
      Array.from(
        { length: n },
        (_, i) =>
          10 +
          6 * Math.sin((2 * Math.PI * i) / (24 * 7)) +
          0.5 * Math.sin((2 * Math.PI * i) / 24),
      ),
    );
    expect(selectSubDailyPeriod(detrendByIndex(values, 1), 24, 31)).toBe(168);
  });

  it("selectSubDailyPeriod ranks an exact phase-mean fit first instead of dropping it", () => {
    // Regression: an exact fit (SSE 0) returned null, so with n=336 and a
    // perfectly weekly pattern the shorter daily candidate won over 168.
    const values = Float64Array.from(
      Array.from({ length: 336 }, (_, i) => i % 168),
    );
    expect(selectSubDailyPeriod(values, 24, 300)).toBe(168);
  });

  it("selectSubDailyPeriod never truncates a cadence candidate above the ceiling", () => {
    // 15-minute cadence: daily 96, weekly 672. MAX_SEASONAL_PERIOD is
    // 366, so the weekly candidate must not win and then be clamped to
    // 366 -- a non-harmonic of the 96-step day.
    const values = Float64Array.from(
      Array.from({ length: 15 * 96 * 4 }, (_, i) => i % 672),
    );
    const residuals = detrendByIndex(values, 1);
    const selected = selectSubDailyPeriod(residuals, 96, 300);
    expect(selected).not.toBe(366);
    expect(selected).not.toBe(672);
    expect([96, 300]).toContain(selected);
    // With a ceiling that admits the weekly cycle, it wins at its true
    // length (the fit is exact).
    expect(selectSubDailyPeriod(residuals, 96, 300, 672)).toBe(672);
  });

  it("clamps the FFT-unavailable cadence fallback to MAX_SEASONAL_PERIOD", () => {
    // One-minute samples: the daily cadence is 1440 observations, above
    // the documented 366 hard ceiling. The fallback used to return
    // trainCount/2 (1152) instead of clamping like every other path.
    const { wasm } = stubWasm();
    (wasm as unknown as Record<string, unknown>).dominant_fft_series = () => {
      throw new Error("[TOO_MUCH_WORK] dominant FFT input cap exceeded");
    };
    const n = 3000;
    const timestamps = BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i) * 60_000n),
    );
    const values = Float64Array.from(
      Array.from(
        { length: n },
        (_, i) => 5 + 3 * Math.sin((2 * Math.PI * i) / 1440),
      ),
    );
    expect(subDailySeasonalPeriod(timestamps)).toBe(1440);
    expect(
      estimatePeriod(wasm, timestamps, values, forecastTrainCount(n)),
    ).toBe(MAX_SEASONAL_PERIOD);
  });

  it("keeps the daily cadence when the FFT export is unavailable", () => {
    const { wasm } = stubWasm();
    (wasm as unknown as Record<string, unknown>).dominant_fft_series = () => {
      throw new Error("[TOO_MUCH_WORK] dominant FFT input cap exceeded");
    };
    const n = 240;
    const timestamps = BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i) * HOUR_MS),
    );
    const values = Float64Array.from(
      Array.from({ length: n }, (_, i) => 5 + 3 * Math.sin((2 * Math.PI * i) / 24)),
    );
    expect(
      estimatePeriod(wasm, timestamps, values, forecastTrainCount(n)),
    ).toBe(24);
  });

  it("does not apply the daily prior to an irregular sub-daily axis", () => {
    const timestamps: bigint[] = [0n];
    for (let i = 1; i < 100; i += 1) {
      timestamps.push(
        (timestamps[i - 1] as bigint) + (i % 3 === 0 ? 3n * HOUR_MS : HOUR_MS),
      );
    }
    expect(subDailySeasonalPeriod(timestamps)).toBeNull();
  });

  it("feeds the daily period to Holt, Holt-Winters, ETS and ARIMA", () => {
    const { timestamps, values } = weatherColumn("temperature_2m");
    const period = estimatePeriod(
      dftStubWasm([]),
      timestamps,
      values,
      forecastTrainCount(values.length),
    );
    expect(period).toBe(24);
    const { wasm, calls } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seen: Record<string, number> = {};
    stub.holt_forecast_options_series = (
      _ts: unknown,
      _vals: unknown,
      horizon: number,
      damped: boolean,
      _transform: string,
      _lambda: number,
      _scale: string,
      _detrend: boolean,
      deseasonalise: boolean,
      fedPeriod: number,
    ) => {
      seen.holt = fedPeriod;
      seen.holtDamped = damped ? 1 : 0;
      seen.holtDeseasonalise = deseasonalise ? 1 : 0;
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 1),
        1,
        2,
        3,
      ]);
    };
    stub.holt_winters_forecast_series = (
      _ts: unknown,
      _vals: unknown,
      fedPeriod: number,
      horizon: number,
    ) => {
      seen["holt-winters"] = fedPeriod;
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 1),
        1,
        2,
        3,
      ]);
    };
    stub.ets_forecast_series = (
      _ts: unknown,
      _vals: unknown,
      fedPeriod: number,
      horizon: number,
    ) => {
      seen.ets = fedPeriod;
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 1),
        ...Array.from({ length: horizon }, () => 0),
        ...Array.from({ length: horizon }, () => 2),
        0,
        1,
        2,
      ]);
    };
    runForecastModel(wasm, "holt", timestamps, values, period);
    runForecastModel(wasm, "holt-winters-additive", timestamps, values, period);
    runForecastModel(wasm, "ets", timestamps, values, period);
    runForecastModel(wasm, "arima", timestamps, values, period);
    expect(seen.holt).toBe(24);
    expect(seen.holtDamped).toBe(1);
    expect(seen.holtDeseasonalise).toBe(1);
    expect(seen["holt-winters"]).toBe(24);
    expect(seen.ets).toBe(24);
    expect(calls.some((call) => call.endsWith(",24"))).toBe(true);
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
  it("computeMetrics matches hand-computed MAE/RMSE/MAPE/sMAPE", () => {
    const metrics = computeMetrics([100, 200], [110, 190]);
    expect(metrics.mae).toBe(10);
    expect(metrics.rmse).toBe(10);
    expect(metrics.mape).toBeCloseTo(7.5, 10);
    expect(metrics.smape).toBeCloseTo(7.326007326, 9);
    // Zero actual: MAPE is undefined (null) but MAE/RMSE/sMAPE still
    // score — a zero-containing series must not lose its whole held-out
    // score.
    const withZero = computeMetrics([0, 100], [50, 110]);
    expect(withZero.mae).toBe(30);
    expect(withZero.rmse).toBeCloseTo(Math.sqrt(1300), 10);
    expect(withZero.mape).toBeNull();
    expect(withZero.smape).toBeCloseTo(104.761904762, 9);
    // Both sides zero is a zero error, not a division by zero.
    expect(computeMetrics([0], [0]).smape).toBe(0);
  });

  it("classifies constant paths without conflating them with a one-point series", () => {
    expect(isConstantSeries([5, 5, 5])).toBe(true);
    expect(isConstantSeries([5, 6, 5])).toBe(false);
    expect(isConstantSeries([])).toBe(false);
    expect(isConstantForecast([5, 5, 5])).toBe(true);
    // A single step is trivially equal to itself but is not a flat path.
    expect(isConstantForecast([5])).toBe(false);
  });

  it("diagnoses SES-by-design, degenerate ARIMA, MAPE and fallback cases", () => {
    const outcome = (
      overrides: Partial<ForecastOutcome> = {},
    ): ForecastOutcome => ({
      model: "ar",
      label: "AR(1) by OLS",
      forecasts: [1, 2, 3],
      futureForecasts: [4],
      futureRefitOnAllSamples: true,
      sesFitted: null,
      trainMetrics: { mae: 1, rmse: 1, mape: 1 },
      testMetrics: { mae: 1, rmse: 1, mape: 1, smape: 1 },
      horizon: 3,
      trainCount: 6,
      order: 1,
      zeroActualShift: null,
      ...overrides,
    });
    // SES's flat multi-step level is by design, never a warning.
    const ses = forecastDiagnostics(
      outcome({ model: "ses", label: "SES", forecasts: [5, 5, 5] }),
    );
    expect(ses.map((entry) => entry.code)).toContain("SES_CONSTANT_BY_DESIGN");
    expect(ses.find((entry) => entry.code === "SES_CONSTANT_BY_DESIGN")?.severity).toBe(
      "info",
    );
    // A flat ARIMA on varying input is a degenerate fit: warning.
    const arima = forecastDiagnostics(
      outcome({ model: "arima", label: "ARIMA", forecasts: [5, 5, 5] }),
      { values: Float64Array.from([1, 4, 2, 8]) },
    );
    expect(arima.map((entry) => entry.code)).toContain("CONSTANT_ARIMA");
    expect(arima.find((entry) => entry.code === "CONSTANT_ARIMA")?.severity).toBe(
      "warning",
    );
    expect(arima.find((entry) => entry.code === "CONSTANT_ARIMA")?.message).toContain(
      "degenerate",
    );
    // The same flat ARIMA on constant input is explained, not alarmed.
    const constantInput = forecastDiagnostics(
      outcome({ model: "arima", label: "ARIMA", forecasts: [5, 5, 5] }),
      { values: Float64Array.from([7, 7, 7]) },
    );
    expect(constantInput.map((entry) => entry.code)).toContain("CONSTANT_INPUT");
    expect(constantInput.map((entry) => entry.code)).not.toContain(
      "CONSTANT_ARIMA",
    );
    // Only the first `trainCount` samples are the training slice: a
    // constant training slice with a varying held-out tail explains the
    // flat path and must not be reported as a degenerate ARIMA.
    const constantTrainingSlice = forecastDiagnostics(
      outcome({ model: "arima", label: "ARIMA", forecasts: [5, 5, 5], trainCount: 4 }),
      { values: Float64Array.from([7, 7, 7, 7, 100, 200]) },
    );
    expect(constantTrainingSlice.map((entry) => entry.code)).toContain(
      "CONSTANT_INPUT",
    );
    expect(constantTrainingSlice.map((entry) => entry.code)).not.toContain(
      "CONSTANT_ARIMA",
    );
    // Unavailable MAPE is named, with zero-safe alternatives.
    const mape = forecastDiagnostics(
      outcome({ testMetrics: { mae: 1, rmse: 1, mape: null, smape: 2 } }),
    );
    expect(mape.find((entry) => entry.code === "MAPE_UNAVAILABLE")?.message).toContain(
      "sMAPE",
    );
    // A missing held-out score and a training-origin future are surfaced.
    const degraded = forecastDiagnostics(
      outcome({ testMetrics: null, futureRefitOnAllSamples: false }),
    );
    expect(degraded.map((entry) => entry.code)).toEqual(
      expect.arrayContaining(["NO_HELD_OUT_SCORE", "FUTURE_REFIT_FALLBACK"]),
    );
    expect(degraded.find((entry) => entry.code === "NO_HELD_OUT_SCORE")?.severity).toBe(
      "warning",
    );
  });

  it("callForecastWithZeroActualShift reads metrics from the end past interval blocks and trailing values", () => {
    const horizon = 3;
    const train = Float64Array.from([1, 2, 3]);
    // ARIMA-like layout with intervals:
    // [forecasts, lower, upper, mae, rmse, mape, aic, bic, p, q, P, Q].
    const withIntervals = Float64Array.from([
      10, 11, 12,
      -1, -2, -3,
      20, 21, 22,
      5, 6, 7,
      100, 200, 1, 2, 1, 0,
    ]);
    const flat = callForecastWithZeroActualShift(
      () => withIntervals,
      train,
      horizon,
      6,
    );
    expect(flat.forecasts).toEqual([10, 11, 12]);
    // Interval blocks are unpacked alongside the forecasts, not mistaken
    // for metrics or trailing values.
    expect(flat.lower).toEqual([-1, -2, -3]);
    expect(flat.upper).toEqual([20, 21, 22]);
    // The metrics after the upper interval block, never the bounds.
    expect([flat.mae, flat.rmse, flat.mape]).toEqual([5, 6, 7]);
    expect(flat.trailing).toEqual([100, 200, 1, 2, 1, 0]);

    // No intervals: the selected period trails the metrics.
    const plain = callForecastWithZeroActualShift(
      () => Float64Array.from([10, 11, 12, 5, 6, 7, 12]),
      train,
      horizon,
      1,
    );
    expect(plain.lower).toBeNull();
    expect(plain.upper).toBeNull();
    expect([plain.mae, plain.rmse, plain.mape]).toEqual([5, 6, 7]);
    expect(plain.trailing).toEqual([12]);

    // The zero-actual retry shifts the interval bounds back exactly like
    // the forecasts (the additive model is shift-equivariant end to end).
    const shifted = callForecastWithZeroActualShift(
      (values) => {
        if ((values[0] as number) === 0) {
          throw new Error("[ZERO_ACTUAL_VALUE] MAPE is undefined for a zero actual");
        }
        return Float64Array.from([
          10, 11, 12,
          1, 2, 3,
          19, 20, 21,
          5, 6, 7,
        ]);
      },
      Float64Array.from([0, 2, 3]),
      horizon,
    );
    expect(shifted.shiftedBy).toBe(1);
    expect(shifted.forecasts).toEqual([9, 10, 11]);
    expect(shifted.lower).toEqual([0, 1, 2]);
    expect(shifted.upper).toEqual([18, 19, 20]);
    expect(shifted.mape).toBeNull();

    // A layout the card cannot parse is a clear error, not misread metrics.
    expect(() =>
      callForecastWithZeroActualShift(
        () => Float64Array.from([10, 11, 12, 5, 6]),
        train,
        horizon,
      ),
    ).toThrow(/forecast export returned 5 values/);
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

  it("dispatches every FORECAST_MODEL_KEYS entry to its documented export", () => {
    const timestamps = BigInt64Array.from(
      Array.from({ length: 30 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 30 }, (_, i) => 100 + (i % 5)),
    );
    for (const model of FORECAST_MODEL_KEYS) {
      const { wasm, calls } = stubWasm();
      const outcome = runForecastModel(wasm, model, timestamps, values, 2);
      const exportName = FORECAST_MODEL_EXPORTS[model];
      expect(exportName, model).toBeTruthy();
      expect(
        calls.some((call) => call === exportName || call.startsWith(`${exportName}:`)),
        `${model} -> ${exportName}: ${calls.join(", ")}`,
      ).toBe(true);
      expect(outcome.model).toBe(model);
      expect(outcome.label.length).toBeGreaterThan(0);
      expect(outcome.forecasts.every((value) => Number.isFinite(value)), model).toBe(true);
      // ETS and unobserved components carry no shared training metrics.
      const metricless =
        model === "ets" || model === "unobserved-components";
      expect(outcome.trainMetrics === null, model).toBe(metricless);
    }
  });

  it("manual ARIMA never uses the degenerate ARIMA(0,1,1) default", () => {
    // ARIMA(0,1,1) forecasts are constant by construction (the last
    // differenced value plus one MA shock, repeated), which read as a
    // broken flat line. Seasonal data now gets the airline form and
    // non-seasonal data ARIMA(1,1,1).
    const timestamps = BigInt64Array.from(
      Array.from({ length: 60 }, (_, i) => BigInt(i) * 2_678_400_000n),
    );
    const values = Float64Array.from(
      Array.from({ length: 60 }, (_, i) => 100 + i + (i % 12)),
    );
    const seasonal = stubWasm();
    runForecastModel(seasonal.wasm, "arima", timestamps, values, 12);
    expect(seasonal.calls).toContain(
      "arima_forecast_series:0,1,1,0,1,1,12",
    );
    expect(seasonal.calls).not.toContain(
      "arima_forecast_series:0,1,1,0,0,0,12",
    );

    const plain = stubWasm();
    runForecastModel(plain.wasm, "arima", timestamps, values, null);
    expect(plain.calls).toContain("arima_forecast_series:1,1,1,0,0,0,0");
    expect(plain.calls).not.toContain("arima_forecast_series:0,1,1,0,1,1,2");
    // A null period still feeds the labelled plumbing fallback to
    // exports that require a period (only ARIMA treats null as "no season").
    let seasonalNaivePeriod: number | null = null;
    const stub = plain.wasm as unknown as Record<string, unknown>;
    stub.seasonal_naive_forecast_series = (
      _ts: unknown,
      _vals: unknown,
      p: number,
      horizon: number,
    ) => {
      seasonalNaivePeriod = p;
      // [forecasts, mae, rmse, mape] -- the shared metric tail.
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 42),
        1,
        2,
        3,
      ]);
    };
    runForecastModel(plain.wasm, "seasonal-naive", timestamps, values, null);
    expect(seasonalNaivePeriod).toBe(FALLBACK_SEASONAL_PERIOD);

    // Too short for seasonal differencing: explicit non-seasonal form.
    const short = stubWasm();
    runForecastModel(
      short.wasm,
      "arima",
      timestamps.slice(0, 20),
      values.slice(0, 20),
      12,
    );
    expect(short.calls).toContain("arima_forecast_series:1,1,1,0,0,0,12");
    expect(short.calls).not.toContain(
      "arima_forecast_series:0,1,1,0,1,1,12",
    );
  });

  it("ARIMA keeps one seasonal specification across the held-out fit and the future refit", () => {
    // n = 20 → trainCount = 16, and 2*period + 4 = 18 for period 7. The
    // old per-fit-length check chose the non-seasonal form for the
    // training fit (16 <= 18) but the seasonal form for the refit on all
    // 20 samples, silently switching the model between the two charted
    // segments. The decision is now made once from the training slice.
    const timestamps = BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i) * 2_678_400_000n),
    );
    const values = Float64Array.from(
      Array.from({ length: 20 }, (_, i) => 100 + i + (i % 7)),
    );
    const { wasm, calls } = stubWasm();
    runForecastModel(wasm, "arima", timestamps, values, 7);
    const arimaCalls = calls.filter((call) =>
      call.startsWith("arima_forecast_series:"),
    );
    expect(arimaCalls).toHaveLength(2);
    expect(new Set(arimaCalls).size).toBe(1);
    expect(arimaCalls[0]).toBe("arima_forecast_series:1,1,1,0,0,0,7");
  });

  it("runForecastModel recovers forecasts and scores for zero-containing series (shift retry)", () => {
    // Regression (real WASM): every forecast export fails the WHOLE
    // call with [ZERO_ACTUAL_VALUE] when a zero actual sits in the
    // training metric window (bundled sunspots), so no model produced
    // a forecast or a score. Additive models are shift-equivariant:
    // fit on values+offset, shift forecasts back, keep MAE/RMSE,
    // report training MAPE as unavailable (null).
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const flat = (horizon: number, fill: number) =>
      Float64Array.from([...Array.from({ length: horizon }, () => fill), 1, 2, 3]);
    const rejectZeros = (vals: readonly number[], horizon: number, fill: number) => {
      if ([...vals].some((v) => v === 0)) {
        throw new Error("[ZERO_ACTUAL_VALUE] zero actual value at index 3: MAPE is undefined for a zero actual");
      }
      return flat(horizon, fill);
    };
    stub.simple_exponential_smoothing_forecast_series = (
      _t: unknown,
      vals: readonly number[],
      horizon: number,
    ) => rejectZeros(vals, horizon, 80);
    stub.holt_forecast_options_series = (
      _t: unknown,
      vals: readonly number[],
      horizon: number,
    ) => rejectZeros(vals, horizon, 70);
    stub.holt_winters_forecast_series = (
      _t: unknown,
      vals: readonly number[],
      _p: number,
      horizon: number,
      model: string,
    ) => {
      if (model === "multiplicative" && [...vals].some((v) => v <= 0)) {
        throw new Error("[NON_POSITIVE_VALUE] non-positive value at index 3: multiplicative seasonality requires strictly positive values");
      }
      return rejectZeros(vals, horizon, 100);
    };

    const timestamps = BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
    );
    // Zero in the training window (index 3) and in the held-out tail
    // (index 18): training MAPE and held-out MAPE are both undefined,
    // but forecasts + MAE/RMSE scores must still be produced.
    const values = Float64Array.from(
      Array.from({ length: 20 }, (_, i) => (i === 3 || i === 18 ? 0 : 100 + i)),
    );
    for (const model of ["ses", "holt", "holt-winters-additive"] as const) {
      const outcome = runForecastModel(wasm, model, timestamps, values, 2);
      expect(outcome.zeroActualShift, model).toBe(1); // offset = 1 - min(0)
      expect(outcome.trainMetrics?.mape, model).toBeNull();
      expect(Number.isFinite(outcome.trainMetrics?.mae), model).toBe(true);
      expect(Number.isFinite(outcome.trainMetrics?.rmse), model).toBe(true);
      expect(outcome.forecasts.every((v) => Number.isFinite(v)), model).toBe(true);
      expect(outcome.testMetrics, model).not.toBeNull();
      expect(outcome.testMetrics?.mape, model).toBeNull(); // zero at index 18
      expect(Number.isFinite(outcome.testMetrics?.mae ?? Number.NaN), model).toBe(true);
    }
    // SES stub fill is 80 on the shifted series -> 79 after shifting back.
    const ses = runForecastModel(wasm, "ses", timestamps, values, 2);
    expect(ses.forecasts).toEqual([79, 79, 79, 79]);
    // Holt-Winters multiplicative legitimately requires strictly
    // positive values: no shift can recover it, the coded error stands.
    expect(() =>
      runForecastModel(wasm, "holt-winters-multiplicative", timestamps, values, 2),
    ).toThrow(/NON_POSITIVE_VALUE/);
  });

  it("runForecastModel keeps the raw path (no shift, real MAPE) when no zero actual is present", () => {
    const { wasm } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 20 }, (_, i) => 100 + i),
    );
    const outcome = runForecastModel(wasm, "ses", timestamps, values, 2);
    expect(outcome.zeroActualShift).toBeNull();
    expect(outcome.trainMetrics).toEqual({ mae: 1, rmse: 2, mape: 3 });
    expect(outcome.testMetrics?.mape).not.toBeNull();
  });

  it("runAnalysisBundle trials calendar zones so a DST axis succeeds in its own zone", () => {
    // Regression (real WASM, bundled NY fixture): the bundle hardcoded
    // UTC, where the NY business-day axis is [IRREGULAR_FREQUENCY] —
    // its headline calendar sections all errored. Zones are now
    // trialled (UTC first) and the successful zone is reported.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.infer_frequency_series = (_t: unknown, zone: string) => {
      if (zone === "UTC") throw new Error("[IRREGULAR_FREQUENCY] irregular frequency in UTC");
      if (zone === "America/New_York") return "B";
      throw new Error("[IRREGULAR_FREQUENCY] irregular frequency");
    };
    stub.has_regular_grid_series = (_t: unknown, zone: string) => {
      if (zone === "UTC") return false;
      return zone === "America/New_York";
    };
    stub.resample_onto_inferred_grid_series = (
      _t: unknown,
      vals: readonly number[],
      zone: string,
    ) => {
      if (zone !== "America/New_York") {
        throw new Error("[IRREGULAR_FREQUENCY] irregular frequency");
      }
      return Float64Array.from(vals);
    };
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(
        [
          "timestamp_ms,value",
          "1709787600000,3",
          "1709874000000,5",
          "1710129600000,4",
          "1710216000000,7",
          "1710302400000,6",
          "1710388800000,8",
          "1710475200000,9",
          "1710734400000,11",
        ].join("\n"),
      ),
    );
    const bundle = runAnalysisBundle(wasm, clean, { method: "pearson", model: "holt" });
    expect(bundle.frequency).toEqual({ status: "ok", value: "B" });
    expect(bundle.frequencyZone).toBe("America/New_York");
    expect(bundle.regularGrid).toEqual({ status: "ok", value: true });
    expect(bundle.regularGridZone).toBe("America/New_York");
    expect(bundle.inferredGridResample.status).toBe("ok");
    expect(bundle.inferredGridZone).toBe("America/New_York");
  });

  it("detectCalendarZone mirrors the bundle's regularGridZone ?? frequencyZone ?? UTC", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const timestamps = BigInt64Array.from([0n, 1000n, 2000n]);
    stub.has_regular_grid_series = (_t: unknown, zone: string) =>
      zone === "America/New_York";
    stub.infer_frequency_series = (_t: unknown, zone: string) => {
      if (zone === "UTC") throw new Error("[IRREGULAR_FREQUENCY]");
      return "H";
    };
    // The regular-grid zone wins, exactly like bundle.regularGridZone.
    expect(detectCalendarZone(wasm, timestamps)).toBe("America/New_York");
    // A grid that is regular nowhere still reports its first zone (UTC),
    // which the bundle's `regularGridZone ?? frequencyZone` also prefers.
    stub.has_regular_grid_series = () => false;
    expect(detectCalendarZone(wasm, timestamps)).toBe("UTC");
    // If the grid probe fails in every zone, the frequency zone is used.
    stub.has_regular_grid_series = () => {
      throw new Error("grid unavailable");
    };
    expect(detectCalendarZone(wasm, timestamps)).toBe("America/New_York");
    // Both probes failing falls back to UTC, never to a later trial zone.
    stub.infer_frequency_series = () => {
      throw new Error("[IRREGULAR_FREQUENCY]");
    };
    expect(detectCalendarZone(wasm, timestamps)).toBe("UTC");
  });

  it("futureForecastHorizon extends past the end (20% of n, at least 1, capped)", () => {
    expect(futureForecastHorizon(5)).toBe(1);
    expect(futureForecastHorizon(20)).toBe(4);
    expect(futureForecastHorizon(144)).toBe(29);
    expect(futureForecastHorizon(1000)).toBe(200);
    expect(futureForecastHorizon(100_000)).toBe(MAX_FUTURE_FORECAST_STEPS);
  });

  it("extrapolatedFutureTimestamps continues the axis at the median gap", () => {
    const daily = [0n, 86_400_000n, 172_800_000n];
    expect(extrapolatedFutureTimestamps(daily, 3)).toEqual([
      259_200_000n,
      345_600_000n,
      432_000_000n,
    ]);
    // Irregular axis: gaps 1000/10000/1000 -> median 1000 is the step.
    expect(extrapolatedFutureTimestamps([0n, 1000n, 11_000n, 12_000n], 2)).toEqual([
      13_000n,
      14_000n,
    ]);
    // Degenerate axes fall back to a 1ms step; zero future steps -> [].
    expect(extrapolatedFutureTimestamps([5000n], 2)).toEqual([5001n, 5002n]);
    expect(extrapolatedFutureTimestamps(daily, 0)).toEqual([]);
    expect(extrapolatedFutureTimestamps([], 3)).toEqual([]);
  });

  it("runForecastModel predicts the whole tail to the end of the series and beyond (no 48-step cap)", () => {
    // Regression: horizon was min(testLength, 48) fitted on the 80%
    // slice, so a 1000-sample upload forecast only 48 of the 200
    // held-out samples and stopped mid-series, never past the end.
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    const seen: { n: number; horizon: number }[] = [];
    stub.seasonal_naive_forecast_series = (
      _t: unknown,
      vals: readonly number[],
      _p: number,
      horizon: number,
    ) => {
      seen.push({ n: vals.length, horizon });
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 42),
        1,
        2,
        3,
      ]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 1000 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 1000 }, (_, i) => 100 + i),
    );
    const outcome = runForecastModel(wasm, "seasonal-naive", timestamps, values, 12);
    // Held-out segment covers every one of the 200 tail samples.
    expect(outcome.trainCount).toBe(800);
    expect(outcome.horizon).toBe(200);
    expect(outcome.forecasts).toHaveLength(200);
    // Training fit asked for held-out + future steps in one call;
    // the future segment is a refit on all 1000 samples.
    expect(seen).toEqual([
      { n: 800, horizon: 400 },
      { n: 1000, horizon: 200 },
    ]);
    expect(outcome.futureForecasts).toHaveLength(futureForecastHorizon(1000));
    expect(outcome.futureRefitOnAllSamples).toBe(true);
    expect(outcome.forecasts.every((v) => v === 42)).toBe(true);
    expect(outcome.futureForecasts.every((v) => v === 42)).toBe(true);
    // Scoring still matches forecasts against the full tail.
    expect(outcome.testMetrics?.mae).toBeCloseTo(
      Array.from({ length: 200 }, (_, i) => Math.abs(900 + i - 42)).reduce(
        (a, b) => a + b,
        0,
      ) / 200,
      10,
    );
  });

  it("runForecastModel falls back to the training-origin tail when the full-series refit cannot run", () => {
    const { wasm } = stubWasm();
    const stub = wasm as unknown as Record<string, unknown>;
    stub.seasonal_naive_forecast_series = (
      _t: unknown,
      vals: readonly number[],
      _p: number,
      horizon: number,
    ) => {
      if (vals.length > 16) {
        throw new Error("[TOO_MUCH_WORK] too much work for seasonal_naive_forecast_series");
      }
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 42),
        1,
        2,
        3,
      ]);
    };
    const timestamps = BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 20 }, (_, i) => 100 + i),
    );
    const outcome = runForecastModel(wasm, "seasonal-naive", timestamps, values, 2);
    expect(outcome.futureRefitOnAllSamples).toBe(false);
    expect(outcome.futureForecasts).toEqual([42, 42, 42, 42]);
    expect(outcome.forecasts).toEqual([42, 42, 42, 42]);
    expect(outcome.testMetrics).not.toBeNull();
  });

  it("runForecastModel carries the SES one-step fitted path (multi-step stays the constant level)", () => {
    const { wasm } = stubWasm();
    const timestamps = BigInt64Array.from(
      Array.from({ length: 20 }, (_, i) => BigInt(i * 1000)),
    );
    const values = Float64Array.from(
      Array.from({ length: 20 }, (_, i) => 100 + i * 2 + (i % 3) * 5),
    );
    const ses = runForecastModel(wasm, "ses", timestamps, values, 2);
    // Stub horizon forecasts are the constant fill — correct SES
    // multi-step shape — but the fitted path must vary.
    expect(ses.forecasts.every((v) => v === ses.forecasts[0])).toBe(true);
    expect(ses.sesFitted).not.toBeNull();
    expect(ses.sesFitted?.values).toHaveLength(16); // training slice
    expect(ses.sesFitted?.values[0]).toBe(values[0]);
    expect(new Set(ses.sesFitted?.values).size).toBeGreaterThan(1);
    expect(Number.isFinite(ses.sesFitted?.level ?? Number.NaN)).toBe(true);
    const holt = runForecastModel(wasm, "holt", timestamps, values, 2);
    expect(holt.sesFitted).toBeNull();
  });
});

describe("sesOneStepFitted", () => {
  it("matches the hand-computed recursion at alpha = 0.5 for [2, 4, 3]", () => {
    const fit = sesOneStepFitted([2, 4, 3]);
    expect(fit.alpha).toBeCloseTo(0.5, 1);
    expect(fit.values[0]).toBe(2);
    expect(fit.values[1]).toBeCloseTo(2, 10);
    expect(fit.values[2]).toBeCloseTo(3, 1);
    expect(fit.level).toBeCloseTo(3, 1);
  });

  it("drives alpha to ~1 on a perfect ramp, so fitted lags one step behind", () => {
    const fit = sesOneStepFitted([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(fit.alpha).toBeGreaterThan(0.95);
    expect(fit.values[7]).toBeCloseTo(7, 1);
    expect(fit.level).toBeCloseTo(8, 1);
  });

  it("fits a constant series as that constant at any alpha", () => {
    const fit = sesOneStepFitted([7, 7, 7, 7]);
    expect(fit.values).toEqual([7, 7, 7, 7]);
    expect(fit.level).toBe(7);
  });

  it("minimises the same SSE the WASM optimiser minimises", () => {
    const values = [10, 12, 11, 14, 13, 15, 14, 16, 15, 18];
    const sseAt = (alpha: number) => {
      let level = values[0] as number;
      let total = 0;
      values.forEach((value, t) => {
        if (t > 0) total += (value - level) ** 2;
        level += alpha * (value - level);
      });
      return total;
    };
    const fit = sesOneStepFitted(values);
    for (const candidate of [0.1, 0.5, 0.9]) {
      expect(sseAt(fit.alpha)).toBeLessThanOrEqual(sseAt(candidate) + 1e-9);
    }
    // The returned level is the recursion's final state.
    const last = values[values.length - 1] as number;
    const fittedLast = fit.values[fit.values.length - 1] as number;
    expect(fit.level).toBeCloseTo(fittedLast + fit.alpha * (last - fittedLast), 10);
  });

  it("rejects short and non-finite inputs explicitly", () => {
    expect(() => sesOneStepFitted([])).toThrow(/at least 2 samples/);
    expect(() => sesOneStepFitted([5])).toThrow(/at least 2 samples/);
    expect(() => sesOneStepFitted([5, Number.NaN, 7])).toThrow(/non-finite value at index 1/);
  });
});
