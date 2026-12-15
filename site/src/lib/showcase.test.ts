import { describe, expect, it } from "vitest";

import type { CleanSeries } from "./pipeline";
import {
  SHOWCASE,
  makeShowcaseContext,
  runShowcase,
} from "./showcase";
import type { TimeSeriesWasm } from "./wasm";

// The full export surface of src/ffi.rs (41 functions). The pre-commit
// site-wasm-coverage hook re-derives this set from the Rust source; this
// list pins it from the site side.
const EXPECTED_EXPORTS = [
  "crate_version",
  "placeholder_summary",
  "placeholder_mean",
  "placeholder_count_in_window",
  "largest_gap_ms",
  "count_gaps_over_ms",
  "rolling_mean_series",
  "downsample_series",
  "upsample_series_linear",
  "descriptive_stats_series",
  "rolling_std_series",
  "autocorrelation_series",
  "partial_autocorrelation_series",
  "augmented_dickey_fuller_series",
  "seasonal_decompose_series",
  "lag_features_series",
  "differenced_series",
  "rolling_features_series",
  "dominant_fft_series",
  "feature_selection_series",
  "seasonal_naive_forecast_series",
  "simple_exponential_smoothing_forecast_series",
  "holt_forecast_series",
  "holt_winters_forecast_series",
  "ar_forecast_series",
  "infer_frequency_series",
  "has_regular_grid_series",
  "iso_timestamp_to_epoch_ms",
  "zoned_timestamp_to_epoch_ms",
  "epoch_ms_to_iso_timestamp",
  "business_day_grid_series",
  "resample_onto_inferred_grid_series",
  "sort_series",
  "deduplicate_series",
  "concat_series",
  "merge_series",
  "align_series",
  "align_series_onto_inferred_grid",
  "impute_series",
  "interpolate_series",
  "upsample_series",
];

function permissiveStub(n: number): TimeSeriesWasm {
  const fill = (len: number, value = 1) => Float64Array.from({ length: len }, () => value);
  const forecast = (horizon: number) =>
    Float64Array.from([...fill(horizon, 5), 1, 2, 3]);
  const stub = {
    crate_version: () => "0.1.0",
    placeholder_summary: () => "count=30",
    placeholder_mean: () => 42,
    placeholder_count_in_window: () => 15,
    largest_gap_ms: () => 2678400000n,
    count_gaps_over_ms: () => 0,
    rolling_mean_series: () => fill(n),
    downsample_series: () => fill(8),
    upsample_series_linear: () => fill(n),
    descriptive_stats_series: () => fill(8),
    rolling_std_series: () => fill(n),
    autocorrelation_series: (_t: unknown, _v: unknown, maxLag: number) => fill(maxLag + 1),
    partial_autocorrelation_series: (_t: unknown, _v: unknown, maxLag: number) => fill(maxLag + 1),
    augmented_dickey_fuller_series: () => fill(5),
    seasonal_decompose_series: (_t: unknown, _v: unknown, period: number) => {
      const filter = period % 2 === 0 ? period + 1 : period;
      const count = Math.max(0, n - filter + 1);
      return fill(n + 2 * count);
    },
    lag_features_series: (_t: unknown, _v: unknown, maxLag: number) =>
      fill(Math.max(0, (n - maxLag) * maxLag)),
    differenced_series: (_t: unknown, _v: unknown, lag: number) =>
      fill(Math.max(0, n - lag)),
    rolling_features_series: () => fill(n * 7),
    dominant_fft_series: () => Float64Array.from([12, 10, 2, 0.16]),
    feature_selection_series: (_f: unknown, _t: unknown, nf: number) =>
      Float64Array.from([
        ...Array.from({ length: nf }, (_, i) => nf - i),
        ...Array.from({ length: nf }, (_, i) => i),
      ]),
    seasonal_naive_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number) => forecast(h),
    simple_exponential_smoothing_forecast_series: (_t: unknown, _v: unknown, h: number) => forecast(h),
    holt_forecast_series: (_t: unknown, _v: unknown, h: number) => forecast(h),
    holt_winters_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number) => forecast(h),
    ar_forecast_series: (_t: unknown, _v: unknown, _o: number, h: number) => forecast(h),
    infer_frequency_series: () => "MS",
    has_regular_grid_series: () => true,
    iso_timestamp_to_epoch_ms: (text: string) => BigInt(Date.parse(text)),
    zoned_timestamp_to_epoch_ms: (text: string) => BigInt(Date.parse(`${text}Z`)),
    epoch_ms_to_iso_timestamp: () => "1970-01-01T00:00:00Z",
    business_day_grid_series: () => BigInt64Array.from([0n, 86400000n]),
    resample_onto_inferred_grid_series: () => fill(3),
    sort_series: (_t: unknown, v: readonly number[]) => Float64Array.from(v),
    deduplicate_series: (ts: readonly bigint[], v: readonly number[]) => {
      const seen = new Map<bigint, number>();
      ts.forEach((t, i) => seen.set(t, (seen.get(t) ?? 0) + (v[i] as number)));
      return Float64Array.from(seen.values());
    },
    concat_series: (_t: unknown, v: readonly number[]) => Float64Array.from(v),
    merge_series: () => fill(20),
    align_series: () => fill(20),
    align_series_onto_inferred_grid: () => fill(20),
    impute_series: (_t: unknown, v: readonly number[]) =>
      Float64Array.from(v.map((x) => (Number.isNaN(x) ? 0 : x))),
    interpolate_series: (_t: unknown, v: readonly number[]) =>
      Float64Array.from(v.map((x) => (Number.isNaN(x) ? 0 : x))),
    upsample_series: () => fill(n),
  };
  return stub as unknown as TimeSeriesWasm;
}

function sampleClean(n = 30): CleanSeries {
  return {
    timestamps: BigInt64Array.from(
      Array.from({ length: n }, (_, i) => BigInt(i) * 2678400000n),
    ),
    values: Float64Array.from(Array.from({ length: n }, (_, i) => 100 + i * 3)),
    extraColumns: [],
    notes: [],
    rawRows: n,
    duplicatesCollapsed: 0,
    missingFilledBy: null,
    missingCount: 0,
  };
}

describe("showcase registry", () => {
  it("lists every WASM export exactly once", () => {
    expect(SHOWCASE.map((entry) => entry.name).sort()).toEqual(
      [...EXPECTED_EXPORTS].sort(),
    );
    expect(new Set(SHOWCASE.map((entry) => entry.name)).size).toBe(41);
  });

  it("runs every entry successfully against a permissive stub", () => {
    const clean = sampleClean();
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    const results = runShowcase(ctx);
    expect(results).toHaveLength(41);
    for (const result of results) {
      expect(result.status, result.name).toBe("ok");
      expect(result.summary.length, result.name).toBeGreaterThan(0);
    }
  });

  it("turns a throwing export into a coded error card, not a crash", () => {
    const clean = sampleClean();
    const stub = permissiveStub(clean.values.length);
    (stub as { descriptive_stats_series: unknown }).descriptive_stats_series = () => {
      throw new Error("[ZERO_VARIANCE] constant series");
    };
    const results = runShowcase(makeShowcaseContext(stub, clean));
    const failed = results.find((r) => r.name === "descriptive_stats_series");
    expect(failed?.status).toBe("error");
    expect(failed?.code).toBe("ZERO_VARIANCE");
    expect(results.every((r) => r.status === "ok" || r.name === "descriptive_stats_series")).toBe(true);
  });
});
