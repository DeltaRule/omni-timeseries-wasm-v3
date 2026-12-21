import { describe, expect, it } from "vitest";

import { bucketStartTimestamps, type CleanSeries } from "./pipeline";
import { formatDateMs } from "./format";
import {
  MAX_U32,
  SHOWCASE,
  backtestSummaryText,
  constantForecastNote,
  forecastChartSeries,
  intervalPercent,
  isConstantForecast,
  makeShowcaseContext,
  resolvedIntervalAlpha,
  runShowcase,
  summarizeArray,
  summarizeBacktest,
  tryZones,
  type ShowcaseParamValue,
  type ShowcaseRunCache,
} from "./showcase";
import type { TimeSeriesWasm } from "./wasm";

// The full export surface of src/ffi.rs (91 functions). The pre-commit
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
  "kpss_test_series",
  "phillips_perron_series",
  "zivot_andrews_test_series",
  "arch_lm_test_series",
  "garch_volatility_series",
  "gjr_garch_volatility_series",
  "egarch_volatility_series",
  "granger_causality_series",
  "var_fit_series",
  "var_select_order_series",
  "var_forecast_series",
  "var_irf_fevd_series",
  "seasonal_decompose_series",
  "stl_decompose_series",
  "mstl_decompose_series",
  "lag_features_series",
  "differenced_series",
  "rolling_features_series",
  "dominant_fft_series",
  "feature_selection_series",
  "multi_series_feature_selection_series",
  "rfe_series",
  "calendar_sine_series",
  "seasonal_naive_forecast_series",
  "simple_exponential_smoothing_forecast_series",
  "holt_forecast_series",
  "holt_winters_forecast_series",
  "ar_forecast_series",
  "theta_forecast_series",
  "forecast_backtest_series",
  "ets_forecast_series",
  "unobserved_components_forecast_series",
  "seasonal_naive_forecast_options_series",
  "simple_exponential_smoothing_forecast_options_series",
  "holt_forecast_options_series",
  "holt_winters_forecast_options_series",
  "ar_forecast_options_series",
  "arima_forecast_series",
  "ar_exog_forecast_series",
  "ar_direct_forecast_series",
  "residual_diagnostics_series",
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
  "rolling_mean_window_series",
  "rolling_std_window_series",
  "rolling_features_window_series",
  "ewma_series",
  "ewma_std_series",
  "lag_lead_features_series",
  "calendar_features_series",
  "scale_matrix_series",
  "one_hot_encode_series",
  "rolling_features_selected_series",
  "rolling_features_window_selected_series",
  "welch_psd_series",
  "spectrogram_series",
  "dominant_windowed_fft_series",
  "lomb_scargle_series",
  "johansen_cointegration_series",
  "vecm_fit_series",
  "vecm_forecast_series",
  "varmax_fit_series",
  "varmax_forecast_series",
];

function permissiveStub(n: number): TimeSeriesWasm {
  const fill = (len: number, value = 1) => Float64Array.from({ length: len }, () => value);
  const forecast = (horizon: number) =>
    Float64Array.from([...fill(horizon, 5), 1, 2, 3]);
  // The *_options_series exports append their selected period/order (and
  // ARIMA its aic/bic/orders) after the metrics; mirror that layout so
  // the card parses the same shape the real boundary returns.
  const forecastWithTrailing = (horizon: number, ...trailing: number[]) =>
    Float64Array.from([...fill(horizon, 5), 1, 2, 3, ...trailing]);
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
    augmented_dickey_fuller_series: () => fill(6),
    kpss_test_series: () => fill(7),
    phillips_perron_series: () => fill(7),
    zivot_andrews_test_series: () => fill(7),
    arch_lm_test_series: () => fill(5),
    garch_volatility_series: (_t: unknown, _v: unknown, horizon: number) =>
      fill(8 + n + Math.max(0, horizon)),
    gjr_garch_volatility_series: (_t: unknown, _v: unknown, horizon: number) =>
      fill(9 + n + Math.max(0, horizon)),
    egarch_volatility_series: (_t: unknown, _v: unknown, horizon: number) =>
      fill(9 + n + Math.max(0, horizon)),
    granger_causality_series: (_t: unknown, _y: unknown, _x: unknown, maxLag: number) =>
      fill(9 * Math.max(0, maxLag)),
    var_fit_series: (
      _e: unknown,
      _k: unknown,
      _x: unknown,
      _nx: unknown,
      order: number,
    ) => fill((2 + 2 * order) * 2 + Math.max(0, n - order) * 2 + 4 + 4),
    var_select_order_series: (
      _e: unknown,
      _k: unknown,
      _x: unknown,
      _nx: unknown,
      maxlags: number,
    ) => fill(4 * maxlags + 4),
    var_forecast_series: (
      _e: unknown,
      _k: unknown,
      _x: unknown,
      _nx: unknown,
      _o: unknown,
      steps: number,
    ) => fill(2 * steps),
    var_irf_fevd_series: (
      _e: unknown,
      _k: unknown,
      _x: unknown,
      _nx: unknown,
      _o: unknown,
      periods: number,
    ) => fill(4 * (periods + 1) + 4 * periods),
    johansen_cointegration_series: (
      _e: unknown,
      nSeries: number,
      _p: unknown,
      _det: unknown,
    ) => fill(nSeries * nSeries + 9 * nSeries),
    vecm_fit_series: (
      _e: unknown,
      nSeries: number,
      _x: unknown,
      _nx: unknown,
      kArDiff: number,
      cointRank: number,
      deterministic: string,
    ) => {
      const outside = Number(deterministic.includes("co")) + Number(deterministic.includes("lo"));
      const inside = Number(deterministic.includes("ci")) + Number(deterministic.includes("li"));
      const q = nSeries * kArDiff + outside;
      return fill(
        nSeries * q +
          (2 * nSeries + inside) * cointRank +
          nSeries * nSeries +
          3,
      );
    },
    vecm_forecast_series: (
      _e: unknown,
      nSeries: number,
      _x: unknown,
      _nx: unknown,
      _p: unknown,
      _r: unknown,
      _det: unknown,
      steps: number,
    ) => fill(nSeries * steps),
    varmax_fit_series: (
      _e: unknown,
      nSeries: number,
      _x: unknown,
      nExog: number,
      arOrder: number,
      maOrder: number,
      trend: string,
    ) => {
      const trendTerms =
        trend === "" || trend === "n" ? 0 : trend === "ct" || trend === "tc" ? 2 : 1;
      const parameters =
        nSeries * trendTerms +
        (arOrder + maOrder) * nSeries * nSeries +
        nSeries * nExog +
        (nSeries * (nSeries + 1)) / 2;
      return fill(2 * parameters + 4);
    },
    varmax_forecast_series: (
      _e: unknown,
      nSeries: number,
      _x: unknown,
      _nx: unknown,
      _p: unknown,
      _q: unknown,
      _t: unknown,
      steps: number,
      _f: unknown,
      alpha: number,
    ) => fill((alpha > 0 ? 3 : 1) * nSeries * steps),
    seasonal_decompose_series: (_t: unknown, _v: unknown, period: number) => {
      const filter = period % 2 === 0 ? period + 1 : period;
      const count = Math.max(0, n - filter + 1);
      return fill(n + 2 * count);
    },
    stl_decompose_series: () => fill(3 * n),
    mstl_decompose_series: (
      _t: unknown,
      _v: unknown,
      periods: Uint32Array | number[],
    ) => fill((periods.length + 2) * n),
    lag_features_series: (_t: unknown, _v: unknown, maxLag: number) =>
      fill(Math.max(0, (n - maxLag) * maxLag)),
    differenced_series: (_t: unknown, _v: unknown, lag: number) =>
      fill(Math.max(0, n - lag)),
    rolling_features_series: () => fill(n * 7),
    rolling_mean_window_series: () => fill(Math.max(0, n - 4)),
    rolling_std_window_series: () => fill(Math.max(0, n - 4)),
    rolling_features_window_series: () => fill(Math.max(0, n - 3) * 7),
    ewma_series: () => fill(n),
    ewma_std_series: () => fill(n),
    lag_lead_features_series: (_t: unknown, _v: unknown, lags: number[], leads: number[]) => {
      const maxLag = Math.max(0, ...lags);
      const maxLead = Math.max(0, ...leads);
      const rows = Math.max(0, n - maxLag - maxLead);
      return fill(rows * (lags.length + leads.length));
    },
    calendar_features_series: (_t: unknown, features: string) =>
      fill(n * features.split(",").length),
    scale_matrix_series: (_fit: unknown, features: readonly number[]) =>
      Float64Array.from(features, (v) => v * 0 + 1),
    one_hot_encode_series: (_fit: readonly number[], values: readonly number[]) =>
      fill(values.length * 2),
    rolling_features_selected_series: (_t: unknown, _v: unknown, _w: unknown, columns: string) =>
      fill(n * columns.split(",").length),
    rolling_features_window_selected_series: (
      _t: unknown,
      _v: unknown,
      _kind: unknown,
      _window: unknown,
      _min: unknown,
      columns: string,
    ) => fill(Math.max(0, n - 3) * columns.split(",").length),
    welch_psd_series: (
      _t: unknown,
      _v: unknown,
      fs: number,
      _window: unknown,
      nperseg: number,
    ) => {
      const bins = Math.floor(nperseg / 2) + 1;
      return Float64Array.from([
        ...Array.from({ length: bins }, (_, k) => (k * fs) / nperseg),
        ...fill(bins),
      ]);
    },
    spectrogram_series: (
      _t: unknown,
      _v: unknown,
      fs: number,
      _window: unknown,
      nperseg: number,
      noverlap: number,
    ) => {
      const bins = Math.floor(nperseg / 2) + 1;
      const step = Math.max(1, nperseg - noverlap);
      const segments = nperseg <= n ? 1 + Math.floor((n - nperseg) / step) : 0;
      return Float64Array.from([
        ...Array.from({ length: bins }, (_, k) => (k * fs) / nperseg),
        ...Array.from({ length: segments }, (_, j) => j * step + nperseg / 2),
        ...fill(bins * segments),
      ]);
    },
    dominant_windowed_fft_series: () =>
      Float64Array.from([12, 10, 2, 0.16, 0.5, 0.9]),
    lomb_scargle_series: (
      _t: unknown,
      _v: unknown,
      frequencies: ArrayLike<number>,
      start: number,
      end: number,
      step: number,
      _normalised: boolean,
      includePeak: boolean,
    ) => {
      const bins =
        frequencies.length > 0
          ? frequencies.length
          : Math.max(0, Math.ceil((end - start) / step));
      return fill(2 * bins + (includePeak ? 2 : 0));
    },
    dominant_fft_series: () => Float64Array.from([12, 10, 2, 0.16]),
    feature_selection_series: (_f: unknown, _t: unknown, nf: number) =>
      Float64Array.from([
        ...Array.from({ length: nf }, (_, i) => nf - i),
        ...Array.from({ length: nf }, (_, i) => i),
      ]),
    multi_series_feature_selection_series: (
      _v: unknown,
      nSeries: number,
      targetIndex: number,
    ) =>
      Float64Array.from([
        ...Array.from({ length: Math.max(0, nSeries - 1) }, () => 0.5),
        ...Array.from({ length: nSeries }, (_, i) => i).filter(
          (i) => i !== targetIndex,
        ),
      ]),
    rfe_series: (_f: unknown, _t: unknown, nf: number, k?: number) =>
      Float64Array.from([
        ...Array.from({ length: nf }, (_, i) => i + 1),
        ...(k === undefined
          ? []
          : Array.from({ length: nf }, (_, i) =>
              i < Math.min(Math.max(k, 0), nf) ? 1 : 0,
            )),
      ]),
    calendar_sine_series: () => fill(n, 0.5),
    seasonal_naive_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number) => forecast(h),
    simple_exponential_smoothing_forecast_series: (_t: unknown, _v: unknown, h: number) => forecast(h),
    holt_forecast_series: (_t: unknown, _v: unknown, h: number) => forecast(h),
    holt_winters_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number) => forecast(h),
    ar_forecast_series: (_t: unknown, _v: unknown, _o: number, h: number) => forecast(h),
    theta_forecast_series: (_t: unknown, _v: unknown, _p: number, h: number, _d: boolean) =>
      forecast(h),
    forecast_backtest_series: (
      _t: unknown,
      _v: unknown,
      _m: string,
      h: number,
      _mode: string,
      _initial: number,
      _step: number,
      _p: number,
      _o: number,
    ) => Float64Array.from([0, 1, 0.5, h, 0.5, 0.1, 0.2, 1.0]),
    ets_forecast_series: (
      _t: unknown,
      _v: unknown,
      _p: number,
      h: number,
      _c: string,
      _a: number,
    ) =>
      Float64Array.from([...fill(h, 5), ...fill(h, 4), ...fill(h, 6), 4, 10, 12]),
    unobserved_components_forecast_series: (
      _t: unknown,
      _v: unknown,
      _m: string,
      _s: number,
      _c: boolean,
      _o: number,
      h: number,
      _a: number,
    ) =>
      Float64Array.from([...fill(h, 5), ...fill(h, 4), ...fill(h, 6), 10, 12, 14, 1, 2]),
    seasonal_naive_forecast_options_series: (_t: unknown, _v: unknown, _p: number, h: number) =>
      forecastWithTrailing(h, 12),
    simple_exponential_smoothing_forecast_options_series: (_t: unknown, _v: unknown, h: number) => forecast(h),
    holt_forecast_options_series: (_t: unknown, _v: unknown, h: number) => forecast(h),
    holt_winters_forecast_options_series: (_t: unknown, _v: unknown, _p: number, h: number) =>
      forecastWithTrailing(h, 12),
    ar_forecast_options_series: (_t: unknown, _v: unknown, _o: number, h: number) =>
      forecastWithTrailing(h, 2),
    arima_forecast_series: (
      _t: unknown,
      _v: unknown,
      _p: number,
      _d: number,
      _q: number,
      _bp: number,
      _bd: number,
      _bq: number,
      _s: number,
      h: number,
    ) => forecastWithTrailing(h, 10, 11, 1, 1, 1, 1),
    ar_exog_forecast_series: (_t: unknown, _v: unknown, _o: number, h: number) => forecast(h),
    ar_direct_forecast_series: (_t: unknown, _v: unknown, _o: number, h: number) => forecast(h),
    residual_diagnostics_series: () =>
      Float64Array.from([...Array.from({ length: 10 }, () => 0.1), 5, 0.5, 8]),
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
    columnNames: ["value"],
    selectedColumnIndex: 0,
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
    expect(new Set(SHOWCASE.map((entry) => entry.name)).size).toBe(
      EXPECTED_EXPORTS.length,
    );
  });

  it("runs every entry successfully against a permissive stub", () => {
    const clean = sampleClean();
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    const results = runShowcase(ctx);
    expect(results).toHaveLength(SHOWCASE.length);
    for (const result of results) {
      expect(result.status, result.name).toBe("ok");
      expect(result.summary.length, result.name).toBeGreaterThan(0);
    }
  });

  it("bivariate runners pair the loaded series with a real second CSV column", () => {
    // Playwright regression: the VAR family was fed [value_t,
    // value_{t-1}], so one VAR equation fitted perfectly (singular
    // residual covariance) and Granger's candidate lags were exactly
    // the target's own lags (singular design). A genuine second column
    // must be used when the CSV has one.
    const n = 40;
    const clean = sampleClean(n);
    const extra = Float64Array.from({ length: n }, (_, i) => Math.cos(i / 4) * 2);
    const multi: CleanSeries = {
      ...clean,
      extraColumns: [{ name: "humidity", values: extra }],
      columnNames: ["temperature", "humidity"],
    };
    const base = permissiveStub(n);
    let varEndog: number[] = [];
    let grangerCause: number[] = [];
    const recording: TimeSeriesWasm = {
      ...base,
      var_fit_series: (...args) => {
        varEndog = [...args[0]];
        return base.var_fit_series(...args);
      },
      granger_causality_series: (...args) => {
        grangerCause = [...args[2]];
        return base.granger_causality_series(...args);
      },
    };
    const results = runShowcase(makeShowcaseContext(recording, multi));
    for (const name of ["var_fit_series", "granger_causality_series"]) {
      expect(results.find((result) => result.name === name)?.status, name).toBe(
        "ok",
      );
    }
    expect(varEndog.filter((_, index) => index % 2 === 0)).toEqual([
      ...clean.values,
    ]);
    expect(varEndog.filter((_, index) => index % 2 === 1)).toEqual([...extra]);
    expect(grangerCause).toEqual([...extra]);
  });

  it("skips constant and affine-copy extra columns when choosing the companion", () => {
    // Review regression: only the first extra column was inspected, so a
    // constant (or scaled copy) first column hid a later genuine variable
    // and reintroduced the singular design the companion avoids.
    const n = 40;
    const clean = sampleClean(n);
    const constant = Float64Array.from({ length: n }, () => 7);
    const affine = Float64Array.from(clean.values, (value) => 3 * value - 11);
    const genuine = Float64Array.from({ length: n }, (_, i) => Math.sin(i / 3) * 5);
    const multi: CleanSeries = {
      ...clean,
      extraColumns: [
        { name: "constant", values: constant },
        { name: "scaled", values: affine },
        { name: "humidity", values: genuine },
      ],
      columnNames: ["temperature", "constant", "scaled", "humidity"],
    };
    const base = permissiveStub(n);
    let varSecond: number[] = [];
    let grangerCause: number[] = [];
    const recording: TimeSeriesWasm = {
      ...base,
      var_fit_series: (...args) => {
        varSecond = [...args[0]].filter((_, index) => index % 2 === 1);
        return base.var_fit_series(...args);
      },
      granger_causality_series: (...args) => {
        grangerCause = [...args[2]];
        return base.granger_causality_series(...args);
      },
    };
    const results = runShowcase(makeShowcaseContext(recording, multi));
    for (const name of ["var_fit_series", "granger_causality_series"]) {
      expect(results.find((result) => result.name === name)?.status, name).toBe(
        "ok",
      );
    }
    expect(varSecond).toEqual([...genuine]);
    expect(grangerCause).toEqual([...genuine]);

    // When every extra column is unusable, fall back to the wiggled
    // lagged companion: never an affine copy of the loaded series.
    const unusable: CleanSeries = {
      ...clean,
      extraColumns: [
        { name: "constant", values: constant },
        { name: "scaled", values: affine },
      ],
      columnNames: ["temperature", "constant", "scaled"],
    };
    let fallbackSecond: number[] = [];
    const fallbackRecording: TimeSeriesWasm = {
      ...base,
      var_fit_series: (...args) => {
        fallbackSecond = [...args[0]].filter((_, index) => index % 2 === 1);
        return base.var_fit_series(...args);
      },
    };
    runShowcase(makeShowcaseContext(fallbackRecording, unusable));
    expect(fallbackSecond).toHaveLength(n);
    expect(fallbackSecond).not.toEqual([...constant]);
    expect(fallbackSecond).not.toEqual([...affine]);
  });

  it("bivariate runners never fall back to an exact lag copy", () => {
    // With one column the companion must still differ from the exact
    // lag copy: that copy is a perfect regressor of itself.
    const n = 40;
    const clean = sampleClean(n);
    const base = permissiveStub(n);
    let second: number[] = [];
    const recording: TimeSeriesWasm = {
      ...base,
      var_fit_series: (...args) => {
        second = [...args[0]].filter((_, index) => index % 2 === 1);
        return base.var_fit_series(...args);
      },
    };
    const results = runShowcase(makeShowcaseContext(recording, clean));
    expect(
      results.find((result) => result.name === "var_fit_series")?.status,
    ).toBe("ok");
    const lagCopy = Array.from(clean.values, (value, t) =>
      t === 0 ? value : (clean.values[t - 1] as number),
    );
    expect(second).toHaveLength(lagCopy.length);
    expect(second).not.toEqual(lagCopy);
  });

  it("graphs every forecast-model card, leaving the non-trajectory ones unchanged", () => {
    const clean = sampleClean();
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(clean.values.length), clean),
    );
    const noChart = new Set([
      "forecast_backtest_series",
      "residual_diagnostics_series",
    ]);
    for (const result of results.filter((r) => r.family === "Forecasts")) {
      if (noChart.has(result.name)) {
        expect(result.series, result.name).toBeUndefined();
        continue;
      }
      expect(result.series?.length, result.name).toBeGreaterThanOrEqual(2);
      const names = result.series?.map((entry) => entry.name) ?? [];
      expect(new Set(names).size, result.name).toBe(names.length);
      // History starts at the first observation; the forecast series
      // continues after the training slice (never overlapping index 0).
      expect(result.series?.[0]?.data[0]?.index, result.name).toBe(0);
      const forecast = result.series?.find((entry) =>
        entry.name.includes("forecast"),
      );
      expect(forecast, result.name).toBeDefined();
      expect(forecast?.data[0]?.index, result.name).toBeGreaterThan(0);
    }
  });

  it("labels SES's varying one-step fitted path next to its constant level forecast", () => {
    const clean = sampleClean(30);
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(clean.values.length), clean),
    );
    const ses = results.find(
      (result) => result.name === "simple_exponential_smoothing_forecast_series",
    );
    expect(ses?.status).toBe("ok");
    // The flat multi-step path is explained in the summary, never silent.
    expect(ses?.summary).toContain("fitted alpha=");
    expect(ses?.summary).toContain("multi-step forecast is constant");
    const fitted = ses?.series?.find((entry) =>
      entry.name.includes("one-step fitted"),
    );
    expect(fitted).toBeDefined();
    expect(new Set(fitted?.data.map((point) => point.value)).size).toBeGreaterThan(1);
    const forecast = ses?.series?.find((entry) =>
      entry.name.includes("forecast"),
    );
    expect(new Set(forecast?.data.map((point) => point.value)).size).toBe(1);
  });

  it("charts the ETS and unobserved-components prediction intervals", () => {
    const clean = sampleClean();
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(clean.values.length), clean),
    );
    for (const name of [
      "ets_forecast_series",
      "unobserved_components_forecast_series",
    ]) {
      const result = results.find((entry) => entry.name === name);
      expect(result?.status, name).toBe("ok");
      const names = result?.series?.map((entry) => entry.name) ?? [];
      expect(names.some((label) => label.includes("interval lower")), name).toBe(true);
      expect(names.some((label) => label.includes("interval upper")), name).toBe(true);
      expect(names.some((label) => label.includes("95%")), name).toBe(true);
    }
  });

  it("charts both VAR equations and carries the dataset units", () => {
    const clean = sampleClean();
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(clean.values.length), clean, "ppm"),
    );
    const varForecast = results.find(
      (result) => result.name === "var_forecast_series",
    );
    expect(varForecast?.series).toHaveLength(4);
    expect(varForecast?.series?.[0]?.name).toContain("ppm");
    const holt = results.find((result) => result.name === "holt_forecast_series");
    expect(holt?.series?.[0]?.name).toContain("ppm");
  });

  it("forecastChartSeries uses an explicit timestamp grid for aggregated inputs", () => {
    const clean = sampleClean(24);
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    const grid = Array.from({ length: 26 }, (_, i) => BigInt(i) * 7_200_000n);
    const chart = forecastChartSeries(ctx, "UC", {
      trainValues: clean.values.slice(0, 20),
      horizon: 6,
      forecasts: [1, 2, 3, 4, 5, 6],
      timestamps: grid,
    });
    expect(chart[0]?.data[19]?.label).toBe(formatDateMs(grid[19] as bigint, true));
    expect(chart[1]?.data[0]?.label).toBe(formatDateMs(grid[20] as bigint, true));
    expect(() =>
      forecastChartSeries(ctx, "UC", {
        trainValues: clean.values.slice(0, 20),
        horizon: 6,
        forecasts: [1, 2, 3, 4, 5, 6],
        timestamps: grid.slice(0, 10),
      }),
    ).toThrow(/timestamp grid has 10 entries for 26 points/);
  });

  it("aggregates the unobserved-components input instead of failing its work budget", () => {
    // Real-WASM regression: at the inferred daily period 24 on hourly
    // data the dense Kalman covariance busts MAX_UC_FIT_VISITS on the
    // raw grid. The card aggregates by the smallest divisor of the
    // period that fits, keeps the daily cycle (24 -> 12) and says so.
    const n = 240;
    const clean: CleanSeries = {
      ...sampleClean(n),
      timestamps: BigInt64Array.from(
        Array.from({ length: n }, (_, i) => BigInt(i) * 3_600_000n),
      ),
      values: Float64Array.from(
        Array.from(
          { length: n },
          (_, i) => 10 + 3 * Math.sin((2 * Math.PI * i) / 24),
        ),
      ),
    };
    const stub = permissiveStub(n) as unknown as Record<string, unknown>;
    stub.dominant_fft_series = () => Float64Array.from([24, 10, 1, 1 / 24]);
    const seenPeriods: number[] = [];
    stub.unobserved_components_forecast_series = (
      _t: unknown,
      _v: unknown,
      _m: string,
      period: number,
      _c: boolean,
      _o: number,
      horizon: number,
    ) => {
      seenPeriods.push(period);
      if (period > 12) {
        throw new Error(
          "[TOO_MUCH_WORK] too much work for unobserved_components_forecast_series: 100 work units requested, limit is 10",
        );
      }
      const fill = (len: number, value: number) =>
        Float64Array.from({ length: len }, () => value);
      return Float64Array.from([
        ...fill(horizon, 5),
        ...fill(horizon, 4),
        ...fill(horizon, 6),
        10,
        12,
        14,
        1,
        2,
      ]);
    };
    const results = runShowcase(
      makeShowcaseContext(
        stub as unknown as TimeSeriesWasm,
        clean,
      ),
    );
    const card = results.find(
      (result) => result.name === "unobserved_components_forecast_series",
    );
    expect(card?.status, card?.summary).toBe("ok");
    expect(seenPeriods).toEqual([24, 12]);
    expect(card?.summary).toContain("aggregated every 2 samples by mean");
    expect(card?.summary).toContain("seasonal period 24 → 12");
  });

  it("explains an unobserved-components input that no aggregation can fit", () => {
    // Eight samples: every divisor stride of the detected period leaves
    // fewer than the 10 training points the structural state needs, so
    // there is no WASM error to quote - the card must still say why it
    // could not run instead of printing "null".
    const clean = sampleClean(8);
    const results = runShowcase(makeShowcaseContext(permissiveStub(8), clean));
    const card = results.find(
      (result) => result.name === "unobserved_components_forecast_series",
    );
    expect(card?.status).toBe("error");
    expect(card?.summary).toContain(
      "no divisor stride of the period leaves enough training points",
    );
    expect(card?.summary).not.toMatch(/^null/);
  });

  it("forecastChartSeries validates its layout and extrapolates future labels", () => {
    const clean = sampleClean(24);
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    const chart = forecastChartSeries(ctx, "ARIMA", {
      trainValues: clean.values.slice(0, 20),
      horizon: 6,
      forecasts: [101, 102, 103, 104, 105, 106],
      lower: [99, 98, 97, 96, 95, 94],
      upper: [103, 104, 105, 106, 107, 108],
      intervalAlpha: 0.05,
    });
    expect(chart.map((entry) => entry.name)).toEqual([
      "value observed",
      "ARIMA 6-step forecast",
      "95% interval lower (6-step)",
      "95% interval upper (6-step)",
    ]);
    expect(chart[0]?.data[0]?.index).toBe(0);
    expect(chart[1]?.data[0]?.index).toBe(20);
    // Past the loaded timestamps, labels continue on the median-gap grid.
    expect(chart[1]?.data[5]?.index).toBe(25);
    expect(chart[1]?.data[5]?.label).toBe(
      formatDateMs(25n * 2678400000n, false),
    );
    expect(() =>
      forecastChartSeries(ctx, "ARIMA", {
        trainValues: clean.values.slice(0, 20),
        horizon: 6,
        forecasts: [1, 2],
      }),
    ).toThrow(/2 forecast step/);
    expect(() =>
      forecastChartSeries(ctx, "ARIMA", {
        trainValues: clean.values.slice(0, 20),
        horizon: 2,
        forecasts: [1, 2],
        lower: [1],
      }),
    ).toThrow(/1 lower bound/);
  });

  it("flags constant forecasts explicitly and labels interval levels", () => {
    expect(isConstantForecast([5, 5, 5])).toBe(true);
    expect(isConstantForecast([5, 6, 5])).toBe(false);
    expect(isConstantForecast([5])).toBe(false);
    expect(constantForecastNote([5, 5], "SES repeats its final level")).toContain(
      "SES repeats its final level",
    );
    expect(constantForecastNote([5, 6], "never shown")).toBeNull();
    expect(intervalPercent(0.05)).toBe("95% ");
    expect(intervalPercent(0)).toBe("");
    expect(intervalPercent(undefined)).toBe("");
    // ETS/UC treat 0 as their 0.05 default, so labels resolve it first;
    // other exports keep 0 (= no intervals) and undefined as-is.
    expect(resolvedIntervalAlpha(0)).toBe(0.05);
    expect(resolvedIntervalAlpha(0, 0.1)).toBe(0.1);
    expect(resolvedIntervalAlpha(0.2)).toBe(0.2);
    expect(resolvedIntervalAlpha(undefined)).toBeUndefined();
  });

  it("summarizes the backtest with sMAPE and an explicit unavailable MAPE", () => {
    // One fold: origin 10, one-step actual 0 (forecast 5, error -5),
    // h-step actual 0 (forecast 5, error -5), then mae/rmse/mape.
    const raw = [10, 5, -5, 5, -5, 5, 5, Number.NaN];
    const summary = summarizeBacktest(raw);
    expect(summary.folds).toBe(1);
    expect(summary.origins).toEqual([10]);
    expect(summary.mae).toBe(5);
    expect(summary.rmse).toBe(5);
    expect(summary.mape).toBeNull();
    // Each pair: 2*5 / (0 + 5) = 2; mean 2 -> 200%.
    expect(summary.smape).toBeCloseTo(200, 10);
    const text = backtestSummaryText(summary, { model: "ses", horizon: 2 });
    expect(text).toContain("MAPE=unavailable (zero actual in scored window)");
    expect(text).toContain("sMAPE=200.000%");
    expect(text).toContain("by definition");
    // A non-SES constant path is flagged instead of being called by design.
    const arimaText = backtestSummaryText(summary, { model: "ar", horizon: 2 });
    expect(arimaText).toContain("constant path, not a varying forecast");
    // horizon 1 has one-step == h-step by definition: no flatness claim.
    expect(
      backtestSummaryText(summary, { model: "ar", horizon: 1 }),
    ).not.toContain("constant path");
    // horizon 3: equal endpoints do not prove a constant path (the
    // intermediate step is not in the flat result), so it must not be
    // asserted as one.
    const longHorizon = backtestSummaryText(summary, { model: "ar", horizon: 3 });
    expect(longHorizon).not.toContain("constant path");
    expect(longHorizon).toContain("whole path is not proven flat");
    expect(() => summarizeBacktest([1, 2, 3])).toThrow(/fold blocks/);
  });

  it("names the interval level ETS and unobserved components actually used", () => {
    const clean = sampleClean();
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    for (const name of [
      "ets_forecast_series",
      "unobserved_components_forecast_series",
    ]) {
      // alpha = 0 is the export's documented "use 0.05" sentinel: the
      // summary and chart must still say 95%, not omit the level.
      const zero = runShowcase(ctx, { [name]: { alpha: 0 } }).find(
        (result) => result.name === name,
      );
      expect(zero?.status, name).toBe("ok");
      expect(zero?.summary, name).toContain("95% interval half-widths");
      expect(
        zero?.series?.some((entry) => entry.name.includes("95% interval lower")),
        name,
      ).toBe(true);
      // A non-default level is named with the level actually requested.
      const ten = runShowcase(ctx, { [name]: { alpha: 0.1 } }).find(
        (result) => result.name === name,
      );
      expect(ten?.status, name).toBe("ok");
      expect(ten?.summary, name).toContain("90% interval half-widths");
      expect(
        ten?.series?.some((entry) => entry.name.includes("90% interval lower")),
        name,
      ).toBe(true);
    }
  });

  it("summarizeArray handles a parser-maximum-size array without spreading it", () => {
    // 1_000_000 rows is the CSV parser's cap; Math.min(...values) throws
    // RangeError well below this size, the loop must not.
    const values = Array.from({ length: 1_000_000 }, (_, i) => i - 500_000);
    values[123] = -999_999;
    values[999_999] = 888_888;
    const summary = summarizeArray("large", values);
    expect(summary).toContain("n=1000000");
    expect(summary).toContain("min=-999,999");
    expect(summary).toContain("max=888,888");
    expect(() => summarizeArray("empty", [])).not.toThrow();
    expect(summarizeArray("empty", [])).toBe("empty: empty");
    expect(summarizeArray("holes", [Number.NaN, Number.NaN])).toContain("min=none");
  });

  it("missing-data runners error clearly on n=1..3 instead of reporting ok/undefined", () => {
    for (const n of [1, 2, 3]) {
      const clean = sampleClean(n);
      const ctx = makeShowcaseContext(permissiveStub(n), clean);
      const results = runShowcase(ctx);
      for (const name of ["impute_series", "interpolate_series"]) {
        const result = results.find((r) => r.name === name);
        expect(result?.status, `${name} n=${n}`).toBe("error");
        expect(result?.summary, `${name} n=${n}`).toMatch(/at least 4 samples/);
        expect(result?.summary, `${name} n=${n}`).not.toContain("undefined");
      }
    }
  });

  it("ACF/PACF runners report the lag-0 value for maxLag=0 instead of a sample-count error", () => {
    // Regression: maxLag=0 is a UI-offered value and the export returns
    // [1.0] for it, but the runners rejected it with a misleading
    // "needs at least 2 samples" error. n=1 resolves to maxLag=0 on both.
    const pairs = [
      ["autocorrelation_series", "ACF"],
      ["partial_autocorrelation_series", "PACF"],
    ] as const;
    const clean = sampleClean(1);
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    const results = runShowcase(ctx);
    for (const [name, label] of pairs) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, `${name} n=1`).toBe("ok");
      expect(result?.summary, `${name} n=1`).toContain(`lag-0 ${label}`);
      expect(result?.summary, `${name} n=1`).not.toMatch(/at least 2 samples/);
      expect(result?.summary, `${name} n=1`).not.toContain("NaN");
      expect(result?.summary, `${name} n=1`).not.toContain("undefined");
    }
    // An explicit maxLag=0 on a longer series behaves the same way.
    const thirty = sampleClean(30);
    const explicitZero = runShowcase(
      makeShowcaseContext(permissiveStub(thirty.values.length), thirty),
      {
        autocorrelation_series: { maxLag: 0 },
        partial_autocorrelation_series: { maxLag: 0 },
      },
    );
    for (const [name, label] of pairs) {
      const result = explicitZero.find((r) => r.name === name);
      expect(result?.status, `${name} maxLag=0`).toBe("ok");
      expect(result?.summary, `${name} maxLag=0`).toContain(`lag-0 ${label}`);
    }
    // n=2 has a genuine lag-1 value on both runners.
    const two = sampleClean(2);
    const twoResults = runShowcase(
      makeShowcaseContext(permissiveStub(two.values.length), two),
    );
    for (const name of ["autocorrelation_series", "partial_autocorrelation_series"]) {
      const result = twoResults.find((r) => r.name === name);
      expect(result?.status, `${name} n=2`).toBe("ok");
      expect(result?.summary, `${name} n=2`).not.toContain("NaN");
    }
  });

  it("ACF/PACF blurbs say 'up to lag 20', not a fixed 0..20 range", () => {
    // Regression: the runners cap maxLag at n-1 (ACF) / floor(n/2)
    // (PACF), so "lags 0..20" misstated small datasets.
    for (const name of ["autocorrelation_series", "partial_autocorrelation_series"]) {
      const entry = SHOWCASE.find((e) => e.name === name);
      expect(entry?.blurb, name).toContain("up to lag 20");
      expect(entry?.blurb, name).not.toContain("0..20");
      expect(entry?.blurb, name).not.toContain("lags 0…20");
    }
    // Same capped-range class: the lag-matrix runners cap at
    // lag 12 and by series length, so "1..12" would overstate
    // small datasets too.
    for (const name of ["lag_features_series", "feature_selection_series"]) {
      const entry = SHOWCASE.find((e) => e.name === name);
      expect(entry?.blurb, name).toContain("up to lag 12");
      expect(entry?.blurb, name).not.toContain("1..12");
      expect(entry?.blurb, name).not.toContain("lag-1..12");
    }
  });

  it("lag-features summary shows only the rows and lags that exist at small n", () => {
    // Regression (real WASM, n=2): the head mapped a fixed 3 rows,
    // producing empty segments ("1.000 |  | ") and still claimed
    // "(lag1,lag2,lag3)" when maxLag=1.
    const cases: { n: number; rows: number; maxLag: number; label: string; headRows: number }[] = [
      { n: 2, rows: 1, maxLag: 1, label: "(lag1)", headRows: 1 },
      { n: 3, rows: 1, maxLag: 2, label: "(lag1,lag2)", headRows: 1 },
      { n: 4, rows: 1, maxLag: 3, label: "(lag1,lag2,lag3)", headRows: 1 },
      { n: 20, rows: 8, maxLag: 12, label: "(lag1,lag2,lag3)", headRows: 3 },
    ];
    for (const { n, rows, maxLag, label, headRows } of cases) {
      const clean = sampleClean(n);
      const ctx = makeShowcaseContext(permissiveStub(n), clean);
      const result = runShowcase(ctx).find((r) => r.name === "lag_features_series");
      expect(result?.status, `n=${n}`).toBe("ok");
      expect(result?.summary, `n=${n}`).toContain(`${rows} rows × ${maxLag} lags`);
      expect(result?.summary, `n=${n}`).toContain(label);
      expect(result?.summary, `n=${n}`).not.toContain("|  |");
      expect(result?.summary, `n=${n}`).not.toContain("undefined");
      const head = result?.summary.split(": ").slice(1).join(": ").split(" | ") ?? [];
      expect(head, `n=${n}`).toHaveLength(headRows);
      for (const rowText of head) {
        expect(rowText.trim(), `n=${n}`).not.toBe("");
        expect(rowText.split(", "), `n=${n}`).toHaveLength(Math.min(3, maxLag));
      }
      if (maxLag < 3) {
        expect(result?.summary, `n=${n}`).not.toContain("lag3");
      }
      if (maxLag < 2) {
        expect(result?.summary, `n=${n}`).not.toContain("lag2");
      }
    }
  });

  it("chart points respect the 240 cap and include the final point at len=1000", () => {
    // Regression: floor(len/240) stride gave 250 points ending at 996.
    const clean = sampleClean(1000);
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    const rolling = runShowcase(ctx).find((r) => r.name === "rolling_mean_series");
    const data = rolling?.series?.[0]?.data ?? [];
    expect(data.length).toBeLessThanOrEqual(240);
    expect(data[0]?.index).toBe(0);
    expect(data[data.length - 1]?.index).toBe(999);
    expect(data[data.length - 1]?.label).toBe(
      formatDateMs(clean.timestamps[999] as bigint),
    );
  });

  it("missing-data runners run cleanly at n=4 with the hole bracketed on both sides", () => {
    const clean = sampleClean(4);
    const ctx = makeShowcaseContext(permissiveStub(4), clean);
    const results = runShowcase(ctx);
    for (const name of ["impute_series", "interpolate_series"]) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("ok");
      expect(result?.summary, name).not.toContain("undefined");
    }
  });

  it("chart labels carry intraday time for hourly data and stay date-only for daily data", () => {
    const hourly: CleanSeries = {
      ...sampleClean(30),
      timestamps: BigInt64Array.from(
        Array.from({ length: 30 }, (_, i) => BigInt(Date.UTC(2024, 0, 1) + i * 3_600_000)),
      ),
    };
    const hourlyCtx = makeShowcaseContext(permissiveStub(30), hourly);
    const rolling = runShowcase(hourlyCtx).find((r) => r.name === "rolling_mean_series");
    const labels = rolling?.series?.[0]?.data.map((p) => p.label) ?? [];
    expect(labels[0]).toBe("2024-01-01 00:00");
    expect(labels[1]).toBe("2024-01-01 01:00");
    expect(new Set(labels).size).toBe(labels.length);

    const daily = sampleClean(30);
    const dailyCtx = makeShowcaseContext(permissiveStub(30), daily);
    const dailyRolling = runShowcase(dailyCtx).find((r) => r.name === "rolling_mean_series");
    expect(dailyRolling?.series?.[0]?.data[0]?.label).toMatch(/^\d{4}-\d{2}-\d{2}$/);
  });

  it("downsample showcase plots bucket aggregates at bucket-start times", () => {
    const clean = sampleClean(30);
    const ctx = makeShowcaseContext(permissiveStub(30), clean);
    const result = runShowcase(ctx).find((r) => r.name === "downsample_series");
    const data = result?.series?.[0]?.data ?? [];
    // The stub returns 8 bucket values; bucket starts are first + k*bucket
    // (bucket = 4 monthly gaps), so labels must be those dates, not "0","1",...
    const bucket = 4n * 2678400000n;
    const starts = bucketStartTimestamps(0n, bucket, data.length);
    expect(data.map((p) => p.label)).toEqual(starts.map((s) => formatDateMs(s)));
    expect(data[0]?.label).not.toBe("0");
  });

  it("downsample runner passes an exclusive end just past the last sample", () => {
    // Regression: the range ended at last + medianGap, so whenever the
    // bucket did not divide it exactly the final bucket started after
    // the last sample and the export rejected it as [EMPTY_BUCKET]
    // (bucketMultiplier=1 failed on every bundled fixture).
    const clean = sampleClean(30);
    const stub = permissiveStub(clean.values.length) as unknown as Record<string, unknown>;
    let seen: { start: bigint; end: bigint; bucket: bigint } | null = null;
    stub.downsample_series = (
      _ts: unknown,
      _values: unknown,
      start: bigint,
      end: bigint,
      bucket: bigint,
    ) => {
      seen = { start, end, bucket };
      return Float64Array.from([1, 2, 3]);
    };
    const result = runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
    ).find((r) => r.name === "downsample_series");
    expect(result?.status, result?.summary).toBe("ok");
    const first = clean.timestamps[0] as bigint;
    const last = clean.timestamps[clean.timestamps.length - 1] as bigint;
    expect(seen).toEqual({ start: first, end: last + 1n, bucket: 4n * 2678400000n });
  });

  it("labels upsampled charts with grid dates, not bare indices", () => {
    // Regression: the upsample runners passed no timestamps, so
    // points() labelled them "0","1","2",… — a date-less axis that
    // cannot be compared with the observed series. Point k must be
    // labelled first + k*step (the grid the runner requested).
    const clean = sampleClean(30);
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    const results = runShowcase(ctx);
    const step = 2678400000n; // sampleClean's monthly gap
    for (const name of ["upsample_series_linear", "upsample_series"]) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("ok");
      const data = result?.series?.[0]?.data ?? [];
      expect(data.length, name).toBeGreaterThan(1);
      expect(data.map((p) => p.label)).toEqual(
        data.map((_, k) => formatDateMs(BigInt(k) * step)),
      );
      expect(data[0]?.label).not.toBe("0");
    }
  });

  it("upsample runners pass last+1 as the exclusive grid end and include the endpoint at small n", () => {
    // Regression (real WASM): passing `last` as grid_end dropped
    // the final point of the half-open grid — n=2 yielded a
    // 1-point "upsampled" series and n=3 yielded 2 points ending
    // before the last observation. The stub mirrors the real
    // half-open rule (points are first + k*step < end) so the
    // recorded end and the returned point count both pin it.
    for (const n of [2, 3]) {
      const clean = sampleClean(n);
      const stub = permissiveStub(n) as unknown as Record<string, unknown>;
      const seenEnds: Record<string, bigint> = {};
      const grid = (name: string) => (
        _ts: readonly bigint[],
        vals: readonly number[],
        first: bigint,
        end: bigint,
        step: bigint,
      ) => {
        seenEnds[name] = end;
        const out: number[] = [];
        for (let t = first, k = 0; t < end; t += step, k += 1) {
          out.push(vals[k] as number);
        }
        return Float64Array.from(out);
      };
      stub.upsample_series_linear = grid("upsample_series_linear");
      stub.upsample_series = grid("upsample_series");
      const results = runShowcase(
        makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
      );
      const last = clean.timestamps[n - 1] as bigint;
      for (const name of ["upsample_series_linear", "upsample_series"]) {
        expect(seenEnds[name], `${name} n=${n}`).toBe(last + 1n);
        const result = results.find((r) => r.name === name);
        expect(result?.status, `${name} n=${n}`).toBe("ok");
        expect(result?.summary, `${name} n=${n}`).toContain(`n=${n}`);
        const data = result?.series?.[0]?.data ?? [];
        expect(data, `${name} n=${n}`).toHaveLength(n);
        expect(data[data.length - 1]?.value, `${name} n=${n}`).toBe(
          clean.values[n - 1] as number,
        );
        expect(data[data.length - 1]?.label, `${name} n=${n}`).toBe(
          formatDateMs(last),
        );
      }
    }
  });

  it("ADF and feature-selection runners use valid parameters at n=8", () => {
    // Real-WASM domains: ADF lag <= floor(n/2)-2 (=2 at n=8) and
    // feature selection needs >= 3 target rows (maxLag 5 at n=8).
    // The stub enforces both, so passing today means the runners
    // request parameters the real exports accept.
    const clean = sampleClean(8);
    const stub = permissiveStub(8) as unknown as Record<string, unknown>;
    const seen: string[] = [];
    stub.augmented_dickey_fuller_series = (
      _t: unknown,
      _v: unknown,
      lag: number,
    ) => {
      seen.push(`adf:${lag}`);
      if (lag > 2) {
        throw new Error(`[LAG_TOO_LARGE] lag ${lag} exceeds the maximum allowed lag 2`);
      }
      return Float64Array.from([0, 0.5, -3, -2, -1]);
    };
    stub.lag_features_series = (
      _t: unknown,
      _v: readonly number[],
      maxLag: number,
    ) => {
      seen.push(`lag:${maxLag}`);
      return Float64Array.from({ length: Math.max(0, (8 - maxLag) * maxLag) }, () => 1);
    };
    stub.feature_selection_series = (
      _f: unknown,
      target: readonly number[],
      nf: number,
    ) => {
      seen.push(`feat:${nf}:${target.length}`);
      if (target.length < 3) {
        throw new Error("[INSUFFICIENT_SAMPLES] at least 3 required");
      }
      return Float64Array.from([
        ...Array.from({ length: nf }, () => 0.5),
        ...Array.from({ length: nf }, (_, i) => i),
      ]);
    };
    stub.ar_forecast_series = (
      _t: unknown,
      _v: unknown,
      order: number,
      horizon: number,
    ) => {
      seen.push(`ar:${order}`);
      if (order > 2) {
        throw new Error("[INSUFFICIENT_SAMPLES] AR order too large for train slice");
      }
      return Float64Array.from([...Array.from({ length: horizon }, () => 5), 1, 2, 3]);
    };
    const results = runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
    );
    const byName = (name: string) => results.find((r) => r.name === name);
    expect(byName("augmented_dickey_fuller_series")?.status).toBe("ok");
    expect(byName("augmented_dickey_fuller_series")?.summary).toContain("lag 2");
    expect(seen).toContain("adf:2");
    expect(byName("feature_selection_series")?.status).toBe("ok");
    expect(seen).toContain("feat:5:3");
    expect(byName("ar_forecast_series")?.status).toBe("ok");
    expect(seen).toContain("ar:2");
  });

  it("ADF runner falls back to a smaller lag when the largest valid lag is singular", () => {
    const clean = sampleClean(8);
    const stub = permissiveStub(8) as unknown as Record<string, unknown>;
    stub.augmented_dickey_fuller_series = (
      _t: unknown,
      _v: unknown,
      lag: number,
    ) => {
      if (lag >= 2) throw new Error("[SINGULAR_DESIGN] singular design");
      return Float64Array.from([0, 0.5, -3, -2, -1]);
    };
    const results = runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
    );
    const adf = results.find((r) => r.name === "augmented_dickey_fuller_series");
    expect(adf?.status).toBe("ok");
    expect(adf?.summary).toContain("lag 1");
  });

  it("ADF runner honours a max-lag input above the preferred lag", () => {
    // Regression: runAdfTest capped every explicit lag at 4, so the
    // showcase's max-lag input did nothing above 4 even when the series'
    // domain allowed it (n=100 allows 48 under regression "c").
    const clean = sampleClean(100);
    const stub = permissiveStub(100) as unknown as Record<string, unknown>;
    const seen: number[] = [];
    stub.augmented_dickey_fuller_series = (
      _t: unknown,
      _v: unknown,
      lag: number,
    ) => {
      seen.push(lag);
      return Float64Array.from([0, 0.5, -3, -2, -1, lag]);
    };
    const result = runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
      { augmented_dickey_fuller_series: { maxLag: 10 } },
    ).find((r) => r.name === "augmented_dickey_fuller_series");
    expect(result?.status).toBe("ok");
    expect(result?.summary).toContain("lag 10");
    expect(seen).toEqual([10]);
  });

  it("AR runner falls back to a smaller order when the design is singular", () => {
    const clean = sampleClean(30);
    const stub = permissiveStub(30) as unknown as Record<string, unknown>;
    stub.ar_forecast_series = (
      _t: unknown,
      _v: unknown,
      order: number,
      horizon: number,
    ) => {
      if (order >= 2) throw new Error("[SINGULAR_DESIGN] singular design");
      return Float64Array.from([...Array.from({ length: horizon }, () => 5), 1, 2, 3]);
    };
    const results = runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
    );
    const ar = results.find((r) => r.name === "ar_forecast_series");
    expect(ar?.status).toBe("ok");
    expect(ar?.summary).toContain("AR(1)");
  });

  it("feature-selection score chart labels are lags 1..N, not indices 0..N-1", () => {
    const clean = sampleClean(30);
    const ctx = makeShowcaseContext(permissiveStub(30), clean);
    const result = runShowcase(ctx).find((r) => r.name === "feature_selection_series");
    expect(result?.status).toBe("ok");
    const labels = result?.series?.[0]?.data.map((p) => p.label) ?? [];
    expect(labels[0]).toBe("1");
    expect(labels[11]).toBe("12");
  });

  it("upsample runners keep date labels on hourly data too", () => {
    const hourly: CleanSeries = {
      ...sampleClean(30),
      timestamps: BigInt64Array.from(
        Array.from({ length: 30 }, (_, i) => BigInt(Date.UTC(2024, 0, 1) + i * 3_600_000)),
      ),
    };
    const ctx = makeShowcaseContext(permissiveStub(30), hourly);
    const result = runShowcase(ctx).find((r) => r.name === "upsample_series_linear");
    const labels = result?.series?.[0]?.data.map((p) => p.label) ?? [];
    expect(labels[0]).toBe("2024-01-01 00:00");
    expect(labels[1]).toBe("2024-01-01 01:00");
  });

  it("tryZones discovers the axis's own zone when UTC fails (DST regression)", () => {
    // Regression (real WASM, bundled NY fixture): tryZones used to
    // abort on the first non-zone error, so an axis that is irregular
    // in UTC but a clean business-day axis in America/New_York never
    // reached the New York trial. The first successful zone now wins
    // and is reported; when every zone fails the FIRST error is
    // thrown (never a later zone's), so failures are not masked.
    const seen: string[] = [];
    const discovered = tryZones((zone) => {
      seen.push(zone);
      if (zone === "UTC") {
        throw new Error("[IRREGULAR_FREQUENCY] irregular axis in UTC");
      }
      return "B";
    });
    expect(discovered).toEqual({ value: "B", zone: "America/New_York" });
    expect(seen).toEqual(["UTC", "America/New_York"]);

    const allZones: string[] = [];
    expect(() =>
      tryZones((zone) => {
        allZones.push(zone);
        throw new Error(`[IRREGULAR_FREQUENCY] irregular in ${zone}`);
      }),
    ).toThrow(/irregular in UTC/); // first zone's error, not the last
    expect(allZones).toEqual(["UTC", "America/New_York", "Europe/London"]);
  });

  it("tryZones still retries on UNKNOWN_TIME_ZONE and throws the first error when all zones fail", () => {
    const seen: string[] = [];
    const retried = tryZones((zone) => {
      seen.push(zone);
      if (zone === "UTC") {
        throw new Error("[UNKNOWN_TIME_ZONE] no such zone");
      }
      return `in ${zone}`;
    });
    expect(retried).toEqual({ value: "in America/New_York", zone: "America/New_York" });
    expect(seen).toEqual(["UTC", "America/New_York"]);

    const zones: string[] = [];
    expect(() =>
      tryZones((zone) => {
        zones.push(zone);
        throw new Error(`[UNKNOWN_TIME_ZONE] unknown ${zone}`);
      }),
    ).toThrow(/unknown UTC/); // first zone's error, not the last
    expect(zones).toEqual(["UTC", "America/New_York", "Europe/London"]);
  });

  it("a linear series gets a null showcase period, labelled as a fallback where used", () => {
    // sampleClean is an exact linear series (100 + 3i): linear
    // detrending leaves only rounding noise, so no period may be
    // presented as detected. Runners that require one use the
    // labelled fallback instead of an invented 12.
    const clean = sampleClean(30);
    const ctx = makeShowcaseContext(permissiveStub(clean.values.length), clean);
    expect(ctx.period).toBeNull();
    const results = runShowcase(ctx);
    const seasonal = results.find((r) => r.name === "seasonal_decompose_series");
    expect(seasonal?.status).toBe("ok");
    expect(seasonal?.summary).toContain("no seasonal period detected");
    const naive = results.find((r) => r.name === "seasonal_naive_forecast_series");
    expect(naive?.status).toBe("ok");
    expect(naive?.summary).toContain("no seasonal period detected");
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

describe("showcase inputs and timing", () => {
  it("times every runner and reports non-negative durations", () => {
    const clean = sampleClean();
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(clean.values.length), clean),
    );
    for (const result of results) {
      expect(Number.isFinite(result.durationMs), result.name).toBe(true);
      expect(result.durationMs, result.name).toBeGreaterThanOrEqual(0);
    }
  });

  it("dominant_fft_series reconciles its raw bin period with the axis cadence and pipeline period", () => {
    const clean = sampleClean();
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(clean.values.length), clean),
    );
    const card = results.find((result) => result.name === "dominant_fft_series");
    expect(card?.status).toBe("ok");
    const labels = (card?.details ?? []).map((detail) => detail.label);
    expect(labels).toContain("median sample interval");
    expect(labels).toContain("period span (samples x interval)");
    expect(labels).toContain("inferred frequency");
    expect(labels).toContain("pipeline seasonal period (observations)");
    expect(
      card?.details?.find((detail) => detail.label === "inferred frequency")?.value,
    ).toBe("MS");
  });

  it("declares unique, well-formed inputs for every parameterised entry", () => {
    for (const entry of SHOWCASE) {
      const keys = (entry.params ?? []).map((spec) => spec.key);
      expect(new Set(keys).size, entry.name).toBe(keys.length);
      for (const spec of entry.params ?? []) {
        const where = `${entry.name}.${spec.key}`;
        expect(["number", "text", "boolean", "select"], where).toContain(spec.kind);
        if (spec.kind === "select") {
          expect(spec.options, where).toBeDefined();
          expect(spec.options, where).toContain(String(spec.defaultValue));
        }
      }
    }
  });

  it("exposes inputs for every export that takes arguments", () => {
    // Only the genuinely no-argument exports may have no controls.
    const noArgs = new Set([
      "crate_version",
      "placeholder_mean",
      "largest_gap_ms",
      "dominant_fft_series",
    ]);
    for (const entry of SHOWCASE) {
      if (!noArgs.has(entry.name)) {
        expect((entry.params ?? []).length, entry.name).toBeGreaterThan(0);
      }
    }
  });

  it("merges overrides into the running context and ignores stale keys", () => {
    const clean = sampleClean(30);
    const stub = permissiveStub(30) as unknown as Record<string, unknown>;
    const seen: number[] = [];
    stub.differenced_series = (_t: unknown, _v: unknown, lag: number) => {
      seen.push(lag);
      return Float64Array.from([1, 2, 3]);
    };
    const results = runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
      { differenced_series: { lag: 4, notAnInput: 99 } },
    );
    expect(seen).toEqual([4]);
    const params = results.find((r) => r.name === "differenced_series")?.params ?? [];
    expect(params.map((state) => [state.spec.key, state.value])).toEqual([["lag", 4]]);
  });

  it("a horizon/training-fraction override reaches the forecast call", () => {
    const clean = sampleClean(30);
    const stub = permissiveStub(30) as unknown as Record<string, unknown>;
    const seen: { horizon: number; train: number }[] = [];
    stub.simple_exponential_smoothing_forecast_series = (
      _t: unknown,
      values: readonly number[],
      horizon: number,
    ) => {
      seen.push({ horizon, train: values.length });
      return Float64Array.from([
        ...Array.from({ length: horizon }, () => 5),
        1,
        2,
        3,
      ]);
    };
    runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
      {
        simple_exponential_smoothing_forecast_series: {
          horizon: 3,
          trainFraction: 0.5,
        },
      },
    );
    expect(seen).toEqual([{ horizon: 3, train: 15 }]);
  });

  it("turns invalid numeric input into a clear error card", () => {
    const clean = sampleClean(30);
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(30), clean),
      { differenced_series: { lag: "" } },
    );
    const result = results.find((r) => r.name === "differenced_series");
    expect(result?.status).toBe("error");
    expect(result?.summary).toContain('parameter "lag"');
    expect(result?.summary).not.toContain("NaN");
  });

  it("anchors count-window charts at the real emitted timestamps for any minPeriods/window", () => {
    // Regression: anchors were reconstructed from the full-window offset
    // (floor(window/2) for centred), so a smaller minPeriods kept the
    // export's early partial windows but the chart dropped their labels
    // (and truncated the series); even windows and window > n were off.
    const clean = sampleClean(10);
    const all = [...clean.timestamps].map((timestamp) => formatDateMs(timestamp));
    const labels = (
      kind: string,
      window: number,
      minPeriods: number,
      emitted: number,
    ): string[] => {
      const stub = permissiveStub(10) as unknown as Record<string, unknown>;
      stub.rolling_mean_window_series = () =>
        Float64Array.from({ length: emitted }, () => 1);
      const results = runShowcase(
        makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
        { rolling_mean_window_series: { kind, window, minPeriods } },
      );
      const result = results.find((r) => r.name === "rolling_mean_window_series");
      expect(result?.status, `${kind} ${window}/${minPeriods}`).toBe("ok");
      return result?.series?.[1]?.data.map((point) => point.label) ?? [];
    };
    // Centred, minPeriods 1: every anchor emits (the full-window offset
    // used to start at 2).
    expect(labels("centred", 5, 1, 10)).toEqual(all);
    // Even window: minPeriods 2 still emits from anchor 0.
    expect(labels("centred", 4, 2, 10)).toEqual(all);
    // Window longer than the series: every anchor's window is clipped
    // to the whole series.
    expect(labels("centred", 100, 5, 10)).toEqual(all);
    // Trailing windows emit as a suffix; forward windows as a prefix.
    expect(labels("trailing_count", 5, 3, 8)).toEqual(all.slice(2));
    expect(labels("forward", 5, 3, 8)).toEqual(all.slice(0, 8));
  });

  it("rejects count-window inputs the export cannot use instead of truncating them", () => {
    const clean = sampleClean(10);
    for (const [overrides, pattern] of [
      [{ minPeriods: 0 }, /"minPeriods"/],
      [{ minPeriods: 6 }, /"minPeriods"/],
      [{ window: 0 }, /"window"/],
      [{ window: 2.5 }, /"window"/],
    ] as const) {
      const results = runShowcase(
        makeShowcaseContext(permissiveStub(10), clean),
        { rolling_mean_window_series: overrides },
      );
      const result = results.find((r) => r.name === "rolling_mean_window_series");
      expect(result?.status).toBe("error");
      expect(result?.summary).toMatch(pattern);
    }
  });

  it("rejects out-of-range fit fractions and window ends instead of clamping them", () => {
    const clean = sampleClean(10);
    const cases: [string, Record<string, ShowcaseParamValue>, RegExp][] = [
      // Both fit-fraction runners used Math.max(1, ...) on any typed
      // value: 0 fitted a single row (one-hot then failed with a
      // misleading UNKNOWN_CATEGORY) and 2 fitted "200%" of the rows.
      ["scale_matrix_series", { fitFraction: 0 }, /"fitFraction".*\[0\.1, 1\]/],
      ["scale_matrix_series", { fitFraction: 1.5 }, /"fitFraction".*\[0\.1, 1\]/],
      ["one_hot_encode_series", { fitFraction: 0 }, /"fitFraction".*\[0\.1, 1\]/],
      ["one_hot_encode_series", { fitFraction: 2 }, /"fitFraction".*\[0\.1, 1\]/],
      // endFraction=0 is an empty window, which the export always
      // rejects; it must be a named error, not an opaque WASM one.
      ["placeholder_count_in_window", { endFraction: 0 }, /"endFraction".*\(0, 1\]/],
      ["placeholder_count_in_window", { endFraction: 1.2 }, /"endFraction".*\(0, 1\]/],
      // A positive fraction below 1/n still selects zero samples.
      ["placeholder_count_in_window", { endFraction: 0.05 }, /selects no samples.*1\/10/],
      // concat_series partitions must both be non-empty: 0/1 always
      // create a zero-length part and 0.05 floors to zero on 10 samples.
      ["concat_series", { firstFraction: 0 }, /"firstFraction".*\(0, 1\)/],
      ["concat_series", { firstFraction: 1 }, /"firstFraction".*\(0, 1\)/],
      ["concat_series", { firstFraction: 0.05 }, /leaves a part empty.*1\/10/],
    ];
    for (const [name, overrides, pattern] of cases) {
      const results = runShowcase(
        makeShowcaseContext(permissiveStub(10), clean),
        { [name]: overrides },
      );
      const result = results.find((r) => r.name === name);
      expect(result?.status, `${name} ${JSON.stringify(overrides)}`).toBe("error");
      expect(result?.summary, `${name} ${JSON.stringify(overrides)}`).toMatch(pattern);
    }
  });

  it("accepts the edge fit fraction and the whole-series window end", () => {
    const clean = sampleClean(10);
    const results = runShowcase(makeShowcaseContext(permissiveStub(10), clean), {
      scale_matrix_series: { fitFraction: 1 },
      one_hot_encode_series: { fitFraction: 0.1 },
      placeholder_count_in_window: { endFraction: 1 },
      concat_series: { firstFraction: 0.1 },
    });
    for (const name of [
      "scale_matrix_series",
      "one_hot_encode_series",
      "placeholder_count_in_window",
      "concat_series",
    ]) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, `${name}: ${result?.summary}`).toBe("ok");
    }
  });

  it("describes the count window by the samples it selects instead of rounding to 100%", () => {
    const clean = sampleClean(10);
    const run = (endFraction: number) =>
      runShowcase(makeShowcaseContext(permissiveStub(10), clean), {
        placeholder_count_in_window: { endFraction },
      }).find((r) => r.name === "placeholder_count_in_window");
    // floor(10 × 0.999) = 9 samples: the old summary rounded the
    // fraction to "100%" while still excluding the last sample.
    const partial = run(0.999);
    expect(partial?.status).toBe("ok");
    expect(partial?.summary).toContain("9 of 10");
    expect(partial?.summary).not.toContain("100%");
    // Only the full window is described as covering all samples.
    const whole = run(1);
    expect(whole?.status).toBe("ok");
    expect(whole?.summary).toContain("10 of 10");
  });

  it("rejects invalid text and fractional segment inputs instead of silently reinterpreting them", () => {
    const clean = sampleClean(30);
    const cases: [string, Record<string, ShowcaseParamValue>, RegExp][] = [
      ["seasonal_naive_forecast_options_series", { periodCandidates: "12,oops" }, /period candidates/],
      ["calendar_sine_series", { periods: "day,fortnight" }, /unknown period/],
      ["welch_psd_series", { nperseg: 16.5 }, /"nperseg"/],
      ["welch_psd_series", { noverlap: 8.5 }, /"noverlap"/],
      ["spectrogram_series", { nperseg: 16.5 }, /"nperseg"/],
    ];
    for (const [name, overrides, pattern] of cases) {
      const results = runShowcase(
        makeShowcaseContext(permissiveStub(30), clean),
        { [name]: overrides },
      );
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("error");
      expect(result?.summary, name).toMatch(pattern);
    }
  });

  it("reuses unchanged entries when only one function's inputs change", () => {
    const clean = sampleClean(30);
    const stub = permissiveStub(30) as unknown as Record<string, unknown>;
    let differencedCalls = 0;
    let smoothedCalls = 0;
    stub.differenced_series = (_t: unknown, _v: unknown, lag: number) => {
      differencedCalls += 1;
      return Float64Array.from([lag]);
    };
    stub.ewma_series = () => {
      smoothedCalls += 1;
      return Float64Array.from({ length: 30 }, () => 1);
    };
    const cache: ShowcaseRunCache = new Map();
    const ctx = makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean);
    runShowcase(ctx, {}, cache);
    expect([differencedCalls, smoothedCalls]).toEqual([1, 1]);
    // Only differenced_series' input changed: it re-runs, the rest reuse
    // their previous results instead of executing all 91 again.
    runShowcase(ctx, { differenced_series: { lag: 2 } }, cache);
    expect([differencedCalls, smoothedCalls]).toEqual([2, 1]);
  });

  it("rejects fractional observation counts that index result matrices", () => {
    const clean = sampleClean(30);
    const cases: [string, Record<string, ShowcaseParamValue>][] = [
      ["differenced_series", { lag: 1.5 }],
      ["lag_features_series", { maxLag: 2.5 }],
      ["scale_matrix_series", { maxLag: 2.5 }],
      ["feature_selection_series", { maxLag: 2.5 }],
      ["autocorrelation_series", { maxLag: 2.5 }],
      ["augmented_dickey_fuller_series", { maxLag: 1.5 }],
      ["descriptive_stats_series", { ddof: 0.5 }],
      // u32 order/lag/count inputs at the boundary: a fraction would be
      // silently truncated (or a negative value wrapped) by WASM.
      ["arima_forecast_series", { p: 1.5 }],
      ["arima_forecast_series", { maxOrder: 1.5 }],
      ["ar_forecast_series", { maxOrder: 1.5 }],
      ["ar_forecast_options_series", { order: 1.5 }],
      ["ar_forecast_options_series", { maxOrder: 1.5 }],
      ["ar_exog_forecast_series", { order: 1.5 }],
      ["ar_direct_forecast_series", { order: 1.5 }],
      ["kpss_test_series", { nlags: 1.5 }],
      ["phillips_perron_series", { lags: 1.5 }],
      ["arch_lm_test_series", { lags: 1.5 }],
      ["garch_volatility_series", { horizon: 1.5 }],
      ["gjr_garch_volatility_series", { horizon: 1.5 }],
      ["egarch_volatility_series", { horizon: 1.5 }],
      ["residual_diagnostics_series", { maxLag: 1.5 }],
      ["residual_diagnostics_series", { modelDf: 1.5 }],
      ["sort_series", { sampleCount: 1.5 }],
      ["deduplicate_series", { sampleCount: 1.5 }],
    ];
    for (const [name, overrides] of cases) {
      const results = runShowcase(
        makeShowcaseContext(permissiveStub(30), clean),
        { [name]: overrides },
      );
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("error");
      expect(result?.summary, name).toContain("must be an integer");
    }
  });

  it("rejects observation counts above the u32 boundary instead of wrapping them", () => {
    // wasm-bindgen converts a JS number to u32 modulo 2^32: 4294967296
    // becomes 0 (a typed ddof silently computed with 0) and -1 becomes
    // 4294967295. Every u32 input must reject both, and the exact upper
    // boundary must still be accepted.
    const clean = sampleClean(30);
    expect(MAX_U32).toBe(0xffff_ffff);
    const cases: [string, Record<string, ShowcaseParamValue>, RegExp][] = [
      ["descriptive_stats_series", { ddof: MAX_U32 + 1 }, /"ddof".*\[0, 4294967295\]/],
      ["descriptive_stats_series", { ddof: -1 }, /"ddof".*\[0, 4294967295\]/],
      ["arima_forecast_series", { p: MAX_U32 + 1 }, /"p".*\[0, 4294967295\]/],
      ["arima_forecast_series", { maxOrder: MAX_U32 + 1 }, /"maxOrder".*\[0, 4294967295\]/],
      ["kpss_test_series", { nlags: MAX_U32 + 1 }, /"nlags".*\[0, 4294967295\]/],
      ["phillips_perron_series", { lags: MAX_U32 + 1 }, /"lags".*\[0, 4294967295\]/],
      ["arch_lm_test_series", { lags: MAX_U32 + 1 }, /"lags".*\[0, 4294967295\]/],
      ["garch_volatility_series", { horizon: MAX_U32 + 1 }, /"horizon".*\[1, 4294967295\]/],
      ["gjr_garch_volatility_series", { horizon: MAX_U32 + 1 }, /"horizon".*\[1, 4294967295\]/],
      ["egarch_volatility_series", { horizon: MAX_U32 + 1 }, /"horizon".*\[1, 4294967295\]/],
      ["residual_diagnostics_series", { maxLag: MAX_U32 + 1 }, /"maxLag".*\[1, 4294967295\]/],
      ["residual_diagnostics_series", { modelDf: MAX_U32 + 1 }, /"modelDf".*\[0, 4294967295\]/],
      ["autocorrelation_series", { maxLag: MAX_U32 + 1 }, /"maxLag".*\[0, 4294967295\]/],
      ["augmented_dickey_fuller_series", { maxLag: MAX_U32 + 1 }, /"maxLag".*\[0, 4294967295\]/],
      // period/horizon/period candidates/offsets are u32 too, but are
      // read through their own helpers rather than integerParam.
      ["seasonal_decompose_series", { period: MAX_U32 + 1 }, /"period".*\[0, 4294967295\]/],
      ["simple_exponential_smoothing_forecast_series", { horizon: MAX_U32 + 1 }, /"horizon".*\[1, 4294967295\]/],
      ["seasonal_naive_forecast_options_series", { periodCandidates: String(MAX_U32 + 1) }, /period candidates.*4294967295/],
      ["lag_lead_features_series", { lags: String(MAX_U32 + 1) }, /offsets.*4294967295/],
    ];
    for (const [name, overrides, pattern] of cases) {
      const results = runShowcase(
        makeShowcaseContext(permissiveStub(30), clean),
        { [name]: overrides },
      );
      const result = results.find((r) => r.name === name);
      expect(result?.status, `${name} ${JSON.stringify(overrides)}`).toBe("error");
      expect(result?.summary, `${name} ${JSON.stringify(overrides)}`).toMatch(pattern);
    }
    // The largest u32 itself is a valid input (the stub accepts it).
    const boundary = runShowcase(
      makeShowcaseContext(permissiveStub(30), clean),
      { descriptive_stats_series: { ddof: MAX_U32 } },
    ).find((r) => r.name === "descriptive_stats_series");
    expect(boundary?.status, boundary?.summary).toBe("ok");
  });

  it("names the charted count-window selected column from the column list", () => {
    const clean = sampleClean(30);
    const run = (columns: string) =>
      runShowcase(
        makeShowcaseContext(permissiveStub(30), clean),
        { rolling_features_window_selected_series: { columns } },
      ).find((result) => result.name === "rolling_features_window_selected_series");
    // The default column order starts with median, so a hard-coded
    // "mean" legend mislabelled the plotted values.
    const medianFirst = run("median,mean");
    expect(medianFirst?.status).toBe("ok");
    expect(medianFirst?.series?.[0]?.name).toContain("selected median");
    expect(medianFirst?.summary).toContain('charting "median"');
    const slopeFirst = run("slope,median");
    expect(slopeFirst?.series?.[0]?.name).toContain("selected slope");
  });

  it("keeps every parameterised entry's default at its pre-input value", () => {
    // The air-passenger SES options demo used standard scaling before the
    // inputs existed; a shared preprocessing default must not change it.
    const entry = SHOWCASE.find(
      (candidate) =>
        candidate.name === "simple_exponential_smoothing_forecast_options_series",
    );
    expect(entry?.params?.find((spec) => spec.key === "scale")?.defaultValue).toBe(
      "standard",
    );
  });

  it("offers only select values the WASM parsers accept", () => {
    const paramsOf = (name: string) =>
      SHOWCASE.find((entry) => entry.name === name)?.params ?? [];
    // parse_forecast_transform: ""/"none", "log", "boxcox" only.
    expect(
      paramsOf("seasonal_naive_forecast_options_series").find(
        (spec) => spec.key === "transform",
      )?.options,
    ).toEqual(["", "log", "boxcox"]);
    // parse_forecast_criterion: ""/"none", "AIC", "BIC" only ("t-stat"
    // belongs to the ADF autolag, not the AR order search).
    expect(
      paramsOf("ar_forecast_options_series").find(
        (spec) => spec.key === "criterion",
      )?.options,
    ).toEqual(["", "AIC", "BIC"]);
  });

  it("offsets one-sided and extrapolated seasonal-decomposition trends by the export's real start", () => {
    const clean = sampleClean(12);
    const stub = permissiveStub(12) as unknown as Record<string, unknown>;
    const period = 4;
    const filter = period + 1; // even period -> period + 1 weights
    stub.seasonal_decompose_series = (
      _t: unknown,
      _v: unknown,
      _period: number,
      _model: string,
      _twoSided: boolean,
      extrapolate: string,
    ) => {
      const extrapolated = extrapolate.trim() !== "" && extrapolate.trim() !== "0";
      const trendLength = extrapolated ? 12 : 12 - filter + 1;
      return Float64Array.from([
        ...Array.from({ length: 12 }, () => 0),
        ...Array.from({ length: trendLength }, (_, i) => 100 + i),
        ...Array.from({ length: trendLength }, () => 0),
      ]);
    };
    const run = (params: Record<string, ShowcaseParamValue>) =>
      runShowcase(makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean), {
        seasonal_decompose_series: { period, ...params },
      }).find((result) => result.name === "seasonal_decompose_series");
    const cases: [Record<string, ShowcaseParamValue>, number][] = [
      [{}, 2], // centred: filterLength/2
      [{ twoSided: false }, filter - 1], // one-sided: filterLength-1
      [{ extrapolateTrend: "period" }, 0], // full-length extrapolated trend
      [{ twoSided: false, extrapolateTrend: "2" }, 0],
    ];
    for (const [params, offset] of cases) {
      const result = run(params);
      const where = JSON.stringify(params);
      expect(result?.status, where).toBe("ok");
      const data = result?.series?.[0]?.data ?? [];
      expect(data, where).toHaveLength(offset === 0 ? 12 : 12 - filter + 1);
      expect(data[0]?.label, where).toBe(
        formatDateMs(clean.timestamps[offset] as bigint),
      );
      expect(data[0]?.value, where).toBe(100);
    }
  });

  it("names only the requested calendar-sine periods in the summary", () => {
    const clean = sampleClean(30);
    const result = runShowcase(makeShowcaseContext(permissiveStub(30), clean), {
      calendar_sine_series: { periods: "day,month" },
    }).find((entry) => entry.name === "calendar_sine_series");
    expect(result?.status).toBe("ok");
    expect(result?.summary).toContain("day/month sines");
    expect(result?.summary).not.toContain("week");
    expect(result?.summary).not.toContain("year");
  });

  it("reports a direction-ignoring sort as a descending mismatch", () => {
    const clean = sampleClean(10);
    const stub = permissiveStub(10) as unknown as Record<string, unknown>;
    // A broken export that always returns the ascending order.
    stub.sort_series = (
      timestamps: readonly bigint[],
      values: readonly number[],
    ) => {
      const pairs = Array.from(timestamps, (ts, i) => ({
        ts,
        i,
        value: values[i] as number,
      }));
      pairs.sort((a, b) =>
        a.ts < b.ts ? -1 : a.ts > b.ts ? 1 : a.i - b.i,
      );
      return Float64Array.from(pairs.map((pair) => pair.value));
    };
    const result = runShowcase(
      makeShowcaseContext(stub as unknown as TimeSeriesWasm, clean),
      { sort_series: { direction: "descending" } },
    ).find((entry) => entry.name === "sort_series");
    expect(result?.summary).toContain("matches the expected descending order: false");
  });

  it("option-forecast cards report the export's trailing selected period/order", () => {
    const clean = sampleClean(30);
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(30), clean),
      {
        seasonal_naive_forecast_options_series: { period: 7 },
        holt_winters_forecast_options_series: { period: 7 },
        ar_forecast_options_series: { order: 1 },
        arima_forecast_series: { period: 7 },
      },
    );
    const summary = (name: string) =>
      results.find((result) => result.name === name)?.summary ?? "";
    // The stubs append 12 (period), 12 (period), 2 (order) and ARIMA's
    // aic=10, bic=11, p=q=P=Q=1: those are the values the cards must
    // show, never the input period 7.
    expect(summary("seasonal_naive_forecast_options_series")).toContain(
      "selected period 12",
    );
    expect(summary("holt_winters_forecast_options_series")).toContain(
      "selected period 12",
    );
    expect(summary("ar_forecast_options_series")).toContain("selected order 2");
    expect(summary("arima_forecast_series")).toContain("p=1, q=1, P=1, Q=1");
  });

  it("rejects fractional period/horizon instead of letting WASM truncate them", () => {
    const clean = sampleClean(30);
    const results = runShowcase(
      makeShowcaseContext(permissiveStub(30), clean),
      {
        seasonal_decompose_series: { period: 2.5 },
        simple_exponential_smoothing_forecast_series: { horizon: 2.5 },
      },
    );
    const decomposition = results.find((r) => r.name === "seasonal_decompose_series");
    expect(decomposition?.status).toBe("error");
    expect(decomposition?.summary).toContain('parameter "period"');
    const ses = results.find(
      (r) => r.name === "simple_exponential_smoothing_forecast_series",
    );
    expect(ses?.status).toBe("error");
    expect(ses?.summary).toContain('parameter "horizon"');
  });
});
