// Real-WASM smoke test: runs the *actual* pipeline/showcase code
// against the *actual* built `--target web` package
// (site/public/wasm/, produced by wasm-pack in site/build.sh) over
// every bundled fixture — the stub-based suites cannot catch
// stub-vs-real parameter-domain mismatches (e.g. an ADF lag the
// real export rejects). Skipped (not failed) when the WASM package
// has not been built, so a bare `npm test` stays green; build.sh
// always builds the package first and runs this file explicitly.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { beforeAll, describe, expect, it } from "vitest";

import { forecastFailureSummary, runAutoPipeline } from "./auto-pipeline";
import { parseDroppedCsv } from "./csv";
import { formatDateMs, formatNumber } from "./format";
import {
  runMultivariatePipeline,
  selectMultivariateFeatures,
} from "./multivariate";
import {
  FORECAST_MODEL_KEYS,
  cleanColumnOptions,
  cleanSeries,
  extrapolatedFutureTimestamps,
  forecastTrainCount,
  futureForecastHorizon,
  runAdfTest,
  runAnalysisBundle,
  runMultiFeatureSelection,
  runFeatureRanking,
  runForecastModel,
  selectCleanColumn,
} from "./pipeline";
import {
  backtestSummaryText,
  makeShowcaseContext,
  runShowcase,
  summarizeBacktest,
} from "./showcase";
import { runAnalysisJob } from "./runtime/analysis-job";
import type { OperationContext } from "./runtime/protocol";
import type { ComputeProgress } from "./compute-progress";
import type { CleanSeries } from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

const here = path.dirname(fileURLToPath(import.meta.url)); // site/src/lib
const wasmGluePath = path.join(here, "../../public/wasm/time_series_wasm_v3.js");
const wasmBytesPath = path.join(here, "../../public/wasm/time_series_wasm_v3_bg.wasm");
const fixturesDir = path.join(here, "../../../verification/fixtures");
const hasRealWasm = existsSync(wasmGluePath) && existsSync(wasmBytesPath);

const fixtureCsvs = hasRealWasm
  ? readdirSync(fixturesDir)
      .filter((name) => name.endsWith(".csv"))
      .sort()
  : [];

/** Every bundled showcase dataset, including the site-local weather CSV. */
const showcaseDatasets = hasRealWasm
  ? [
      { name: "weather.csv", file: path.join(here, "fixtures/weather.csv") },
      ...fixtureCsvs.map((name) => ({
        name,
        file: path.join(fixturesDir, name),
      })),
    ]
  : [];

/**
 * Showcase cards allowed to fail on a bundled fixture, mapped to the
 * stable code each must fail with (null for a JS-side explanation with
 * no WASM error code). All other fixtures must run all 91 default cards
 * successfully: the multivariate defaults in particular used to feed the
 * VAR family an exact lag copy of the target, which made one equation
 * fit perfectly (SINGULAR_RESIDUAL_COVARIANCE) and Granger's candidate
 * collinear with the target's own lags (SINGULAR_DESIGN).
 */
const SHOWCASE_ERROR_ALLOWLIST: Record<
  string,
  Record<string, string | null>
> = {
  // Eight observations: below the GARCH/ETS sample minimum, too short for
  // the forecast regressions, a one-hot category only seen in the scored
  // matrix, and a structural seasonal state that no stride can fit.
  "calendar_dst_business_day.csv": {
    garch_volatility_series: "INSUFFICIENT_SAMPLES",
    gjr_garch_volatility_series: "INSUFFICIENT_SAMPLES",
    egarch_volatility_series: "INSUFFICIENT_SAMPLES",
    one_hot_encode_series: "UNKNOWN_CATEGORY",
    rfe_series: "INSUFFICIENT_OBSERVATIONS",
    var_select_order_series: "INSUFFICIENT_OBSERVATIONS",
    ets_forecast_series: "INSUFFICIENT_SAMPLES",
    unobserved_components_forecast_series: null,
    arima_forecast_series: "INSUFFICIENT_OBSERVATIONS",
    ar_exog_forecast_series: "INSUFFICIENT_OBSERVATIONS",
    ar_direct_forecast_series: "INSUFFICIENT_OBSERVATIONS",
    residual_diagnostics_series: "LAG_TOO_LARGE",
  },
  // Regular-grid inference needs a single spacing; this fixture is
  // deliberately irregular, and RFE has more parameters than rows.
  "synthetic_seeded.csv": {
    rfe_series: "INSUFFICIENT_OBSERVATIONS",
    infer_frequency_series: "IRREGULAR_FREQUENCY",
    resample_onto_inferred_grid_series: "IRREGULAR_FREQUENCY",
    align_series_onto_inferred_grid: "IRREGULAR_FREQUENCY",
  },
};

describe.skipIf(!hasRealWasm)("real WASM pipeline (built package)", () => {
  let wasm: TimeSeriesWasm;

  beforeAll(async () => {
    // Same loading shape as lib/wasm.ts, from the filesystem.
    const glueUrl = pathToFileURL(wasmGluePath).href;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const glue: any = await import(/* @vite-ignore */ glueUrl);
    await glue.default({ module_or_path: readFileSync(wasmBytesPath) });
    wasm = glue as unknown as TimeSeriesWasm;
  }, 60_000);

  it("loads the built artefact and reports a crate version", () => {
    expect(typeof wasm.crate_version()).toBe("string");
    expect(wasm.crate_version().length).toBeGreaterThan(0);
  });

  for (const dataset of showcaseDatasets) {
    it(
      `cleanSeries + runAnalysisBundle + default showcase on ${dataset.name}`,
      () => {
        const text = readFileSync(dataset.file, "utf8");
        const parsed = parseDroppedCsv(text, {
          isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
        });
        const clean = cleanSeries(wasm, parsed);
        expect(clean.values.length).toBeGreaterThan(0);
        expect([...clean.values].every((v) => Number.isFinite(v))).toBe(true);

        const bundle = runAnalysisBundle(wasm, clean, {
          method: "pearson",
          model: "holt-winters-additive",
        });
        expect(bundle.clean).toBe(clean);
        // Core sections must really succeed against the real exports
        // (this is what stub-only tests cannot prove).
        expect(bundle.summary.status, bundle.summary.status === "error" ? bundle.summary.message : "").toBe("ok");
        expect(bundle.descriptive.status).toBe("ok");
        if (bundle.descriptive.status === "ok") {
          expect(bundle.descriptive.value).toHaveLength(8);
          expect(bundle.descriptive.value.every((v) => Number.isFinite(v))).toBe(true);
        }
        // Every other section is either ok with finite numbers or a
        // graceful caught [CODE] error — never a crash/undefined.
        for (const section of [
          bundle.acf,
          bundle.pacf,
          bundle.features,
          bundle.forecast,
          bundle.seasonal,
          bundle.downsampled,
        ]) {
          expect(["ok", "error"]).toContain(section.status);
          if (section.status === "error") {
            expect(section.message.length).toBeGreaterThan(0);
          }
        }

        const results = runShowcase(makeShowcaseContext(wasm, clean));
        expect(results).toHaveLength(91);
        for (const result of results) {
          expect(result.summary.length, result.name).toBeGreaterThan(0);
          // An *ok* card must never report a leaked JS `undefined`
          // value (the n=2..3 impute bug). Error cards quote the
          // WASM message verbatim, whose prose may legitimately
          // contain the word ("MAPE is undefined for a zero actual").
          if (result.status === "ok") {
            expect(result.summary, result.name).not.toContain("undefined");
          }
        }
        // Default inputs must succeed everywhere except the documented
        // inherently-inapplicable cards of the tiny/irregular fixtures.
        const errors = Object.fromEntries(
          results
            .filter((result) => result.status === "error")
            .map((result) => [result.name, result.code]),
        );
        expect(errors).toEqual(SHOWCASE_ERROR_ALLOWLIST[dataset.name] ?? {});
      },
      120_000,
    );
  }

  it("hourly weather uses the 24-hour daily period for seasonal forecasts (real WASM)", () => {
    // Playwright regression: the FFT's multi-day synoptic bin won, so
    // Holt-Winters/ARIMA/ETS were handed a ~297 period, blowing budgets
    // and producing degenerate forecasts.
    const text = readFileSync(path.join(here, "fixtures/weather.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    expect(clean.values.length).toBe(744);
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "holt-winters-additive",
    });
    expect(bundle.period).toBe(24);
    expect(bundle.forecast.status).toBe("ok");
    if (bundle.forecast.status === "ok") {
      const outcome = bundle.forecast.value;
      expect(outcome.testMetrics).not.toBeNull();
      // Temperature is in °C: the wrong multi-day period produced 34-49.
      expect(outcome.testMetrics?.rmse ?? Infinity).toBeLessThan(10);
    }
    for (const model of ["ets", "arima"] as const) {
      const outcome = runForecastModel(
        wasm,
        model,
        clean.timestamps,
        clean.values,
        24,
      );
      expect(outcome.forecasts.length, model).toBeGreaterThan(0);
      expect(outcome.forecasts.every((value) => Number.isFinite(value)), model).toBe(true);
    }
    // Holt has no seasonal state; without deseasonalising at the inferred
    // period its undamped trend ran away (held-out RMSE ~27, forecasts
    // reaching -43 °C). The picker now uses the damped, seasonally
    // adjusted options export.
    const holt = runForecastModel(wasm, "holt", clean.timestamps, clean.values, 24);
    expect(holt.testMetrics).not.toBeNull();
    expect(holt.testMetrics?.rmse ?? Infinity).toBeLessThan(10);
    const observedMin = Math.min(...clean.values);
    const observedMax = Math.max(...clean.values);
    for (const value of [...holt.forecasts, ...holt.futureForecasts]) {
      expect(value).toBeGreaterThan(observedMin - 20);
      expect(value).toBeLessThan(observedMax + 20);
    }
    const cards = runShowcase(makeShowcaseContext(wasm, clean));
    const card = (name: string) => cards.find((result) => result.name === name);
    for (const name of [
      "ets_forecast_series",
      "holt_winters_forecast_series",
      "arima_forecast_series",
      "seasonal_decompose_series",
    ]) {
      expect(card(name)?.status, `${name}: ${card(name)?.summary ?? ""}`).toBe("ok");
    }
    // The structural seasonal state at period 24 is too wide for the
    // documented per-call budget on the raw hourly grid; the card must
    // aggregate (surfaced in the summary) rather than fail or silently
    // drop the seasonal term.
    const structural = card("unobserved_components_forecast_series");
    expect(structural?.status, structural?.summary).toBe("ok");
    expect(structural?.summary).toMatch(/aggregated every \d+ samples by mean/);
    expect(structural?.summary).toMatch(/seasonal period 24 → \d+/);
    expect(
      card("dominant_fft_series")?.details?.find(
        (detail) => detail.label === "pipeline seasonal period (observations)",
      )?.value,
    ).toBe("24");
    // Auto mode: the two models that used to fail on the multi-day period
    // (ETS work budget, ARIMA with 0 regression observations) now run,
    // and whatever still fails is named in the prediction stage detail.
    const auto = runAutoPipeline(wasm, clean);
    expect(auto.period).toBe(24);
    const outcomeOf = (model: string) =>
      auto.forecastCandidates.find((candidate) => candidate.model === model)?.outcome;
    expect(outcomeOf("ets")?.status).toBe("ok");
    expect(outcomeOf("arima")?.status).toBe("ok");
    const predictionDetail =
      auto.stages.find((stage) => stage.id === "forecast")?.detail ?? "";
    for (const candidate of auto.forecastCandidates) {
      if (candidate.outcome.status === "error") {
        expect(predictionDetail, candidate.model).toContain(candidate.model);
      }
    }
    if (forecastFailureSummary(auto.forecastCandidates) !== "") {
      expect(predictionDetail).toContain(forecastFailureSummary(auto.forecastCandidates));
    }
    // A usable winner plus any failed model is a partial step: the
    // stepper must not say plain Done (Playwright regression).
    const failedForecasts = auto.forecastCandidates.filter(
      (candidate) => candidate.outcome.status === "error",
    );
    const forecastStage = auto.stages.find((stage) => stage.id === "forecast");
    expect(forecastStage?.status).toBe(
      failedForecasts.length > 0 ? "warning" : "ok",
    );
  }, 120_000);

  it("multi-column weather supports the Manual/exog walkthrough (real WASM)", () => {
    // The manual/exog tutorial loads this bundled example and then supplies
    // future rows: the multivariate card must exist, select at least one CSV
    // column as exogenous, block the models until future values arrive, and
    // run them once the rows match the requested template on the grid.
    const text = readFileSync(path.join(here, "fixtures/weather.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    const auto = runAutoPipeline(wasm, clean);
    expect(auto.multivariate).not.toBeNull();
    const multivariate = auto.multivariate;
    if (multivariate === null) {
      return;
    }
    expect(multivariate.selection.targetName).toBe("temperature_2m");
    const external = multivariate.selection.selected.filter(
      (feature) => feature.kind === "column",
    );
    expect(external.length).toBeGreaterThan(0);
    expect(multivariate.future.ready).toBe(false);
    expect(multivariate.future.reason).toContain("future");

    const horizon = futureForecastHorizon(clean.values.length);
    const futureTimestamps = extrapolatedFutureTimestamps(
      [...clean.timestamps],
      horizon,
    );
    const columns = cleanColumnOptions(clean);
    const lastValue = (name: string) => {
      const column = columns.find((entry) => entry.name === name);
      expect(column, name).toBeDefined();
      return column?.values[column.values.length - 1] ?? 0;
    };
    const futureText = [
      `timestamp_ms,${external.map((feature) => feature.name).join(",")}`,
      ...futureTimestamps.map(
        (timestamp) =>
          `${timestamp},${external.map((feature) => lastValue(feature.name)).join(",")}`,
      ),
    ].join("\n");
    const withFutureRows = runAutoPipeline(wasm, clean, {
      futureRows: parseDroppedCsv(futureText),
    });
    const unblocked = withFutureRows.multivariate;
    expect(unblocked).not.toBeNull();
    if (unblocked === null) {
      return;
    }
    expect(unblocked.future.ready).toBe(true);
    expect(unblocked.future.missingColumns).toEqual([]);
    expect(unblocked.models.length).toBeGreaterThan(0);
    expect(unblocked.models.some((entry) => entry.outcome.status === "ok")).toBe(
      true,
    );
  }, 120_000);

  it("backtest survives zero-crossing temperatures (real WASM)", () => {
    // Playwright regression: a zero held-out temperature made the whole
    // forecast_backtest_series call fail with [ZERO_ACTUAL_VALUE],
    // discarding every fold. MAE/RMSE must still score, MAPE is NaN.
    const text = readFileSync(path.join(here, "fixtures/weather.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    // Index 125 of the fixture is exactly 0.0 °C; this slice keeps it
    // inside the scored window of an origin-5 fold (horizon 1, step 1).
    const timestamps = clean.timestamps.slice(120, 140);
    const values = clean.values.slice(120, 140);
    expect([...values]).toContain(0);
    const raw = wasm.forecast_backtest_series(
      timestamps,
      values,
      "ar",
      1,
      "expanding",
      5,
      1,
      0,
      1,
    );
    expect(raw[raw.length - 1]).toBeNaN();
    expect(Number.isFinite(raw[raw.length - 2])).toBe(true);
    expect(Number.isFinite(raw[raw.length - 3])).toBe(true);
    const summary = summarizeBacktest([...raw]);
    expect(summary.mape).toBeNull();
    expect(Number.isFinite(summary.smape)).toBe(true);
    const summaryText = backtestSummaryText(summary, {
      model: "ar",
      horizon: 1,
    });
    expect(summaryText).toContain("MAPE=unavailable (zero actual in scored window)");
    expect(summaryText).toContain("sMAPE=");
  }, 120_000);

  it("ACF/PACF showcase runners report lag 0 (not ok/NaN) at n=1 against real WASM", () => {
    // Regression: at n=1 maxLag=0, so lag-1 ACF/PACF do not exist; the
    // runners once reported ok cards claiming `lag-1 ACF = NaN`, then
    // rejected the UI-offered maxLag=0 with a misleading sample-count
    // error. maxLag=0 is valid and the export returns [1.0].
    const clean: CleanSeries = {
      timestamps: BigInt64Array.from([0n]),
      values: Float64Array.from([42]),
      extraColumns: [],
      columnNames: ["value"],
      selectedColumnIndex: 0,
      notes: [],
      rawRows: 1,
      duplicatesCollapsed: 0,
      missingFilledBy: null,
      missingCount: 0,
    };
    const results = runShowcase(makeShowcaseContext(wasm, clean));
    for (const name of ["autocorrelation_series", "partial_autocorrelation_series"]) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("ok");
      expect(result?.summary, name).toContain("lag-0");
      expect(result?.summary, name).not.toContain("NaN");
    }
  });

  it(
    "handles a fractional-seconds, missing-marker, multi-column drop",
    () => {
      const rows = Array.from({ length: 24 }, (_, i) => {
        const a = i === 10 ? "" : `${100 + i * 2}`;
        return `${1700000000 + i}.5,${a},${900 - i}`;
      });
      const text = ["timestamp_s,a,b", ...rows].join("\n");
      const parsed = parseDroppedCsv(text, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      });
      const clean = cleanSeries(wasm, parsed);
      expect(clean.columnNames).toEqual(["a", "b"]);
      expect([...clean.values].every((v) => Number.isFinite(v))).toBe(true);

      const selected = selectCleanColumn(clean, 1);
      expect(cleanColumnOptions(selected).map((o) => o.name)).toEqual(["a", "b"]);
      const bundle = runAnalysisBundle(wasm, selected, {
        method: "pearson",
        model: "holt",
      });
      expect(bundle.descriptive.status).toBe("ok");
      if (bundle.descriptive.status === "ok") {
        // Column b runs 900, 899, ... — its sum differs from column a.
        expect(bundle.descriptive.value[1]).toBeGreaterThan(10_000);
      }
      const results = runShowcase(makeShowcaseContext(wasm, selected));
      expect(results).toHaveLength(91);
      for (const result of results) {
        if (result.status === "ok") {
          expect(result.summary, result.name).not.toContain("undefined");
        }
      }
    },
    120_000,
  );

  it("zero-containing sunspots still forecast and score under every additive-capable model (real WASM)", () => {
    // Regression: sunspots contain zero actuals in the training
    // window, so EVERY forecast export failed the whole call with
    // [ZERO_ACTUAL_VALUE] and the page showed no forecast/score from
    // any model. Additive-capable models now recover via the exact
    // shift retry (training MAPE null, MAE/RMSE kept, held-out score
    // kept); Holt-Winters multiplicative still correctly refuses
    // non-positive values.
    const text = readFileSync(path.join(fixturesDir, "sunspots.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    expect([...clean.values].some((v) => v === 0)).toBe(true);
    for (const model of [
      "holt-winters-additive",
      "seasonal-naive",
      "ar",
      "ses",
      "holt",
    ] as const) {
      const outcome = runForecastModel(
        wasm,
        model,
        clean.timestamps,
        clean.values,
        11,
      );
      expect(outcome.zeroActualShift, model).not.toBeNull();
      expect(outcome.trainMetrics?.mape, model).toBeNull();
      expect(Number.isFinite(outcome.trainMetrics?.mae), model).toBe(true);
      expect(Number.isFinite(outcome.trainMetrics?.rmse), model).toBe(true);
      expect(outcome.forecasts.length, model).toBe(outcome.horizon);
      expect(
        outcome.forecasts.every((v) => Number.isFinite(v)),
        model,
      ).toBe(true);
      // Beyond-the-end segment: full-tail horizon (no 48 cap) plus
      // future steps past the last observed sample, all finite.
      expect(outcome.horizon, model).toBe(
        clean.values.length - outcome.trainCount,
      );
      expect(outcome.futureForecasts.length, model).toBe(
        futureForecastHorizon(clean.values.length),
      );
      expect(
        outcome.futureForecasts.every((v) => Number.isFinite(v)),
        model,
      ).toBe(true);
      // Held-out sunspots contain no zero: full MAPE score present.
      expect(outcome.testMetrics, model).not.toBeNull();
      expect(outcome.testMetrics?.mape, model).not.toBeNull();
    }
    expect(() =>
      runForecastModel(wasm, "holt-winters-multiplicative", clean.timestamps, clean.values, 11),
    ).toThrow(/NON_POSITIVE_VALUE/);
    // The showcase forecast runners recover the same way.
    const results = runShowcase(makeShowcaseContext(wasm, clean));
    for (const name of [
      "seasonal_naive_forecast_series",
      "simple_exponential_smoothing_forecast_series",
      "holt_forecast_series",
      "holt_winters_forecast_series",
      "ar_forecast_series",
    ]) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("ok");
      expect(result?.summary, name).toContain("MAPE=unavailable");
    }
  }, 120_000);

  it("New York DST fixture calendar sections succeed in America/New_York (real WASM)", () => {
    // Regression: the bundle hardcoded UTC (irregular there) and the
    // showcase zone trial aborted on the UTC error, so the bundled
    // DST dataset's headline calendar functions all errored even
    // though the axis is a clean "B" grid in America/New_York.
    const text = readFileSync(
      path.join(fixturesDir, "calendar_dst_business_day.csv"),
      "utf8",
    );
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    const bundle = runAnalysisBundle(wasm, clean, {
      method: "pearson",
      model: "holt",
    });
    expect(bundle.frequency).toEqual({ status: "ok", value: "B" });
    expect(bundle.frequencyZone).toBe("America/New_York");
    expect(bundle.regularGrid).toEqual({ status: "ok", value: true });
    expect(bundle.regularGridZone).toBe("America/New_York");
    expect(bundle.inferredGridResample.status).toBe("ok");
    expect(bundle.inferredGridZone).toBe("America/New_York");
    if (bundle.inferredGridResample.status === "ok") {
      expect(bundle.inferredGridResample.value).toHaveLength(8);
    }
    const results = runShowcase(makeShowcaseContext(wasm, clean));
    for (const name of [
      "infer_frequency_series",
      "has_regular_grid_series",
      "resample_onto_inferred_grid_series",
    ]) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("ok");
      expect(result?.summary, name).toContain("America/New_York");
    }
  }, 120_000);

  it("dropped semicolon/tab/multiline/text-column CSVs analyse end-to-end (real WASM)", () => {
    // Regression: the parser rejected `;`/tab-delimited files, quoted
    // multiline fields and files with an extra text column.
    const semi = [
      "timestamp_ms;value;label",
      '1700000000000;10;"first line',
      'second line"',
      "1700086400000;20;plain",
      "1700172800000;30;plain",
      "1700259200000;40;plain",
      "1700345600000;50;plain",
      "1700432000000;60;plain",
    ].join("\n");
    const parsedSemi = parseDroppedCsv(semi, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    expect(parsedSemi.ignoredColumns).toEqual(["label"]);
    const cleanSemi = cleanSeries(wasm, parsedSemi);
    expect([...cleanSemi.values]).toEqual([10, 20, 30, 40, 50, 60]);
    const bundleSemi = runAnalysisBundle(wasm, cleanSemi, {
      method: "pearson",
      model: "holt",
    });
    expect(bundleSemi.descriptive.status).toBe("ok");

    const tabbed = parseDroppedCsv(
      "timestamp_ms\tvalue\n1700000000000\t1,5\n1700086400000\t2\n",
    );
    // Decimal comma is only normalised under a non-comma delimiter:
    // here the tab file's "1,5" reads as 1.5.
    expect([...(tabbed.columns[0] as Float64Array)]).toEqual([1.5, 2]);
  }, 120_000);

  it("small-n lag shapes match their labels against real WASM (n=2 lag-features, n=8 ACF/PACF)", () => {
    // Regression: at n=2 the lag-features summary mapped a fixed
    // 3 rows ("1.000 |  | ") and claimed "(lag1,lag2,lag3)" with
    // maxLag=1; at n=8 the bundle ACF has lags 0..7 and PACF 0..4,
    // not a hardcoded 0..20.
    const cleanOf = (values: number[]): CleanSeries => ({
      timestamps: BigInt64Array.from(
        values.map((_, i) => BigInt(i) * 86_400_000n),
      ),
      values: Float64Array.from(values),
      extraColumns: [],
      columnNames: ["value"],
      selectedColumnIndex: 0,
      notes: [],
      rawRows: values.length,
      duplicatesCollapsed: 0,
      missingFilledBy: null,
      missingCount: 0,
    });

    const two = cleanOf([10, 20]);
    const result = runShowcase(makeShowcaseContext(wasm, two)).find(
      (r) => r.name === "lag_features_series",
    );
    expect(result?.status).toBe("ok");
    expect(result?.summary).toContain("1 rows × 1 lags");
    expect(result?.summary).toContain("(lag1)");
    expect(result?.summary).not.toContain("lag2");
    expect(result?.summary).not.toContain("lag3");
    expect(result?.summary).not.toContain("|  |");
    expect(result?.summary).not.toContain("undefined");

    const eight = cleanOf([3, 5, 4, 6, 5, 7, 6, 8]);
    const bundle = runAnalysisBundle(wasm, eight, {
      method: "pearson",
      model: "holt",
    });
    expect(bundle.acf.status).toBe("ok");
    if (bundle.acf.status === "ok") {
      expect(bundle.acf.value).toHaveLength(8); // lags 0..7
    }
    expect(bundle.pacf.status).toBe("ok");
    if (bundle.pacf.status === "ok") {
      expect(bundle.pacf.value).toHaveLength(5); // lags 0..4
    }
  }, 120_000);

  it("decimal-comma fractional-seconds timestamps and distinct multi-column missing fills work against real WASM", () => {
    // Regression: `timestamp_seconds;…` with `1700000000,5` threw
    // because timestamp cells never got decimal-comma
    // normalization; and a multi-column file whose columns are
    // filled by different methods reported only the last method.
    const parsed = parseDroppedCsv(
      [
        "timestamp_seconds;a;b",
        "1700000000,5;10,5;",
        "1700000001,5;;20",
        "1700000002,5;30;30",
        "1700000003,5;40;40",
      ].join("\n"),
      { isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s) },
    );
    expect(parsed.timestamps).toEqual([
      1700000000500n,
      1700000001500n,
      1700000002500n,
      1700000003500n,
    ]);
    const clean = cleanSeries(wasm, parsed);
    expect([...clean.values].every((v) => Number.isFinite(v))).toBe(true);
    expect(
      [...(clean.extraColumns[0]?.values ?? [])].every((v) =>
        Number.isFinite(v),
      ),
    ).toBe(true);
    // Column a interpolates its interior hole; column b zero-fills
    // its leading hole. Both methods must be reported, in order.
    expect(clean.missingFilledBy).toBe(
      "interpolate_series(linear), impute_series(zero_fill)",
    );
    expect(clean.missingCount).toBe(2);
  }, 120_000);

  it("upsample grids include the final observed point (real WASM half-open grid)", () => {
    // Regression: both upsample exports use a half-open grid
    // (`grid_start + k*step < grid_end`). The site passed `last`
    // as the end, dropping the endpoint (3-point daily -> 2
    // points; showcase n=2 -> 1 point). Pin the real semantics
    // directly, then through the bundle and the showcase.
    const cleanOf = (values: number[]): CleanSeries => ({
      timestamps: BigInt64Array.from(
        values.map((_, i) => BigInt(i) * 86_400_000n),
      ),
      values: Float64Array.from(values),
      extraColumns: [],
      columnNames: ["value"],
      selectedColumnIndex: 0,
      notes: [],
      rawRows: values.length,
      duplicatesCollapsed: 0,
      missingFilledBy: null,
      missingCount: 0,
    });

    const three = cleanOf([10, 20, 30]);
    const step = 86_400_000n;
    const last = three.timestamps[2] as bigint;
    const directExcluded = wasm.upsample_series_linear(
      three.timestamps,
      three.values,
      0n,
      last,
      step,
      86_400_000n,
    );
    expect([...directExcluded]).toEqual([10, 20]); // real half-open rule
    const directIncluded = wasm.upsample_series_linear(
      three.timestamps,
      three.values,
      0n,
      last + 1n,
      step,
      86_400_000n,
    );
    expect([...directIncluded]).toEqual([10, 20, 30]);

    for (const values of [[10, 20], [10, 20, 30]] as const) {
      const clean = cleanOf([...values]);
      const bundle = runAnalysisBundle(wasm, clean, {
        method: "pearson",
        model: "holt",
      });
      expect(bundle.upsampledLinear.status).toBe("ok");
      if (bundle.upsampledLinear.status === "ok") {
        expect(bundle.upsampledLinear.value).toEqual([...values]);
      }
      expect(bundle.upsampledNearest.status).toBe("ok");
      if (bundle.upsampledNearest.status === "ok") {
        expect(bundle.upsampledNearest.value).toEqual([...values]);
      }
      const results = runShowcase(makeShowcaseContext(wasm, clean));
      for (const name of ["upsample_series_linear", "upsample_series"]) {
        const result = results.find((r) => r.name === name);
        expect(result?.status, `${name} n=${values.length}`).toBe("ok");
        expect(result?.summary, `${name} n=${values.length}`).toContain(
          `n=${values.length}`,
        );
        const data = result?.series?.[0]?.data ?? [];
        expect(data, `${name} n=${values.length}`).toHaveLength(values.length);
        expect(data[data.length - 1]?.value).toBe(
          values[values.length - 1] as number,
        );
      }
    }
  }, 120_000);

  it("an all-missing column is a cleaning error against real WASM, never a fabricated zero series", () => {
    // Regression: fillMissing zero-filled ANY interpolation
    // failure, including [ALL_MISSING], so an all-NA column was
    // analysed/forecast/scored as constant zeros. cleanSeries
    // must throw a clear error naming the column instead.
    const sole = parseDroppedCsv(
      "timestamp_ms,value\n0,NA\n86400000,\n172800000,NaN\n259200000,NA\n",
      { isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s) },
    );
    expect(() => cleanSeries(wasm, sole)).toThrow(/no finite observed sample/);
    expect(() => cleanSeries(wasm, sole)).toThrow(/primary column/);

    const multi = parseDroppedCsv(
      "timestamp_ms,a,b\n0,10,NA\n86400000,20,\n172800000,30,NA\n259200000,40,NaN\n",
      { isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s) },
    );
    expect(() => cleanSeries(wasm, multi)).toThrow(/column "b"/);

    // With observed data present the leading-hole zero-fill
    // fallback still works end-to-end against the real exports.
    const sparse = cleanSeries(
      wasm,
      parseDroppedCsv("timestamp_ms,value\n0,\n86400000,9\n172800000,\n", {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    );
    expect([...sparse.values]).toEqual([0, 9, 0]);
    expect(sparse.missingFilledBy).toContain("zero_fill");
  }, 120_000);

  it("parser probes (unterminated quote, headerless decimal-comma, text-placeholder row) hold end-to-end against real WASM", () => {
    // Regression: an unterminated quoted field silently swallowed
    // the rest of the file; headerless semicolon+decimal-comma
    // sniffing re-split fractional-seconds timestamps; and a
    // headerless first row with a text value was dropped as a
    // header. Each now errors explicitly or parses correctly,
    // through the real pipeline.
    expect(() =>
      parseDroppedCsv(
        'timestamp_ms,value,label\n0,10,"open\n86400000,20,plain\n',
        { isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s) },
      ),
    ).toThrow(/CSV line 2: unterminated quoted field/);

    const headerless = parseDroppedCsv(
      "1700000000,5;1,5\n1700000001,5;2,5\n1700000002,5;3,5\n1700000003,5;4,5\n",
      { isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s) },
    );
    expect(headerless.timestamps).toEqual([
      1700000000500n,
      1700000001500n,
      1700000002500n,
      1700000003500n,
    ]);
    expect([...(headerless.columns[0] as Float64Array)]).toEqual([1.5, 2.5, 3.5, 4.5]);
    const cleanHeaderless = cleanSeries(wasm, headerless);
    expect([...cleanHeaderless.values].every((v) => Number.isFinite(v))).toBe(true);

    expect(() =>
      parseDroppedCsv("1700000000000,hello\n1700000001000,5\n", {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    ).toThrow(/CSV line 1/);
    const withText = parseDroppedCsv(
      "1700000000000,hello,10\n1700000001000,world,20\n1700000002000,again,30\n1700000003000,more,40\n",
      { isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s) },
    );
    expect(withText.rowCount).toBe(4);
    expect(withText.ignoredColumns).toEqual(["column2"]);
    const cleanText = cleanSeries(wasm, withText);
    expect([...cleanText.values]).toEqual([10, 20, 30, 40]);
  }, 120_000);

  it("auto pipeline runs NaN removal -> features -> best prediction end-to-end (real WASM)", async () => {
    const { runAutoPipelineFromParsed } = await import("./auto-pipeline");
    // One dropped CSV with a missing interior sample: auto mode must
    // fill it (stage 1), rank lag features by consensus (stage 3),
    // and fit/score every forecast model, picking a best (stage 4) —
    // against the real exports, over the bundled AirPassengers shape
    // plus a hole.
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const lines = text.trim().split("\n");
    const holeAt = 60;
    const [ts, val] = (lines[1 + holeAt] ?? "").split(",");
    lines[1 + holeAt] = `${ts},`;
    void val;
    const parsed = parseDroppedCsv(lines.join("\n"), {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const result = runAutoPipelineFromParsed(wasm, parsed);
    expect(result.clean?.missingCount).toBeGreaterThanOrEqual(1);
    expect([...(result.clean?.values ?? [])].every((v) => Number.isFinite(v))).toBe(true);
    expect(result.stages.map((s) => s.id)).toEqual([
      "clean",
      "analyse",
      "features",
      "forecast",
    ]);
    expect(result.stages[0]?.status).toBe("ok");
    expect(result.stages[0]?.detail).toMatch(/missing sample/);
    expect(result.bestLag?.lag).toBeGreaterThanOrEqual(1);
    expect(result.featureRankings.filter((s) => s.status === "ok").length).toBeGreaterThanOrEqual(3);
    expect(result.forecastCandidates).toHaveLength(FORECAST_MODEL_KEYS.length);
    expect(result.bestForecast).not.toBeNull();
    // The pick must be the head of the ranked leaderboard, on its
    // declared basis — never a training RMSE compared against other
    // models' held-out RMSEs (see rankForecastCandidates).
    const { rankForecastCandidates } = await import("./auto-pipeline");
    const ranked = rankForecastCandidates(result.forecastCandidates);
    expect(result.bestForecast?.basis).toBe(ranked[0]?.basis);
    expect(result.bestForecast?.score).toBe(ranked[0]?.score);
    expect(result.bestForecast?.outcome).toBe(
      ranked[0]?.candidate.outcome.status === "ok"
        ? ranked[0].candidate.outcome.value
        : undefined,
    );
    if (result.bestForecast?.basis === "held-out") {
      expect(Number.isFinite(result.bestForecast?.outcome.testMetrics?.rmse)).toBe(true);
    }
    for (const candidate of result.forecastCandidates) {
      if (candidate.outcome.status === "ok") {
        expect(candidate.outcome.value.forecasts.every((v) => Number.isFinite(v))).toBe(true);
      }
    }
  }, 120_000);

  it("multi-entry selection ranks wind/humidity against temperature and date sines rank too (real WASM)", () => {
    const csv = [
      "timestamp_ms,temperature,wind,humidity",
      "1705276800000,10,10,50",
      "1705280400000,20,30,40",
      "1705284000000,30,20,30",
      "1705287600000,40,50,20",
      "1705291200000,50,40,10",
    ].join("\n");
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(csv, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    );
    const columnsOnly = runMultiFeatureSelection(wasm, clean, "pearson", {
      includeCalendarSines: false,
    });
    expect(columnsOnly.rows.map((row) => row.name)).toEqual(["humidity", "wind"]);
    expect(columnsOnly.rows[0]?.score).toBeCloseTo(-1, 9);
    expect(columnsOnly.rows[1]?.score).toBeCloseTo(0.8, 9);
    expect(columnsOnly.bestPerTarget.map((row) => row.bestName)).toEqual([
      "humidity",
      "temperature",
      "temperature",
    ]);
    // With the sines on, date candidates join the same ranking and
    // the direct sine export is sin(0)/sin(pi/2) at midnight/noon.
    const withSines = runMultiFeatureSelection(wasm, clean, "pearson");
    expect(withSines.zone).toBe("UTC");
    expect(
      withSines.rows.some((row) => row.kind === "calendar" && row.period === "day"),
    ).toBe(true);
    const sine = wasm.calendar_sine_series(
      [1705276800000n, 1705320000000n],
      "day",
      "UTC",
    );
    expect(sine[0]).toBe(0);
    expect(sine[1]).toBe(1);
  }, 120_000);

  it("multi-entry selection can make the day sine the best correlate (real WASM)", () => {
    // Hourly axis over two days with the target following the day
    // fraction exactly: sin(pi * hour/24) is the real day sine, so the
    // day candidate must rank first. The monthly bundled dataset only
    // ever surfaces year/week (day and month are constant at midnight
    // on the 1st), which is exactly the "not only year and week" gap.
    const lines = ["timestamp_ms,temperature"];
    for (let i = 0; i < 48; i += 1) {
      const value = Math.sin(Math.PI * ((i % 24) / 24));
      lines.push(`${1705276800000 + i * 3_600_000},${value}`);
    }
    const clean = cleanSeries(wasm, parseDroppedCsv(lines.join("\n")));
    const selection = runMultiFeatureSelection(wasm, clean, "pearson");
    expect(selection.zone).toBe("UTC");
    expect(selection.rows[0]?.period).toBe("day");
    expect(selection.rows[0]?.name).toBe("date (day sine)");
    expect(selection.rows[0]?.score).toBeCloseTo(1, 9);
    expect(selection.bestPerTarget[0]?.bestPeriod).toBe("day");
    // Every period is accounted for: ranked ones keep their place and
    // any constant sine is listed with its reason instead of vanishing.
    expect(selection.calendarCandidates.map((candidate) => candidate.period)).toEqual([
      "day",
      "week",
      "month",
      "year",
    ]);
  }, 120_000);

  it("manual mutual_info shrinks to the real WASM budget width at n=1838 and n=2000", () => {
    // Boundary against the *real* pair budget (40,000,000 visits =
    // rows^2 x lags): at n=1838 the full 12-lag matrix needs
    // 40,011,312 visits and the real export rejects it with
    // [TOO_MUCH_WORK], so the page must shrink (11 lags at 1838,
    // 10 at the old auto threshold 2000) and still produce a
    // ranking — never a guaranteed failure at a width it chose.
    const series = (n: number) => ({
      timestamps: BigInt64Array.from(
        Array.from({ length: n }, (_, i) => BigInt(i) * 86_400_000n),
      ),
      values: Float64Array.from(
        Array.from(
          { length: n },
          (_, i) => 100 + (i % 13) * 3 + Math.sin(i / 7) * 5 + i * 0.01,
        ),
      ),
    });
    // The real export really does reject full width at n=1838.
    const at1838 = series(1838);
    const fullMatrix = wasm.lag_features_series(at1838.timestamps, at1838.values, 12);
    expect(() =>
      wasm.feature_selection_series(fullMatrix, at1838.values.slice(12), 12, "mutual_info"),
    ).toThrow(/\[TOO_MUCH_WORK\]/);
    for (const [n, expectedWidth] of [
      [1838, 11],
      [2000, 10],
    ] as const) {
      const { timestamps, values } = series(n);
      const ranking = runFeatureRanking(wasm, timestamps, values, "mutual_info");
      expect(ranking.maxLag, `n=${n}`).toBe(expectedWidth);
      expect(ranking.rows, `n=${n}`).toHaveLength(expectedWidth);
      expect(
        ranking.rows.every((row) => Number.isFinite(row.score)),
        `n=${n}`,
      ).toBe(true);
    }
  }, 120_000);

  it("uploaded 1000-sample CSV forecasts to the end and beyond; SES fitted level matches WASM (real WASM)", () => {
    // Ticket regression, end-to-end against the real exports: a
    // 1000-sample upload used to forecast only 48 of the 200
    // held-out samples (stopping mid-series) and never past the
    // last observed sample; SES appeared as a bare straight line.
    const rows = Array.from({ length: 1000 }, (_, i) => {
      const value = 100 + i * 0.5 + 15 * Math.sin((2 * Math.PI * i) / 12);
      return `${1_705_276_800_000 + i * 86_400_000},${value.toFixed(4)}`;
    });
    const parsed = parseDroppedCsv(["timestamp_ms,value", ...rows].join("\n"));
    const clean = cleanSeries(wasm, parsed);
    expect(clean.values.length).toBe(1000);
    const trainCount = forecastTrainCount(1000);
    for (const model of ["ses", "holt", "holt-winters-additive", "seasonal-naive"] as const) {
      const outcome = runForecastModel(wasm, model, clean.timestamps, clean.values, 12);
      expect(outcome.trainCount, model).toBe(trainCount);
      expect(outcome.horizon, model).toBe(1000 - trainCount);
      expect(outcome.forecasts.length, model).toBe(outcome.horizon);
      expect(outcome.futureForecasts.length, model).toBe(futureForecastHorizon(1000));
      expect(outcome.futureRefitOnAllSamples, model).toBe(true);
      expect(outcome.forecasts.every((v) => Number.isFinite(v)), model).toBe(true);
      expect(outcome.futureForecasts.every((v) => Number.isFinite(v)), model).toBe(true);
      if (model === "ses") {
        // Multi-step SES is the constant level (by definition), but
        // the one-step fitted path varies and its final level must
        // agree with the WASM forecast level (both optimise the
        // same SSE; tolerance is 5% of the training range).
        expect(new Set(outcome.forecasts).size, model).toBe(1);
        expect(outcome.sesFitted).not.toBeNull();
        expect(outcome.sesFitted?.values).toHaveLength(trainCount);
        expect(outcome.sesFitted?.values[0]).toBe(clean.values[0]);
        expect(new Set(outcome.sesFitted?.values).size).toBeGreaterThan(1);
        const train = [...clean.values.slice(0, trainCount)];
        const range = Math.max(...train) - Math.min(...train);
        expect(
          Math.abs((outcome.sesFitted?.level ?? Number.NaN) - (outcome.forecasts[0] as number)),
          model,
        ).toBeLessThanOrEqual(0.05 * range);
      } else {
        expect(outcome.sesFitted, model).toBeNull();
      }
    }
  }, 120_000);

  it("every manual forecast model runs and scores against real WASM on a positive seasonal series", () => {
    // The manual picker must not offer a model the real exports reject:
    // this dispatches EVERY FORECAST_MODEL_KEYS entry through
    // runForecastModel on AirPassengers (all-positive, seasonal), so a
    // newly wired model is proven against the real WASM boundary, not
    // only the stub. ETS and unobserved components return no shared
    // training metrics; every other export carries the metric tail.
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(text, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    );
    const futureSteps = futureForecastHorizon(clean.values.length);
    for (const model of FORECAST_MODEL_KEYS) {
      const outcome = runForecastModel(
        wasm,
        model,
        clean.timestamps,
        clean.values,
        12,
      );
      expect(outcome.model, model).toBe(model);
      expect(outcome.horizon, model).toBe(
        clean.values.length - outcome.trainCount,
      );
      expect(outcome.forecasts.length, model).toBe(outcome.horizon);
      expect(outcome.forecasts.every((v) => Number.isFinite(v)), model).toBe(true);
      expect(outcome.futureForecasts.length, model).toBe(futureSteps);
      expect(
        outcome.futureForecasts.every((v) => Number.isFinite(v)),
        model,
      ).toBe(true);
      // AirPassengers has no zero actual, so no shift retry is needed.
      expect(outcome.zeroActualShift, model).toBeNull();
      expect(outcome.testMetrics, model).not.toBeNull();
      expect(Number.isFinite(outcome.testMetrics?.rmse), model).toBe(true);
      if (model === "ets" || model === "unobserved-components") {
        expect(outcome.trainMetrics, model).toBeNull();
      } else {
        expect(outcome.trainMetrics, model).not.toBeNull();
        expect(Number.isFinite(outcome.trainMetrics?.mae), model).toBe(true);
      }
    }
  }, 120_000);

  it("manual ARIMA forecasts vary on AirPassengers and CO2 while SES stays level-only", () => {
    // Regression: manual ARIMA used to be ARIMA(0,1,1), whose multi-step
    // forecast is a constant (the last level plus one MA shock, repeated),
    // and SES is the constant final level by definition. ARIMA now uses the
    // airline form on seasonal data, so its trajectory must vary; SES must
    // stay explicitly level-only with a varying one-step fitted path.
    for (const csvName of ["air_passengers.csv", "mauna_loa_co2.csv"]) {
      const text = readFileSync(path.join(fixturesDir, csvName), "utf8");
      const clean = cleanSeries(
        wasm,
        parseDroppedCsv(text, {
          isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
        }),
      );
      const arima = runForecastModel(
        wasm,
        "arima",
        clean.timestamps,
        clean.values,
        12,
      );
      expect(new Set(arima.forecasts).size, csvName).toBeGreaterThan(1);
      expect(new Set(arima.futureForecasts).size, csvName).toBeGreaterThan(1);
      const ses = runForecastModel(
        wasm,
        "ses",
        clean.timestamps,
        clean.values,
        12,
      );
      expect(new Set(ses.forecasts).size, csvName).toBe(1);
      expect(
        new Set(ses.sesFitted?.values ?? []).size,
        csvName,
      ).toBeGreaterThan(1);
    }
  }, 120_000);

  it("the ARIMA showcase card charts a varying forecast with its intervals (real WASM)", () => {
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(text, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    );
    const result = runShowcase(makeShowcaseContext(wasm, clean, "thousand passengers per month"), {
      arima_forecast_series: { alpha: 0.05 },
    }).find((r) => r.name === "arima_forecast_series");
    expect(result?.status, result?.summary).toBe("ok");
    const forecast = result?.series?.find((entry) =>
      entry.name.includes("forecast"),
    );
    expect(new Set(forecast?.data.map((point) => point.value)).size).toBeGreaterThan(1);
    expect(result?.series?.some((entry) => entry.name.includes("95% interval lower"))).toBe(true);
    expect(result?.series?.some((entry) => entry.name.includes("95% interval upper"))).toBe(true);
    expect(result?.series?.[0]?.name).toContain("thousand passengers per month");
    // The flatness note only appears for a genuinely constant path.
    expect(result?.summary).not.toContain("multi-step forecast is constant");
  }, 120_000);

  it("custom showcase inputs run against real WASM and are reported per card", () => {
    // Non-default values across several families: the runners must pass
    // them through to the real exports (the stub suite pins the wiring,
    // this pins that the chosen values are actually valid WASM domains).
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    const overrides: Record<string, Record<string, number | string | boolean>> = {
      autocorrelation_series: { maxLag: 5 },
      descriptive_stats_series: { ddof: 1, biasCorrected: true },
      downsample_series: { aggregation: "count", bucketMultiplier: 6 },
      impute_series: { method: "zero_fill" },
      // Centred with minPeriods 1 emits one anchor per sample: the chart
      // must keep all of them, labelled by their own timestamps.
      rolling_mean_window_series: { kind: "centred", window: 5, minPeriods: 1 },
      simple_exponential_smoothing_forecast_series: {
        horizon: 4,
        trainFraction: 0.6,
      },
      sort_series: { direction: "descending" },
    };
    const results = runShowcase(makeShowcaseContext(wasm, clean), overrides);
    for (const name of Object.keys(overrides)) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, `${name}: ${result?.summary}`).toBe("ok");
      expect(result?.durationMs, name).toBeGreaterThanOrEqual(0);
      expect(
        result?.params.some((state) => state.value !== state.spec.defaultValue),
        name,
      ).toBe(true);
    }
    const acf = results.find((r) => r.name === "autocorrelation_series");
    expect(acf?.series?.[0]?.data).toHaveLength(6); // lags 0..5
    const counted = results.find((r) => r.name === "rolling_mean_window_series");
    const countedChart = counted?.series?.[1]?.data ?? [];
    expect(counted?.status, counted?.summary).toBe("ok");
    expect(countedChart).toHaveLength(clean.values.length);
    expect(countedChart[0]?.label).toBe(formatDateMs(clean.timestamps[0] as bigint));
    expect(countedChart[countedChart.length - 1]?.label).toBe(
      formatDateMs(clean.timestamps[clean.timestamps.length - 1] as bigint),
    );
  }, 120_000);

  it("downsample showcase accepts the minimum bucket multiplier (real WASM)", () => {
    // Regression: the range ended at last + medianGap, so with a bucket
    // that did not divide it the trailing bucket started after the last
    // sample and the export rejected the whole call as [EMPTY_BUCKET].
    // bucketMultiplier=1 (the control's minimum) failed on every fixture.
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    for (const bucketMultiplier of [1, 3]) {
      const result = runShowcase(makeShowcaseContext(wasm, clean), {
        downsample_series: { bucketMultiplier },
      }).find((r) => r.name === "downsample_series");
      expect(result?.status, `${bucketMultiplier}: ${result?.summary}`).toBe("ok");
    }
  }, 120_000);

  it("count-window chart anchors match the real export for every kind", () => {
    // The anchors mirror the export's clipped-window emission rule; the
    // direct export length is the independent oracle for the slice, and
    // `first` is derived by hand from the documented [lo, hi) ranges.
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    const all = [...clean.timestamps].map((timestamp) => formatDateMs(timestamp));
    const cases = [
      // window 6, min_periods 5: anchor 0 and 1 clip to 3 and 4 samples.
      { kind: "centred", window: 6, minPeriods: 5, first: 2 },
      // trailing: anchor 0 has one sample, anchor 1 has two.
      { kind: "trailing_count", window: 5, minPeriods: 2, first: 1 },
      { kind: "forward", window: 5, minPeriods: 2, first: 0 },
    ] as const;
    for (const { kind, window, minPeriods, first } of cases) {
      const direct = wasm.rolling_mean_window_series(
        clean.timestamps,
        clean.values,
        kind,
        window,
        minPeriods,
      );
      const result = runShowcase(makeShowcaseContext(wasm, clean), {
        rolling_mean_window_series: { kind, window, minPeriods },
      }).find((r) => r.name === "rolling_mean_window_series");
      expect(result?.status, `${kind}: ${result?.summary}`).toBe("ok");
      const labels =
        result?.series?.[1]?.data.map((point) => point.label) ?? [];
      expect(labels, kind).toEqual(all.slice(first, first + direct.length));
    }
  }, 120_000);

  it("ADF ct/ctt use their own real lag domain instead of the c cap (real WASM)", () => {
    // statsmodels domain: lag <= n//2 - ntrend - 1. At n=8 that is 2
    // for "c", 1 for "ct" and 0 for "ctt"; capping every regression at
    // the "c" value made ct/ctt fail with [LAG_TOO_LARGE].
    const timestamps = BigInt64Array.from(
      Array.from({ length: 8 }, (_, i) => BigInt(i) * 86_400_000n),
    );
    const values = Float64Array.from([3, 5, 4, 7, 6, 8, 9, 11]);
    for (const [regression, expected] of [
      ["c", 2],
      ["ct", 1],
      ["ctt", 0],
    ] as const) {
      const outcome = runAdfTest(wasm, timestamps, values, {
        regression,
        maxLag: 99,
      });
      expect(outcome.lag, regression).toBe(expected);
    }
  }, 120_000);

  it("ADF regression 'n' on even n never requests a lag with too few observations (real WASM)", () => {
    // At n=4 the statsmodels n/2 domain allows lag 1, but lag 1 leaves
    // observations == parameters (2 == 2), so the real export throws
    // [INSUFFICIENT_OBSERVATIONS] while lag 0 succeeds. The lag cap must
    // include the regression's observation requirement, not just n/2.
    const timestamps = BigInt64Array.from([
      0n, 86_400_000n, 172_800_000n, 259_200_000n,
    ]);
    const values = Float64Array.from([3, 5, 4, 7]);
    const outcome = runAdfTest(wasm, timestamps, values, {
      regression: "n",
      maxLag: 99,
    });
    expect(outcome.lag).toBe(0);
  }, 120_000);

  it("ARIMA with alpha > 0 reports the metrics after the interval blocks (real WASM)", () => {
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(text, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    );
    const trainCount = forecastTrainCount(clean.values.length);
    const horizon = 12;
    const period = 12;
    const alpha = 0.05;
    const raw = [
      ...wasm.arima_forecast_series(
        clean.timestamps.slice(0, trainCount),
        clean.values.slice(0, trainCount),
        0,
        1,
        1,
        0,
        1,
        1,
        period,
        horizon,
        "",
        0,
        new Float64Array(0),
        new Float64Array(0),
        0,
        alpha,
      ),
    ];
    // Intervals really are inserted between forecasts and metrics.
    expect(raw).toHaveLength(3 * horizon + 9);
    const result = runShowcase(makeShowcaseContext(wasm, clean), {
      arima_forecast_series: {
        p: 0,
        d: 1,
        q: 1,
        bigP: 0,
        bigD: 1,
        bigQ: 1,
        period,
        horizon,
        alpha,
      },
    }).find((r) => r.name === "arima_forecast_series");
    expect(result?.status, result?.summary).toBe("ok");
    expect(result?.summary).toContain(
      `training MAE=${formatNumber(raw[3 * horizon] as number)}`,
    );
    expect(result?.summary).toContain(
      `RMSE=${formatNumber(raw[3 * horizon + 1] as number)}`,
    );
    expect(result?.summary).toContain(
      `MAPE=${formatNumber(raw[3 * horizon + 2] as number)}%`,
    );
    expect(result?.summary).toContain("p=0, q=1, P=0, Q=1");
    // The interval blocks are charted, not just skipped over when
    // reading the metrics from the end of the flat layout.
    const names = result?.series?.map((entry) => entry.name) ?? [];
    expect(names.some((name) => name.includes("95% interval lower"))).toBe(true);
    expect(names.some((name) => name.includes("95% interval upper"))).toBe(true);
  }, 120_000);

  it("AR-exog and AR-direct with alpha > 0 report metrics after the interval blocks (real WASM)", () => {
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(text, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    );
    const trainCount = forecastTrainCount(clean.values.length);
    const horizon = 12;
    const alpha = 0.05;
    const trainTs = clean.timestamps.slice(0, trainCount);
    const trainValues = clean.values.slice(0, trainCount);
    const exog = Float64Array.from({ length: trainCount }, (_, i) => Math.sin(i / 5));
    const futureExog = Float64Array.from({ length: horizon }, (_, i) =>
      Math.sin((trainCount + i) / 5),
    );
    const cases = [
      {
        name: "ar_exog_forecast_series",
        raw: [
          ...wasm.ar_exog_forecast_series(
            trainTs, trainValues, 2, horizon, exog, 1, futureExog, alpha,
          ),
        ],
      },
      {
        name: "ar_direct_forecast_series",
        raw: [
          ...wasm.ar_direct_forecast_series(
            trainTs, trainValues, 2, horizon, new Float64Array(0), 0,
            new Float64Array(0), alpha,
          ),
        ],
      },
    ];
    const results = runShowcase(
      makeShowcaseContext(wasm, clean),
      Object.fromEntries(cases.map(({ name }) => [name, { alpha }])),
    );
    for (const { name, raw } of cases) {
      // Intervals really are inserted between forecasts and metrics.
      expect(raw, name).toHaveLength(3 * horizon + 3);
      const result = results.find((r) => r.name === name);
      expect(result?.status, `${name}: ${result?.summary}`).toBe("ok");
      expect(result?.summary, name).toContain(
        `training MAE=${formatNumber(raw[3 * horizon] as number)}`,
      );
      expect(result?.summary, name).toContain(
        `RMSE=${formatNumber(raw[3 * horizon + 1] as number)}`,
      );
    }
  }, 120_000);

  it("multivariate auto path uses humidity/date features and future exogenous rows on hourly weather (real WASM)", () => {
    // The full no-code path against the real exports: weather.csv has
    // time + temperature (target) + humidity/wind (external). Date features
    // are generated from the axis, relevance decides which features enter
    // the models, and every exogenous method must stay inside its WASM
    // work budget on 744 hourly rows (a 149-step held-out tail + horizon).
    const text = readFileSync(path.join(here, "fixtures/weather.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    expect(clean.values.length).toBe(744);
    expect(clean.extraColumns.map((column) => column.name)).toEqual([
      "relative_humidity_2m",
      "wind_speed_10m",
    ]);

    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 6,
      minAbsScore: 0.1,
    });
    const selectedNames = selection.selected.map((entry) => entry.name);
    // Acceptance: humidity is auto-selected for the temperature target,
    // alongside at least one date feature.
    expect(selectedNames).toContain("relative_humidity_2m");
    expect(
      selection.selected.some((entry) => entry.kind === "calendar"),
    ).toBe(true);

    // Without future rows the exogenous models are blocked and explained
    // on the end-to-end auto result (not just the multivariate helper).
    const blockedAuto = runAutoPipeline(wasm, clean);
    const blocked = blockedAuto.multivariate;
    if (blocked === null) {
      throw new Error("auto pipeline did not produce a multivariate result");
    }
    expect(blocked.stage.status).toBe("blocked");
    expect(blocked.models).toEqual([]);
    expect(blocked.future.reason ?? "").toContain("Future values are required");
    for (const column of blocked.future.missingColumns) {
      expect(blocked.future.reason ?? "").toContain(column);
    }

    // Future external values: reuse the fixture's first horizon-many
    // humidity/wind readings on timestamps continuing the hourly axis.
    const horizon = futureForecastHorizon(clean.values.length);
    const step =
      (clean.timestamps[1] as bigint) - (clean.timestamps[0] as bigint);
    const last = clean.timestamps[clean.timestamps.length - 1] as bigint;
    const humidity = clean.extraColumns[0]?.values ?? new Float64Array(0);
    const wind = clean.extraColumns[1]?.values ?? new Float64Array(0);
    const futureLines = ["timestamp_ms,relative_humidity_2m,wind_speed_10m"];
    for (let i = 0; i < horizon; i += 1) {
      futureLines.push(
        `${last + BigInt(i + 1) * step},${humidity[i] as number},${wind[i] as number}`,
      );
    }
    const futureRows = parseDroppedCsv(futureLines.join("\n"));
    const auto = runAutoPipeline(wasm, clean, { futureRows });
    const result = auto.multivariate;
    if (result === null) {
      throw new Error("auto pipeline did not produce a multivariate result");
    }
    expect(result.future.ready).toBe(true);
    expect(result.future.external.map((entry) => entry.name)).toEqual(
      blocked.future.missingColumns,
    );
    expect(result.stage.status, result.stage.detail).toBe("ok");
    const ok = result.models.filter((entry) => entry.outcome.status === "ok");
    // Multiple methods overlaid on one graph, not just one exogenous path.
    expect(ok.length).toBeGreaterThanOrEqual(2);
    expect(result.overlay.length).toBeGreaterThanOrEqual(3);
    expect(result.best).not.toBeNull();
    if (result.best?.outcome.status === "ok") {
      expect(result.best.outcome.value.testMetrics).not.toBeNull();
      expect(result.best.outcome.value.futureForecasts).toHaveLength(horizon);
    }
  }, 180_000);

  it("multivariate pipeline uses the requested zone for date features (real WASM)", () => {
    // Regression: runMultivariatePipeline used to ignore
    // FutureExogOptions.zone, so America/New_York produced exactly the
    // UTC day sine. Every calendar feature must match the zone's export.
    const text = readFileSync(path.join(here, "fixtures/weather.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const clean = cleanSeries(wasm, parsed);
    const zone = "America/New_York";
    const result = runMultivariatePipeline(wasm, clean, {
      zone,
      selectedFeatureNames: ["date (day sine)"],
      models: ["ar-exog"],
    });
    expect(result.selection.zone).toBe(zone);
    const day = result.future.calendar.find((entry) => entry.period === "day");
    if (day === undefined) {
      throw new Error("the day sine was not generated for the future rows");
    }
    const expected = wasm.calendar_sine_series(
      result.future.futureTimestamps,
      "day",
      zone,
    );
    const utc = wasm.calendar_sine_series(
      result.future.futureTimestamps,
      "day",
      "UTC",
    );
    expect([...day.values]).toEqual([...expected]);
    expect([...expected]).not.toEqual([...utc]);
  }, 120_000);

  it("seasonal-decomposition trend starts at the export's real offset (real WASM)", () => {
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const clean = cleanSeries(
      wasm,
      parseDroppedCsv(text, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      }),
    );
    const period = 12;
    const filter = period + 1;
    const run = (params: Record<string, number | string | boolean>) =>
      runShowcase(makeShowcaseContext(wasm, clean), {
        seasonal_decompose_series: { period, ...params },
      }).find((r) => r.name === "seasonal_decompose_series");

    const twoSided = run({});
    expect(twoSided?.status, twoSided?.summary).toBe("ok");
    const centred = twoSided?.series?.[0]?.data ?? [];
    expect(centred).toHaveLength(clean.values.length - filter + 1);
    expect(centred[0]?.label).toBe(
      formatDateMs(clean.timestamps[Math.floor(filter / 2)] as bigint),
    );

    const oneSided = run({ twoSided: false });
    const past = oneSided?.series?.[0]?.data ?? [];
    expect(past[0]?.label).toBe(
      formatDateMs(clean.timestamps[filter - 1] as bigint),
    );

    const extrapolated = run({ extrapolateTrend: "period" });
    const full = extrapolated?.series?.[0]?.data ?? [];
    expect(full).toHaveLength(clean.values.length);
    expect(full[0]?.label).toBe(formatDateMs(clean.timestamps[0] as bigint));
  }, 120_000);

  it("worker analysis job reports progress and is cloneable + deterministic (real WASM)", () => {
    const text = readFileSync(path.join(fixturesDir, "air_passengers.csv"), "utf8");
    const parsed = parseDroppedCsv(text, {
      isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
    });
    const payload = {
      parsed,
      columnIndex: 0,
      mode: "auto" as const,
      method: "pearson",
      model: "holt-winters-additive" as const,
      futureRows: null,
      includeCalendarSines: true,
    };
    const progress: ComputeProgress[] = [];
    const context: OperationContext = {
      report: (event) => progress.push(event),
      shouldCancel: () => false,
    };
    const first = runAnalysisJob(payload, context, wasm);
    expect(progress.at(-1)?.fraction).toBe(1);
    for (let index = 1; index < progress.length; index += 1) {
      expect(progress[index]?.fraction).toBeGreaterThanOrEqual(
        progress[index - 1]?.fraction ?? 0,
      );
    }
    expect(first.autoResult).not.toBeNull();
    expect(first.bundle.descriptive.status).toBe("ok");
    // The result really crosses postMessage unchanged, and a rerun of the
    // same input gives the same numbers (determinism across reloads).
    expect(structuredClone(first)).toEqual(first);
    const second = runAnalysisJob(
      payload,
      { report: () => {}, shouldCancel: () => false },
      wasm,
    );
    expect(second).toEqual(first);
  }, 120_000);
});
