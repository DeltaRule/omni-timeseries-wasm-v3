import { describe, expect, it } from "vitest";

import type { ParsedCsv } from "./csv";
import {
  FUTURE_EXOG_REQUIRED,
  parseHorizonInput,
  runForecastLab,
  toggleFeatureSelection,
  toggleOverlayModel,
} from "./forecast-lab";
import type { CleanSeries } from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

const HOUR_MS = 3_600_000n;

interface ExogCall {
  name: string;
  rows: number;
  nExog: number;
  exog: number[];
  futureExog: number[];
  horizon: number;
  alpha: number;
}

function cleanSeries(rows = 96, values?: number[]): CleanSeries {
  const timestamps = Array.from({ length: rows }, (_, i) => BigInt(i) * HOUR_MS);
  const target =
    values ?? Array.from({ length: rows }, (_, i) => 10 + Math.sin((2 * Math.PI * i) / 24));
  const humidity = target.map((value) => 80 - 2 * value);
  const wind = target.map((_, i) => 5 + 3 * Math.cos((2 * Math.PI * i) / 24));
  return {
    timestamps: BigInt64Array.from(timestamps),
    values: Float64Array.from(target),
    extraColumns: [
      { name: "humidity", values: Float64Array.from(humidity) },
      { name: "wind", values: Float64Array.from(wind) },
    ],
    columnNames: ["temperature", "humidity", "wind"],
    selectedColumnIndex: 0,
    notes: [],
    rawRows: rows,
    duplicatesCollapsed: 0,
    missingFilledBy: null,
    missingCount: 0,
  };
}

function futureRows(startIndex: number, rows: number): ParsedCsv {
  return {
    timestamps: Array.from({ length: rows }, (_, i) => BigInt(startIndex + i) * HOUR_MS),
    columnNames: ["timestamp_ms", "humidity", "wind"],
    columns: [
      Float64Array.from({ length: rows }, (_, i) => 60 + (i % 5)),
      Float64Array.from({ length: rows }, () => 5),
    ],
    ignoredColumns: [],
    rowCount: rows,
  };
}

function pearson(a: readonly number[], b: readonly number[]): number {
  const n = a.length;
  const meanA = a.reduce((sum, value) => sum + value, 0) / n;
  const meanB = b.reduce((sum, value) => sum + value, 0) / n;
  let cov = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i += 1) {
    const da = (a[i] as number) - meanA;
    const db = (b[i] as number) - meanB;
    cov += da * db;
    varA += da * da;
    varB += db * db;
  }
  return varA === 0 || varB === 0 ? 0 : cov / Math.sqrt(varA * varB);
}

/** Stub WASM: AR is flat-ish, AR-exog visibly depends on the first exog value. */
function stubWasm(): { wasm: TimeSeriesWasm; exogCalls: ExogCall[] } {
  const exogCalls: ExogCall[] = [];
  const wasm = {
    calendar_sine_series: (
      timestamps: readonly bigint[],
      period: string,
    ): Float64Array => {
      const span =
        period === "day" ? 24 : period === "week" ? 24 * 7 : period === "year" ? 24 * 365 : 24 * 30;
      return Float64Array.from(timestamps, (timestamp) =>
        Math.sin((2 * Math.PI * Number(timestamp)) / (span * Number(HOUR_MS))),
      );
    },
    multi_series_feature_selection_series: (
      flat: readonly number[],
      nSeries: number,
      targetIndex: number,
      _method: string,
    ): Float64Array => {
      const rows = flat.length / nSeries;
      const column = (c: number): number[] =>
        Array.from({ length: rows }, (_, r) => flat[r * nSeries + c] as number);
      const target = column(targetIndex);
      const candidates = Array.from({ length: nSeries }, (_, i) => i).filter(
        (i) => i !== targetIndex,
      );
      const scores = candidates.map((i) => pearson(column(i), target));
      const ranking = candidates
        .map((index, position) => ({ index, score: scores[position] as number }))
        .sort((a, b) => Math.abs(b.score) - Math.abs(a.score) || a.index - b.index)
        .map((entry) => entry.index);
      return Float64Array.from([...scores, ...ranking]);
    },
    ar_forecast_series: (
      _timestamps: unknown,
      values: readonly number[],
      _order: number,
      horizon: number,
    ): Float64Array => {
      const last = values[values.length - 1] as number;
      return Float64Array.from([
        ...Array.from({ length: horizon }, (_, i) => last + i * 0.1),
        0.5,
        0.7,
        1,
      ]);
    },
    ar_exog_forecast_series: (
      _timestamps: unknown,
      values: readonly number[],
      _order: number,
      horizon: number,
      exog: readonly number[],
      nExog: number,
      futureExog: readonly number[],
      alpha: number,
    ): Float64Array => {
      if (exog.length !== values.length * nExog) {
        throw new Error(
          `[INVALID_EXOG] exog has ${exog.length} entries for ${values.length} rows x ${nExog}`,
        );
      }
      if (futureExog.length !== horizon * nExog) {
        throw new Error(
          `[INVALID_EXOG] future exog has ${futureExog.length} entries for ${horizon} steps x ${nExog}`,
        );
      }
      exogCalls.push({
        name: "ar-exog",
        rows: values.length,
        nExog,
        exog: [...exog],
        futureExog: [...futureExog],
        horizon,
        alpha,
      });
      const last = values[values.length - 1] as number;
      const signal = nExog > 0 ? (exog[exog.length - 1] as number) * 0.01 : 0;
      const forecasts = Array.from(
        { length: horizon },
        (_, i) => last + signal + i * 0.1,
      );
      if (alpha > 0) {
        return Float64Array.from([
          ...forecasts,
          ...forecasts.map((value) => value - 1),
          ...forecasts.map((value) => value + 1),
          0.5,
          0.7,
          1,
        ]);
      }
      return Float64Array.from([...forecasts, 0.5, 0.7, 1]);
    },
  } as unknown as TimeSeriesWasm;
  return { wasm, exogCalls };
}

describe("feature/model toggle helpers", () => {
  it("materialises the automatic selection on the first feature toggle", () => {
    // Automatic (null) + click "wind": the relevance-selected features are
    // kept and only wind changes, instead of the click silently dropping them.
    expect(toggleFeatureSelection(null, "wind", ["humidity", "day"])).toEqual([
      "humidity",
      "day",
      "wind",
    ]);
    expect(toggleFeatureSelection(["humidity", "wind"], "humidity", [])).toEqual([
      "wind",
    ]);
    expect(toggleFeatureSelection([], "humidity", ["day"])).toEqual(["humidity"]);
  });

  it("adds/removes overlay models without duplicates", () => {
    expect(toggleOverlayModel(["ar"], "arima")).toEqual(["ar", "arima"]);
    expect(toggleOverlayModel(["ar", "arima"], "ar")).toEqual(["arima"]);
  });
});

describe("parseHorizonInput", () => {
  it("treats empty as automatic and rejects non-positive/non-integer values", () => {
    expect(parseHorizonInput("")).toEqual({ horizon: null, error: null });
    expect(parseHorizonInput("  ")).toEqual({ horizon: null, error: null });
    expect(parseHorizonInput("12")).toEqual({ horizon: 12, error: null });
    expect(parseHorizonInput("0").horizon).toBeNull();
    expect(parseHorizonInput("0").error).toContain("positive whole number");
    expect(parseHorizonInput("1.5").horizon).toBeNull();
    expect(parseHorizonInput("abc").horizon).toBeNull();
    expect(parseHorizonInput("501").error).toContain("capped at 500");
  });
});

describe("runForecastLab (manual Analyse & Predict controls)", () => {
  it("uses manually selected exogenous columns in the AR-exog fit and metrics", () => {
    const { wasm, exogCalls } = stubWasm();
    const clean = cleanSeries();
    const plain = runForecastLab(wasm, clean, {
      models: ["ar", "ar-exog"],
      selectedFeatureNames: [],
    });
    const withExog = runForecastLab(wasm, clean, {
      models: ["ar", "ar-exog"],
      selectedFeatureNames: ["humidity"],
      futureRows: futureRows(96, 20),
    });
    const plainAr = plain.models.find((entry) => entry.model === "ar-exog");
    const exogAr = withExog.models.find((entry) => entry.model === "ar-exog");
    expect(plainAr?.outcome.status).toBe("ok");
    expect(exogAr?.outcome.status).toBe("ok");
    if (plainAr?.outcome.status !== "ok" || exogAr?.outcome.status !== "ok") {
      throw new Error("expected both AR-exog runs to succeed");
    }
    // The exogenous columns really entered the WASM call.
    const exogOnly = exogCalls.filter((call) => call.nExog > 0);
    expect(exogOnly.length).toBeGreaterThan(0);
    expect(exogOnly[0]?.nExog).toBe(1);
    expect(exogOnly.some((call) => call.rows === clean.values.length)).toBe(true);
    // …and changed the score versus the no-exog run (the Playwright
    // finding was identical MAE/RMSE because exog was a no-op).
    expect(exogAr.outcome.value.testMetrics?.rmse).not.toBe(
      plainAr.outcome.value.testMetrics?.rmse,
    );
    expect(withExog.exogNames).toEqual(["humidity"]);
  });

  it("blocks exogenous models with the reason when future rows are missing, never silently univariate", () => {
    const { wasm } = stubWasm();
    const result = runForecastLab(wasm, cleanSeries(), {
      models: ["ar", "ar-exog"],
      selectedFeatureNames: ["humidity"],
    });
    const arExog = result.models.find((entry) => entry.model === "ar-exog");
    expect(arExog?.outcome.status).toBe("error");
    if (arExog?.outcome.status === "error") {
      expect(arExog.outcome.code).toBe(FUTURE_EXOG_REQUIRED);
      expect(arExog.outcome.message).toContain("humidity");
    }
    expect(arExog?.blockedReason).toContain("humidity");
    // A model that needs no exogenous values still runs.
    expect(result.models.find((entry) => entry.model === "ar")?.outcome.status).toBe("ok");
    expect(result.stage.status).toBe("blocked");
  });

  it("applies the horizon to the future segment and the future-row plan", () => {
    const { wasm } = stubWasm();
    const result = runForecastLab(wasm, cleanSeries(), {
      models: ["ar"],
      selectedFeatureNames: [],
      horizon: 7,
    });
    expect(result.horizon).toBe(7);
    expect(result.future.horizon).toBe(7);
    const ar = result.models[0];
    expect(ar?.outcome.status).toBe("ok");
    if (ar?.outcome.status === "ok") {
      expect(ar.outcome.value.futureForecasts).toHaveLength(7);
    }
  });

  it("overlays every successful model and adds interval bounds when requested", () => {
    const { wasm } = stubWasm();
    const result = runForecastLab(wasm, cleanSeries(), {
      models: ["ar", "ar-exog"],
      selectedFeatureNames: ["humidity"],
      futureRows: futureRows(96, 20),
      intervals: true,
    });
    const names = result.overlay.map((series) => series.name);
    expect(names[0]).toBe("observed (held-out)");
    expect(names.some((name) => name.includes("AR"))).toBe(true);
    expect(names.some((name) => name.includes("lower 95%"))).toBe(true);
    expect(names.some((name) => name.includes("upper 95%"))).toBe(true);
    // Every overlaid point sits on the observed or future index axis.
    for (const series of result.overlay) {
      for (const point of series.data) {
        expect(point.index).toBeGreaterThanOrEqual(result.models[0]?.outcome.status === "ok" ? result.models[0].outcome.value.trainCount : 0);
      }
    }
  });

  it("explains an unavailable MAPE instead of a bare dash", () => {
    const { wasm } = stubWasm();
    // A zero actual in the held-out tail makes MAPE undefined.
    const values = Array.from({ length: 96 }, (_, i) => i + 1);
    values[90] = 0;
    const result = runForecastLab(wasm, cleanSeries(96, values), {
      models: ["ar"],
      selectedFeatureNames: [],
    });
    const ar = result.models[0];
    expect(ar?.outcome.status).toBe("ok");
    if (ar?.outcome.status === "ok") {
      expect(ar.outcome.value.testMetrics?.mape).toBeNull();
    }
    const notes = result.diagnostics.find((entry) => entry.model === "ar")?.notes ?? [];
    expect(notes.some((note) => note.code === "MAPE_UNAVAILABLE")).toBe(true);
    expect(
      notes.find((note) => note.code === "MAPE_UNAVAILABLE")?.message,
    ).toContain("zero");
  });

  it("keeps a failed export as a named error while the other models stay on the graph", () => {
    const { wasm } = stubWasm();
    const result = runForecastLab(wasm, cleanSeries(), {
      models: ["ar", "theta"],
      selectedFeatureNames: [],
    });
    const theta = result.models.find((entry) => entry.model === "theta");
    const ar = result.models.find((entry) => entry.model === "ar");
    expect(theta?.outcome.status).toBe("error");
    expect(ar?.outcome.status).toBe("ok");
    expect(result.stage.status).toBe("warning");
    expect(result.stage.detail).toContain("theta");
  });
});
