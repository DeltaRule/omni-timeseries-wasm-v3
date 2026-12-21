import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import { parseDroppedCsv, type ParsedCsv } from "./csv";
import {
  MULTIVARIATE_MODEL_KEYS,
  buildFutureExog,
  buildTrainingExog,
  multivariateOverlay,
  planFutureExog,
  runMultivariateModels,
  runMultivariatePipeline,
  selectMultivariateFeatures,
  type ExogFeature,
  type MultivariateModelOutcome,
} from "./multivariate";
import {
  cleanColumnOptions,
  forecastDiagnostics,
  selectCleanColumn,
  type CleanSeries,
} from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

const HOUR_MS = 3_600_000n;

function cleanFrom(parsed: ParsedCsv, columnIndex = 0): CleanSeries {
  const base: CleanSeries = {
    timestamps: BigInt64Array.from(parsed.timestamps),
    values: parsed.columns[0] as Float64Array,
    extraColumns: parsed.columns.slice(1).map((values, i) => ({
      name: parsed.columnNames[i + 1] ?? `value${i + 2}`,
      values,
    })),
    columnNames: parsed.columnNames,
    selectedColumnIndex: 0,
    notes: [],
    rawRows: parsed.rowCount,
    duplicatesCollapsed: 0,
    missingFilledBy: null,
    missingCount: 0,
  };
  return columnIndex === 0 ? base : selectCleanColumn(base, columnIndex);
}

/**
 * Hourly synthetic weather: temperature is a daily sine, humidity is an
 * exact negative affine function of it (-1 correlation), wind follows a
 * cosine (uncorrelated with the daily sine over whole cycles).
 */
function hourlyParsed(rows = 96): ParsedCsv {
  const timestamps: bigint[] = [];
  const temperature: number[] = [];
  const humidity: number[] = [];
  const wind: number[] = [];
  for (let i = 0; i < rows; i += 1) {
    timestamps.push(BigInt(i) * HOUR_MS);
    const cycle = Math.sin((2 * Math.PI * i) / 24);
    const temp = 15 + 10 * cycle;
    temperature.push(temp);
    humidity.push(80 - 2 * temp);
    wind.push(5 + 3 * Math.cos((2 * Math.PI * i) / 24));
  }
  return {
    timestamps,
    columnNames: ["temperature_2m", "relative_humidity_2m", "wind_speed_10m"],
    columns: [
      Float64Array.from(temperature),
      Float64Array.from(humidity),
      Float64Array.from(wind),
    ],
    ignoredColumns: [],
    rowCount: rows,
  };
}

function futureRowsCsv(
  startIndex: number,
  rows: number,
  options: {
    humidity?: (i: number) => number;
    omitHumidity?: boolean;
    startMs?: bigint;
  } = {},
): string {
  const header = options.omitHumidity
    ? "timestamp_ms,wind_speed_10m"
    : "timestamp_ms,relative_humidity_2m,wind_speed_10m";
  const lines = [header];
  for (let i = 0; i < rows; i += 1) {
    const timestamp =
      options.startMs !== undefined
        ? options.startMs + BigInt(i) * HOUR_MS
        : BigInt(startIndex + i) * HOUR_MS;
    const humidity = options.humidity ? options.humidity(i) : 60 + (i % 7);
    lines.push(
      options.omitHumidity
        ? `${timestamp},5`
        : `${timestamp},${humidity},5`,
    );
  }
  return lines.join("\n");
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
  return cov / Math.sqrt(varA * varB);
}

interface ExogCall {
  name: string;
  rows: number;
  nExog: number;
  exog: number[];
  futureExog: number[];
  horizon: number;
}

/** Stub WASM implementing the exports the multivariate pipeline calls. */
function stubWasm(options: { failArima?: boolean; failVarRefit?: boolean } = {}): {
  wasm: TimeSeriesWasm;
  calls: string[];
  exogCalls: ExogCall[];
} {
  const calls: string[] = [];
  const exogCalls: ExogCall[] = [];
  let varForecastCalls = 0;
  const calendar = (
    timestamps: readonly bigint[],
    period: string,
    zone = "UTC",
  ): Float64Array => {
    calls.push(`calendar_sine_series:${period}:${zone}`);
    const periodMs: Record<string, number> = {
      day: Number(HOUR_MS) * 24,
      week: Number(HOUR_MS) * 24 * 7,
      month: Number(HOUR_MS) * 24 * 30,
      year: Number(HOUR_MS) * 24 * 365,
    };
    const span = periodMs[period];
    if (span === undefined) {
      throw new Error(`[INVALID_PERIOD] unknown period ${period}`);
    }
    // A fixed local offset per zone: a non-UTC request must produce
    // different values, so a pipeline that ignores the zone is visible.
    const zoneOffsetMs: Record<string, number> = {
      UTC: 0,
      "America/New_York": -5 * Number(HOUR_MS),
    };
    const offset = zoneOffsetMs[zone] ?? 0;
    return Float64Array.from(timestamps, (timestamp) =>
      Math.sin((2 * Math.PI * (Number(timestamp) + offset)) / span),
    );
  };
  const flatExog = (
    name: string,
    values: readonly number[],
    horizon: number,
    exog: readonly number[],
    nExog: number,
    futureExog: readonly number[],
  ): void => {
    exogCalls.push({
      name,
      rows: values.length,
      nExog,
      exog: [...exog],
      futureExog: [...futureExog],
      horizon,
    });
    if (exog.length !== values.length * nExog) {
      throw new Error(
        `[INVALID_EXOG] ${name}: exog has ${exog.length} entries for ${values.length} rows x ${nExog}`,
      );
    }
    if (futureExog.length !== horizon * nExog) {
      throw new Error(
        `[INVALID_EXOG] ${name}: future exog has ${futureExog.length} entries for ${horizon} steps x ${nExog}`,
      );
    }
  };
  const wasm = {
    calendar_sine_series: calendar,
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
      const scores = candidates.map((i) => pearson(column(i), target));
      const ranking = candidates
        .map((index, position) => ({ index, score: scores[position] as number }))
        .sort((a, b) => b.score - a.score || a.index - b.index)
        .map((entry) => entry.index);
      return Float64Array.from([...scores, ...ranking]);
    },
    ar_exog_forecast_series: (
      _timestamps: unknown,
      values: readonly number[],
      _order: number,
      horizon: number,
      exog: readonly number[],
      nExog: number,
      futureExog: readonly number[],
    ) => {
      calls.push("ar_exog_forecast_series");
      flatExog("ar-exog", values, horizon, exog, nExog, futureExog);
      const last = values[values.length - 1] as number;
      return Float64Array.from([
        ...Array.from(
          { length: horizon },
          (_, i) => last + i * 0.1 + (futureExog[i * nExog] ?? 0) * 0.01,
        ),
        0.5,
        0.7,
        1,
      ]);
    },
    arima_forecast_series: (
      _timestamps: unknown,
      values: readonly number[],
      _p: number,
      _d: number,
      _q: number,
      _P: number,
      _D: number,
      _Q: number,
      _period: number,
      horizon: number,
      _criterion: string,
      _maxOrder: number,
      exog: readonly number[],
      futureExog: readonly number[],
      nExog: number,
    ) => {
      calls.push("arima_forecast_series");
      if (options.failArima) {
        throw new Error("[TOO_MUCH_WORK] arima exceeded its work budget");
      }
      flatExog("arima", values, horizon, exog, nExog, futureExog);
      const last = values[values.length - 1] as number;
      return Float64Array.from([
        ...Array.from(
          { length: horizon },
          (_, i) => last + i * 0.05 + (futureExog[i * nExog] ?? 0) * 0.005,
        ),
        0.4,
        0.6,
        1.1,
        10,
        11,
        1,
        1,
        0,
        0,
      ]);
    },
    ar_direct_forecast_series: (
      _timestamps: unknown,
      values: readonly number[],
      _order: number,
      horizon: number,
      exog: readonly number[],
      nExog: number,
      futureExog: readonly number[],
    ) => {
      calls.push("ar_direct_forecast_series");
      flatExog("ar-direct", values, horizon, exog, nExog, futureExog);
      const last = values[values.length - 1] as number;
      return Float64Array.from([
        ...Array.from(
          { length: horizon },
          (_, i) => last + i * 0.02 + (futureExog[i * nExog] ?? 0) * 0.02,
        ),
        0.6,
        0.8,
        1.2,
      ]);
    },
    var_select_order_series: (
      endog: readonly number[],
      nSeries: number,
      exog: readonly number[],
      nExog: number,
      maxlags: number,
    ) => {
      calls.push(`var_select_order_series:${maxlags}`);
      const rows = endog.length / nSeries;
      if (exog.length !== rows * nExog) {
        throw new Error("[INVALID_VAR_SHAPE] training exog shape");
      }
      const criteria = Array.from({ length: maxlags }, (_, p) => [
        10 - p,
        11 - p,
        12 - p,
        13 - p,
      ]).flat();
      return Float64Array.from([...criteria, 1, 1, 1, 1]);
    },
    var_forecast_series: (
      endog: readonly number[],
      nSeries: number,
      exog: readonly number[],
      nExog: number,
      order: number,
      steps: number,
      exogFuture: readonly number[],
    ) => {
      calls.push(`var_forecast_series:${order}:${steps}`);
      varForecastCalls += 1;
      // The second call is the full-series refit; the first is the
      // held-out fit whose tail is the documented fallback.
      if (options.failVarRefit && varForecastCalls > 1) {
        throw new Error("[TOO_MUCH_WORK] var refit exceeded its work budget");
      }
      const rows = endog.length / nSeries;
      if (exog.length !== rows * nExog) {
        throw new Error("[INVALID_VAR_SHAPE] training exog shape");
      }
      if (exogFuture.length !== steps * nExog) {
        throw new Error("[INVALID_VAR_SHAPE] future exog shape");
      }
      const last = endog[(rows - 1) * nSeries] as number;
      return Float64Array.from(
        { length: steps },
        (_, i) => last + (i + 1) * 0.3 + (exogFuture[i * nExog] ?? 0) * 0.01,
      );
    },
  };
  return { wasm: wasm as unknown as TimeSeriesWasm, calls, exogCalls };
}

function featureByName(
  clean: CleanSeries,
  name: string,
  score = 1,
): ExogFeature {
  const columns = cleanColumnOptions(clean);
  const columnIndex = columns.findIndex((column) => column.name === name);
  return {
    name,
    kind: "column",
    period: null,
    columnIndex,
    score,
    rank: 1,
  };
}

describe("multivariate feature selection", () => {
  it("auto-selects the relevant external column and date sine, capped and thresholded", () => {
    const { wasm, calls } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    expect(selection.targetName).toBe("temperature_2m");
    expect(selection.selected.map((entry) => entry.name)).toEqual([
      "date (day sine)",
      "relative_humidity_2m",
    ]);
    // |score| is the relevance key: humidity is a perfectly negative
    // correlate and must not be dropped for its sign.
    expect(selection.selected[1]?.score).toBeCloseTo(-1, 6);
    expect(
      selection.ranked.find((entry) => entry.name === "wind_speed_10m")?.score,
    ).toBeCloseTo(0, 6);
    // The ranked matrix is the 3 CSV columns plus the 4 calendar sines.
    expect(calls).toContain(
      "multi_series_feature_selection_series:7:0:pearson",
    );
    // One ranking only: the auto path does not repeat it per column.
    expect(
      calls.filter((call) => call.startsWith("multi_series_feature_selection_series")),
    ).toHaveLength(1);
  });

  it("drops a near-duplicate candidate and records the reason", () => {
    // On this synthetic axis humidity is an exact affine function of the
    // day sine, so the default 0.95 de-duplication keeps only the first.
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 3,
      minAbsScore: 0.9,
    });
    expect(selection.selected.map((entry) => entry.name)).toEqual([
      "date (day sine)",
    ]);
    expect(selection.redundant[0]?.name).toBe("relative_humidity_2m");
    expect(selection.redundant[0]?.withName).toBe("date (day sine)");
    expect(Math.abs(selection.redundant[0]?.correlation ?? 0)).toBeCloseTo(1, 6);
  });

  it("honours a manual override list and names unknown entries", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      selectedFeatureNames: ["wind_speed_10m", "nope"],
    });
    expect(selection.selected.map((entry) => entry.name)).toEqual([
      "wind_speed_10m",
    ]);
    expect(selection.note).toContain("nope");
  });

  it("captures a constant target as a note instead of throwing", () => {
    const { wasm } = stubWasm();
    const parsed = hourlyParsed();
    parsed.columns[0] = Float64Array.from({ length: parsed.rowCount }, () => 3);
    const selection = selectMultivariateFeatures(wasm, cleanFrom(parsed));
    expect(selection.selected).toEqual([]);
    expect(selection.note).toContain("constant");
  });
});

describe("future exogenous planning", () => {
  it("blocks external features without future rows but still generates date features", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    const plan = planFutureExog(wasm, clean, selection.selected, null);
    expect(plan.ready).toBe(false);
    expect(plan.missingColumns).toEqual(["relative_humidity_2m"]);
    expect(plan.reason).toContain("Future values are required");
    expect(plan.reason).toContain("relative_humidity_2m");
    expect(plan.reason).toContain("never silently dropped");
    // Date-derived features are generated automatically for the horizon.
    expect(plan.calendar.map((entry) => entry.period)).toEqual(["day"]);
    expect(plan.calendar[0]?.values).toHaveLength(plan.horizon);
    expect(plan.futureTimestamps).toHaveLength(plan.horizon);
  });

  it("is ready with future rows carrying every selected external column", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    const rows = parseDroppedCsv(futureRowsCsv(96, 20));
    const plan = planFutureExog(wasm, clean, selection.selected, rows);
    expect(plan.ready).toBe(true);
    expect(plan.reason).toBeNull();
    expect(plan.timestampsProvided).toBe(true);
    expect(plan.external.map((entry) => entry.name)).toEqual([
      "relative_humidity_2m",
    ]);
    expect([...plan.external[0]!.values]).toEqual(
      Array.from({ length: 20 }, (_, i) => 60 + (i % 7)),
    );
  });

  it("can be ready from date features alone (no external columns)", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean);
    const calendarOnly = selection.selected.filter(
      (entry) => entry.kind === "calendar",
    );
    expect(calendarOnly.length).toBeGreaterThan(0);
    const plan = planFutureExog(wasm, clean, calendarOnly, null);
    expect(plan.ready).toBe(true);
    expect(plan.reason).toBeNull();
  });

  it("ignores supplied future rows for a calendar-only selection", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean);
    const calendarOnly = selection.selected.filter(
      (entry) => entry.kind === "calendar",
    );
    // Stale rows (starting before the end) would block if they were
    // validated, but there is no external column to pair them with.
    const stale = parseDroppedCsv(futureRowsCsv(50, 5));
    const plan = planFutureExog(wasm, clean, calendarOnly, stale);
    expect(plan.ready).toBe(true);
    expect(plan.reason).toBeNull();
    expect(plan.timestampsProvided).toBe(false);
    expect(plan.rowProblems).toEqual([]);
    expect(plan.note).toContain("ignored");
    expect(plan.futureTimestamps).toHaveLength(plan.horizon);
  });

  it("reports a missing column, a NaN cell, bad order and too few rows", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selected = [
      featureByName(clean, "relative_humidity_2m"),
      featureByName(clean, "wind_speed_10m"),
    ];
    const omitted = parseDroppedCsv(
      futureRowsCsv(96, 20, { omitHumidity: true }),
    );
    expect(planFutureExog(wasm, clean, selected, omitted).missingColumns).toEqual([
      "relative_humidity_2m",
    ]);

    const withNaN = parseDroppedCsv(
      futureRowsCsv(96, 20, { humidity: (i) => (i === 3 ? Number.NaN : 50) }),
    );
    const nanPlan = planFutureExog(wasm, clean, selected, withNaN);
    expect(nanPlan.ready).toBe(false);
    expect(nanPlan.rowProblems.join(" ")).toContain("missing value at future row 4");

    const beforeEnd = parseDroppedCsv(futureRowsCsv(50, 20));
    expect(
      planFutureExog(wasm, clean, selected, beforeEnd).rowProblems.join(" "),
    ).toContain("must start after the last observed timestamp");

    const tooFew = parseDroppedCsv(futureRowsCsv(96, 5));
    expect(
      planFutureExog(wasm, clean, selected, tooFew).rowProblems.join(" "),
    ).toContain("only 5 future row(s) supplied");

    const tooMany = parseDroppedCsv(futureRowsCsv(96, 25));
    const manyPlan = planFutureExog(wasm, clean, selected, tooMany);
    expect(manyPlan.ready).toBe(true);
    expect(manyPlan.note).toContain("the first 20");
  });

  it("blocks future rows that do not sit on the observed timestamp grid", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selected = [featureByName(clean, "relative_humidity_2m")];
    // Correct start, then one hour is skipped: values would shift by a row.
    const hour = Number(HOUR_MS);
    const lines = ["timestamp_ms,relative_humidity_2m"];
    for (let i = 0; i < 20; i += 1) {
      lines.push(`${(96 + i + (i >= 2 ? 1 : 0)) * hour},50`);
    }
    const plan = planFutureExog(
      wasm,
      clean,
      selected,
      parseDroppedCsv(lines.join("\n")),
    );
    expect(plan.ready).toBe(false);
    expect(plan.rowProblems.join(" ")).toContain("future row 3");
    expect(plan.rowProblems.join(" ")).toContain("expected");
    expect(plan.rowProblems.join(" ")).toContain(
      "do not match the observed timestamp grid",
    );
  });

  it("ignores an invalid extra row beyond the horizon", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selected = [featureByName(clean, "relative_humidity_2m")];
    const lines = futureRowsCsv(96, 21).split("\n");
    // Row 21 is beyond the 20-step horizon: duplicate row 20's timestamp.
    // Only the first `horizon` rows are used, so this must not block.
    lines[21] = lines[20] as string;
    const plan = planFutureExog(
      wasm,
      clean,
      selected,
      parseDroppedCsv(lines.join("\n")),
    );
    expect(plan.ready).toBe(true);
    expect(plan.rowProblems).toEqual([]);
    expect(plan.note).toContain("the first 20");
  });

  it("blocks duplicate or descending future timestamps", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selected = [featureByName(clean, "relative_humidity_2m")];
    const lines = futureRowsCsv(96, 20).split("\n");
    const second = lines[2] as string;
    lines[2] = lines[3] as string;
    lines[3] = second;
    const plan = planFutureExog(
      wasm,
      clean,
      selected,
      parseDroppedCsv(lines.join("\n")),
    );
    expect(plan.ready).toBe(false);
    expect(plan.rowProblems.join(" ")).toContain("not strictly increasing");
  });
});

describe("exogenous matrices", () => {
  it("builds the training matrix in selection order and refuses a blocked future", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    const training = buildTrainingExog(wasm, clean, selection.selected);
    expect(training.nExog).toBe(2);
    expect(training.names).toEqual(["date (day sine)", "relative_humidity_2m"]);
    expect(training.matrix).toHaveLength(clean.values.length * 2);
    const blocked = planFutureExog(wasm, clean, selection.selected, null);
    expect(() => buildFutureExog(selection.selected, blocked)).toThrow(
      /Future values are required/,
    );
    const ready = planFutureExog(
      wasm,
      clean,
      selection.selected,
      parseDroppedCsv(futureRowsCsv(96, 20)),
    );
    const future = buildFutureExog(selection.selected, ready);
    expect(future.matrix).toHaveLength(ready.horizon * 2);
    expect(future.names).toEqual(training.names);
  });
});

describe("exogenous forecast methods", () => {
  function readyRun(options: { failArima?: boolean } = {}) {
    const { wasm, calls, exogCalls } = stubWasm(options);
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    const plan = planFutureExog(
      wasm,
      clean,
      selection.selected,
      parseDroppedCsv(futureRowsCsv(96, 20)),
    );
    const models = runMultivariateModels(wasm, clean, selection.selected, plan, {
      period: 24,
    });
    return { wasm, calls, exogCalls, clean, selection, plan, models };
  }

  it("feeds the real exog/future-exog matrices to AR, ARIMA, direct AR and VARX", () => {
    const { models, exogCalls, calls } = readyRun();
    expect(models.map((entry) => entry.model)).toEqual([
      ...MULTIVARIATE_MODEL_KEYS,
    ]);
    expect(
      models.every((entry) => entry.outcome.status === "ok"),
    ).toBe(true);
    const varx = models.find((entry) => entry.model === "varx");
    expect(
      varx?.outcome.status === "ok"
        ? varx.outcome.value.futureRefitOnAllSamples
        : null,
    ).toBe(true);
    // Every AR-shaped method got two fits (held-out, then full refit) and
    // both were shape-validated inside the stub.
    for (const name of ["ar-exog", "arima", "ar-direct"]) {
      expect(exogCalls.filter((call) => call.name === name)).toHaveLength(2);
    }
    // Held-out fit: training rows, then the observed held-out rows plus
    // the supplied future rows as its future exog.
    const heldOut = exogCalls.find((call) => call.name === "ar-exog");
    expect(heldOut?.rows).toBe(76);
    expect(heldOut?.horizon).toBe(40);
    const refit = exogCalls.filter((call) => call.name === "ar-exog")[1];
    expect(refit?.rows).toBe(96);
    expect(refit?.horizon).toBe(20);
    expect(calls.some((call) => call.startsWith("var_forecast_series:"))).toBe(true);
  });

  it("keeps one method's failure visible while the others still run", () => {
    const { models } = readyRun({ failArima: true });
    const arima = models.find((entry) => entry.model === "arima");
    expect(arima?.outcome.status).toBe("error");
    expect(arima?.outcome.status === "error" ? arima.outcome.code : null).toBe(
      "TOO_MUCH_WORK",
    );
    expect(
      models.filter((entry) => entry.model !== "arima").every(
        (entry) => entry.outcome.status === "ok",
      ),
    ).toBe(true);
  });

  it("falls back to the training-origin VAR tail when the full-series refit fails", () => {
    const { wasm } = stubWasm({ failVarRefit: true });
    const clean = cleanFrom(hourlyParsed());
    const selection = selectMultivariateFeatures(wasm, clean, {
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    const plan = planFutureExog(
      wasm,
      clean,
      selection.selected,
      parseDroppedCsv(futureRowsCsv(96, 20)),
    );
    const models = runMultivariateModels(wasm, clean, selection.selected, plan, {
      period: 24,
    });
    const varx = models.find((entry) => entry.model === "varx");
    expect(varx?.outcome.status).toBe("ok");
    if (varx?.outcome.status !== "ok") {
      throw new Error("expected VARX to fall back, not fail");
    }
    // The held-out call's beyond-the-end tail is used, and the contract
    // flag (and its diagnostic) say it is not a full-series refit.
    expect(varx.outcome.value.futureRefitOnAllSamples).toBe(false);
    expect(varx.outcome.value.futureForecasts).toHaveLength(plan.horizon);
    expect(
      forecastDiagnostics(varx.outcome.value).map((entry) => entry.code),
    ).toContain("FUTURE_REFIT_FALLBACK");
  });

  it("overlays every successful method on the same held-out + future window", () => {
    const { clean, plan, models } = readyRun();
    const overlay = multivariateOverlay(clean, plan, models);
    expect(overlay[0]?.name).toBe("observed (held-out)");
    expect(overlay[0]?.data).toHaveLength(20);
    for (const series of overlay.slice(1)) {
      expect(series.data).toHaveLength(20 + plan.horizon);
      expect(series.data[0]?.index).toBe(76);
      expect(series.data[series.data.length - 1]?.index).toBe(
        96 + plan.horizon - 1,
      );
    }
  });
});

describe("multivariate pipeline orchestration", () => {
  it("retains cleaning counts and blocks exogenous models without future values", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const result = runMultivariatePipeline(wasm, clean, {
      maxFeatureCorrelation: 1.1,
    });
    expect(result.stage.status).toBe("blocked");
    expect(result.stage.detail).toContain("blocked");
    expect(result.models).toEqual([]);
    expect(result.best).toBeNull();
    expect(result.cleaning.rawRows).toBe(96);
    expect(result.cleaning.cleanedSamples).toBe(96);
    expect(result.cleaning.missingCount).toBe(0);
    expect(result.cleaning.duplicatesCollapsed).toBe(0);
    expect(result.selection.selected.length).toBeGreaterThan(0);
    expect(result.overlay).toHaveLength(1);
  });

  it("runs every method once future rows exist and picks the best held-out RMSE", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const result = runMultivariatePipeline(wasm, clean, {
      futureRows: parseDroppedCsv(futureRowsCsv(96, 20)),
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    expect(result.stage.status).toBe("ok");
    expect(result.models).toHaveLength(MULTIVARIATE_MODEL_KEYS.length);
    expect(result.best).not.toBeNull();
    expect(result.best?.outcome.status).toBe("ok");
    expect(result.overlay.length).toBe(1 + result.models.length);
    // The pipeline honours a custom horizon for both future rows and models.
    expect(result.future.horizon).toBe(20);
  });

  it("reports no relevant feature instead of running a disguised univariate model", () => {
    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const result = runMultivariatePipeline(wasm, clean, {
      futureRows: parseDroppedCsv(futureRowsCsv(96, 20)),
      minAbsScore: 2,
    });
    expect(result.selection.selected).toEqual([]);
    expect(result.stage.status).toBe("error");
    expect(result.stage.detail).toContain("no relevant feature");
    expect(result.models).toEqual([]);
  });

  it("supports a custom multi-step horizon", () => {    const { wasm } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const result = runMultivariatePipeline(wasm, clean, {
      futureRows: parseDroppedCsv(futureRowsCsv(96, 5)),
      horizon: 5,
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    expect(result.stage.status).toBe("ok");
    expect(result.future.horizon).toBe(5);
    const best = result.best as MultivariateModelOutcome;
    expect(best.outcome.status).toBe("ok");
    if (best.outcome.status === "ok") {
      expect(best.outcome.value.futureForecasts).toHaveLength(5);
    }
  });

  it("threads the requested zone into selection, training and future date features", () => {
    const { wasm, calls } = stubWasm();
    const clean = cleanFrom(hourlyParsed());
    const base = {
      futureRows: parseDroppedCsv(futureRowsCsv(96, 20)),
      selectedFeatureNames: ["date (day sine)", "relative_humidity_2m"],
    };
    const ny = runMultivariatePipeline(wasm, clean, {
      ...base,
      zone: "America/New_York",
    });
    expect(ny.selection.zone).toBe("America/New_York");
    const calendarCalls = calls.filter((call) =>
      call.startsWith("calendar_sine_series:"),
    );
    expect(calendarCalls.length).toBeGreaterThan(0);
    // Every calendar feature (ranking, training matrix, future rows)
    // used the requested zone, never the UTC default.
    expect(
      calendarCalls.every((call) => call.endsWith(":America/New_York")),
    ).toBe(true);
    const utc = runMultivariatePipeline(wasm, clean, { ...base, zone: "UTC" });
    expect(ny.future.calendar.length).toBeGreaterThan(0);
    expect([...ny.future.calendar[0]!.values]).not.toEqual([
      ...utc.future.calendar[0]!.values,
    ]);
  });

  it("marks a partially failed model set as warning, never plain ok", () => {
    const { wasm } = stubWasm({ failArima: true });
    const clean = cleanFrom(hourlyParsed());
    const result = runMultivariatePipeline(wasm, clean, {
      futureRows: parseDroppedCsv(futureRowsCsv(96, 20)),
      maxFeatures: 2,
      minAbsScore: 0.9,
      maxFeatureCorrelation: 1.1,
    });
    expect(result.stage.status).toBe("warning");
    expect(result.models.some((entry) => entry.outcome.status === "error")).toBe(
      true,
    );
    expect(result.best).not.toBeNull();
  });
});

describe("hourly weather performance / work budget", () => {
  it("keeps the 744-row hourly weather run bounded: feature cap and a fixed WASM call budget", () => {
    const text = readFileSync(
      new URL("./fixtures/weather.csv", import.meta.url),
      "utf8",
    );
    const parsed = parseDroppedCsv(text);
    expect(parsed.rowCount).toBe(744);
    const clean = cleanFrom(parsed);
    const { wasm, calls } = stubWasm();
    const lastTimestamp = parsed.timestamps[parsed.timestamps.length - 1] as bigint;
    const futureRows = parseDroppedCsv(
      futureRowsCsv(0, 149, { startMs: lastTimestamp + HOUR_MS }),
    );
    const result = runMultivariatePipeline(wasm, clean, {
      futureRows,
      maxFeatures: 4,
    });
    // The work budget is bounded by construction: at most four exogenous
    // features enter any model and the ranking runs once (not per column).
    expect(result.selection.selected.length).toBeLessThanOrEqual(4);
    expect(
      calls.filter((call) => call.startsWith("multi_series_feature_selection_series")),
    ).toHaveLength(1);
    // 4 models x (held-out fit + full refit), plus one VAR order search
    // and two VAR forecasts for VARX.
    expect(calls.filter((call) => call === "ar_exog_forecast_series")).toHaveLength(2);
    expect(calls.filter((call) => call === "arima_forecast_series")).toHaveLength(2);
    expect(calls.filter((call) => call === "ar_direct_forecast_series")).toHaveLength(2);
    expect(calls.filter((call) => call.startsWith("var_select_order_series"))).toHaveLength(1);
    expect(calls.filter((call) => call.startsWith("var_forecast_series"))).toHaveLength(2);
    expect(result.stage.status).toBe("ok");
    expect(result.models.every((entry) => entry.outcome.status === "ok")).toBe(true);
  });
});
