import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import {
  CalendarCandidateTable,
  CalendarSineToggle,
  ComputeProgressPanel,
  DiagnosticNote,
  DiagnosticNotes,
  LargeFileGuidance,
  PipelineStepsList,
  SectionCard,
  buildForecastChartSeries,
  forecastFlatnessDiagnostic,
  forecastFlatnessNote,
  lagRangeLabel,
  lagSectionLabel,
  predictionFailureSummary,
  resultsPlaceholderMessage,
  toChartSeries,
} from "./App";
import { assessLargeFile } from "./lib/large-file";
import { formatDateMs, timestampsNeedTimeLabels } from "./lib/format";
import type { ParsedCsv } from "./lib/csv";
import type { ForecastOutcome } from "./lib/pipeline";

describe("lag range labels (App ACF/PACF descriptions)", () => {
  it("derives the range from the returned array length, not a fixed 0…20", () => {
    // Regression: the ACF/PACF card descriptions hardcoded lags
    // 0…20, but the bundle caps maxLag at n-1 (ACF) / floor(n/2)
    // (PACF) — e.g. the bundled DST fixture (n=8) shows ACF 0…7
    // and n=1 shows only lag 0.
    expect(lagRangeLabel(0)).toBe("no lags");
    expect(lagRangeLabel(1)).toBe("lag 0");
    expect(lagRangeLabel(2)).toBe("lags 0…1");
    expect(lagRangeLabel(8)).toBe("lags 0…7");
    expect(lagRangeLabel(21)).toBe("lags 0…20");
    expect(
      lagSectionLabel({ status: "ok", value: [1, 0.5, 0.25, 0.125, 0.0625] }),
    ).toBe("lags 0…4");
    expect(
      lagSectionLabel({ status: "error", message: "boom", code: null }),
    ).toBe("lags 0 up to lag 20");
  });
});

describe("resultsPlaceholderMessage (App results fallback card)", () => {
  it("renders loading, failed and ready distinctly", () => {
    // Regression: the fallback card branched only on `wasm`, so a
    // failed load (wasmError set, wasm still null) read "Loading
    // WebAssembly…" forever, contradicting the header's failed-load
    // status. The error must win over both other states.
    expect(resultsPlaceholderMessage(false, null)).toBe("Loading WebAssembly…");
    expect(resultsPlaceholderMessage(true, null)).toBe(
      "Load or drop a dataset above to run the analysis.",
    );
    expect(resultsPlaceholderMessage(false, "HTTP 404")).toBe(
      "WebAssembly failed to load — choose or drop a CSV file above to retry loading it.",
    );
    expect(resultsPlaceholderMessage(true, "HTTP 404")).toBe(
      "WebAssembly failed to load — choose or drop a CSV file above to retry loading it.",
    );
  });
});

describe("PipelineStepsList (App auto/manual stepper rendering)", () => {
  it("renders every step's label, text status and detail (never colour alone)", () => {
    // Behavioural render (SSR markup, like Charts.test.tsx): the
    // stepper the page shows for upload -> clean -> analyse ->
    // features -> prediction, with faithful per-step statuses.
    // Terminal failure downstream of a failed step is "skipped",
    // and a step whose inputs are missing is "not-started" — the
    // synchronous pipeline has no waiting/in-progress state.
    const markup = renderToStaticMarkup(
      <PipelineStepsList
        steps={[
          { label: "1 · Upload one CSV", status: "done", detail: "data.csv · 20 rows" },
          { label: "2 · NaN removal & cleaning", status: "error", detail: "[ALL_MISSING] no finite observed sample" },
          { label: "3 · Analyse", status: "skipped", detail: "Skipped — cleaning failed: [ALL_MISSING] no finite observed sample" },
          { label: "4 · Feature selection", status: "skipped", detail: "Skipped — cleaning failed: [ALL_MISSING] no finite observed sample" },
          { label: "5 · Prediction", status: "not-started", detail: "Not started — needs a cleaned series from step 2." },
        ]}
      />,
    );
    for (const label of [
      "1 · Upload one CSV",
      // SSR markup HTML-escapes the ampersand in the label text.
      "2 · NaN removal &amp; cleaning",
      "3 · Analyse",
      "4 · Feature selection",
      "5 · Prediction",
    ]) {
      expect(markup, label).toContain(label);
    }
    expect(markup).toContain("Done");
    expect(markup).toContain("Needs attention — see below");
    expect(markup).toContain("Skipped");
    expect(markup).toContain("Not started");
    // No waiting/progress claim anywhere: the pipeline runs
    // synchronously, so pending steps have not started.
    expect(markup).not.toContain("Waiting");
    expect(markup).toContain("Skipped — cleaning failed: [ALL_MISSING] no finite observed sample");
    expect(markup).toContain("[ALL_MISSING] no finite observed sample");
    // Exactly one error step is announced as needing attention.
    expect(markup.split("Needs attention — see below")).toHaveLength(2);
    // Exactly two skipped steps (analyse + feature selection):
    // each contributes its status text plus its detail prefix.
    expect(markup.split("Skipped")).toHaveLength(5);
  });

  it("renders a partial step as needs-attention, never as Done", () => {
    // Playwright regression: a usable best model plus failed models was
    // rendered as plain Done in auto mode.
    const markup = renderToStaticMarkup(
      <PipelineStepsList
        steps={[
          { label: "1 · Upload one CSV", status: "done", detail: "data.csv · 20 rows" },
          { label: "2 · NaN removal & cleaning", status: "done", detail: "20 cleaned samples" },
          { label: "3 · Analyse", status: "done", detail: "20 samples; ADF ok" },
          { label: "4 · Feature selection", status: "done", detail: "best lag 1" },
          {
            label: "5 · Prediction",
            status: "warning",
            detail: "best SES; 11/12 models ran; failed: ets [TOO_MUCH_WORK]",
          },
        ]}
      />,
    );
    expect(markup).toContain("Partial — needs attention, see below");
    expect(markup).toContain("ets [TOO_MUCH_WORK]");
    // Five steps, but only the four fully successful ones say Done.
    expect(markup.match(/>Done</g)).toHaveLength(4);
  });
});

describe("SectionCard controls (App multiple-entries sine toggle)", () => {
  // Regression: the calendar-sine toggle lived inside SectionCard's
  // ok-only children, so when runMultiFeatureSelection errored — a
  // single-column CSV with sines off (the error says "enable the
  // calendar sines"), a perfect f_regression correlate, or
  // mutual_info over budget with sines on — the card showed only
  // the alert and the button disappeared, trapping the user with
  // no way to act on the error message. Controls now render above
  // the ok/error branch, in both states. SSR markup splits the
  // label text from the interpolated on/off at a comment node, so
  // assert the fragments (and aria-pressed) separately.
  it("renders the controls alongside the error alert, without the ok children", () => {
    const markup = renderToStaticMarkup(
      <SectionCard
        title="Feature selection — multiple entries"
        section={{
          status: "error",
          message:
            'no candidate entry with variation remains (the CSV has a single value column; enable the calendar sines to test date relevance)',
          code: "TOO_FEW_SERIES",
        }}
        controls={
          <CalendarSineToggle includeCalendarSines={false} onToggle={() => {}} />
        }
      >
        {(value: string) => <p>ranked ok {value}</p>}
      </SectionCard>,
    );
    expect(markup).toContain("Caught TOO_FEW_SERIES error");
    expect(markup).toContain("enable the calendar sines");
    expect(markup).toContain("Calendar sine candidates (day/week/month/year):");
    expect(markup).toContain('aria-pressed="false"');
    expect(markup).toContain("off");
    expect(markup).not.toContain("ranked ok");
  });

  it("renders the controls alongside the ok children", () => {
    const markup = renderToStaticMarkup(
      <SectionCard
        title="Feature selection — multiple entries"
        section={{ status: "ok", value: "temperature" }}
        controls={
          <CalendarSineToggle includeCalendarSines onToggle={() => {}} />
        }
      >
        {(value: string) => <p>ranked ok {value}</p>}
      </SectionCard>,
    );
    expect(markup).toContain("ranked ok");
    expect(markup).toContain("temperature");
    expect(markup).toContain("Calendar sine candidates (day/week/month/year):");
    expect(markup).toContain('aria-pressed="true"');
  });

  it("labels the toggle on/off from includeCalendarSines", () => {
    const on = renderToStaticMarkup(
      <CalendarSineToggle includeCalendarSines onToggle={() => {}} />,
    );
    expect(on).toContain('aria-pressed="true"');
    expect(on).toContain("Calendar sine candidates (day/week/month/year):");
    expect(on).toContain("toggle off to rank only the CSV columns");
    const off = renderToStaticMarkup(
      <CalendarSineToggle includeCalendarSines={false} onToggle={() => {}} />,
    );
    expect(off).toContain('aria-pressed="false"');
    expect(off).toContain("Calendar sine candidates (day/week/month/year):");
  });
});

describe("CalendarCandidateTable (App multiple-entries date candidates)", () => {
  it("lists every period, ranked or excluded with its reason", () => {
    // Regression: only the non-constant periods reached the ranking, so
    // a monthly axis showed year and week while day (and month)
    // silently disappeared. Every period now has a row.
    const markup = renderToStaticMarkup(
      <CalendarCandidateTable
        zone="UTC"
        candidates={[
          { period: "day", name: "date (day sine)", status: "excluded", rank: null, score: null, reason: "constant day sine on this axis" },
          { period: "week", name: "date (week sine)", status: "ranked", rank: 2, score: -0.008, reason: null },
          { period: "month", name: "date (month sine)", status: "excluded", rank: null, score: null, reason: "constant month sine on this axis" },
          { period: "year", name: "date (year sine)", status: "ranked", rank: 1, score: 0.26, reason: null },
        ]}
      />,
    );
    expect(markup).toContain("Calendar sine candidates (zone UTC)");
    for (const period of ["day", "week", "month", "year"]) {
      expect(markup).toContain(`>${period}<`);
    }
    expect(markup).toContain("constant day sine on this axis");
    expect(markup).toContain("constant month sine on this axis");
    expect(markup).toContain("ranked");
    expect(markup).toContain("excluded");
    expect(markup).toContain("0.260");
  });

  it("renders nothing when the sines are off", () => {
    expect(
      renderToStaticMarkup(<CalendarCandidateTable candidates={[]} zone={null} />),
    ).toBe("");
  });
});

describe("toChartSeries (App main/seasonal/downsample charts)", () => {
  it("respects the 900-point cap and includes the final point at len=2000", () => {
    // Regression: floor(len/900) stride plotted 1000 points for
    // len=2000 and omitted the final observed point (index 1999).
    const values = Array.from({ length: 2000 }, (_, i) => i);
    const timestamps = Array.from({ length: 2000 }, (_, i) => BigInt(i) * 86_400_000n);
    const chartSeries = toChartSeries("observed", values, timestamps);
    expect(chartSeries.data.length).toBeLessThanOrEqual(900);
    expect(chartSeries.data[0]?.index).toBe(0);
    expect(chartSeries.data[chartSeries.data.length - 1]?.index).toBe(1999);
    expect(chartSeries.data[chartSeries.data.length - 1]?.value).toBe(1999);
  });

  it("keeps every point at or below the cap and honours the offset axis", () => {
    const values = Array.from({ length: 2000 }, (_, i) => i);
    const timestamps = Array.from({ length: 2100 }, (_, i) => BigInt(i) * 86_400_000n);
    const chartSeries = toChartSeries("forecast", values, timestamps, 100, true);
    expect(chartSeries.dashed).toBe(true);
    expect(chartSeries.data[0]?.index).toBe(100);
    expect(chartSeries.data[chartSeries.data.length - 1]?.index).toBe(2099);
    expect(chartSeries.data.length).toBeLessThanOrEqual(900);
  });
});

describe("buildForecastChartSeries (main chart forecast segments)", () => {
  const outcomeOf = (
    overrides: Partial<ForecastOutcome> & Pick<ForecastOutcome, "forecasts" | "trainCount">,
  ): ForecastOutcome => ({
    model: "holt",
    label: "Holt linear trend",
    futureForecasts: [],
    futureRefitOnAllSamples: true,
    sesFitted: null,
    trainMetrics: { mae: 1, rmse: 1, mape: 1 },
    testMetrics: null,
    horizon: overrides.forecasts.length,
    order: null,
    zeroActualShift: null,
    ...overrides,
  });

  it("draws the held-out forecast to the last observed sample and a future segment beyond it", () => {
    // Regression: the chart forecast used to stop at
    // trainCount + min(testLength, 48) — mid-series on a 1000-sample
    // upload — and never extended past the final observed sample.
    const n = 1000;
    const step = 86_400_000n;
    const start = 1_705_276_800_000n;
    const values = Array.from({ length: n }, (_, i) => 100 + i);
    const timestamps = Array.from({ length: n }, (_, i) => start + BigInt(i) * step);
    const outcome = outcomeOf({
      forecasts: Array.from({ length: 200 }, (_, i) => 900 + i),
      futureForecasts: Array.from({ length: 200 }, (_, i) => 1200 + i),
      trainCount: 800,
    });
    const series = buildForecastChartSeries(outcome, values, timestamps, " (auto-selected best)");
    expect(series).toHaveLength(2);
    const heldOut = series[0];
    const future = series[1];
    expect(heldOut?.name).toContain("held-out forecast");
    expect(heldOut?.name).toContain("(auto-selected best)");
    // Anchored at the last training sample, reaching index n-1.
    expect(heldOut?.data[0]?.index).toBe(799);
    expect(heldOut?.data[heldOut.data.length - 1]?.index).toBe(999);
    expect(heldOut?.data.length).toBeLessThanOrEqual(900);
    // Future segment anchors at the last observed sample and runs
    // 200 steps past the end, labelled by extrapolated dates.
    expect(future?.name).toContain("future forecast beyond series");
    expect(future?.name).toContain("refit on all samples");
    expect(future?.data[0]?.index).toBe(999);
    expect(future?.data[0]?.value).toBe(values[999]);
    const lastFuture = future?.data[future.data.length - 1];
    expect(lastFuture?.index).toBe(1199);
    const extended = [
      ...timestamps,
      ...Array.from({ length: 200 }, (_, i) => start + BigInt(1000 + i) * step),
    ];
    expect(lastFuture?.label).toBe(
      formatDateMs(
        start + 1199n * step,
        timestampsNeedTimeLabels(extended),
      ),
    );
    expect(lastFuture?.label).not.toBe("1199");
  });

  it("labels a training-origin future fallback as such", () => {
    const values = [10, 11, 12, 13, 14];
    const timestamps = values.map((_, i) => BigInt(i) * 1000n);
    const outcome = outcomeOf({
      forecasts: [14],
      futureForecasts: [15],
      futureRefitOnAllSamples: false,
      trainCount: 4,
    });
    const series = buildForecastChartSeries(outcome, values, timestamps);
    expect(series[1]?.name).toContain("training-origin extension");
    expect(series[1]?.name).toContain("full-series refit unavailable");
    expect(series[1]?.data[series[1].data.length - 1]?.index).toBe(5);
  });

  it("SES draws its varying one-step fitted path, then the constant level tail", () => {
    // Regression: SES appeared as a bare straight line because only
    // its (by-definition constant) multi-step forecasts were drawn.
    // The fitted segment must follow the training data; only the
    // held-out/future tail is flat, at the final level.
    const n = 20;
    const trainCount = 16;
    const values = Array.from({ length: n }, (_, i) => 100 + i * 2 + (i % 3) * 5);
    const timestamps = Array.from({ length: n }, (_, i) => BigInt(i) * 1000n);
    const fitted = Array.from({ length: trainCount }, (_, i) => 90 + i * 1.7);
    const outcome = outcomeOf({
      model: "ses",
      label: "Simple exponential smoothing",
      forecasts: [55, 55, 55, 55],
      futureForecasts: [55, 55],
      sesFitted: { alpha: 0.42, values: fitted, level: 55 },
      trainCount,
    });
    const series = buildForecastChartSeries(outcome, values, timestamps);
    expect(series).toHaveLength(2);
    const combined = series[0];
    expect(combined?.name).toContain("one-step fitted & held-out forecast");
    expect(combined?.data).toHaveLength(n);
    expect(combined?.data[0]?.index).toBe(0);
    expect(combined?.data[5]?.value).toBeCloseTo(fitted[5] as number, 10);
    expect(combined?.data[combined.data.length - 1]?.index).toBe(n - 1);
    // Fitted part varies; held-out tail is the constant level.
    expect(new Set(combined?.data.slice(0, trainCount).map((p) => p.value)).size).toBeGreaterThan(1);
    expect(combined?.data.slice(trainCount).every((p) => p.value === 55)).toBe(true);
    const future = series[1];
    expect(future?.data[0]?.index).toBe(n - 1);
    expect(future?.data[future.data.length - 1]?.index).toBe(n + 1);
    expect(future?.data.slice(1).every((p) => p.value === 55)).toBe(true);
  });

  it("omits the future segment for a legacy outcome without future forecasts", () => {
    const values = [10, 11, 12, 13, 14];
    const timestamps = values.map((_, i) => BigInt(i) * 1000n);
    const outcome = outcomeOf({ forecasts: [14], trainCount: 4 });
    const series = buildForecastChartSeries(outcome, values, timestamps);
    expect(series).toHaveLength(1);
    expect(series[0]?.data[series[0].data.length - 1]?.index).toBe(4);
  });

  it("explains a constant forecast path with its severity, never leaving a flat line silent", () => {
    expect(
      forecastFlatnessNote(outcomeOf({ forecasts: [1, 2, 3], trainCount: 4 })),
    ).toBeNull();
    const ses = forecastFlatnessNote(
      outcomeOf({ model: "ses", forecasts: [5, 5], trainCount: 4 }),
    );
    expect(ses).toContain("by definition");
    expect(ses).toMatch(/^Note: /);
    const arima = forecastFlatnessNote(
      outcomeOf({ model: "arima", forecasts: [5, 5], trainCount: 4 }),
    );
    expect(arima).toContain("constant on this data");
    // A degenerate ARIMA is a warning, not an informational note.
    expect(arima).toMatch(/^Warning: /);
    // A constant training slice explains the same flat path even when
    // the held-out tail passed in is not constant.
    const constantTrainingSlice = forecastFlatnessNote(
      outcomeOf({ model: "arima", forecasts: [5, 5], trainCount: 4 }),
      [7, 7, 7, 7, 100, 200],
    );
    expect(constantTrainingSlice).toContain("input series is constant");
    expect(constantTrainingSlice).toMatch(/^Note: /);
  });

  it("renders severity in text and styling, so a warning never looks informational", () => {
    const warning = forecastFlatnessDiagnostic(
      outcomeOf({ model: "arima", forecasts: [5, 5], trainCount: 4 }),
    );
    if (!warning) {
      throw new Error("expected a flat-ARIMA warning diagnostic");
    }
    expect(warning.severity).toBe("warning");
    const warningMarkup = renderToStaticMarkup(
      <DiagnosticNote diagnostic={warning} />,
    );
    expect(warningMarkup).toContain("Warning:");
    expect(warningMarkup).toContain("text-destructive");

    const info = forecastFlatnessDiagnostic(
      outcomeOf({ model: "ses", forecasts: [5, 5], trainCount: 4 }),
    );
    if (!info) {
      throw new Error("expected an SES informational diagnostic");
    }
    expect(info.severity).toBe("info");
    const infoMarkup = renderToStaticMarkup(<DiagnosticNote diagnostic={info} />);
    expect(infoMarkup).toContain("Note:");
    expect(infoMarkup).not.toContain("text-destructive");
  });

  it("separates adjacent diagnostics so they never read as one run-on note", () => {
    const markup = renderToStaticMarkup(
      <DiagnosticNotes
        notes={[
          {
            severity: "info",
            code: "SES_CONSTANT_BY_DESIGN",
            message: "First note.",
          },
          {
            severity: "warning",
            code: "CONSTANT_ARIMA",
            message: "Second note.",
          },
        ]}
      />,
    );
    const text = markup.replace(/<[^>]*>/g, "");
    expect(text).toBe("Note: First note. Warning: Second note.");
  });

  it("never promises a best model when every forecast model failed", () => {
    const partial = predictionFailureSummary(2, 12, true);
    expect(partial.title).toContain("partial");
    expect(partial.title).toContain("2 of 12");
    expect(partial.detail).toContain("best model below");

    // Playwright regression: with zero successful models the card still
    // said "partial" and pointed at a best model that does not exist.
    const total = predictionFailureSummary(12, 12, false);
    expect(total.title).toContain("failed");
    expect(total.title).toContain("all 12");
    expect(total.title).not.toContain("Partial");
    expect(total.detail).not.toContain("best model below");
    expect(total.detail).toContain("Needs attention");
  });
});

describe("ComputeProgressPanel (worker progress/cancel UI)", () => {
  it("renders a real progressbar, the current export and a Cancel button while running", () => {
    const markup = renderToStaticMarkup(
      <ComputeProgressPanel
        label="Analysis"
        state={{
          status: "running",
          progress: { fraction: 0.42, phase: "auto-forecast", detail: "Fitted ar" },
          error: null,
        }}
        onCancel={() => {}}
      />,
    );
    expect(markup).toContain('role="progressbar"');
    expect(markup).toContain('aria-valuenow="42"');
    expect(markup).toContain("Fitted ar");
    expect(markup).toContain("Cancel");
  });

  it("renders nothing when idle or done", () => {
    for (const status of ["idle", "done"] as const) {
      expect(
        renderToStaticMarkup(
          <ComputeProgressPanel
            label="Analysis"
            state={{ status, progress: null, error: null }}
          />,
        ),
      ).toBe("");
    }
  });

  it("offers a retry after cancellation and shows the failure text", () => {
    const cancelled = renderToStaticMarkup(
      <ComputeProgressPanel
        label="Analysis"
        state={{ status: "cancelled", progress: null, error: null }}
        onRetry={() => {}}
      />,
    );
    expect(cancelled).toContain("Analysis cancelled");
    expect(cancelled).toContain("Run again");

    const failed = renderToStaticMarkup(
      <ComputeProgressPanel
        label="Function showcase"
        state={{ status: "error", progress: null, error: "[TOO_MUCH_WORK] budget" }}
      />,
    );
    expect(failed).toContain("Function showcase failed");
    expect(failed).toContain("[TOO_MUCH_WORK] budget");
  });
});

describe("LargeFileGuidance", () => {
  it("renders the plain-language warnings for a large CSV", () => {
    const assessment = assessLargeFile({
      rowCount: 50_000,
      columnNames: ["value"],
    } as ParsedCsv);
    const markup = renderToStaticMarkup(
      <LargeFileGuidance assessment={assessment} />,
    );
    expect(markup).toContain("Large file");
    expect(markup).toContain("Charts plot");
    expect(markup).toContain("mutual_info");
    expect(markup).toContain("nothing is uploaded");
  });

  it("renders nothing for a small CSV", () => {
    const assessment = assessLargeFile({
      rowCount: 100,
      columnNames: ["value"],
    } as ParsedCsv);
    expect(
      renderToStaticMarkup(<LargeFileGuidance assessment={assessment} />),
    ).toBe("");
    expect(renderToStaticMarkup(<LargeFileGuidance assessment={null} />)).toBe("");
  });
});
