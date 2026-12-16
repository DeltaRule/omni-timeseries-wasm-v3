import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import {
  CalendarSineToggle,
  PipelineStepsList,
  SectionCard,
  lagRangeLabel,
  lagSectionLabel,
  resultsPlaceholderMessage,
  toChartSeries,
} from "./App";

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
