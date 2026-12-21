import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { ShowcaseCard } from "./ShowcaseCard";
import { applyShowcaseOverrides } from "../lib/showcase-session";
import type { ShowcaseResult } from "../lib/showcase";

function result(overrides: Partial<ShowcaseResult> = {}): ShowcaseResult {
  return {
    name: "differenced_series",
    family: "Features",
    blurb: "Lag-k differences x_t - x_{t-k}.",
    status: "ok",
    summary: "differences (lag 1): n=3",
    code: null,
    durationMs: 0.42,
    params: [
      {
        spec: {
          key: "lag",
          label: "Lag (observations)",
          kind: "number",
          defaultValue: 1,
          min: 1,
        },
        value: 1,
      },
    ],
    ...overrides,
  };
}

describe("ShowcaseCard timing and inputs", () => {
  it("shows the measured duration and collapsed default inputs", () => {
    const markup = renderToStaticMarkup(<ShowcaseCard result={result()} />);
    expect(markup).toContain("420.0 µs");
    expect(markup).toContain("Inputs (1)");
    expect(markup).toContain("defaults");
    expect(markup).not.toContain("Reset inputs");
  });

  it("marks changed inputs, keeps the entered value and offers a reset", () => {
    const markup = renderToStaticMarkup(
      <ShowcaseCard
        result={result({
          params: [
            {
              spec: {
                key: "lag",
                label: "Lag (observations)",
                kind: "number",
                defaultValue: 1,
                min: 1,
              },
              value: "4",
            },
          ],
        })}
        onParamChange={() => {}}
        onParamReset={() => {}}
      />,
    );
    expect(markup).toContain("1 changed");
    expect(markup).toContain('value="4"');
    expect(markup).toContain("Reset inputs");
  });

  it("keeps the typed value visible on the previous card while a re-run is pending", () => {
    // Regression: an edit cleared all results, unmounting the card (and
    // the focused input) after the first keystroke. The pending override
    // is overlaid on the last computed result instead.
    const [pending] = applyShowcaseOverrides([result()], {
      differenced_series: { lag: "12" },
    });
    const markup = renderToStaticMarkup(
      <ShowcaseCard
        result={pending}
        onParamChange={() => {}}
        onParamReset={() => {}}
      />,
    );
    expect(markup).toContain('value="12"');
    expect(markup).toContain("1 changed");
    // The last completed summary is still shown until the worker answers.
    expect(markup).toContain("differences (lag 1): n=3");
  });

  it("treats the typed string form of a default as unchanged", () => {
    // Number fields deliver strings: retyping "1" over the numeric
    // default 1 must not claim a change (or offer a reset).
    const markup = renderToStaticMarkup(
      <ShowcaseCard
        result={result({
          params: [
            {
              spec: {
                key: "lag",
                label: "Lag (observations)",
                kind: "number",
                defaultValue: 1,
                min: 1,
              },
              value: "1",
            },
            {
              spec: {
                key: "lambda",
                label: "Box-Cox lambda",
                kind: "number",
                defaultValue: Number.NaN,
              },
              value: "",
            },
          ],
        })}
        onParamChange={() => {}}
        onParamReset={() => {}}
      />,
    );
    expect(markup).toContain("defaults");
    expect(markup).not.toContain("changed");
    expect(markup).not.toContain("Reset inputs");
  });

  it("renders select, boolean and text controls with their current values", () => {
    const markup = renderToStaticMarkup(
      <ShowcaseCard
        result={result({
          name: "seasonal_decompose_series",
          params: [
            {
              spec: {
                key: "model",
                label: "Model",
                kind: "select",
                defaultValue: "additive",
                options: ["additive", "multiplicative"],
              },
              value: "multiplicative",
            },
            {
              spec: {
                key: "twoSided",
                label: "Two-sided filter",
                kind: "boolean",
                defaultValue: true,
              },
              value: true,
            },
            {
              spec: {
                key: "zone",
                label: "Zone",
                kind: "text",
                defaultValue: "UTC",
                help: "IANA zone name",
              },
              value: "Europe/London",
            },
          ],
        })}
        onParamChange={() => {}}
      />,
    );
    // Radix Select renders its trigger (the chosen value text is
    // client-side only), so pin the trigger and the changed count.
    expect(markup).toContain('id="seasonal_decompose_series-model"');
    expect(markup).toContain("Two-sided filter");
    expect(markup).toContain("Europe/London");
    expect(markup).toContain("IANA zone name");
    expect(markup).toContain("2 changed");
  });

  it("still shows the duration on an error card and skips the inputs box when there are none", () => {
    const markup = renderToStaticMarkup(
      <ShowcaseCard
        result={result({
          status: "error",
          code: "TOO_MUCH_WORK",
          summary: "[TOO_MUCH_WORK] budget exceeded",
          params: [],
          durationMs: 12.5,
        })}
      />,
    );
    expect(markup).toContain("12.5 ms");
    expect(markup).toContain("TOO_MUCH_WORK");
    expect(markup).not.toContain("Inputs (");
  });

  it("renders a multi-series forecast chart with a screen-reader label", () => {
    const markup = renderToStaticMarkup(
      <ShowcaseCard
        result={result({
          name: "arima_forecast_series",
          family: "Forecasts",
          series: [
            {
              name: "value observed",
              data: [
                { index: 0, label: "1949-01-01", value: 112 },
                { index: 1, label: "1949-02-01", value: 118 },
              ],
            },
            {
              name: "ARIMA 2-step forecast",
              dashed: true,
              data: [
                { index: 2, label: "1949-03-01", value: 130 },
                { index: 3, label: "1949-04-01", value: 140 },
              ],
            },
          ],
        })}
      />,
    );
    expect(markup).toContain('role="img"');
    expect(markup).toContain(
      "Line chart with 2 series: value observed; ARIMA 2-step forecast",
    );
  });
});
