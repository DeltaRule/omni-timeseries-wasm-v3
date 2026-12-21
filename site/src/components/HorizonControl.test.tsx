import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { HorizonControl, type HorizonControlProps } from "./HorizonControl";
import { parseHorizonInput } from "@/lib/forecast-lab";

function render(overrides: Partial<HorizonControlProps> = {}): string {
  return renderToStaticMarkup(
    <HorizonControl
      value=""
      onChange={() => {}}
      parsed={{ horizon: null, error: null }}
      max={500}
      automaticSteps={149}
      mode="auto"
      {...overrides}
    />,
  );
}

describe("HorizonControl (shared auto/manual forecast horizon)", () => {
  it("labels the input, describes it and shows the automatic horizon in effect", () => {
    const markup = render();
    expect(markup).toContain('id="forecast-horizon"');
    expect(markup).toContain("Forecast horizon (steps beyond the series)");
    expect(markup).toContain('aria-describedby="forecast-horizon-help"');
    expect(markup).toContain('aria-invalid="false"');
    expect(markup).toContain("Capped at 500 steps");
    expect(markup).toContain("automatic (149 step(s) for this series)");
  });

  it("marks a non-positive value invalid and never shows it as the horizon in effect", () => {
    const markup = render({
      value: "0",
      parsed: parseHorizonInput("0", 500),
    });
    expect(markup).toContain('aria-invalid="true"');
    expect(markup).toContain("positive whole number");
    // The invalid text does not silently become a 0-step forecast.
    expect(markup).toContain("automatic (149 step(s) for this series)");
    expect(markup).not.toContain(">0 step(s)<");
  });

  it("explains a capped value instead of clamping it silently", () => {
    const markup = render({
      value: "501",
      parsed: parseHorizonInput("501", 500),
    });
    expect(markup).toContain('aria-invalid="true"');
    expect(markup).toContain("capped at 500");
    expect(markup).toContain("text-destructive");
  });

  it("shows a typed horizon in effect and the manual future-values requirement", () => {
    const markup = render({
      value: "12",
      parsed: parseHorizonInput("12", 500),
      mode: "manual",
    });
    expect(markup).toContain('aria-invalid="false"');
    expect(markup).toContain("12 step(s)");
    expect(markup).toContain("Manual mode also needs future values");
  });

  it("says automatic when no series is loaded", () => {
    expect(render({ automaticSteps: null })).toContain(">automatic<");
  });
});
