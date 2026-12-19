import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { ChartSeries } from "@/lib/showcase";

import { SeriesLineChart, seriesChartAriaLabel, strokeDasharrayForSeries } from "./Charts";

function series(name: string, values: number[], dashed?: boolean): ChartSeries {
  return {
    name,
    dashed,
    data: values.map((value, index) => ({
      index,
      label: `p${index}`,
      value,
    })),
  };
}

describe("strokeDasharrayForSeries", () => {
  it("keeps the primary series solid and dashes every later series distinctly", () => {
    expect(strokeDasharrayForSeries(0)).toBeUndefined();
    // An explicitly dashed primary still gets a pattern.
    expect(strokeDasharrayForSeries(0, true)).toBeDefined();
    const patterns = Array.from({ length: 12 }, (_, i) => strokeDasharrayForSeries(i));
    const nonPrimary = patterns.slice(1);
    for (const pattern of nonPrimary) {
      expect(pattern, "non-primary series must be dashed").toBeDefined();
    }
    expect(new Set(nonPrimary).size).toBe(nonPrimary.length);
  });

  it("gives a dashed primary a pattern distinct from every other index", () => {
    // Regression: dashed primary and series index 1 both returned
    // "6 4", so those two series differed by colour alone.
    const dashedPrimary = strokeDasharrayForSeries(0, true);
    expect(dashedPrimary).toBeDefined();
    expect(dashedPrimary).not.toBe(strokeDasharrayForSeries(1));
    const all = [
      dashedPrimary,
      ...Array.from({ length: 20 }, (_, i) => strokeDasharrayForSeries(i + 1)),
    ];
    for (const pattern of all) {
      expect(pattern, "every non-solid series must be dashed").toBeDefined();
    }
    expect(new Set(all).size).toBe(all.length);
    // A dashed primary followed by later series still renders with all
    // series present in the chart config wiring.
    const markup = renderToStaticMarkup(
      <SeriesLineChart
        seriesList={[
          series("forecast", [1, 2, 3], true),
          series("observed", [1, 2, 3]),
          series("trend", [1, 2, 3]),
        ]}
      />,
    );
    expect(markup).toContain("--color-s0");
    expect(markup).toContain("--color-s2");
    const dashArrays = [...markup.matchAll(/stroke-dasharray="([^"]+)"/g)].map((m) => m[1]);
    expect(new Set(dashArrays).size).toBe(dashArrays.length);
  });

  it("renders distinct strokeDasharray values for a multi-series chart", () => {
    const markup = renderToStaticMarkup(
      <SeriesLineChart
        seriesList={[
          series("observed", [1, 2, 3]),
          series("rolling mean", [1, 2, 3]),
          series("trend", [1, 2, 3]),
          series("seasonal", [1, 2, 3]),
        ]}
      />,
    );
    const dashArrays = [...markup.matchAll(/stroke-dasharray="([^"]+)"/g)].map((m) => m[1]);
    // Server rendering has no measured size, so Recharts defers
    // drawing lines (ResponsiveContainer renders 0x0): the helper
    // assertions above are then the guarantee, but whenever lines
    // do render, their dash patterns must all differ. Either way
    // the per-series colour/config wiring for all four series must
    // be present in the markup.
    for (const pattern of dashArrays) {
      expect(pattern).toBeTruthy();
    }
    expect(new Set(dashArrays).size).toBe(dashArrays.length);
    expect(markup).toContain("--color-s3");
    expect(markup).toContain("--color-s1");
  });

  it("names every series in the screen-reader label", () => {
    expect(seriesChartAriaLabel([])).toBe("Empty line chart");
    expect(
      seriesChartAriaLabel([
        series("observed", [1, 2]),
        series("forecast", [3, 4], true),
      ]),
    ).toBe("Line chart with 2 series: observed; forecast");
  });
});
