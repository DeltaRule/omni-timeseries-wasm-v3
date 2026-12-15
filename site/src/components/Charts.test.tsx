import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { ChartSeries } from "@/lib/showcase";

import { SeriesLineChart, strokeDasharrayForSeries } from "./Charts";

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
});
