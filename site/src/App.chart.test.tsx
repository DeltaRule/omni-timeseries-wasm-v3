import { describe, expect, it } from "vitest";

import { toChartSeries } from "./App";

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
