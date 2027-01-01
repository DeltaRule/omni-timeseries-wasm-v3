import { describe, expect, it } from "vitest";

import { incompatiblePortReason, portTypeAccepts } from "./ports";
import { PORT_TYPES, type PortType } from "./types";

/** The documented strict matrix, written independently of the implementation. */
function expected(target: PortType, source: PortType): boolean {
  if (target === source) {
    return true;
  }
  if (target === "Table") {
    return source === "TimeSeriesSet" || source === "Dataset" || source === "Forecast";
  }
  if (target === "TimeSeriesSet") {
    return source === "Forecast";
  }
  if (target === "JSON") {
    return source !== "Error";
  }
  return false;
}

describe("port compatibility matrix", () => {
  it("matches every target/source pair of the port contract", () => {
    expect(PORT_TYPES).toHaveLength(13);
    expect(PORT_TYPES).toContain("Analysis");
    expect(PORT_TYPES).toContain("Residuals");
    expect(PORT_TYPES).toContain("Chart");
    for (const target of PORT_TYPES) {
      for (const source of PORT_TYPES) {
        expect(
          portTypeAccepts(target, source),
          `${source} -> ${target}`,
        ).toBe(expected(target, source));
      }
    }
  });

  it("does not coerce Number into Table or Table into TimeSeriesSet", () => {
    expect(portTypeAccepts("Table", "Number")).toBe(false);
    expect(portTypeAccepts("TimeSeriesSet", "Table")).toBe(false);
  });

  it("explains a rejected pair with both concrete types", () => {
    const reason = incompatiblePortReason("Table", "Number");
    expect(reason).toContain("Number");
    expect(reason).toContain("Table");
  });
});
