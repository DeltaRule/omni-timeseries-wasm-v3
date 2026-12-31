import { describe, expect, it } from "vitest";

import {
  CURATED_MANIFESTS,
  NODE_CATALOG,
  defaultParams,
  enumOptions,
  getManifest,
  groupByCategory,
  missingRequirements,
  searchManifests,
} from "./catalog";

describe("node catalog", () => {
  it("contains the curated set plus every Advanced raw export", () => {
    expect(CURATED_MANIFESTS).toHaveLength(38);
    expect(getManifest("output.download")?.name).toBe("download");
    expect(getManifest("download")?.params.some((p) => p.name === "format")).toBe(true);
    const advanced = NODE_CATALOG.filter(
      (manifest) => manifest.category === "Advanced",
    );
    expect(advanced.length).toBeGreaterThanOrEqual(88);
    expect(NODE_CATALOG.length).toBe(CURATED_MANIFESTS.length + advanced.length);
    expect(new Set(NODE_CATALOG.map((manifest) => manifest.name)).size).toBe(
      NODE_CATALOG.length,
    );
    expect(getManifest("forecast.ar")?.category).toBe("Forecast");
    expect(getManifest("var_fit_series")?.category).toBe("Advanced");
  });

  it("searches names, categories and descriptions case-insensitively", () => {
    expect(
      searchManifests(NODE_CATALOG, "rolling mean").map((entry) => entry.name),
    ).toContain("transform.rolling_mean");
    expect(
      searchManifests(NODE_CATALOG, "largest gap").map((entry) => entry.name),
    ).toContain("largest_gap_ms");
    expect(searchManifests(NODE_CATALOG, "")).toHaveLength(NODE_CATALOG.length);
    expect(searchManifests(NODE_CATALOG, "no-such-node-anywhere")).toEqual([]);
  });

  it("ranks exact/prefix name matches before description matches", () => {
    const results = searchManifests(NODE_CATALOG, "sort");
    expect(results[0].name.startsWith("sort")).toBe(true);
    expect(results.map((entry) => entry.name)).toContain("transform.sort");
  });

  it("groups in palette order with Advanced last and no empty groups", () => {
    const groups = groupByCategory(NODE_CATALOG);
    expect(groups[0].category).toBe("Input");
    expect(groups[groups.length - 1].category).toBe("Advanced");
    for (const group of groups) {
      expect(group.manifests.length).toBeGreaterThan(0);
      expect(
        group.manifests.every((entry) => entry.category === group.category),
      ).toBe(true);
    }
  });

  it("applies declared defaults and reports missing requirements", () => {
    const difference = getManifest("transform.difference");
    expect(difference).toBeDefined();
    expect(defaultParams(difference!)).toEqual({ order: 1 });
    expect(missingRequirements(difference!, {}, new Set())).toEqual([
      "input series",
    ]);
    expect(
      missingRequirements(difference!, {}, new Set(["series"])),
    ).toEqual([]);

    const ar = getManifest("model.ar");
    expect(missingRequirements(ar!, {}, new Set(["series"]))).toEqual([
      "parameter order",
    ]);
  });

  it("treats a literal value on an input as satisfying it", () => {
    const difference = getManifest("transform.difference")!;
    expect(
      missingRequirements(difference, { series: { kind: "TimeSeriesSet", series: [] } }, new Set()),
    ).toEqual([]);
    // A connected edge still satisfies the input without a literal.
    expect(missingRequirements(difference, {}, new Set(["series"]))).toEqual([]);
    expect(missingRequirements(difference, {}, new Set())).toEqual([
      "input series",
    ]);
  });

  it("parses Enum parameter options", () => {
    const sort = getManifest("transform.sort");
    const spec = sort?.params.find((param) => param.name === "direction");
    expect(spec && enumOptions(spec)).toEqual(["ascending", "descending"]);
    const order = sort?.params.find((param) => param.name === "order");
    expect(order).toBeUndefined();
    expect(
      enumOptions({
        name: "window",
        type: "Integer",
        required: false,
        description: "",
      }),
    ).toBeNull();
  });
});
