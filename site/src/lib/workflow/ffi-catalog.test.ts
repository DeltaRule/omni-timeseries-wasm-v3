import { describe, expect, it } from "vitest";

import {
  ffiSource,
  mapPortType,
  parseFfiNodes,
  rawManifestFromFfi,
  rawWasmManifests,
  returnPortType,
  splitTopLevel,
  stripOption,
} from "./ffi-catalog";

const SAMPLE = `
/// Summary of the sample export.
///
/// Longer detail that is not part of the summary.
#[allow(clippy::needless_pass_by_value)]
#[wasm_bindgen]
pub fn sample_export(
    timestamps_ms: &[i64],
    values: Vec<f64>,
    options: Option<&str>,
    flag: bool,
) -> Result<String, JsValue> {
    unimplemented!()
}

/// A unit-returning export.
#[wasm_bindgen]
pub fn no_output(threshold: i64) {
    let _ = threshold;
}
`;

describe("ffi catalog", () => {
  it("parses parameters, optionality, return type and doc summary", () => {
    const nodes = parseFfiNodes(SAMPLE);
    expect(nodes).toHaveLength(2);
    expect(nodes[0].name).toBe("sample_export");
    expect(nodes[0].description).toBe("Summary of the sample export.");
    expect(nodes[0].inputs).toEqual([
      { name: "timestamps_ms", rustType: "&[i64]", optional: false },
      { name: "values", rustType: "Vec<f64>", optional: false },
      { name: "options", rustType: "&str", optional: true },
      { name: "flag", rustType: "bool", optional: false },
    ]);
    expect(nodes[0].returnType).toBe("Result<String, JsValue>");
    expect(returnPortType(nodes[0].returnType)).toBe("String");
    expect(nodes[1].returnType).toBeNull();
    expect(returnPortType(nodes[1].returnType)).toBeNull();
  });

  it("maps every documented Rust type and leaves unknown types unmapped", () => {
    expect(mapPortType("&[i64]")).toBe("TimeSeriesSet");
    expect(mapPortType("Vec<f64>")).toBe("TimeSeriesSet");
    expect(mapPortType("&[u32]")).toBe("Table");
    expect(mapPortType("Vec<bool>")).toBe("Table");
    expect(mapPortType("&str")).toBe("String");
    expect(mapPortType("bool")).toBe("Boolean");
    expect(mapPortType("u64")).toBe("Number");
    expect(mapPortType("JsValue")).toBe("JSON");
    expect(mapPortType("SomethingElse")).toBeNull();
  });

  it("strips Option<T> and splits nested top-level lists", () => {
    expect(stripOption("Option<&[f64]>")).toEqual({
      inner: "&[f64]",
      optional: true,
    });
    expect(stripOption("f64")).toEqual({ inner: "f64", optional: false });
    expect(splitTopLevel("a: i64, b: Vec<f64>, c: Result<u32, JsValue>")).toEqual([
      "a: i64",
      "b: Vec<f64>",
      "c: Result<u32, JsValue>",
    ]);
  });

  it("generates one Advanced manifest per real WASM export", () => {
    const parsed = parseFfiNodes(ffiSource);
    expect(parsed.length).toBeGreaterThanOrEqual(88);
    const manifests = rawWasmManifests();
    expect(manifests).toHaveLength(parsed.length);
    for (const manifest of manifests) {
      expect(manifest.category).toBe("Advanced");
      expect(manifest.source).toEqual({ kind: "RawWasm", export: manifest.name });
      expect(manifest.description.trim()).not.toBe("");
      expect(manifest.raw).toBeDefined();
    }
    for (const node of parsed) {
      for (const input of node.inputs) {
        expect(
          mapPortType(input.rustType),
          `${node.name}.${input.name}: ${input.rustType}`,
        ).not.toBeNull();
      }
    }
  });

  it("derives the documented ports for known exports", () => {
    const manifests = new Map(
      rawWasmManifests().map((manifest) => [manifest.name, manifest]),
    );
    const summary = manifests.get("placeholder_summary");
    // Array args -> data input ports; scalar args -> node params.
    expect(summary?.inputs.map((port) => [port.name, port.type])).toEqual([
      ["timestamps_ms", "TimeSeriesSet"],
      ["values", "TimeSeriesSet"],
    ]);
    expect(summary?.params.map((p) => [p.name, p.type])).toEqual([
      ["timestamps_msColumn", "String"],
      ["valuesColumn", "String"],
      ["options", "String"],
    ]);
    const gaps = manifests.get("largest_gap_ms");
    expect(gaps?.outputs[0]).toMatchObject({ name: "output", type: "Number" });
    expect(manifests.get("placeholder_mean")?.description).toContain(
      "Placeholder mean of an owned flat `Vec<f64>` (`Float64Array` / `number[]` in JS), demonstrating the owned-input shape at the boundary.",
    );
    const rolling = manifests.get("rolling_mean_series");
    expect(rolling?.raw?.params).toEqual([
      { name: "timestamps_ms", rustType: "&[i64]", optional: false },
      { name: "values", rustType: "&[f64]", optional: false },
      { name: "window_ms", rustType: "i64", optional: false },
    ]);
    // scalar window_ms becomes a node param
    expect(rolling?.params.some((p) => p.name === "window_ms" && p.type === "Integer")).toBe(true);
  });

  it("keeps a raw manifest's signature metadata", () => {
    const node = parseFfiNodes(SAMPLE)[0];
    const manifest = rawManifestFromFfi(node);
    expect(manifest.raw?.returnType).toBe("Result<String, JsValue>");
    expect(manifest.raw?.params[2]).toEqual({
      name: "options",
      rustType: "&str",
      optional: true,
    });
  });
});
