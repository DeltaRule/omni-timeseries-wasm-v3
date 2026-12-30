import { describe, expect, it } from "vitest";

import { rawWasmManifests } from "./ffi-catalog";
import { createLocalExecutor } from "./executors";
import type { GraphNode } from "./types";

function dummyForPortType(type: string): unknown {
  switch (type) {
    case "TimeSeriesSet":
      return { kind: "TimeSeriesSet", series: [{ timestamps_ms: [1n, 2n, 3n], values: [1, 2, 3] }] };
    case "Table":
      return { kind: "Table", columns: [{ name: "value", type: "number", values: [1, 2, 3] }] };
    case "Number":
      return 1;
    case "String":
      return "x";
    case "Boolean":
      return true;
    case "JSON":
      return { ok: true };
    case "Forecast":
      return { kind: "Forecast", mean: [1], timestamps: [1], fitted: [1], actual: [1] };
    case "Metrics":
      return { kind: "Metrics", values: { mae: 0 } };
    case "Dataset":
      return { kind: "Dataset", series: [{ timestamps_ms: [1n], values: [1] }] };
    case "Error":
      return { code: "E", message: "e" };
    default:
      return 1;
  }
}

describe("golden raw WASM node definitions", () => {
  const manifests = rawWasmManifests();

  it("generates a manifest for every WASM export with stable contract fields", () => {
    expect(manifests.length).toBeGreaterThanOrEqual(88);
    const names = new Set<string>();
    for (const m of manifests) {
      expect(m.category).toBe("Advanced");
      expect(m.source.kind).toBe("RawWasm");
      if (m.source.kind === "RawWasm") {
        expect(m.source.export).toBe(m.name);
      }
      expect(m.name.trim()).not.toBe("");
      expect(names.has(m.name)).toBe(false);
      names.add(m.name);
      expect(m.description.trim().length).toBeGreaterThan(0);
      expect(m.raw).toBeDefined();
      expect(Array.isArray(m.raw?.params)).toBe(true);
      // every input port has a type and description
      for (const inp of m.inputs) {
        expect(inp.name).toBeTruthy();
        expect(typeof inp.type).toBe("string");
        expect(inp.description).toContain("Rust parameter");
      }
      // output is either absent or typed
      for (const out of m.outputs) {
        expect(out.name).toBe("output");
        expect(typeof out.type).toBe("string");
      }
    }
  });

  it("executes every raw node through the local executor dispatch (mocked WASM) with golden inputs/outputs", async () => {
    // Build a mock wasm module that implements every export name.
    const wasm: Record<string, (...args: unknown[]) => unknown> = {};
    for (const m of manifests) {
      wasm[m.name] = (..._args: unknown[]) => {
        // return a value that matches the declared output type
        const outType = m.outputs[0]?.type;
        switch (outType) {
          case "TimeSeriesSet":
            return [1, 2, 3]; // rawOutput will wrap arrays
          case "Table":
            return [1, 2, 3];
          case "Number":
            return 42;
          case "String":
            return "ok";
          case "Boolean":
            return true;
          case "JSON":
            return { ok: true, export: m.name };
          default:
            return null;
        }
      };
    }

    const exec = createLocalExecutor({ wasm: wasm as any });
    for (const m of manifests) {
      const node: GraphNode = { id: `n_${m.name}`, kind: m.name, params: {}, position: { x: 0, y: 0 } };
      const inputs: Record<string, unknown> = {};
      for (const p of m.inputs) {
        inputs[p.name] = dummyForPortType(p.type);
      }
      const result = await exec(node, inputs, {
        manifest: m,
        signal: new AbortController().signal,
        log: () => {},
      });
      // output shape must match manifest
      if (m.outputs.length === 0) {
        expect(result).toEqual({});
      } else {
        expect(Object.prototype.hasOwnProperty.call(result, "output")).toBe(true);
      }
    }
  });

  it("surfaces WASM_EXPORT_NOT_FOUND as a coded node error", async () => {
    const m = manifests[0];
    const exec = createLocalExecutor({ wasm: {} as any });
    const node: GraphNode = { id: "n1", kind: m.name, params: {}, position: { x: 0, y: 0 } };
    const inputs: Record<string, unknown> = {};
    for (const p of m.inputs) inputs[p.name] = dummyForPortType(p.type);
    await expect(
      exec(node, inputs, { manifest: m, signal: new AbortController().signal, log: () => {} })
    ).rejects.toMatchObject({ name: "NodeExecutionError", code: "WASM_EXPORT_NOT_FOUND" });
  });
});
