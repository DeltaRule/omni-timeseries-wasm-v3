import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { beforeAll, describe, expect, it } from "vitest";

import { rawWasmManifests } from "./ffi-catalog";
import { createLocalExecutor, rawOutput } from "./executors";
import type { GraphNode, NodeManifest } from "./types";
import type { TimeSeriesWasm } from "../wasm";

const here = path.dirname(fileURLToPath(import.meta.url));
const wasmCandidates = [
  ...(process.env.TS_WASM_WEB_DIR ? [process.env.TS_WASM_WEB_DIR] : []),
  path.join(here, "../../../public/wasm"),
  path.join(here, "../../../dist/wasm"),
  "/tmp/tswasm-web",
];
function findWasmDir(): string | null {
  for (const dir of wasmCandidates) {
    if (existsSync(path.join(dir, "time_series_wasm_v3.js")) && existsSync(path.join(dir, "time_series_wasm_v3_bg.wasm"))) {
      return dir;
    }
  }
  return null;
}
const wasmDir = findWasmDir();
const wasmGluePath = path.join((wasmDir ?? wasmCandidates[0]), "time_series_wasm_v3.js");
const wasmBytesPath = path.join((wasmDir ?? wasmCandidates[0]), "time_series_wasm_v3_bg.wasm");
const hasRealWasm = wasmDir !== null;

function isArrayRustType(rustType: string): boolean {
  const c = rustType.replace(/\s+/g, "");
  return ["&[i64]", "Vec<i64>", "&[f64]", "Vec<f64>", "&[u32]", "Vec<u32>", "&[bool]", "Vec<bool>"].includes(c);
}

function isScalarRustType(rustType: string): boolean {
  return !isArrayRustType(rustType);
}

function sampleScalar(name: string, rustType: string): unknown {
  const c = rustType.replace(/\s+/g, "");
  const n = name.toLowerCase();
  switch (c) {
    case "i64":
    case "u64":
      if (n.includes("window") || n.includes("step") || n.includes("bucket")) return 2n;
      if (n.includes("horizon")) return 2n;
      if (n.includes("start")) return 0n;
      if (n.includes("end")) return 10_000n;
      return 2n;
    case "i32":
    case "u32":
    case "usize":
      if (n.includes("order") || n.includes("lag") || n.includes("window")) return 2;
      if (n.includes("horizon")) return 2;
      if (n.includes("ddof")) return 1;
      return 1;
    case "f64":
      if (n.includes("alpha") || n.includes("level")) return 0.05;
      if (n.includes("threshold")) return 1;
      return 1;
    case "bool":
      return true;
    case "&str":
    case "String":
      if (n.includes("method")) return "linear";
      if (n.includes("aggregation") || n.includes("agg")) return "mean";
      if (n.includes("strategy") || n.includes("fill")) return "forward";
      if (n.includes("type") || n.includes("kind")) return "additive";
      return "mean";
    case "JsValue":
      return { seed: 1 };
    default:
      return 1;
  }
}

function sampleArray(rustType: string): unknown {
  const c = rustType.replace(/\s+/g, "");
  switch (c) {
    case "&[i64]":
    case "Vec<i64>":
      return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n]);
    case "&[f64]":
    case "Vec<f64>":
      return Float64Array.from([1, 2, 3, 4, 5]);
    case "&[u32]":
    case "Vec<u32>":
      return Uint32Array.from([1, 2, 3, 4, 5]);
    case "&[bool]":
    case "Vec<bool>":
      return [true, false, true, false, true];
    default:
      return [1, 2, 3];
  }
}

function buildDirectArgs(manifest: NodeManifest): unknown[] {
  const raw = manifest.raw!;
  return raw.params.map((p) => (isArrayRustType(p.rustType) ? sampleArray(p.rustType) : sampleScalar(p.name, p.rustType)));
}

function buildNodeInputsAndParams(manifest: NodeManifest): { inputs: Record<string, unknown>; params: Record<string, unknown> } {
  const inputs: Record<string, unknown> = {};
  const params: Record<string, unknown> = {};
  const raw = manifest.raw!;
  // wire inputs for array ports using raw type info (important for i64 non-timestamp arrays)
  for (const p of raw.params) {
    if (!isArrayRustType(p.rustType)) continue;
    const compact = p.rustType.replace(/\s+/g, "");
    const isI64 = compact === "&[i64]" || compact === "Vec<i64>";
    const timeLike = /^(timestamps?_ms|time|timestamp|ts|date)$/i.test(p.name) || /time|timestamp|date/i.test(p.name);
    if (isI64) {
      if (timeLike) {
        inputs[p.name] = { kind: "TimeSeriesSet", series: [{ name: "s", timestamps_ms: [0n, 1000n, 2000n, 3000n, 4000n], values: [1, 2, 3, 4, 5] }] };
        params[`${p.name}Column`] = "time";
      } else {
        // Non-timestamp i64 array: provide as Table Int64 column and select it explicitly.
        inputs[p.name] = {
          kind: "Table",
          row_count: 5,
          columns: [
            { name: p.name, type: "Int64", values: [0, 1000, 2000, 3000, 4000] },
            { name: "time", type: "Int64", values: [0, 1000, 2000, 3000, 4000] },
          ],
          metadata: {},
        };
        params[`${p.name}Column`] = p.name;
      }
    } else {
      // f64/u32/bool arrays: TimeSeriesSet/Table with numeric/bool values.
      const inp = manifest.inputs.find((i) => i.name === p.name);
      if (inp?.type === "Table") {
        inputs[p.name] = { kind: "Table", row_count: 5, columns: [{ name: "value", type: "number", values: [1, 2, 3, 4, 5] }], metadata: {} };
      } else {
        inputs[p.name] = { kind: "TimeSeriesSet", series: [{ name: "s", timestamps_ms: [0n, 1000n, 2000n, 3000n, 4000n], values: [1, 2, 3, 4, 5] }] };
      }
      params[`${p.name}Column`] = "value";
    }
  }
  // fill scalar params
  for (const p of raw.params) {
    if (isScalarRustType(p.rustType)) {
      params[p.name] = sampleScalar(p.name, p.rustType);
    }
  }
  // column selector params get defaults from manifest (do not override explicit choices above)
  for (const p of manifest.params) {
    if (params[p.name] === undefined && p.default !== undefined) params[p.name] = p.default;
    if (params[p.name] === undefined && p.type === "String") params[p.name] = p.name.includes("timestamp") ? "time" : "value";
  }
  return { inputs, params };
}

function jsonSafe(value: unknown): unknown {
  return JSON.parse(JSON.stringify(value, (_k, v) => (typeof v === "bigint" ? Number(v) : v)));
}

describe("golden raw WASM node definitions (per export)", () => {
  const manifests = rawWasmManifests();

  it("generates one manifest per WASM export with stable contract fields", () => {
    expect(manifests.length).toBeGreaterThanOrEqual(88);
    const names = new Set<string>();
    for (const m of manifests) {
      expect(m.category).toBe("Advanced");
      expect(m.source.kind).toBe("RawWasm");
      if (m.source.kind === "RawWasm") expect(m.source.export).toBe(m.name);
      expect(m.name.trim()).not.toBe("");
      expect(names.has(m.name)).toBe(false);
      names.add(m.name);
      expect(m.description).toContain("Signature:");
      expect(m.raw).toBeDefined();
      expect(Array.isArray(m.raw?.params)).toBe(true);
      // Required contract: every raw node includes work budget + cancellation metadata.
      expect(m.workBudget && typeof m.workBudget === "object").toBe(true);
      expect(typeof (m.workBudget as any).kind).toBe("string");
      expect(m.cancellation && typeof m.cancellation === "object").toBe(true);
      expect(typeof (m.cancellation as any).kind).toBe("string");
      // Array args map to column selector params; scalar args map to node params.
      const rawParams = m.raw!.params;
      for (const rp of rawParams) {
        if (isArrayRustType(rp.rustType)) {
          // has an input port for wiring
          expect(m.inputs.some((i) => i.name === rp.name)).toBe(true);
          // has a column selector param
          expect(m.params.some((p) => p.name === `${rp.name}Column`)).toBe(true);
        } else {
          // scalar mapped to node param
          expect(m.params.some((p) => p.name === rp.name)).toBe(true);
        }
      }
      // outputs typed (unsupported -> JSON by mapping, but we always emit a typed port)
      for (const out of m.outputs) {
        expect(out.name).toBe("output");
        expect(typeof out.type).toBe("string");
      }
    }
  });

  it("raw node outputs are JSON-safe for preview/download", () => {
    // Every raw node must produce JSON-safe preview/download payloads.
    // This asserts the mapping contract without requiring the WASM build.
    const jsonSafe = (v: unknown) =>
      JSON.parse(
        JSON.stringify(v, (_k, val) => {
          if (typeof val === "bigint") return Number(val);
          if (val instanceof Float64Array || val instanceof BigInt64Array || val instanceof Int32Array || val instanceof Uint32Array) {
            return Array.from(val as unknown as ArrayLike<unknown>).map((x) => (typeof x === "bigint" ? Number(x) : x));
          }
          if (typeof val === "number" && !Number.isFinite(val)) return null;
          return val;
        }),
      );
    for (const m of manifests) {
      const outType = m.outputs?.[0]?.type ?? "JSON";
      // Representative result shapes: typed array, plain array, object, scalar.
      const samples: unknown[] = [
        new Float64Array([1, 2, 3]),
        [1, 2, 3],
        { kind: outType, value: 1, nested: [1n, 2n] },
        42,
        "ok",
      ];
      for (const sample of samples) {
        const mapped = rawOutput(outType, m.raw?.returnType ?? null, sample);
        // Must be JSON-serializable (JSON-safe preview/download contract).
        expect(() => jsonSafe(mapped)).not.toThrow();
        const safe = jsonSafe(mapped);
        expect(safe).toBeTypeOf("object");
      }
    }
  });
});

const wasmRequired = process.env.TS_WASM_REQUIRE === "1" || !!process.env.TS_WASM_WEB_PKG;
const describeGolden = (hasRealWasm || wasmRequired) ? describe : describe.skip;

describeGolden("golden raw WASM node execution vs direct WASM (per export)", () => {
  let wasm: TimeSeriesWasm;
  const manifests = rawWasmManifests();

  beforeAll(async () => {
    if (!hasRealWasm) {
      throw new Error(
        `Real WASM build is required for golden execution tests but was not found. Searched: ${wasmCandidates.join(", ")}. ` +
        `Build with: wasm-pack build --target web --out-dir /tmp/tswasm-web --dev (or unset TS_WASM_REQUIRE to skip).`
      );
    }
    const glueUrl = pathToFileURL(wasmGluePath).href;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const glue: any = await import(/* @vite-ignore */ glueUrl);
    await glue.default({ module_or_path: readFileSync(wasmBytesPath) });
    wasm = glue as unknown as TimeSeriesWasm;
  }, 120_000);

  it("every export has a matching WASM function", () => {
    for (const m of manifests) {
      const fn = (wasm as any)[m.name];
      expect(typeof fn, `missing wasm export ${m.name}`).toBe("function");
    }
  });

  for (const m of rawWasmManifests()) {
    it(`golden: ${m.name}`, async () => {
      const exec = createLocalExecutor({ wasm });
      const { inputs, params } = buildNodeInputsAndParams(m);
      const node: GraphNode = { id: `n_${m.name}`, kind: m.name, params: params as any, position: { x: 0, y: 0 } };
      const ctx = { manifest: m, signal: new AbortController().signal, log: () => {} };

      const directArgs = buildDirectArgs(m);
      const directFn = (wasm as any)[m.name] as (...args: unknown[]) => unknown;

      let directResult: unknown;
      let directError: unknown;
      try {
        directResult = directFn.apply(wasm, directArgs);
      } catch (e) {
        directError = e;
      }

      let nodeResult: Record<string, unknown> | undefined;
      let nodeError: unknown;
      try {
        nodeResult = await exec(node, inputs, ctx);
      } catch (e) {
        nodeError = e;
      }

      if (directError) {
        // Error propagation: node should also error (direct WASM domain error propagates).
        expect(nodeError, `node should error when direct WASM errors for ${m.name}: ${String(directError)}`).toBeTruthy();
        return;
      }

      expect(nodeError, `node errored unexpectedly for ${m.name}: ${String(nodeError)}`).toBeFalsy();
      expect(nodeResult).toBeDefined();

      // Compare to direct WASM output (normalized through rawOutput for shape parity).
      const expected = rawOutput(m.outputs[0]?.type ?? "JSON", m.raw?.returnType ?? null, directResult);
      // JSON-safe preview/download: result must be JSON-serializable.
      expect(() => JSON.stringify(nodeResult)).not.toThrow();
      expect(() => JSON.stringify(expected)).not.toThrow();

      const normNode = jsonSafe(nodeResult);
      const normExpected = jsonSafe(expected);
      expect(normNode).toEqual(normExpected);
    });
  }
});

describe("raw WASM node error propagation (per export)", () => {
  const manifests = rawWasmManifests();
  it("surfaces WASM_EXPORT_NOT_FOUND as a coded node error for every export", async () => {
    const exec = createLocalExecutor({ wasm: {} as any });
    for (const m of manifests) {
      const node: GraphNode = { id: `n_${m.name}`, kind: m.name, params: {}, position: { x: 0, y: 0 } };
      const { inputs } = buildNodeInputsAndParams(m);
      await expect(
        exec(node, inputs, { manifest: m, signal: new AbortController().signal, log: () => {} })
      ).rejects.toMatchObject({ name: "NodeExecutionError", code: "WASM_EXPORT_NOT_FOUND" });
    }
  });

  it("surfaces missing WASM module as an error (not crash)", async () => {
    const exec = createLocalExecutor({ wasm: null });
    const m = manifests[0];
    const node: GraphNode = { id: "n1", kind: m.name, params: {}, position: { x: 0, y: 0 } };
    const { inputs } = buildNodeInputsAndParams(m);
    await expect(
      exec(node, inputs, { manifest: m, signal: new AbortController().signal, log: () => {} })
    ).rejects.toThrow();
  });
});
