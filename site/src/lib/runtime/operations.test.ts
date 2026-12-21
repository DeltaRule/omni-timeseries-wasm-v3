import { describe, expect, it } from "vitest";

import { parseDroppedCsv } from "../csv";
import { runOperation, createWasmTaskPool } from "./operations";
import { createMinimalWasmStub } from "./test-wasm-stub";

const CSV = "timestamp_ms,value\n0,1\n1000,2\n2000,3\n3000,4\n4000,5\n5000,6\n";

const ANALYSIS_PAYLOAD = {
  parsed: parseDroppedCsv(CSV),
  columnIndex: 0,
  mode: "manual" as const,
  method: "pearson",
  model: "holt-winters-additive" as const,
  futureRows: null,
  includeCalendarSines: false,
};

const context = { report: () => {}, shouldCancel: () => false };

describe("runOperation", () => {
  it("dispatches the analysis operation", () => {
    const result = runOperation(
      "analysis",
      ANALYSIS_PAYLOAD,
      context,
      createMinimalWasmStub(),
    ) as { bundle: { descriptive: { status: string } }; activeClean: unknown };
    expect(result.activeClean).toBeDefined();
    expect(["ok", "error"]).toContain(result.bundle.descriptive.status);
  });

  it("fails loudly on an unknown operation", () => {
    expect(() =>
      runOperation("not-an-operation", null, context, createMinimalWasmStub()),
    ).toThrow(/unknown compute operation "not-an-operation"/);
  });
});

describe("createWasmTaskPool", () => {
  it("runs inline (no Worker) against the supplied WASM instance", async () => {
    const wasm = createMinimalWasmStub();
    const pool = createWasmTaskPool({
      getWasm: () => wasm,
      createWorker: () => null,
      documentUrl: "https://owner.github.io/repo/index.html",
    });
    const progress: number[] = [];
    const result = await pool.run(
      "analysis",
      ANALYSIS_PAYLOAD,
      { onProgress: (event) => progress.push(event.fraction) },
    );
    expect(result).toBeDefined();
    expect(pool.mode).toBe("inline");
    expect(progress.length).toBeGreaterThan(0);
    expect(progress.at(-1)).toBe(1);
    pool.dispose();
  });

  it("rejects when no WASM instance is loaded yet", async () => {
    const pool = createWasmTaskPool({
      getWasm: () => null,
      createWorker: () => null,
    });
    await expect(pool.run("analysis", ANALYSIS_PAYLOAD)).rejects.toThrow(
      /WebAssembly is not loaded yet/,
    );
    pool.dispose();
  });
});
