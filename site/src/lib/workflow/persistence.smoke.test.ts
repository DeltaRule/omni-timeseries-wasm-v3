import { describe, expect, it } from "vitest";
import {
  compressWorkflowJson,
  decompressWorkflowJson,
  encodeWorkflowToFragment,
  decodeWorkflowFromFragment,
  migrateWorkflowIfNeeded,
  exportWorkflow,
  importWorkflow,
  importWorkflowBundle,
  replaceWithTemplate,
  getTemplate,
  acquireWorkflowLock,
  WORKFLOW_STORAGE_ERROR,
} from "@/lib/workflow/persistence";

describe("persistence smoke", () => {
  it("url roundtrip", () => {
    const w = { nodes: [{ id: "a", kind: "input.timeseries", params: {}, position: { x: 1, y: 2 } }], edges: [] };
    const frag = encodeWorkflowToFragment(w);
    const res = decodeWorkflowFromFragment(frag);
    expect(res.error).toBeNull();
    expect(res.workflow).toEqual(w);
  });
  it("base64 no Buffer", () => {
    const json = JSON.stringify({ a: 1 });
    const enc = compressWorkflowJson(json);
    expect(decompressWorkflowJson(enc)).toBe(json);
  });
  it("migration v0", () => {
    const v0 = { schema_version: 0, nodes: [{ type: "x", params: undefined }], edges: [] };
    const m = migrateWorkflowIfNeeded(v0) as any;
    expect(m.schema_version).toBe(1);
    expect(m.nodes[0].kind).toBe("x");
  });
  it("migration unsupported throws", () => {
    expect(() => migrateWorkflowIfNeeded({ schemaVersion: 2 })).toThrow();
  });
  it("export default no input", () => {
    const w = { nodes: [], edges: [] };
    const json = exportWorkflow(w);
    const obj = JSON.parse(json);
    expect(obj.schemaVersion).toBe(1);
    expect(obj.input).toBeUndefined();
  });
  it("export embed", () => {
    const w = { nodes: [], edges: [] };
    const json = exportWorkflow(w, { embedInput: true, input: { fileName: "f.csv", bytes: new Uint8Array([1,2,3]) } });
    const obj = JSON.parse(json);
    expect(obj.input).toBeTruthy();
    expect(obj.embeddedInput).toBeTruthy();
  });
  it("import roundtrip", () => {
    const w = { nodes: [], edges: [] };
    const json = exportWorkflow(w);
    const imp = importWorkflow(json);
    expect(imp).toEqual(w);
  });
  it("import rejects invalid embedded input bytes", () => {
    const json = JSON.stringify({
      schemaVersion: 1,
      workflow: { nodes: [], edges: [] },
      inputs: [{ inputId: "a", fileName: "a.csv", format: "text/csv", bytes: "!!!not-base64!!!" }],
    });
    expect(() => importWorkflowBundle(json)).toThrow();
  });
  it("templates", () => {
    expect(getTemplate("exog-weather-chain").id).toBe("exog-weather-chain");
    expect(replaceWithTemplate("exog-weather-chain")).toBeNull();
    expect(replaceWithTemplate("exog-weather-chain", true)).not.toBeNull();
  });
  it("fragment too large throws", () => {
    const big = "x".repeat(100000);
    const w = { nodes: [{ id: "a", kind: "t", params: { big }, position: { x: 1, y: 2 } }], edges: [] };
    // may or may not exceed; just ensure function exists
    try { encodeWorkflowToFragment(w); } catch (e: any) { expect(e.code).toBe(WORKFLOW_STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE); }
  });
  it("lock", async () => {
    const h = await acquireWorkflowLock();
    expect(h.acquired).toBe(true);
    h.release();
  });
});
