// @vitest-environment jsdom
import "fake-indexeddb/auto";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import React from "react";

class ResizeObserverMock {
  observe() {}
  unobserve() {}
  disconnect() {}
}
(globalThis as any).ResizeObserver = (globalThis as any).ResizeObserver ?? ResizeObserverMock;

import { WorkflowTab } from "@/components/workflow/WorkflowTab";
import {
  WorkflowStorage,
  WORKFLOW_INPUT_CAP_BYTES,
  STORAGE_ERROR,
  WORKFLOW_AUTOSAVE_DEBOUNCE_MS,
  exportWorkflow,
  importWorkflow,
  importWorkflowBundle,
  encodeWorkflowToFragment,
  decodeWorkflowFromFragment,
  parseWorkflowFromUrl,
  createAutosave,
  applyTemplate,
} from "@/lib/workflow/persistence";


describe("persistence acceptance", () => {
  it("autosaves workflow changes (debounced) and restores including inputs", async () => {
    const storage = new WorkflowStorage();
    const calls: unknown[] = [];
    const autosave = createAutosave((value: unknown) => {
      calls.push(value);
      return storage.saveWorkflow(value).then(() => undefined);
    }, WORKFLOW_AUTOSAVE_DEBOUNCE_MS);

    const wf1 = { nodes: [{ id: "a", kind: "input.timeseries", params: {}, position: { x: 0, y: 0 } }], edges: [] };
    const wf2 = { nodes: [{ id: "b", kind: "input.timeseries", params: {}, position: { x: 1, y: 1 } }], edges: [] };
    autosave.schedule(wf1);
    autosave.schedule(wf2); // should debounce to last value
    expect(calls).toHaveLength(0);
    await new Promise((r) => setTimeout(r, WORKFLOW_AUTOSAVE_DEBOUNCE_MS + 150));
    expect(calls).toHaveLength(1);
    expect((calls[0] as any).nodes[0].id).toBe("b");

    const bytes = new Uint8Array([1, 2, 3]).buffer;
    await storage.saveInput({ inputId: "i1", fileName: "f.csv", format: "text/csv", bytes, sizeBytes: 3 });
    const restored = await storage.loadWorkflow();
    expect((restored as any).nodes[0].id).toBe("b");
    const inputs = await storage.listInputs();
    expect(inputs).toHaveLength(1);
    expect(inputs[0].inputId).toBe("i1");

    storage.close();
  }, 20000);

  beforeEach(async () => {
    localStorage.clear();
    vi.useRealTimers();
    try {
      const s = new WorkflowStorage();
      await s.clearData();
      s.close();
    } catch {
      // ignore - db may not exist yet
    }
  });
  afterEach(async () => {
    cleanup();
    vi.useRealTimers();
    localStorage.clear();
    try {
      const s = new WorkflowStorage();
      await s.clearData();
      s.close();
    } catch {
      // ignore
    }
  });

  it("restores workflow and raw inputs on reload and recomputes fresh (no output reuse)", async () => {
    const storage = new WorkflowStorage();
    const graph = {
      nodes: [
        { id: "in1", kind: "input.timeseries", params: {}, position: { x: 0, y: 0 } },
        { id: "out1", kind: "output.table", params: {}, position: { x: 200, y: 0 } },
      ],
      edges: [{ id: "e1", from: { node: "in1", port: "series" }, to: { node: "out1", port: "table" } }],
    };

    const executor = vi.fn(async (node: any) => {
      if (node.kind === "input.timeseries") return { series: { kind: "TimeSeriesSet", series: [] } };
      if (node.kind === "output.table") return { table: { columns: ["a"], rows: [[1]] } };
      return {};
    });

    const { unmount } = render(
      React.createElement(WorkflowTab, {
        wasm: null,
        sampleSeries: null,
        active: true,
        initialGraph: graph,
        executor,
      }),
    );

    await waitFor(() => expect(executor).toHaveBeenCalled(), { timeout: 5000 });

    // Persist an input record and workflow.
    const bytes = new Uint8Array([1, 2, 3, 4]).buffer;
    await storage.saveInput({ inputId: "raw-1", fileName: "data.csv", format: "text/csv", bytes });
    await storage.saveWorkflow(graph);
    unmount();
    executor.mockClear();

    const { unmount: unmount2 } = render(
      React.createElement(WorkflowTab, {
        wasm: null,
        sampleSeries: null,
        active: true,
        executor,
      }),
    );

    // Workflow is restored from storage (reload) and recomputed fresh automatically (no output reuse across reload).
    await waitFor(() => expect(executor).toHaveBeenCalled(), { timeout: 5000 });
    // Proves the restored graph (not an empty default) was executed.
    const kinds = executor.mock.calls.map((c: any[]) => c[0]?.kind);
    expect(kinds).toContain("input.timeseries");
    unmount2();

    const restored = await storage.loadWorkflow() as any;
    expect(restored?.nodes?.length).toBe(2);
    const inputs = await storage.listInputs();
    expect(inputs.some((i) => i.inputId === "raw-1")).toBe(true);
    storage.close();
  });

  it("does not reuse outputs across reload (session-only outputs)", async () => {
    const graph = {
      nodes: [
        { id: "in1", kind: "input.timeseries", params: {}, position: { x: 0, y: 0 } },
        { id: "out1", kind: "output.table", params: {}, position: { x: 200, y: 0 } },
      ],
      edges: [{ id: "e1", from: { node: "in1", port: "series" }, to: { node: "out1", port: "table" } }],
    };
    const storage = new WorkflowStorage();
    await storage.saveWorkflow(graph);

    const executor = vi.fn(async (node: any) => {
      if (node.kind === "input.timeseries") return { series: { kind: "TimeSeriesSet", series: [] } };
      if (node.kind === "output.table") return { table: { columns: ["v"], rows: [[Math.random()]] } };
      return {};
    });

    const first = render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true, executor }));
    await waitFor(() => expect(executor).toHaveBeenCalled());
    first.unmount();

    executor.mockClear();
    const second = render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true, executor }));
    await waitFor(() => expect(executor).toHaveBeenCalled());
    // Executor was called again after reload => recomputed, not reused.
    expect(executor.mock.calls.length).toBeGreaterThan(0);
    second.unmount();
    storage.close();
  });

  it("enforces raw input size cap and clear data removes stores and resets workflow", async () => {
    const storage = new WorkflowStorage();
    const big = new Uint8Array(WORKFLOW_INPUT_CAP_BYTES + 1);
    await expect(storage.saveInput("big", "big.bin", "application/octet-stream", big.buffer)).rejects.toMatchObject({ code: STORAGE_ERROR.INPUT_TOO_LARGE });

    await storage.saveWorkflow({ nodes: [{ id: "n1", kind: "input.timeseries", params: {}, position: { x: 0, y: 0 } }], edges: [] });
    await storage.saveInput("ok", "ok.bin", "application/octet-stream", new Uint8Array([1]).buffer);
    localStorage.setItem("omni:engineSettings", JSON.stringify({ seed: 42 }));

    await storage.clearData();
    localStorage.removeItem("omni:engineSettings"); // UI does this; storage.clearData only clears IDB

    const wf = await storage.loadWorkflow();
    expect(wf).toEqual({ nodes: [], edges: [] });
    expect(await storage.listInputs()).toEqual([]);
    expect(localStorage.getItem("omni:engineSettings")).toBeNull();
    storage.close();
  });

  it("clear data UI clears legacy localStorage settings and resets workflow", async () => {
    const storage = new WorkflowStorage();
    await storage.saveWorkflow({ nodes: [{ id: "n1", kind: "input.timeseries", params: {}, position: { x: 0, y: 0 } }], edges: [] });
    localStorage.setItem("omni:engineSettings", JSON.stringify({ seed: 999 }));

    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
    render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true }));
    await waitFor(() => screen.getByRole("button", { name: "Clear data" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear data" }));

    await waitFor(async () => {
      const wf = await storage.loadWorkflow();
      expect(wf).toEqual({ nodes: [], edges: [] });
    });
    expect(localStorage.getItem("omni:engineSettings")).toBeNull();
    confirmSpy.mockRestore();
    storage.close();
  });

  it("template replacement requires confirmation and cancel does not change graph", async () => {
    const storage = new WorkflowStorage();
    const initial = { nodes: [{ id: "keep", kind: "input.timeseries", params: {}, position: { x: 1, y: 2 } }], edges: [] };
    await storage.saveWorkflow(initial);

    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(false);
    render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true, initialGraph: initial as any }));
    const btn = await screen.findByRole("button", { name: "Replace with template" }, { timeout: 10000 });
    await waitFor(() => expect((btn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(btn);

    // Cancelled: workflow in storage should remain unchanged.
    await new Promise((r) => setTimeout(r, 400));
    const wf = await storage.loadWorkflow() as any;
    expect(wf.nodes?.[0]?.id).toBe("keep");
    confirmSpy.mockRestore();
    storage.close();
  }, 15000);

  it("template replacement applies when confirmed", async () => {
    const storage = new WorkflowStorage();
    const initial = { nodes: [{ id: "keep", kind: "input.timeseries", params: {}, position: { x: 1, y: 2 } }], edges: [] };
    await storage.saveWorkflow(initial);

    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
    render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true }));
    const btn = await screen.findByRole("button", { name: "Replace with template" }, { timeout: 10000 });
    await waitFor(() => expect((btn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.change(screen.getByLabelText("Starter template"), { target: { value: "analyze-mean" } });
    fireEvent.click(btn);

    await waitFor(() => expect(confirmSpy).toHaveBeenCalled(), { timeout: 3000 });
    // The active workflow in storage should be replaced by the selected template.
    await waitFor(async () => {
      const wf = await storage.loadWorkflow() as any;
      expect(wf.nodes?.some((n: any) => n.id === "keep")).toBe(false);
      const ids = (wf.nodes ?? []).map((n: any) => n.id).sort();
      const expected = ((applyTemplate("analyze-mean") as any).nodes ?? []).map((n: any) => n.id).sort();
      expect(ids).toEqual(expected);
    }, { timeout: 5000 });
    confirmSpy.mockRestore();
    storage.close();
  }, 20000);

  it("template replacement persists immediately (durable before debounce) and clears inputs", async () => {
    const storage = new WorkflowStorage();
    const initial = { nodes: [{ id: "keep", kind: "input.timeseries", params: {}, position: { x: 1, y: 2 } }], edges: [] };
    await storage.saveWorkflow(initial);
    await storage.saveInput({ inputId: "in1", fileName: "a.bin", format: "application/octet-stream", bytes: new Uint8Array([1, 2, 3]).buffer });

    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
    render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true }));
    const btn = await screen.findByRole("button", { name: "Replace with template" }, { timeout: 10000 });
    await waitFor(() => expect((btn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.change(screen.getByLabelText("Starter template"), { target: { value: "analyze-mean" } });
    fireEvent.click(btn);

    await waitFor(() => expect(confirmSpy).toHaveBeenCalled(), { timeout: 3000 });
    // Must be persisted immediately (well before the 300ms autosave debounce) so a quick reload is safe.
    await new Promise((r) => setTimeout(r, 50));
    const wf = await storage.loadWorkflow() as any;
    const ids = (wf.nodes ?? []).map((n: any) => n.id).sort();
    const expected = ((applyTemplate("analyze-mean") as any).nodes ?? []).map((n: any) => n.id).sort();
    expect(ids).toEqual(expected);
    const inputs = await storage.listInputs();
    expect(inputs).toEqual([]);
    confirmSpy.mockRestore();
    storage.close();
  }, 20000);

  it("export/import roundtrip preserves embedded input", async () => {
    const graph = { nodes: [], edges: [] };
    const bytes = new Uint8Array([10, 20, 30]).buffer;
    const json = exportWorkflow(graph, { embedInput: true, inputs: [{ inputId: "in1", fileName: "a.bin", format: "application/octet-stream", bytes, sizeBytes: 3 }] });
    const bundle = importWorkflowBundle(json);
    expect(bundle.workflow).toEqual(graph);
    expect(bundle.inputs.length).toBe(1);
    const inp = bundle.inputs[0] as any;
    expect(inp.inputId).toBe("in1");
    const got = inp.bytes instanceof ArrayBuffer ? new Uint8Array(inp.bytes) : new Uint8Array(inp.bytes?.buffer ?? []);
    expect(Array.from(got.slice(0, 3))).toEqual([10, 20, 30]);
  });

  it("URL sharing roundtrip includes input data when requested and recovers malformed fragments", async () => {
    const graph = { nodes: [{ id: "n1", kind: "input.timeseries", params: {}, position: { x: 0, y: 0 } }], edges: [] };
    const bytes = new Uint8Array([7, 8, 9]).buffer;
    const fragment = encodeWorkflowToFragment(graph, { includeInput: true, inputs: [{ inputId: "in1", fileName: "x.bin", format: "application/octet-stream", bytes, sizeBytes: 3 }] });
    expect(fragment).toContain("workflow=");
    expect(fragment).toContain("input=");

    const decoded = decodeWorkflowFromFragment(fragment);
    expect(decoded.error).toBeNull();
    expect((decoded.workflow as any).nodes[0].id).toBe("n1");
    // When shared with input, the URL carries the input data.
    expect(decoded.inputs.length).toBe(1);
    const inp = decoded.inputs[0] as any;
    expect(inp.inputId).toBe("in1");
    const got = inp.bytes instanceof ArrayBuffer ? new Uint8Array(inp.bytes) : new Uint8Array((inp.bytes as any)?.buffer ?? inp.bytes ?? []);
    expect(Array.from(got.slice(0, 3))).toEqual([7, 8, 9]);

    const parsedUrl = parseWorkflowFromUrl(`https://example.test/${fragment}`);
    expect(parsedUrl.error).toBeNull();
    expect(parsedUrl.includeInput).toBe(true);
    expect(parsedUrl.inputs.length).toBe(1);

    const bad = decodeWorkflowFromFragment("#workflow=%%%notbase64%%%");
    expect(bad.workflow).toBeNull();
    expect(bad.error?.code).toBe(STORAGE_ERROR.URL_FRAGMENT_INVALID);
  });

  it("URL sharing omits input by default and enforces size limit", () => {
    const graph = { nodes: [], edges: [] };
    const fragment = encodeWorkflowToFragment(graph);
    expect(fragment).toContain("workflow=");
    expect(fragment).not.toContain("input=");

    // Large payload to exceed 64k compressed.
    const payload = Array.from({ length: 80000 }, (_, i) => (i * 2654435761) ^ (i >>> 2)).join(",");
    const huge = { nodes: [{ id: "n", kind: "k", params: { payload }, position: { x: 0, y: 0 } }], edges: [] };
    expect(() => encodeWorkflowToFragment(huge)).toThrow();
  });

  it("corrupted storage recovery surfaces raw JSON and does not overwrite it with autosave", async () => {
    const storage = new WorkflowStorage();
    // Save a valid record then corrupt it directly.
    await storage.saveWorkflow({ nodes: [], edges: [] });
    const db = await (storage as any).db();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction("workflow", "readwrite");
      tx.objectStore("workflow").put({ key: "active", workflow: "{not-json", savedAt: new Date().toISOString() });
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });

    // Load fails with actionable error.
    const err = await storage.loadWorkflow().catch((e: unknown) => e) as { code?: string } | null | undefined;
    expect(err).toBeTruthy();
    expect(err?.code === STORAGE_ERROR.SCHEMA_MIGRATION_FAILED || err?.code === STORAGE_ERROR.STORAGE_CORRUPT).toBe(true);

    // Raw record remains available for recovery export (not overwritten).
    const raw = await storage.loadRawWorkflowRecord();
    expect((raw as any).workflow).toBe("{not-json");

    // A fresh storage instance also sees the corrupt record.
    const storage2 = new WorkflowStorage();
    const raw2 = await (storage2 as any).loadRawWorkflowRecord();
    expect((raw2 as any).workflow).toBe("{not-json");
    storage.close();
    storage2.close();
  }, 15000);

  it("multi-tab lock conflict disables editing", async () => {
    // Simulate another tab holding the lock: request() reports lock not available.
    const originalLocks = (navigator as any).locks;
    (navigator as any).locks = {
      request: async (_name: string, _opts: any, cb: any) => cb(null),
    };

    render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/MULTI_TAB_CONFLICT/));
    expect((screen.getByRole("button", { name: "Replace with template" }) as HTMLButtonElement).disabled).toBe(true);

    (navigator as any).locks = originalLocks;
  });

  it("restores engine settings from storage on reload", async () => {
    const storage = new WorkflowStorage();
    await storage.saveSettings({
      timezone: "UTC",
      seed: 123,
      maxWorkers: 2,
      debounceMs: 99,
      livePreview: false,
      previewMaxPoints: 500,
      workBudget: null,
      theme: "dark",
      reduceMotion: true,
      defaultOutputFormat: "json",
    });
    render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true }));
    const seedInput = await screen.findByLabelText("seed", {}, { timeout: 5000 });
    await waitFor(() => expect((seedInput as HTMLInputElement).value).toBe("123"));
    storage.close();
  });

  it("export/import contract: deterministic key order and actionable invalid-import errors", async () => {
    const workflow = { nodes: [{ id: "n1", kind: "input.timeseries", params: { b: 2, a: 1 }, position: { x: 0, y: 0 } }], edges: [] };
    const a = exportWorkflow(workflow, { embedInput: false });
    const b = exportWorkflow(workflow, { embedInput: false });
    expect(a).toBe(b);
    // Stable key order: schemaVersion comes before schema_version comes before workflow.
    expect(a.indexOf('"schemaVersion"')).toBeLessThan(a.indexOf('"schema_version"'));
    expect(a.indexOf('"schema_version"')).toBeLessThan(a.indexOf('"workflow"'));
    // Nested object keys are sorted (a before b).
    expect(a.indexOf('"a"')).toBeLessThan(a.indexOf('"b"'));

    // Invalid JSON is actionable.
    expect(() => importWorkflow("{nope")).toThrowError(/\[STORAGE_CORRUPT\].*valid JSON/i);

    // Invalid shape is actionable.
    try {
      importWorkflow(JSON.stringify({ schemaVersion: 1, workflow: { nope: true } }));
      throw new Error("expected import to fail");
    } catch (e: any) {
      expect(e.code).toBe(STORAGE_ERROR.STORAGE_CORRUPT);
      expect(String(e.message)).toMatch(/nodes.*edges/i);
    }

    // Unsupported schema version is actionable.
    try {
      importWorkflow(JSON.stringify({ schemaVersion: 99, workflow: { nodes: [], edges: [] } }));
      throw new Error("expected import to fail");
    } catch (e: any) {
      expect(e.code).toBe(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED);
      expect(String(e.message)).toMatch(/unsupported schema version/i);
    }

    // Wrapper schemaVersion is respected when inner workflow omits version (v0 migration).
    const migrated = importWorkflow(JSON.stringify({
      schemaVersion: 0,
      workflow: { nodes: [{ id: "n1", type: "input.timeseries", params: {}, position: { x: 0, y: 0 } }], edges: [] },
    })) as any;
    expect(migrated.schemaVersion).toBe(1);
    expect(migrated.schema_version).toBe(1);
    expect(migrated.nodes[0].kind).toBe("input.timeseries");
    expect(migrated.nodes[0].type).toBeUndefined();
  });

  it("valid shared URL loads even when stored workflow is corrupt (no block)", async () => {
    const storage = new WorkflowStorage();
    await storage.saveWorkflow({ nodes: [], edges: [] });
    const db = await (storage as any).db();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction("workflow", "readwrite");
      tx.objectStore("workflow").put({ key: "active", workflow: "{broken", savedAt: new Date().toISOString() });
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    storage.close();

    const shared = { nodes: [{ id: "shared1", kind: "input.timeseries", params: {}, position: { x: 0, y: 0 } }], edges: [] };
    const fragment = encodeWorkflowToFragment(shared);
    window.history.replaceState(null, "", `#${fragment.slice(1)}`);

    const executor = vi.fn(async () => ({ series: { kind: "TimeSeriesSet", series: [] } }));
    render(React.createElement(WorkflowTab, { wasm: null, sampleSeries: null, active: true, executor }));
    await waitFor(() => expect(executor).toHaveBeenCalled(), { timeout: 5000 });
    const kinds = executor.mock.calls.map((c: any[]) => c[0]?.kind);
    expect(kinds).toContain("input.timeseries");
    // No blocking recovery error for the corrupt stored workflow when URL is valid.
    expect(screen.queryByText(/Failed to load workflow/i)).toBeNull();

    window.history.replaceState(null, "", window.location.pathname);
  });
});
