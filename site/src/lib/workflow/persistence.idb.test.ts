import "fake-indexeddb/auto";
import { describe, expect, it, beforeEach } from "vitest";
import { WorkflowStorage, WORKFLOW_INPUT_CAP_BYTES } from "@/lib/workflow/persistence";

describe("idb storage", () => {
  let storage: WorkflowStorage;
  beforeEach(() => {
    storage = new WorkflowStorage({ dbName: "test-" + Math.random() });
  });

  it("save/load workflow", async () => {
    await storage.saveWorkflow({ nodes: [], edges: [] });
    const loaded = await storage.loadWorkflow();
    expect(loaded).toEqual({ nodes: [], edges: [] });
  });

  it("size cap", async () => {
    const big = new ArrayBuffer(WORKFLOW_INPUT_CAP_BYTES + 1);
    await expect(storage.saveInput("i", "f", "text/plain", big)).rejects.toThrow(/INPUT_TOO_LARGE/);
  });

  it("loadInput enforces size-cap/corruption guard like listInputs", async () => {
    // Mismatched sizeBytes should be rejected by loadInput (corruption guard).
    const storage2 = new WorkflowStorage({ dbName: "test-" + Math.random() });
    const db2 = await storage2.db();
    const tx2 = db2.transaction("inputs", "readwrite");
    tx2.objectStore("inputs").put({
      inputId: "bad",
      fileName: "bad.bin",
      format: "application/octet-stream",
      bytes: new ArrayBuffer(10),
      sizeBytes: 999, // mismatch
      savedAt: new Date().toISOString(),
    });
    await new Promise<void>((res, rej) => { tx2.oncomplete = () => res(); tx2.onerror = () => rej(tx2.error); });
    await expect(storage2.loadInput("bad")).rejects.toThrow(/STORAGE_CORRUPT/);

    // Also over-cap record should be rejected by loadInput (same guard as listInputs).
    const storage3 = new WorkflowStorage({ dbName: "test-" + Math.random(), inputCapBytes: 5 });
    const db3 = await storage3.db();
    const tx3 = db3.transaction("inputs", "readwrite");
    tx3.objectStore("inputs").put({
      inputId: "over",
      fileName: "over.bin",
      format: "application/octet-stream",
      bytes: new ArrayBuffer(10),
      sizeBytes: 10,
      savedAt: new Date().toISOString(),
    });
    await new Promise<void>((res, rej) => { tx3.oncomplete = () => res(); tx3.onerror = () => rej(tx3.error); });
    await expect(storage3.loadInput("over")).rejects.toThrow(/STORAGE_CORRUPT/);
    await expect(storage3.listInputs()).rejects.toThrow(/STORAGE_CORRUPT/);
  });

  it("clear data", async () => {
    await storage.saveWorkflow({ nodes: [{id:'n1'}], edges: [] });
    await storage.saveSettings({ timezone: "UTC" });
    await storage.clearData();
    // clear resets active workflow to empty
    expect(await storage.loadWorkflow()).toEqual({ nodes: [], edges: [] });
    expect(await storage.loadSettings()).toBeNull();
  });

  it("settings", async () => {
    await storage.saveSettings({ timezone: "X" });
    expect(await storage.loadSettings()).toEqual({ timezone: "X" });
  });

  it("corrupt storage", async () => {
    // open raw db to corrupt
    const db = await storage.db();
    const tx = db.transaction("workflow", "readwrite");
    tx.objectStore("workflow").put({ key: "active", workflow: 42, savedAt: "x" });
    await new Promise((res, rej) => { tx.oncomplete = res; tx.onerror = rej; });
    // migrateWorkflowIfNeeded(42) returns 42 (not object? actually 42 not object -> returns input) no throw.
    // So not corrupt. Use a record missing key.
    const tx2 = db.transaction("workflow", "readwrite");
    tx2.objectStore("workflow").put({ key: "active", workflow: 42, savedAt: "x" });
    await new Promise((res, rej) => { tx2.oncomplete = res; tx2.onerror = rej; });
    await expect(storage.loadWorkflow()).rejects.toThrow(/STORAGE_CORRUPT/);
  });
});
