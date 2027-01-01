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
