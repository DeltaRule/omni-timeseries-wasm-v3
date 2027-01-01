import { describe, expect, it, beforeEach, vi } from "vitest";

describe("lock", () => {
  beforeEach(() => {
    Object.defineProperty(global, "navigator", { value: { locks: undefined }, writable: true, configurable: true });
  });

  it("no locks -> acquired", async () => {
    const { acquireWorkflowLock } = await import("@/lib/workflow/persistence");
    const h = await acquireWorkflowLock();
    expect(h.acquired).toBe(true);
    expect(h.conflict).toBe(false);
  });

  it("lock granted", async () => {
      // Simulate granted by calling cb with lock and holding promise
    let heldResolve: () => void;
    const held = new Promise<void>((r) => (heldResolve = r));
    const request2 = vi.fn((_name, _opts, cb) => {
      const lock = { name: "l" };
      cb(lock);
      // return promise that resolves when released
      return (async () => {
        await held;
        return undefined;
      })();
    });
    Object.defineProperty(global, "navigator", { value: { locks: { request: request2 } }, writable: true, configurable: true });
    const { acquireWorkflowLock } = await import("@/lib/workflow/persistence");
    const h = await acquireWorkflowLock();
    expect(h.acquired).toBe(true);
    expect(h.conflict).toBe(false);
    h.release();
    heldResolve!();
  });

  it("conflict when no lock", async () => {
    const request = vi.fn((_name, _opts, cb) => {
      cb(null);
      return Promise.resolve();
    });
    Object.defineProperty(global, "navigator", { value: { locks: { request } }, writable: true, configurable: true });
    const { acquireWorkflowLock } = await import("@/lib/workflow/persistence");
    const h = await acquireWorkflowLock();
    expect(h.acquired).toBe(false);
    expect(h.conflict).toBe(true);
  });
});
