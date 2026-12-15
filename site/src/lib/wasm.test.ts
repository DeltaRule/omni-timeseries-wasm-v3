import { describe, expect, it, vi } from "vitest";

import { createLoadOnce } from "./wasm";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe("createLoadOnce", () => {
  it("invokes the loader once and caches a success", async () => {
    const load = vi.fn(async () => "wasm");
    const loadOnce = createLoadOnce(load);

    await expect(loadOnce()).resolves.toBe("wasm");
    await expect(loadOnce()).resolves.toBe("wasm");

    expect(load).toHaveBeenCalledTimes(1);
  });

  it("shares a single in-flight load between concurrent callers", async () => {
    const gate = deferred<string>();
    const load = vi.fn(() => gate.promise);
    const loadOnce = createLoadOnce(load);

    const first = loadOnce();
    const second = loadOnce();
    expect(load).toHaveBeenCalledTimes(1);

    gate.resolve("wasm");
    await expect(first).resolves.toBe("wasm");
    await expect(second).resolves.toBe("wasm");
    expect(load).toHaveBeenCalledTimes(1);
  });

  it("retries after a rejection instead of caching the failure", async () => {
    // Regression: a failed initial WASM load used to block the file
    // picker (disabled while `wasm` was null) even though the loader
    // was meant to retry on the next drop/select.
    const load = vi
      .fn()
      .mockRejectedValueOnce(new Error("HTTP 404"))
      .mockResolvedValueOnce("wasm");
    const loadOnce = createLoadOnce(load);

    await expect(loadOnce()).rejects.toThrow("HTTP 404");
    await expect(loadOnce()).resolves.toBe("wasm");

    expect(load).toHaveBeenCalledTimes(2);
  });

  it("rejects every concurrent awaiter of a failed load, then retries", async () => {
    const gate = deferred<string>();
    const load = vi
      .fn()
      .mockImplementationOnce(() => gate.promise)
      .mockResolvedValueOnce("wasm");
    const loadOnce = createLoadOnce(load);

    const first = loadOnce();
    const second = loadOnce();
    gate.reject(new Error("boom"));

    await expect(first).rejects.toThrow("boom");
    await expect(second).rejects.toThrow("boom");
    await expect(loadOnce()).resolves.toBe("wasm");
    expect(load).toHaveBeenCalledTimes(2);
  });

  it("treats a synchronous loader throw as a rejection and retries", async () => {
    const load = vi
      .fn()
      .mockImplementationOnce(() => {
        throw new Error("sync boom");
      })
      .mockResolvedValueOnce("wasm");
    const loadOnce = createLoadOnce(load);

    await expect(loadOnce()).rejects.toThrow("sync boom");
    await expect(loadOnce()).resolves.toBe("wasm");
    expect(load).toHaveBeenCalledTimes(2);
  });
});
