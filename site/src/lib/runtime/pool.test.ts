import { describe, expect, it, vi } from "vitest";

import { ComputeCancelledError, type ComputeProgress } from "../compute-progress";
import {
  TaskPool,
  defaultPoolSize,
  type WorkerLike,
} from "./pool";
import type { MainToWorkerMessage, WorkerToMainMessage } from "./protocol";

class FakeWorker implements WorkerLike {
  posted: MainToWorkerMessage[] = [];
  terminated = false;
  private listeners = new Map<string, ((event: unknown) => void)[]>();

  addEventListener(type: string, listener: (event: never) => void) {
    const list = this.listeners.get(type) ?? [];
    list.push(listener as (event: unknown) => void);
    this.listeners.set(type, list);
  }

  postMessage(message: unknown) {
    this.posted.push(message as MainToWorkerMessage);
  }

  terminate() {
    this.terminated = true;
  }

  emitMessage(message: WorkerToMainMessage) {
    for (const listener of this.listeners.get("message") ?? []) {
      listener({ data: message });
    }
  }

  emitError(message: string) {
    for (const listener of this.listeners.get("error") ?? []) {
      listener({ message });
    }
  }
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

function poolWith(workers: FakeWorker[], extra: Partial<ConstructorParameters<typeof TaskPool>[0]> = {}) {
  let index = 0;
  return new TaskPool({
    size: workers.length,
    createWorker: () => workers[index++] ?? null,
    ...extra,
  });
}

describe("defaultPoolSize", () => {
  it("caps the pool at two workers and never drops below one", () => {
    expect(defaultPoolSize(16)).toBe(2);
    expect(defaultPoolSize(8)).toBe(2);
    expect(defaultPoolSize(2)).toBe(1);
    expect(defaultPoolSize(1)).toBe(1);
    expect(defaultPoolSize(undefined)).toBe(2);
  });
});

describe("TaskPool with workers", () => {
  it("posts a run, forwards progress and resolves the worker result", async () => {
    const worker = new FakeWorker();
    const pool = poolWith([worker]);
    const progress: ComputeProgress[] = [];
    const promise = pool.run("analysis", { rows: 2 }, {
      onProgress: (event) => progress.push(event),
    });
    expect(worker.posted[0]).toEqual({
      type: "run",
      id: 1,
      operation: "analysis",
      payload: { rows: 2 },
    });
    worker.emitMessage({
      type: "progress",
      id: 1,
      progress: { fraction: 0.5, phase: "auto", detail: "halfway" },
    });
    // A stray id must not leak progress into this task.
    worker.emitMessage({
      type: "progress",
      id: 99,
      progress: { fraction: 0.9, phase: "other", detail: "wrong task" },
    });
    worker.emitMessage({ type: "done", id: 1, result: { ok: true } });
    await expect(promise).resolves.toEqual({ ok: true });
    expect(progress).toEqual([{ fraction: 0.5, phase: "auto", detail: "halfway" }]);
    expect(pool.mode).toBe("worker");
  });

  it("queues beyond the pool size and reuses a freed worker in order", async () => {
    const first = new FakeWorker();
    const second = new FakeWorker();
    const pool = poolWith([first, second]);
    const one = pool.run("analysis", 1);
    const two = pool.run("analysis", 2);
    const three = pool.run("analysis", 3);
    expect(first.posted).toHaveLength(1);
    expect(second.posted).toHaveLength(1);
    first.emitMessage({ type: "done", id: 1, result: "one" });
    await expect(one).resolves.toBe("one");
    expect(first.posted[1]).toMatchObject({ type: "run", id: 3, payload: 3 });
    second.emitMessage({ type: "done", id: 2, result: "two" });
    first.emitMessage({ type: "done", id: 3, result: "three" });
    await expect(two).resolves.toBe("two");
    await expect(three).resolves.toBe("three");
  });

  it("maps a worker-side failed message to an Error", async () => {
    const worker = new FakeWorker();
    const pool = poolWith([worker]);
    const promise = pool.run("analysis", null);
    worker.emitMessage({ type: "failed", id: 1, message: "[TOO_MUCH_WORK] budget" });
    await expect(promise).rejects.toThrow("[TOO_MUCH_WORK] budget");
  });

  it("maps a worker-side ComputeCancelledError back to the pool error type", async () => {
    const worker = new FakeWorker();
    const pool = poolWith([worker]);
    const promise = pool.run("analysis", null);
    worker.emitMessage({
      type: "failed",
      id: 1,
      message: "stopped",
      name: "ComputeCancelledError",
    });
    await expect(promise).rejects.toBeInstanceOf(ComputeCancelledError);
  });

  it("cancels a queued task without ever posting it", async () => {
    const worker = new FakeWorker();
    const pool = poolWith([worker]);
    const running = pool.run("analysis", "running");
    const controller = new AbortController();
    const queued = pool.run("analysis", "queued", { signal: controller.signal });
    controller.abort();
    await expect(queued).rejects.toBeInstanceOf(ComputeCancelledError);
    expect(worker.posted).toHaveLength(1);
    worker.emitMessage({ type: "done", id: 1, result: "done" });
    await expect(running).resolves.toBe("done");
  });

  it("cancels a running task by terminating and respawning its worker", async () => {
    const first = new FakeWorker();
    const second = new FakeWorker();
    const pool = poolWith([first, second]);
    const controller = new AbortController();
    const cancelled = pool.run("analysis", null, { signal: controller.signal });
    controller.abort();
    await expect(cancelled).rejects.toBeInstanceOf(ComputeCancelledError);
    expect(first.terminated).toBe(true);
    // The replacement worker takes the next task.
    const next = pool.run("analysis", "next");
    expect(second.posted[0]).toMatchObject({ type: "run", payload: "next" });
    second.emitMessage({ type: "done", id: 2, result: "ok" });
    await expect(next).resolves.toBe("ok");
  });

  it("rejects a running task and respawns after a worker crash", async () => {
    const first = new FakeWorker();
    const second = new FakeWorker();
    const pool = poolWith([first, second]);
    const crashed = pool.run("analysis", null);
    first.emitError("boom");
    await expect(crashed).rejects.toThrow("boom");
    expect(first.terminated).toBe(true);
    const next = pool.run("analysis", "after crash");
    expect(second.posted[0]).toMatchObject({ type: "run", payload: "after crash" });
    second.emitMessage({ type: "done", id: 2, result: 1 });
    await expect(next).resolves.toBe(1);
  });

  it("falls back to inline work when every worker fails to initialise", async () => {
    const worker = new FakeWorker();
    const inline = vi.fn(() => "inline result");
    const pool = poolWith([worker], {
      init: { type: "init", glueUrl: "glue.js", wasmUrl: "mod.wasm" },
      runInline: inline,
    });
    const promise = pool.run("analysis", { payload: true });
    // Not ready yet: nothing posted beyond init.
    expect(worker.posted[0]).toMatchObject({ type: "init" });
    worker.emitMessage({ type: "init-error", message: "wasm 404" });
    await expect(promise).resolves.toBe("inline result");
    expect(inline).toHaveBeenCalledTimes(1);
  });

  it("reports worker initialisation failure when no inline runner exists", async () => {
    const worker = new FakeWorker();
    const pool = poolWith([worker], {
      init: { type: "init", glueUrl: "glue.js", wasmUrl: "mod.wasm" },
    });
    const promise = pool.run("analysis", null);
    worker.emitMessage({ type: "init-error", message: "wasm 404" });
    await expect(promise).rejects.toThrow(/Web Workers are unavailable/);
  });

  it("dispose rejects queued and running tasks", async () => {
    const worker = new FakeWorker();
    const pool = poolWith([worker]);
    const running = pool.run("analysis", 1);
    const queued = pool.run("analysis", 2);
    pool.dispose();
    await expect(running).rejects.toBeInstanceOf(ComputeCancelledError);
    await expect(queued).rejects.toBeInstanceOf(ComputeCancelledError);
    await expect(pool.run("analysis", 3)).rejects.toThrow(/disposed/);
  });
});

describe("TaskPool inline fallback", () => {
  it("runs without Worker support, forwarding progress", async () => {
    const pool = new TaskPool({
      createWorker: () => null,
      runInline: (_operation, _payload, context) => {
        context.report({ fraction: 0.5, phase: "inline", detail: "half" });
        return "inline";
      },
    });
    const progress: ComputeProgress[] = [];
    await expect(
      pool.run("analysis", null, { onProgress: (event) => progress.push(event) }),
    ).resolves.toBe("inline");
    expect(pool.mode).toBe("inline");
    expect(progress).toEqual([{ fraction: 0.5, phase: "inline", detail: "half" }]);
  });

  it("falls back to inline work when the Worker constructor throws", async () => {
    // Regression: a throwing createWorker escaped the Promise executor,
    // leaving the task queued (and possibly run twice later).
    const inline = vi.fn(() => "inline result");
    const pool = new TaskPool({
      createWorker: () => {
        throw new Error("Worker blocked by CSP");
      },
      runInline: inline,
    });
    await expect(pool.run("analysis", null)).resolves.toBe("inline result");
    await expect(pool.run("analysis", null)).resolves.toBe("inline result");
    expect(inline).toHaveBeenCalledTimes(2);
    expect(pool.mode).toBe("inline");
  });

  it("checks the abort signal cooperatively between inline steps", async () => {
    const controller = new AbortController();
    let sawCancel = false;
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const pool = new TaskPool({
      createWorker: () => null,
      runInline: async (_operation, _payload, context) => {
        context.report({ fraction: 0.2, phase: "inline", detail: "step 1" });
        await gate;
        sawCancel = context.shouldCancel();
        if (sawCancel) {
          throw new ComputeCancelledError();
        }
        return "finished";
      },
    });
    const promise = pool.run("analysis", null, { signal: controller.signal });
    await flush();
    controller.abort();
    await expect(promise).rejects.toBeInstanceOf(ComputeCancelledError);
    release();
    await flush();
    expect(sawCancel).toBe(true);
  });

  it("rejects clearly when neither Worker nor an inline runner exists", async () => {
    const pool = new TaskPool({ createWorker: () => null });
    await expect(pool.run("analysis", null)).rejects.toThrow(/Web Workers are unavailable/);
  });

  it("rejects an already-aborted signal before running anything", async () => {
    const runInline = vi.fn();
    const pool = new TaskPool({ createWorker: () => null, runInline });
    const controller = new AbortController();
    controller.abort();
    await expect(pool.run("analysis", null, { signal: controller.signal })).rejects.toBeInstanceOf(
      ComputeCancelledError,
    );
    expect(runInline).not.toHaveBeenCalled();
  });
});
