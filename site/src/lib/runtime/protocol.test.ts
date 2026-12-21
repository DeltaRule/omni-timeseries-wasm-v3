import { describe, expect, it, vi } from "vitest";

import { ComputeCancelledError } from "../compute-progress";
import {
  createWorkerRequestHandler,
  type OperationRunner,
  type WorkerToMainMessage,
} from "./protocol";

function handlerWith(runOperation: OperationRunner) {
  const posted: WorkerToMainMessage[] = [];
  const handler = createWorkerRequestHandler({
    runOperation,
    post: (message) => posted.push(message),
  });
  return { handler, posted };
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("createWorkerRequestHandler", () => {
  it("runs an operation and posts progress then the result", async () => {
    const { handler, posted } = handlerWith((operation, payload, context) => {
      expect(operation).toBe("analysis");
      expect(payload).toEqual({ rows: 2 });
      context.report({ fraction: 0.5, phase: "auto", detail: "halfway" });
      return { done: true };
    });
    handler.handleMessage({ type: "run", id: 7, operation: "analysis", payload: { rows: 2 } });
    await flush();
    expect(posted).toEqual([
      { type: "progress", id: 7, progress: { fraction: 0.5, phase: "auto", detail: "halfway" } },
      { type: "done", id: 7, result: { done: true } },
    ]);
  });

  it("posts a failed message with the error text and name", async () => {
    const { handler, posted } = handlerWith(() => {
      throw new Error("[TOO_MUCH_WORK] budget");
    });
    handler.handleMessage({ type: "run", id: 1, operation: "analysis", payload: null });
    await flush();
    expect(posted).toEqual([
      {
        type: "failed",
        id: 1,
        message: "[TOO_MUCH_WORK] budget",
        name: "Error",
      },
    ]);
  });

  it("answers a run cancelled before it started without running the operation", async () => {
    const run = vi.fn();
    const { handler, posted } = handlerWith(run);
    handler.handleMessage({ type: "cancel", id: 4 });
    handler.handleMessage({ type: "run", id: 4, operation: "analysis", payload: null });
    await flush();
    expect(run).not.toHaveBeenCalled();
    expect(posted).toEqual([{ type: "cancelled", id: 4 }]);
  });

  it("turns shouldCancel true during a running async operation and reports cancelled", async () => {
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    let sawCancel = false;
    const { handler, posted } = handlerWith(async (_operation, _payload, context) => {
      await gate;
      sawCancel = context.shouldCancel();
      throw new ComputeCancelledError();
    });
    handler.handleMessage({ type: "run", id: 2, operation: "analysis", payload: null });
    await flush();
    handler.handleMessage({ type: "cancel", id: 2 });
    release();
    await flush();
    expect(sawCancel).toBe(true);
    expect(posted).toEqual([{ type: "cancelled", id: 2 }]);
  });

  it("forgets settled run ids so the cancelled set does not grow", async () => {
    const { handler } = handlerWith(() => 1);
    handler.handleMessage({ type: "run", id: 1, operation: "analysis", payload: null });
    await flush();
    handler.handleMessage({ type: "run", id: 2, operation: "analysis", payload: null });
    await flush();
    expect(handler.cancelledIds.size).toBe(0);
  });

  it("ignores unknown message types", async () => {
    const { handler, posted } = handlerWith(() => 1);
    handler.handleMessage({ type: "bogus" } as unknown as Parameters<typeof handler.handleMessage>[0]);
    await flush();
    expect(posted).toEqual([]);
  });
});
