// Compute operation registry shared by the worker entry and the pool's
// inline fallback, plus the browser-facing pool factory.
import type { TimeSeriesWasm } from "../wasm";
import { runAnalysisJob, type AnalysisJobPayload } from "./analysis-job";
import { runShowcaseJob, type ShowcaseJobPayload } from "./showcase-job";
import { TaskPool, type WorkerLike } from "./pool";
import type { OperationContext, WorkerInitMessage } from "./protocol";

export const OPERATION_NAMES = ["analysis", "showcase"] as const;
export type OperationName = (typeof OPERATION_NAMES)[number];

/** Dispatch one named operation against a WASM instance. */
export function runOperation(
  name: string,
  payload: unknown,
  context: OperationContext,
  wasm: TimeSeriesWasm,
): unknown {
  switch (name) {
    case "analysis":
      return runAnalysisJob(payload as AnalysisJobPayload, context, wasm);
    case "showcase":
      return runShowcaseJob(payload as ShowcaseJobPayload, context, wasm);
    default:
      throw new Error(`unknown compute operation "${name}"`);
  }
}

export interface CreateWasmTaskPoolOptions {
  /** The main thread's WASM instance, used only by the inline fallback. */
  getWasm: () => TimeSeriesWasm | null;
  size?: number;
  hardwareConcurrency?: number;
  /** Defaults to document.baseURI in the browser. */
  documentUrl?: string;
  /** Injected in tests; defaults to a real module Worker. */
  createWorker?: () => WorkerLike | null;
}

/**
 * Pool wired for this app: workers load ./wasm/... relative to the page
 * (sub-path safe), while the inline fallback reuses the main thread's
 * already-loaded module.
 */
export function createWasmTaskPool(options: CreateWasmTaskPoolOptions): TaskPool {
  const documentUrl =
    options.documentUrl ??
    (typeof document !== "undefined" ? document.baseURI : undefined);
  const init: WorkerInitMessage | undefined =
    documentUrl === undefined
      ? undefined
      : {
          type: "init",
          glueUrl: new URL("./wasm/time_series_wasm_v3.js", documentUrl).href,
          wasmUrl: new URL("./wasm/time_series_wasm_v3_bg.wasm", documentUrl).href,
        };
  return new TaskPool({
    size: options.size,
    hardwareConcurrency: options.hardwareConcurrency,
    init,
    createWorker: options.createWorker ?? browserWorkerFactory(),
    runInline: (operation, payload, context) => {
      const wasm = options.getWasm();
      if (wasm === null) {
        throw new Error("WebAssembly is not loaded yet");
      }
      return runOperation(operation, payload, context, wasm);
    },
  });
}

/** A factory for real module workers, or null where Worker is unavailable. */
export function browserWorkerFactory(): () => WorkerLike | null {
  return () => {
    if (typeof Worker === "undefined") {
      return null;
    }
    return new Worker(new URL("./wasm-worker.ts", import.meta.url), {
      type: "module",
    }) as unknown as WorkerLike;
  };
}
