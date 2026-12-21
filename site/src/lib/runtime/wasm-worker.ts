// Web Worker entry: owns a wasm-bindgen instance and serves compute
// operations over the protocol in protocol.ts. Loaded by pool.ts through
// Vite's `new Worker(new URL(...), { type: "module" })` bundling.
import { messageOf } from "../compute-progress";
import { loadWasmAt, type TimeSeriesWasm } from "../wasm";
import { runOperation } from "./operations";
import {
  createWorkerRequestHandler,
  type MainToWorkerMessage,
  type WorkerRequestHandler,
  type WorkerToMainMessage,
} from "./protocol";

interface WorkerScopeLike {
  addEventListener(
    type: "message",
    listener: (event: MessageEvent<MainToWorkerMessage>) => void,
  ): void;
  postMessage(message: WorkerToMainMessage): void;
}

const scope = self as unknown as WorkerScopeLike;
let wasm: TimeSeriesWasm | null = null;
let handler: WorkerRequestHandler | null = null;
let initPromise: Promise<void> | null = null;

function post(message: WorkerToMainMessage): void {
  scope.postMessage(message);
}

function initialise(glueUrl: string, wasmUrl: string): Promise<void> {
  return loadWasmAt(wasmUrl, glueUrl)
    .then((loaded) => {
      wasm = loaded.wasm;
      handler = createWorkerRequestHandler({
        post,
        runOperation: (operation, payload, context) => {
          if (wasm === null) {
            throw new Error("WebAssembly is not ready in this worker");
          }
          return runOperation(operation, payload, context, wasm);
        },
      });
      post({ type: "ready" });
    })
    .catch((error: unknown) => {
      // The pool turns this into a rejected task (or its inline
      // fallback); never leave an unhandled rejection in the worker.
      post({ type: "init-error", message: messageOf(error) });
    });
}

scope.addEventListener("message", (event) => {
  const message = event.data;
  if (message.type === "init") {
    initPromise ??= initialise(message.glueUrl, message.wasmUrl);
    return;
  }
  if (message.type === "run") {
    // Runs can arrive while the module is still loading: execute them in
    // arrival order once init settles.
    void (initPromise ?? Promise.resolve()).then(() => handler?.handleMessage(message));
    return;
  }
  if (message.type === "cancel") {
    handler?.handleMessage(message);
  }
});
