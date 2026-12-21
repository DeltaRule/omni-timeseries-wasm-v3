// Message protocol between the page and its WASM compute worker(s).
//
// The worker owns a wasm-bindgen instance and executes named operations
// (see operations.ts). Every run is identified by a numeric id so
// progress, results and cancellation cannot cross between overlapping
// jobs. Cancellation is cooperative inside the worker and enforced by
// the pool: a synchronous WASM export cannot be interrupted, so the pool
// terminates the worker and respawns it (see pool.ts).
import {
  messageOf,
  type CancelCheck,
  type ComputeProgress,
  type ProgressReporter,
} from "../compute-progress";

export interface WorkerInitMessage {
  type: "init";
  /** Absolute URL of the wasm-pack web glue. */
  glueUrl: string;
  /** Absolute URL of the .wasm binary the glue instantiates. */
  wasmUrl: string;
}

export interface WorkerRunMessage {
  type: "run";
  id: number;
  operation: string;
  payload: unknown;
}

export interface WorkerCancelMessage {
  type: "cancel";
  id: number;
}

export type MainToWorkerMessage =
  | WorkerInitMessage
  | WorkerRunMessage
  | WorkerCancelMessage;

export interface WorkerReadyMessage {
  type: "ready";
}

export interface WorkerInitErrorMessage {
  type: "init-error";
  message: string;
}

export interface WorkerProgressMessage {
  type: "progress";
  id: number;
  progress: ComputeProgress;
}

export interface WorkerDoneMessage {
  type: "done";
  id: number;
  result: unknown;
}

export interface WorkerFailedMessage {
  type: "failed";
  id: number;
  message: string;
  /** Error class name, so the pool can map cancellation back to its own error. */
  name?: string;
}

export interface WorkerCancelledMessage {
  type: "cancelled";
  id: number;
}

export type WorkerToMainMessage =
  | WorkerReadyMessage
  | WorkerInitErrorMessage
  | WorkerProgressMessage
  | WorkerDoneMessage
  | WorkerFailedMessage
  | WorkerCancelledMessage;

/** What an operation gets from the runtime while it runs. */
export interface OperationContext {
  report: ProgressReporter;
  shouldCancel: CancelCheck;
}

export type OperationRunner = (
  operation: string,
  payload: unknown,
  context: OperationContext,
) => unknown | Promise<unknown>;

export interface WorkerRequestHandlerOptions {
  runOperation: OperationRunner;
  post: (message: WorkerToMainMessage) => void;
}

export interface WorkerRequestHandler {
  handleMessage(message: MainToWorkerMessage): void;
  /** Run ids cancelled before their work started. */
  readonly cancelledIds: ReadonlySet<number>;
}

/**
 * The worker-side message loop, independent of `self` so it is testable
 * with a fake post() and fake operations:
 *   * run -> progress* -> done | failed | cancelled;
 *   * cancel marks the id: a queued run answers "cancelled" and a
 *     running operation's shouldCancel() turns true at its next
 *     checkpoint (the pool additionally terminates a stuck worker).
 * Every id is forgotten when its run settles, so the set cannot grow
 * without bound.
 */
export function createWorkerRequestHandler({
  runOperation,
  post,
}: WorkerRequestHandlerOptions): WorkerRequestHandler {
  const cancelled = new Set<number>();
  return {
    cancelledIds: cancelled,
    handleMessage(message) {
      if (message.type === "cancel") {
        cancelled.add(message.id);
        return;
      }
      if (message.type !== "run") {
        return;
      }
      const { id, operation, payload } = message;
      if (cancelled.has(id)) {
        cancelled.delete(id);
        post({ type: "cancelled", id });
        return;
      }
      void Promise.resolve()
        .then(() =>
          runOperation(operation, payload, {
            report: (progress) => post({ type: "progress", id, progress }),
            shouldCancel: () => cancelled.has(id),
          }),
        )
        .then(
          (result) => {
            if (cancelled.has(id)) {
              post({ type: "cancelled", id });
            } else {
              post({ type: "done", id, result });
            }
          },
          (error: unknown) => {
            if (cancelled.has(id)) {
              post({ type: "cancelled", id });
            } else {
              post({
                type: "failed",
                id,
                message: messageOf(error),
                name: error instanceof Error ? error.name : undefined,
              });
            }
          },
        )
        .finally(() => {
          cancelled.delete(id);
        });
    },
  };
}
