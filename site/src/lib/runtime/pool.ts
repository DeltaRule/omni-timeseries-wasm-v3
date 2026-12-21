// A small Web Worker pool with progress forwarding and cancellation.
//
// Design notes:
//   * One task per worker at a time; extra tasks queue in submission
//     order. Workers are created lazily on first use (bounded by
//     `size`) and each receives the init payload once; runs are only
//     posted after its "ready" acknowledgement.
//   * A running WASM export cannot be interrupted from inside the
//     worker (synchronous call), so aborting a running task terminates
//     that worker and transparently spawns a replacement. Queued tasks
//     are simply removed. Aborted tasks reject with
//     ComputeCancelledError.
//   * Without Worker support (Node tests, exotic embeds) the same queue
//     runs through an injected inline runner, checking the abort signal
//     between the operation's own progress checkpoints.
//
// Everything is injected (worker factory, init payload, inline runner)
// so the pool has no browser-only dependency and is fully unit-tested
// with fake workers.
import {
  ComputeCancelledError,
  type ComputeProgress,
  type ProgressReporter,
} from "../compute-progress";
import type {
  MainToWorkerMessage,
  OperationRunner,
  WorkerInitMessage,
  WorkerToMainMessage,
} from "./protocol";

/** The subset of the DOM Worker the pool uses. */
export interface WorkerLike {
  postMessage(message: unknown): void;
  terminate(): void;
  addEventListener(type: string, listener: (event: never) => void): void;
}

export interface TaskPoolOptions {
  size?: number;
  hardwareConcurrency?: number;
  createWorker?: () => WorkerLike | null;
  init?: WorkerInitMessage;
  runInline?: OperationRunner;
}

export interface RunOptions {
  signal?: AbortSignal;
  onProgress?: ProgressReporter;
}

interface Task {
  id: number;
  operation: string;
  payload: unknown;
  signal?: AbortSignal;
  onProgress?: ProgressReporter;
  resolve: (value: unknown) => void;
  reject: (error: unknown) => void;
  abortListener?: () => void;
  settled: boolean;
}

interface Slot {
  worker: WorkerLike | null;
  ready: boolean;
  task: Task | null;
  dead: boolean;
}

/**
 * Worker count from available cores, capped at 2: each worker instantiates
 * its own WASM memory, so a bigger pool multiplies memory for little gain
 * (the page runs one analysis and one showcase job at a time).
 */
export function defaultPoolSize(hardwareConcurrency?: number): number {
  const cores =
    typeof hardwareConcurrency === "number" && hardwareConcurrency > 0
      ? hardwareConcurrency
      : 4;
  return Math.min(2, Math.max(1, Math.floor(cores / 2) || 1));
}

export class TaskPool {
  private readonly slots: Slot[] = [];
  private readonly queue: Task[] = [];
  private readonly createWorker: (() => WorkerLike | null) | undefined;
  private readonly init: WorkerInitMessage | undefined;
  private readonly runInline: OperationRunner | undefined;
  private readonly size: number;
  private nextId = 0;
  private disposed = false;
  private slotsInitialized = false;
  private inlineRunning = false;
  private inlineTask: Task | null = null;

  constructor(options: TaskPoolOptions = {}) {
    this.createWorker = options.createWorker;
    this.init = options.init;
    this.runInline = options.runInline;
    this.size = Math.max(
      1,
      Math.floor(options.size ?? defaultPoolSize(options.hardwareConcurrency)),
    );
  }

  /** Spawn the workers on first use, not at page load. */
  private ensureSlots(): void {
    if (this.slotsInitialized) {
      return;
    }
    this.slotsInitialized = true;
    for (let i = 0; i < this.size; i += 1) {
      const slot = this.spawnSlot();
      if (slot === null) {
        break; // Worker unavailable: runInline (if any) takes over.
      }
      this.slots.push(slot);
    }
  }

  /** "worker" when at least one Worker exists, "inline" otherwise. */
  get mode(): "worker" | "inline" {
    return this.slots.some((slot) => !slot.dead) ? "worker" : "inline";
  }

  run<T = unknown>(
    operation: string,
    payload: unknown,
    options: RunOptions = {},
  ): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error("compute pool has been disposed"));
    }
    if (options.signal?.aborted) {
      return Promise.reject(new ComputeCancelledError());
    }
    return new Promise<T>((resolve, reject) => {
      const task: Task = {
        id: (this.nextId += 1),
        operation,
        payload,
        signal: options.signal,
        onProgress: options.onProgress,
        resolve: (value) => resolve(value as T),
        reject,
        settled: false,
      };
      if (task.signal) {
        task.abortListener = () => this.cancelTask(task);
        task.signal.addEventListener("abort", task.abortListener, { once: true });
      }
      this.queue.push(task);
      this.pump();
    });
  }

  dispose(): void {
    this.disposed = true;
    const disposedError = () => new ComputeCancelledError("compute pool disposed");
    for (const task of this.queue.splice(0)) {
      this.rejectTask(task, disposedError());
    }
    if (this.inlineTask) {
      this.rejectTask(this.inlineTask, disposedError());
    }
    for (const slot of this.slots) {
      const task = slot.task;
      slot.task = null;
      if (task) {
        this.rejectTask(task, disposedError());
      }
      slot.worker?.terminate();
      slot.worker = null;
      slot.dead = true;
    }
    this.slots.length = 0;
  }

  private spawnSlot(): Slot | null {
    // A Worker constructor can throw (CSP, an unsupported URL, a
    // hostile embed); treat that exactly like "no Worker available" so
    // the documented inline fallback still applies instead of leaving
    // the task queued behind a rejected promise.
    let worker: WorkerLike | null = null;
    try {
      worker = this.createWorker?.() ?? null;
    } catch {
      worker = null;
    }
    if (!worker) {
      return null;
    }
    const slot: Slot = {
      worker,
      ready: this.init === undefined,
      task: null,
      dead: false,
    };
    worker.addEventListener("message", (event) => {
      this.onWorkerMessage(slot, event as MessageEvent<WorkerToMainMessage>);
    });
    worker.addEventListener("error", (event) => {
      this.onWorkerError(slot, event as ErrorEvent);
    });
    if (this.init) {
      worker.postMessage(this.init);
    }
    return slot;
  }

  private pump(): void {
    if (this.disposed) {
      return;
    }
    this.ensureSlots();
    if (this.slots.every((slot) => slot.dead)) {
      this.pumpInline();
      return;
    }
    while (this.queue.length > 0) {
      const slot = this.slots.find(
        (candidate) =>
          !candidate.dead && candidate.ready && candidate.task === null,
      );
      if (!slot) {
        return;
      }
      const task = this.queue.shift();
      if (task) {
        this.assign(slot, task);
      }
    }
  }

  private pumpInline(): void {
    if (this.inlineRunning || this.queue.length === 0) {
      return;
    }
    if (!this.runInline) {
      const unavailable = new Error(
        "Web Workers are unavailable in this environment and no inline runner was provided",
      );
      for (const task of this.queue.splice(0)) {
        this.rejectTask(task, unavailable);
      }
      return;
    }
    const task = this.queue.shift();
    if (!task) {
      return;
    }
    this.inlineRunning = true;
    this.inlineTask = task;
    void Promise.resolve()
      .then(() =>
        this.runInline?.(task.operation, task.payload, {
          report: (progress) => task.onProgress?.(progress),
          shouldCancel: () => task.signal?.aborted ?? false,
        }),
      )
      .then(
        (result) => this.resolveTask(task, result),
        (error: unknown) => this.rejectTask(task, error),
      )
      .finally(() => {
        this.inlineRunning = false;
        this.inlineTask = null;
        this.pump();
      });
  }

  private assign(slot: Slot, task: Task): void {
    slot.task = task;
    const message: MainToWorkerMessage = {
      type: "run",
      id: task.id,
      operation: task.operation,
      payload: task.payload,
    };
    try {
      slot.worker?.postMessage(message);
    } catch (error) {
      slot.task = null;
      this.rejectTask(task, error);
      this.restartSlot(slot);
    }
  }

  private onWorkerMessage(slot: Slot, event: MessageEvent<WorkerToMainMessage>): void {
    const message = event.data;
    if (!message || typeof message !== "object") {
      return;
    }
    switch (message.type) {
      case "ready":
        slot.ready = true;
        this.pump();
        return;
      case "init-error": {
        slot.dead = true;
        slot.ready = false;
        const task = slot.task;
        slot.task = null;
        slot.worker?.terminate();
        slot.worker = null;
        if (task) {
          this.rejectTask(task, new Error(`compute worker failed to start: ${message.message}`));
        }
        this.pump();
        return;
      }
      case "progress":
        if (slot.task?.id === message.id) {
          slot.task.onProgress?.(message.progress as ComputeProgress);
        }
        return;
      case "done": {
        const task = slot.task;
        if (!task || task.id !== message.id) {
          return;
        }
        slot.task = null;
        this.resolveTask(task, message.result);
        this.pump();
        return;
      }
      case "failed": {
        const task = slot.task;
        if (!task || task.id !== message.id) {
          return;
        }
        slot.task = null;
        this.rejectTask(
          task,
          message.name === "ComputeCancelledError"
            ? new ComputeCancelledError(message.message)
            : new Error(message.message),
        );
        this.pump();
        return;
      }
      case "cancelled": {
        const task = slot.task;
        if (!task || task.id !== message.id) {
          return;
        }
        slot.task = null;
        this.rejectTask(task, new ComputeCancelledError());
        this.pump();
        return;
      }
      default:
        return;
    }
  }

  private onWorkerError(slot: Slot, event: ErrorEvent): void {
    const task = slot.task;
    slot.task = null;
    if (task) {
      this.rejectTask(task, new Error(event.message || "compute worker crashed"));
    }
    this.terminateSlot(slot);
    this.restartSlot(slot);
    this.pump();
  }

  private cancelTask(task: Task): void {
    if (task.settled) {
      return;
    }
    const queuedIndex = this.queue.indexOf(task);
    if (queuedIndex >= 0) {
      this.queue.splice(queuedIndex, 1);
      this.rejectTask(task, new ComputeCancelledError());
      return;
    }
    if (this.inlineTask === task) {
      // Cannot interrupt synchronous inline work; reject now and let the
      // operation stop at its next shouldCancel() checkpoint.
      this.rejectTask(task, new ComputeCancelledError());
      return;
    }
    const slot = this.slots.find((candidate) => candidate.task === task);
    if (!slot) {
      this.rejectTask(task, new ComputeCancelledError());
      return;
    }
    slot.task = null;
    this.terminateSlot(slot);
    this.rejectTask(task, new ComputeCancelledError());
    this.restartSlot(slot);
    this.pump();
  }

  private terminateSlot(slot: Slot): void {
    slot.worker?.terminate();
    slot.worker = null;
    slot.ready = false;
    slot.dead = true;
  }

  private restartSlot(slot: Slot): void {
    if (this.disposed) {
      return;
    }
    const index = this.slots.indexOf(slot);
    if (index < 0) {
      return;
    }
    const fresh = this.spawnSlot();
    if (fresh) {
      this.slots[index] = fresh;
    } else {
      slot.dead = true;
      slot.worker = null;
    }
  }

  private resolveTask(task: Task, result: unknown): void {
    if (task.settled) {
      return;
    }
    task.settled = true;
    this.detachAbort(task);
    task.resolve(result);
  }

  private rejectTask(task: Task, error: unknown): void {
    if (task.settled) {
      return;
    }
    task.settled = true;
    this.detachAbort(task);
    task.reject(error);
  }

  private detachAbort(task: Task): void {
    if (task.signal && task.abortListener) {
      task.signal.removeEventListener("abort", task.abortListener);
      task.abortListener = undefined;
    }
  }
}
