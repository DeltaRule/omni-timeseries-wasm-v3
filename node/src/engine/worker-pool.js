// worker_threads adapter: a small FIFO pool that runs one job per
// worker and respawns a worker after a crash. The shared core never
// imports node:worker_threads; only this adapter does.

import { Worker } from 'node:worker_threads';

const WORKER_URL = new URL('./worker-node.js', import.meta.url);

class PoolWorker {
  constructor(pool, worker) {
    this.pool = pool;
    this.worker = worker;
    this.idle = true;
    this.current = null;
  }
}

/** A worker_threads-backed executor pool. */
export class NodeWorkerPool {
  constructor(options = {}) {
    this.size = options.size ?? 2;
    this.timeoutMs = options.timeoutMs ?? 60_000;
    this.workers = [];
    this.queue = [];
    this.closed = false;
    this.spawns = 0;
    this.terminations = 0;
    this.completed = 0;
    this.failed = 0;
  }

  /** Queue a job and resolve with the worker's outputs. */
  run(job) {
    if (this.closed) return Promise.reject(new Error('worker pool is closed'));
    return new Promise((resolve, reject) => {
      this.queue.push({ job, resolve, reject });
      this.pump();
    });
  }

  spawn() {
    // Never inherit the parent's execArgv: flags such as --input-type
    // are only valid for eval/stdin and break loading the worker file.
    const worker = new Worker(WORKER_URL, { execArgv: [] });
    const entry = new PoolWorker(this, worker);
    worker.on('message', (message) => this.onMessage(entry, message));
    worker.on('error', (error) => this.onFailure(entry, error));
    worker.on('exit', (code) => {
      if (this.closed) return;
      if (this.workers.includes(entry)) {
        if (entry.current) this.onFailure(entry, new Error(`worker exited with code ${code}`));
        else this.workers.splice(this.workers.indexOf(entry), 1);
      }
      this.pump();
    });
    this.workers.push(entry);
    this.spawns += 1;
    return entry;
  }

  pump() {
    if (this.closed) return;
    while (this.queue.length > 0) {
      let worker = this.workers.find((entry) => entry.idle);
      if (!worker && this.workers.length < this.size) worker = this.spawn();
      if (!worker) return;
      const task = this.queue.shift();
      worker.idle = false;
      worker.current = task;
      task.jobId = `${this.spawns}-${this.completed}-${this.failed}-${Date.now()}`;
      task.timer = setTimeout(() => {
        this.onFailure(worker, new Error(`worker job timed out after ${this.timeoutMs} ms`));
      }, this.timeoutMs);
      worker.worker.postMessage({ id: task.jobId, ...task.job });
    }
  }

  onMessage(worker, message) {
    const task = worker.current;
    if (!task || message?.id !== task.jobId) return;
    clearTimeout(task.timer);
    worker.current = null;
    worker.idle = true;
    if (message.ok) {
      this.completed += 1;
      task.resolve(message.outputs ?? {});
    } else {
      this.failed += 1;
      const error = new Error(message.message ?? 'worker job failed');
      error.code = message.code ?? 'NODE_FAILED';
      error.details = message.details ?? {};
      task.reject(error);
    }
    this.pump();
  }

  onFailure(worker, error) {
    const index = this.workers.indexOf(worker);
    if (index >= 0) this.workers.splice(index, 1);
    const task = worker.current;
    worker.current = null;
    if (task) {
      clearTimeout(task.timer);
      this.failed += 1;
      const failure = new Error(error.message ?? 'worker failed');
      failure.code = 'WORKER_FAILED';
      task.reject(failure);
    }
    this.terminations += 1;
    worker.worker.terminate().catch(() => {});
    this.pump();
  }

  /** Terminate every worker and reject queued jobs. */
  async close() {
    this.closed = true;
    for (const task of this.queue.splice(0)) {
      task.reject(new Error('worker pool closed before the job ran'));
    }
    const exits = this.workers.map((entry) => {
      if (entry.current) {
        clearTimeout(entry.current.timer);
        entry.current.reject(new Error('worker pool closed'));
        entry.current = null;
      }
      return entry.worker.terminate();
    });
    this.workers = [];
    this.terminations += exits.length;
    await Promise.allSettled(exits);
  }

  stats() {
    return {
      workers: this.workers.length,
      spawns: this.spawns,
      terminations: this.terminations,
      completed: this.completed,
      failed: this.failed,
      queued: this.queue.length,
    };
  }
}

/** Whether worker_threads can be used in this environment. */
export function nodeWorkerBackendAvailable() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}
