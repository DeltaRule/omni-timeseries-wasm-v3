// Debounced file watching for the `watch` CLI command. Kept separate
// from the CLI parser so tests can drive it with an AbortController and
// a short debounce instead of signal timing.

import { watch as fsWatch } from 'node:fs';
import path from 'node:path';

/**
 * Watch files and run `run(reason, signal)` initially and after
 * debounced changes. Resolves when `signal` aborts (or immediately
 * without one when `maxRuns` is reached). The per-run signal aborts when
 * the outer signal does, so an in-flight run can be cancelled instead of
 * finishing before watch exits.
 */
export async function watchWorkflow(options) {
  const {
    files,
    debounceMs = 300,
    signal,
    run,
    maxRuns = Number.POSITIVE_INFINITY,
  } = options;
  let runs = 0;
  let running = false;
  let pending = null;
  let timer = null;
  let closed = false;
  let currentRun = null;
  const watchers = [];
  // A finite maxRuns is how tests stop without a signal; a long-running
  // CLI watch always supplies its signal instead.
  const controller = new AbortController();
  const effectiveSignal = signal ?? (Number.isFinite(maxRuns) ? controller.signal : undefined);

  const finishIfDone = () => {
    if (runs >= maxRuns && !running && !timer) {
      closed = true;
    }
  };

  // Aborting the watch also aborts the run that is executing right now
  // (executors receive the signal through the engine settings) and drops
  // any debounced rerun that has not started yet.
  const abortNow = () => {
    clearTimeout(timer);
    timer = null;
    pending = null;
    currentRun?.abort();
  };
  if (effectiveSignal) {
    if (effectiveSignal.aborted) abortNow();
    else effectiveSignal.addEventListener('abort', abortNow, { once: true });
  }

  const execute = async (reason) => {
    if (closed || effectiveSignal?.aborted) return;
    if (running) {
      pending = reason;
      return;
    }
    running = true;
    const runController = new AbortController();
    currentRun = runController;
    if (effectiveSignal?.aborted) runController.abort();
    try {
      await run(reason, runController.signal);
      runs += 1;
    } finally {
      running = false;
      currentRun = null;
    }
    if (runs >= maxRuns) {
      controller.abort();
      closed = true;
    }
    if (pending !== null && !closed && !effectiveSignal?.aborted) {
      const next = pending;
      pending = null;
      await execute(next);
    } else {
      finishIfDone();
    }
  };

  const schedule = (reason) => {
    if (closed || effectiveSignal?.aborted) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      execute(reason).catch(() => {
        // The run callback owns error reporting; keep watching.
      });
    }, debounceMs);
  };

  // Watch parent directories, not the files themselves: an atomic save
  // (write a temporary file, then rename it over the target) replaces the
  // inode, so a watcher attached to the old file goes silent. Directory
  // events are filtered to the target basenames; when a platform omits
  // the filename every event is treated as relevant.
  const targets = new Map();
  for (const file of files) {
    const resolved = path.resolve(file);
    const directory = path.dirname(resolved);
    if (!targets.has(directory)) targets.set(directory, new Set());
    targets.get(directory).add(path.basename(resolved));
  }
  for (const [directory, names] of targets) {
    try {
      const watcher = fsWatch(directory, (event, filename) => {
        const name = filename === null ? null : String(filename);
        if (name === null || names.has(name)) schedule('change');
      });
      watcher.on('error', () => {});
      watchers.push(watcher);
    } catch {
      // The directory itself may be gone: fall back to the files, whose
      // absence the initial run reports.
      for (const name of names) {
        try {
          const watcher = fsWatch(path.join(directory, name), () => schedule('change'));
          watcher.on('error', () => {});
          watchers.push(watcher);
        } catch {
          // A missing optional input is reported by the initial run.
        }
      }
    }
  }

  try {
    await execute('initial');
  } catch (error) {
    // A failed initial run must not leave fs watchers keeping the
    // process alive: close them before surfacing the error.
    closed = true;
    clearTimeout(timer);
    for (const watcher of watchers) watcher.close();
    throw error;
  }
  if (runs >= maxRuns) {
    for (const watcher of watchers) watcher.close();
    return { runs };
  }

  await new Promise((resolve) => {
    if (effectiveSignal) {
      if (effectiveSignal.aborted) resolve();
      else effectiveSignal.addEventListener('abort', resolve, { once: true });
    }
  });
  closed = true;
  clearTimeout(timer);
  for (const watcher of watchers) watcher.close();
  while (running) {
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  return { runs };
}
