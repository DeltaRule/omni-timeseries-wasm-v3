// Debounced file watching for the `watch` CLI command. Kept separate
// from the CLI parser so tests can drive it with an AbortController and
// a short debounce instead of signal timing.

import { watch as fsWatch } from 'node:fs';

/**
 * Watch files and run `run(reason)` initially and after debounced
 * changes. Resolves when `signal` aborts (or immediately without one
 * when `maxRuns` is reached).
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

  const execute = async (reason) => {
    if (closed || effectiveSignal?.aborted) return;
    if (running) {
      pending = reason;
      return;
    }
    running = true;
    try {
      await run(reason);
      runs += 1;
    } finally {
      running = false;
    }
    if (runs >= maxRuns) {
      controller.abort();
      closed = true;
    }
    if (pending !== null && !closed) {
      const next = pending;
      pending = null;
      await execute(next);
    } else {
      finishIfDone();
    }
  };

  const schedule = (reason) => {
    if (closed) return;
    clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      execute(reason).catch(() => {
        // The run callback owns error reporting; keep watching.
      });
    }, debounceMs);
  };

  // Install watchers before the first run so a change made while it is
  // running is queued instead of lost.
  for (const file of files) {
    try {
      watchers.push(fsWatch(file, () => schedule('change')));
    } catch {
      // A missing optional input is reported by the initial run.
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
