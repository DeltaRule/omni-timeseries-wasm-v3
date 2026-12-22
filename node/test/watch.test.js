import test from 'node:test';
import assert from 'node:assert/strict';
import { appendFileSync, renameSync } from 'node:fs';
import path from 'node:path';
import { watchWorkflow } from '../src/watch.js';
import { tempDir, writeFile, multiSeriesWorkflow } from './helpers.js';

test('watchWorkflow runs initially and after a debounced change', { timeout: 10000 }, async () => {
  const dir = tempDir();
  const workflow = writeFile(path.join(dir, 'workflow.json'), JSON.stringify(multiSeriesWorkflow()));
  const reasons = [];
  setTimeout(() => appendFileSync(workflow, '\n'), 150);
  const result = await watchWorkflow({
    files: [workflow],
    debounceMs: 20,
    maxRuns: 2,
    run: async (reason) => {
      reasons.push(reason);
    },
  });
  assert.equal(result.runs, 2);
  assert.deepEqual(reasons, ['initial', 'change']);
});

test('watchWorkflow closes its watchers when the initial run throws', { timeout: 10000 }, async () => {
  const dir = tempDir();
  const workflow = writeFile(path.join(dir, 'workflow.json'), JSON.stringify(multiSeriesWorkflow()));
  await assert.rejects(
    watchWorkflow({
      files: [workflow],
      debounceMs: 10,
      run: async (reason) => {
        if (reason === 'initial') throw new Error('initial boom');
      },
    }),
    /initial boom/,
  );
});

test('watchWorkflow stops when the signal aborts', { timeout: 10000 }, async () => {
  const dir = tempDir();
  const workflow = writeFile(path.join(dir, 'workflow.json'), JSON.stringify(multiSeriesWorkflow()));
  const controller = new AbortController();
  let runs = 0;
  const pending = watchWorkflow({
    files: [workflow],
    debounceMs: 10,
    signal: controller.signal,
    run: async () => {
      runs += 1;
      if (runs === 1) setTimeout(() => controller.abort(), 20);
    },
  });
  const result = await pending;
  assert.equal(result.runs, 1);
});

test('watchWorkflow keeps watching after an atomic save (rename over the file)', { timeout: 10000 }, async () => {
  const dir = tempDir();
  const workflow = writeFile(path.join(dir, 'workflow.json'), JSON.stringify(multiSeriesWorkflow()));
  const reasons = [];
  setTimeout(() => {
    // Editors commonly write a temporary file and rename it into place:
    // the watched inode is replaced, so a file watcher would go silent.
    const temporary = path.join(dir, 'workflow.json.tmp');
    writeFile(temporary, JSON.stringify(multiSeriesWorkflow()));
    renameSync(temporary, workflow);
  }, 150);
  const result = await watchWorkflow({
    files: [workflow],
    debounceMs: 20,
    maxRuns: 2,
    run: async (reason) => {
      reasons.push(reason);
    },
  });
  assert.equal(result.runs, 2);
  assert.deepEqual(reasons, ['initial', 'change']);
});

test('watchWorkflow aborts an in-flight run when the signal aborts', { timeout: 10000 }, async () => {
  const dir = tempDir();
  const workflow = writeFile(path.join(dir, 'workflow.json'), JSON.stringify(multiSeriesWorkflow()));
  const controller = new AbortController();
  let sawAbort = false;
  const pending = watchWorkflow({
    files: [workflow],
    debounceMs: 10,
    signal: controller.signal,
    run: async (reason, signal) => {
      if (reason !== 'initial') return;
      await new Promise((resolve) => signal.addEventListener('abort', resolve, { once: true }));
      sawAbort = true;
    },
  });
  setTimeout(() => controller.abort(), 50);
  const result = await pending;
  assert.equal(result.runs, 1);
  assert.equal(sawAbort, true);
});
