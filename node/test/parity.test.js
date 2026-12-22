// Transport parity for the shared core.
//
// The "browser" side here is createBrowserEngine(), i.e. the shared core
// with the inline backend. This is the supplementary realm check: the
// actual shared Rust foundation is exercised by foundation-parity.test.js,
// and the browser-globals realm run (no Node globals) is in
// browser-host-runner.mjs. What these tests pin down is that only the
// transport differs -- inline execution versus Node's worker_threads --
// while every node's outputs are byte-identical after canonical
// normalization.

import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  createBrowserEngine,
  runWorkflow,
  canonicalJson,
  serializePayload,
} from '../src/index.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE_DIR = path.join(HERE, 'fixtures');

function readFixture(name) {
  return readFileSync(path.join(FIXTURE_DIR, name));
}

function loadFixtureWorkflow() {
  return JSON.parse(readFixture('multi-series.workflow.json').toString('utf8'));
}

function normalizePorts(ports) {
  // Canonical comparison surface: identity + canonicalized value + type.
  return ports.map((item) => ({
    nodeId: item.nodeId,
    port: item.port,
    type: item.type ?? null,
    value: JSON.parse(canonicalJson(item.value)),
  }));
}

function normalizeRun(result) {
  const files = {};
  for (const item of result.ports) {
    for (const format of ['csv', 'tsv', 'json']) {
      files[`${item.nodeId}:${item.port}.${format}`] = serializePayload(item.value, format);
    }
  }
  return {
    outputs: JSON.parse(canonicalJson(result.outputs)),
    ports: normalizePorts(result.ports),
    files,
  };
}

// Execute the browser entry point in a Node-free browser realm (see
// browser-host-runner.mjs) and return the same normalised shape.
function runBrowserHost() {
  const child = spawnSync(
    process.execPath,
    [
      '--experimental-vm-modules',
      path.join(HERE, '..', 'scripts', 'browser-host-runner.mjs'),
      path.join(FIXTURE_DIR, 'multi-series.workflow.json'),
      path.join(FIXTURE_DIR, 'multi-series.csv'),
    ],
    { encoding: 'utf8' },
  );
  assert.equal(child.status, 0, child.stderr);
  return JSON.parse(child.stdout);
}

// A real Chromium is optional: it needs the playwright devDependency and
// `npx playwright install chromium`. The browser-globals realm below always
// runs; when Chromium is present this additionally exercises an actual
// browser process.
function realBrowserAvailable() {
  if (process.env.OMNI_BROWSER === '0') return false;
  try {
    const require = createRequire(import.meta.url);
    const { chromium } = require('playwright');
    return existsSync(chromium.executablePath());
  } catch {
    return false;
  }
}

function runRealBrowser() {
  const child = spawnSync(
    process.execPath,
    [
      path.join(HERE, '..', 'scripts', 'browser-playwright-runner.mjs'),
      path.join(FIXTURE_DIR, 'multi-series.workflow.json'),
      path.join(FIXTURE_DIR, 'multi-series.csv'),
    ],
    { encoding: 'utf8' },
  );
  if (child.status === 3) return null;
  assert.equal(child.status, 0, child.stderr);
  return JSON.parse(child.stdout);
}

test('transport parity: multi-series fixture is byte-identical inline vs worker_threads', async () => {
  const workflow = loadFixtureWorkflow();
  const inputs = { raw0: readFixture('multi-series.csv').toString('utf8') };

  const inline = await createBrowserEngine({ seed: 42, timezone: 'UTC' }).run(workflow, inputs);
  const threaded = await runWorkflow(workflow, inputs, {
    seed: 42,
    timezone: 'UTC',
    backend: 'worker_threads',
  });

  assert.equal(inline.status, 'ok', JSON.stringify(inline.errors));
  assert.equal(threaded.status, 'ok', JSON.stringify(threaded.errors));
  assert.equal(inline.backend, 'inline');
  assert.equal(threaded.backend, 'worker_threads');

  // Byte-for-byte after canonical normalization (same JSON bytes).
  assert.equal(canonicalJson(inline.outputs), canonicalJson(threaded.outputs));
  assert.equal(canonicalJson(normalizePorts(inline.ports)), canonicalJson(normalizePorts(threaded.ports)));
});

test('browser-globals realm parity: no Node globals matches worker_threads byte-for-byte', async () => {
  const browser = runBrowserHost();
  const threaded = await runWorkflow(
    loadFixtureWorkflow(),
    { raw0: readFixture('multi-series.csv').toString('utf8') },
    { seed: 42, timezone: 'UTC', backend: 'worker_threads' },
  );
  assert.equal(threaded.status, 'ok', JSON.stringify(threaded.errors));
  assert.deepEqual(browser, normalizeRun(threaded));
});

test(
  'real browser parity: Chromium matches worker_threads byte-for-byte',
  { skip: realBrowserAvailable() ? false : 'playwright + Chromium are not installed' },
  async () => {
    const browser = runRealBrowser();
    if (browser === null) return;
    const threaded = await runWorkflow(
      loadFixtureWorkflow(),
      { raw0: readFixture('multi-series.csv').toString('utf8') },
      { seed: 42, timezone: 'UTC', backend: 'worker_threads' },
    );
    assert.equal(threaded.status, 'ok', JSON.stringify(threaded.errors));
    assert.deepEqual(browser, normalizeRun(threaded));
  },
);

test('transport parity: every tabular port serializes byte-identically across formats', async () => {
  const workflow = loadFixtureWorkflow();
  const inputs = { raw0: readFixture('multi-series.csv') };

  const inline = await createBrowserEngine().run(workflow, inputs);
  const threaded = await runWorkflow(workflow, inputs, { backend: 'worker_threads' });

  assert.equal(inline.status, 'ok');
  assert.equal(threaded.status, 'ok');

  for (const format of ['csv', 'tsv', 'json']) {
    for (const left of inline.ports) {
      const right = threaded.ports.find((item) => item.nodeId === left.nodeId && item.port === left.port);
      assert.ok(right, `missing port ${left.nodeId}:${left.port} in worker result`);
      const leftBytes = serializePayload(left.value, format);
      const rightBytes = serializePayload(right.value, format);
      assert.equal(
        leftBytes,
        rightBytes,
        `format ${format} differs for ${left.nodeId}:${left.port}`,
      );
    }
  }
});

test('transport parity: deterministic re-run in Node is byte-identical', async () => {
  const workflow = loadFixtureWorkflow();
  const inputs = { raw0: readFixture('multi-series.csv').toString('utf8') };
  const a = await runWorkflow(workflow, inputs, { backend: 'worker_threads', seed: 42 });
  const b = await runWorkflow(workflow, inputs, { backend: 'worker_threads', seed: 42 });
  assert.equal(a.status, 'ok');
  assert.equal(b.status, 'ok');
  assert.equal(canonicalJson(a.outputs), canonicalJson(b.outputs));
});
