import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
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

test('parity: same multi-series fixture produces byte-identical outputs in browser and Node', async () => {
  const workflow = loadFixtureWorkflow();
  const inputs = { raw0: readFixture('multi-series.csv').toString('utf8') };

  const browser = await createBrowserEngine({ seed: 42, timezone: 'UTC' }).run(workflow, inputs);
  const node = await runWorkflow(workflow, inputs, {
    seed: 42,
    timezone: 'UTC',
    backend: 'worker_threads',
  });

  assert.equal(browser.status, 'ok', JSON.stringify(browser.errors));
  assert.equal(node.status, 'ok', JSON.stringify(node.errors));
  assert.equal(browser.backend, 'inline');
  assert.equal(node.backend, 'worker_threads');

  // Byte-for-byte after canonical normalization (same JSON bytes).
  assert.equal(canonicalJson(browser.outputs), canonicalJson(node.outputs));
  assert.equal(canonicalJson(normalizePorts(browser.ports)), canonicalJson(normalizePorts(node.ports)));
});

test('parity: every tabular port serializes byte-identically across formats', async () => {
  const workflow = loadFixtureWorkflow();
  const inputs = { raw0: readFixture('multi-series.csv') };

  const browser = await createBrowserEngine().run(workflow, inputs);
  const node = await runWorkflow(workflow, inputs, { backend: 'worker_threads' });

  assert.equal(browser.status, 'ok');
  assert.equal(node.status, 'ok');

  for (const format of ['csv', 'tsv', 'json']) {
    for (const left of browser.ports) {
      const right = node.ports.find((item) => item.nodeId === left.nodeId && item.port === left.port);
      assert.ok(right, `missing port ${left.nodeId}:${left.port} in node result`);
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

test('parity: deterministic re-run in Node is byte-identical', async () => {
  const workflow = loadFixtureWorkflow();
  const inputs = { raw0: readFixture('multi-series.csv').toString('utf8') };
  const a = await runWorkflow(workflow, inputs, { backend: 'worker_threads', seed: 42 });
  const b = await runWorkflow(workflow, inputs, { backend: 'worker_threads', seed: 42 });
  assert.equal(a.status, 'ok');
  assert.equal(b.status, 'ok');
  assert.equal(canonicalJson(a.outputs), canonicalJson(b.outputs));
});
