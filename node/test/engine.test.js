import test from 'node:test';
import assert from 'node:assert/strict';
import {
  runWorkflow,
  createEngine,
  createBrowserEngine,
  canonicalJson,
  serializePayload,
  registerNode,
} from '../src/index.js';
import { baseWorkflow, multiSeriesWorkflow, MULTI_SERIES_CSV } from './helpers.js';

function outputsByPort(result) {
  return result.ports.map((item) => ({ nodeId: item.nodeId, port: item.port, value: item.value }));
}

test('transport parity: inline shared core and worker_threads produce byte-identical outputs', async () => {
  const workflow = multiSeriesWorkflow();
  const inputs = { raw0: MULTI_SERIES_CSV };
  const inline = await createBrowserEngine().run(workflow, inputs);
  const threaded = await runWorkflow(workflow, inputs, { backend: 'worker_threads' });
  assert.equal(inline.status, 'ok', JSON.stringify(inline.errors));
  assert.equal(threaded.status, 'ok', JSON.stringify(threaded.errors));
  assert.equal(inline.backend, 'inline');
  assert.equal(threaded.backend, 'worker_threads');
  // Canonical normalisation: identical values and identical key order.
  assert.equal(canonicalJson(inline.outputs), canonicalJson(threaded.outputs));
  assert.deepEqual(outputsByPort(inline), outputsByPort(threaded));
  for (const format of ['csv', 'tsv', 'json']) {
    for (const left of inline.ports) {
      const right = threaded.ports.find((item) => item.nodeId === left.nodeId && item.port === left.port);
      assert.equal(
        serializePayload(left.value, format),
        serializePayload(right.value, format),
        `${left.nodeId}:${left.port} ${format}`,
      );
    }
  }
});

test('the session cache reuses outputs across runs with stable versions', async () => {
  const workflow = baseWorkflow({
    id: 'wf_cache',
    nodes: [
      { id: 'c0', kind: 'meta.constant', params: { value: { answer: 42 } }, position: null },
      { id: 'o0', kind: 'output.download', params: { filename: 'out.json' }, position: null },
    ],
    edges: [{ id: 'e0', from: { node: 'c0', port: 'value' }, to: { node: 'o0', port: 'json' } }],
  });
  const engine = createEngine({ backend: 'inline' });
  const first = await engine.run(workflow);
  const second = await engine.run(workflow);
  assert.equal(first.status, 'ok');
  assert.equal(second.status, 'ok');
  assert.equal(canonicalJson(first.outputs), canonicalJson(second.outputs));
  // Output nodes are side-effecting and must run on every invocation:
  // the second run still sees the sink even though meta.constant was cached.
  assert.equal(first.sinks.length, 1);
  assert.equal(second.sinks.length, 1);
  assert.ok(second.cache.hits >= 1, JSON.stringify(second.cache));
});

test('the session cache hits on reruns of workflows that start from input nodes', async () => {
  const engine = createEngine({ backend: 'inline' });
  const workflow = multiSeriesWorkflow();
  const first = await engine.run(workflow, { raw0: MULTI_SERIES_CSV });
  const second = await engine.run(workflow, { raw0: MULTI_SERIES_CSV });
  assert.equal(first.status, 'ok', JSON.stringify(first.errors));
  assert.equal(second.status, 'ok', JSON.stringify(second.errors));
  assert.equal(first.cache.hits, 0);
  assert.ok(second.cache.hits >= 1, JSON.stringify(second.cache));
  assert.equal(canonicalJson(first.outputs), canonicalJson(second.outputs));
  // The input really changed: every downstream cache key changes too.
  // Cache stats are cumulative for the engine session, so compare the
  // delta rather than the absolute count.
  const hitsBefore = second.cache.hits;
  const changed = MULTI_SERIES_CSV.replace('0,alpha,1', '0,alpha,99');
  const third = await engine.run(workflow, { raw0: changed });
  assert.equal(third.status, 'ok');
  assert.equal(third.cache.hits, hitsBefore, JSON.stringify(third.cache));
  assert.notEqual(canonicalJson(third.outputs), canonicalJson(first.outputs));
});

test('custom nodes registered programmatically run through the engine', async () => {
  registerNode(
    {
      name: 'test.double',
      version: 1,
      category: 'Custom',
      description: 'Double a JSON number',
      inputs: [{ name: 'value', type: 'JSON', optional: false, description: 'in' }],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'out' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
      source: { kind: 'Custom' },
    },
    (context) => ({ value: context.inputs.value * 2 }),
  );
  const workflow = baseWorkflow({
    id: 'wf_custom',
    nodes: [
      { id: 'c0', kind: 'meta.constant', params: { value: 21 }, position: null },
      { id: 'd0', kind: 'test.double', params: {}, position: null },
    ],
    edges: [{ id: 'e0', from: { node: 'c0', port: 'value' }, to: { node: 'd0', port: 'value' } }],
  });
  // Even with the worker backend the custom executor runs in-process,
  // because arbitrary closures cannot cross a thread boundary.
  const result = await runWorkflow(workflow, {}, { backend: 'worker_threads' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  assert.equal(result.outputs.d0.value, 42);
});

test('a missing raw input is a structured run error, not a crash', async () => {
  const result = await runWorkflow(multiSeriesWorkflow(), {}, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.equal(result.errors[0].code, 'INPUT_NOT_FOUND');
  assert.match(result.errors[0].message, /no input value/);
});

test('engine settings are validated', () => {
  assert.throws(() => createEngine({ max_workers: 0 }), /max_workers/);
  assert.throws(() => createEngine({ preview_max_points: 0 }), /preview_max_points/);
  assert.throws(() => createEngine({ backend: 'magic' }), /backend/);
  // camelCase aliases are accepted for JS callers.
  assert.equal(createEngine({ maxWorkers: 3 }).settings.max_workers, 3);
});
