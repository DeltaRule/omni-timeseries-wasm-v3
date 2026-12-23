import test from 'node:test';
import assert from 'node:assert/strict';
import {
  runWorkflow,
  createEngine,
  createBrowserEngine,
  canonicalJson,
  serializePayload,
  registerNode,
  registerExecutor,
  getExecutor,
  deriveSeed,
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
  for (const settings of [
    { seed: -1 },
    { seed: 1.5 },
    { seed: 2n ** 64n },
    { debounce_ms: -5 },
    { debounce_ms: 1.5 },
    { theme: 'magenta' },
    { reduce_motion: 'yes' },
    { work_budget: 'lots' },
    { work_budget: 0 },
    { timezone: ' ' },
  ]) {
    assert.throws(() => createEngine(settings), /engine settings/, String(settings));
  }
  // camelCase aliases are accepted for JS callers.
  assert.equal(createEngine({ maxWorkers: 3 }).settings.max_workers, 3);
  assert.equal(createEngine({ seed: 2n ** 63n }).settings.seed, 2n ** 63n);
});

test('node seeds are derived deterministically from the engine master seed', async () => {
  const seen = new Map();
  registerNode(
    {
      name: 'test.seed_probe',
      version: 1,
      category: 'Custom',
      description: 'Record the derived node seed',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'seed text' }],
      params: [{ name: 'tag', type: 'String', required: true, default: 'x', description: 'cache tag' }],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    (context) => {
      seen.set(context.node.id, context.seed);
      return { value: context.seed.toString() };
    },
  );
  const workflow = baseWorkflow({
    id: 'wf_seeds',
    // The workflow document's recorded seed does not drive execution:
    // the engine settings are the master seed, exactly like the shared
    // Rust engine.
    seed: 999,
    nodes: [
      { id: 'a', kind: 'test.seed_probe', params: { tag: 'a' }, position: null },
      { id: 'b', kind: 'test.seed_probe', params: { tag: 'b' }, position: null },
    ],
  });
  const result = await runWorkflow(workflow, {}, { backend: 'inline', seed: 123 });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  assert.equal(typeof seen.get('a'), 'bigint');
  assert.notEqual(seen.get('a'), seen.get('b'));
  assert.equal(seen.get('a'), deriveSeed(123, ['a', 'test.seed_probe', '1']));
  assert.equal(seen.get('b'), deriveSeed(123, ['b', 'test.seed_probe', '1']));
});

test('ids such as __proto__ stay ordinary output keys', async () => {
  const workflow = baseWorkflow({
    id: 'wf_proto',
    nodes: [{ id: '__proto__', kind: 'meta.constant', params: { value: 7 }, position: null }],
  });
  const result = await runWorkflow(workflow, {}, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  assert.equal(result.outputs['__proto__'].value, 7);
  assert.equal(result.ports.length, 1);
});

test('RunResult.logs are per run and include run_complete', async () => {
  const engine = createEngine({ backend: 'inline' });
  const workflow = baseWorkflow({
    id: 'wf_logs',
    nodes: [{ id: 'c0', kind: 'meta.constant', params: { value: 1 }, position: null }],
  });
  const first = await engine.run(workflow);
  const second = await engine.run(workflow);
  assert.equal(first.logs.filter((entry) => entry.event === 'run_start').length, 1);
  assert.equal(second.logs.filter((entry) => entry.event === 'run_start').length, 1);
  assert.equal(first.logs.at(-1).event, 'run_complete');
  assert.equal(second.logs.at(-1).event, 'run_complete');
});

test('a refit forecast has non-zero-width intervals', async () => {
  const workflow = baseWorkflow({
    id: 'wf_refit',
    nodes: [
      { id: 'n0', kind: 'input.timeseries', params: {}, position: null },
      { id: 'n1', kind: 'forecast.ar', params: { horizon: 3 }, position: null },
    ],
    edges: [{ id: 'e0', from: { node: 'n0', port: 'series' }, to: { node: 'n1', port: 'series' } }],
  });
  const result = await runWorkflow(workflow, { raw0: MULTI_SERIES_CSV }, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  const forecast = result.outputs.n1.forecast;
  assert.ok(forecast.series.length > 0);
  for (const series of forecast.series) {
    series.values.forEach((value, index) => {
      assert.ok(series.lower[index] < value, `${series.key}[${index}] lower`);
      assert.ok(series.upper[index] > value, `${series.key}[${index}] upper`);
    });
  }
});

test('max_workers bounds concurrent node execution', async () => {
  let active = 0;
  let peak = 0;
  registerNode(
    {
      name: 'test.concurrency_probe',
      version: 1,
      category: 'Custom',
      description: 'Track concurrent executions',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'node id' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Supported', check_interval: 'between awaits' },
      docs_link: 'test',
    },
    async (context) => {
      active += 1;
      peak = Math.max(peak, active);
      await new Promise((resolve) => setTimeout(resolve, 20));
      active -= 1;
      return { value: context.node.id };
    },
  );
  const workflow = baseWorkflow({
    id: 'wf_concurrency',
    nodes: ['a', 'b', 'c'].map((id) => ({ id, kind: 'test.concurrency_probe', params: {}, position: null })),
  });
  const serial = await runWorkflow(workflow, {}, { backend: 'inline', max_workers: 1 });
  assert.equal(serial.status, 'ok', JSON.stringify(serial.errors));
  assert.equal(peak, 1);
  peak = 0;
  const parallel = await runWorkflow(workflow, {}, { backend: 'inline', max_workers: 2 });
  assert.equal(parallel.status, 'ok', JSON.stringify(parallel.errors));
  assert.equal(peak, 2);
});

test('work_budget and explicit manifest limits are enforced', async () => {
  registerNode(
    {
      name: 'test.budget_probe',
      version: 1,
      category: 'Custom',
      description: 'Charge five work units',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'constant' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    (context) => {
      context.chargeWork(5);
      return { value: 1 };
    },
  );
  const workflow = baseWorkflow({
    id: 'wf_budget',
    nodes: [{ id: 'a', kind: 'test.budget_probe', params: {}, position: null }],
  });
  const within = await runWorkflow(workflow, {}, { backend: 'inline', work_budget: 10 });
  assert.equal(within.status, 'ok', JSON.stringify(within.errors));
  const over = await runWorkflow(workflow, {}, { backend: 'inline', work_budget: 2 });
  assert.equal(over.status, 'error');
  assert.equal(over.errors[0].code, 'NODE_EXECUTION_FAILED');
  assert.match(over.errors[0].message, /work budget/);

  // A node's own explicit budget is tighter than the global one.
  registerNode(
    {
      name: 'test.budget_explicit',
      version: 1,
      category: 'Custom',
      description: 'Explicit budget',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'constant' }],
      params: [],
      work_budget: { kind: 'Explicit', operation: 'probe', limit: 3 },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    (context) => {
      context.chargeWork(5);
      return { value: 1 };
    },
  );
  const explicit = await runWorkflow(
    baseWorkflow({
      id: 'wf_budget_explicit',
      nodes: [{ id: 'a', kind: 'test.budget_explicit', params: {}, position: null }],
    }),
    {},
    { backend: 'inline', work_budget: 100 },
  );
  assert.equal(explicit.status, 'error');
  assert.match(explicit.errors[0].message, /limit 3/);
});

test('aborting the run cancels a node while it is executing', async () => {
  let startedResolve;
  const started = new Promise((resolve) => {
    startedResolve = resolve;
  });
  registerNode(
    {
      name: 'test.cancel_probe',
      version: 1,
      category: 'Custom',
      description: 'Wait until cancelled',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'cancelled' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Supported', check_interval: 'on abort' },
      docs_link: 'test',
    },
    (context) =>
      new Promise((resolve) => {
        startedResolve();
        context.signal.addEventListener('abort', () => resolve({ value: 'cancelled' }), { once: true });
      }),
  );
  const controller = new AbortController();
  const running = runWorkflow(
    baseWorkflow({
      id: 'wf_cancel',
      nodes: [{ id: 'a', kind: 'test.cancel_probe', params: {}, position: null }],
    }),
    {},
    { backend: 'inline', signal: controller.signal },
  );
  await started;
  controller.abort();
  const result = await running;
  assert.equal(result.status, 'error');
  assert.equal(result.errors[0].code, 'WORKER_FAILED');
  assert.match(result.errors[0].message, /cancelled/);
});

test('an already-aborted signal does not leave an unhandled rejection', async () => {
  registerNode(
    {
      name: 'test.reject_after_abort',
      version: 1,
      category: 'Custom',
      description: 'Reject after the run was aborted',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'never produced' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Supported', check_interval: 'on abort' },
      docs_link: 'test',
    },
    async (context) => {
      await new Promise((resolve) => setTimeout(resolve, 10));
      throw new Error(`executor failed after abort (aborted=${context.signal.aborted})`);
    },
  );
  const cases = [
    { backend: 'inline', kind: 'test.reject_after_abort', params: {} },
    // A curated node exercises the worker_threads cancellation path.
    { backend: 'worker_threads', kind: 'meta.constant', params: { value: 1 } },
  ];
  for (const { backend, kind, params } of cases) {
    const rejections = [];
    const onUnhandled = (reason) => rejections.push(reason);
    process.on('unhandledRejection', onUnhandled);
    try {
      const controller = new AbortController();
      const result = await runWorkflow(
        baseWorkflow({
          id: `wf_aborted_${backend}`,
          nodes: [{ id: 'a', kind, params, position: null }],
        }),
        {},
        {
          backend,
          signal: controller.signal,
          // Abort while node_start is logged: by the time the node's promise
          // is raced the signal is already aborted.
          onLog: (entry) => {
            if (entry.event === 'node_start') controller.abort();
          },
        },
      );
      assert.equal(result.status, 'error');
      assert.equal(result.errors[0].code, 'WORKER_FAILED');
      // Give a late executor/cancellation rejection time to surface.
      await new Promise((resolve) => setTimeout(resolve, 50));
      assert.deepEqual(rejections, [], `${backend} leaked an unhandled rejection`);
    } finally {
      process.off('unhandledRejection', onUnhandled);
    }
  }
});

test('a model forecast over a series with no finite samples fails clearly', async () => {
  registerNode(
    {
      name: 'test.nan_series',
      version: 1,
      category: 'Custom',
      description: 'Emit a series whose only samples are NaN',
      inputs: [],
      outputs: [{ name: 'series', type: 'TimeSeriesSet', optional: false, description: 'nan series' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    () => ({
      series: {
        kind: 'TimeSeriesSet',
        series: [{ metadata: { key: [['id', 'empty']] }, timestamps_ms: [0, 1000], values: ['NaN', 'NaN'] }],
      },
    }),
  );
  registerNode(
    {
      name: 'test.supplied_model',
      version: 1,
      category: 'Custom',
      description: 'Emit a hand-written AR model descriptor',
      inputs: [],
      outputs: [{ name: 'model', type: 'JSON', optional: false, description: 'model' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    () => ({
      model: {
        kind: 'Model',
        model: 'ar',
        series: [{ key: 'id=empty', intercept: 0, coefficients: [0.5], residual_variance: 1 }],
      },
    }),
  );
  const workflow = baseWorkflow({
    id: 'wf_empty_forecast',
    nodes: [
      { id: 's0', kind: 'test.nan_series', params: {}, position: null },
      { id: 'm0', kind: 'test.supplied_model', params: {}, position: null },
      { id: 'f0', kind: 'forecast.ar', params: { horizon: 2 }, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 's0', port: 'series' }, to: { node: 'f0', port: 'series' } },
      { id: 'e1', from: { node: 'm0', port: 'model' }, to: { node: 'f0', port: 'model' } },
    ],
  });
  const result = await runWorkflow(workflow, {}, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.match(result.errors[0].message, /no finite samples/);
});

test('the session cache never serves one node another node\'s output', async () => {
  registerNode(
    {
      name: 'test.seeded_value',
      version: 1,
      category: 'Custom',
      description: 'Emit the derived node seed',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'seed' }],
      params: [{ name: 'tag', type: 'String', required: true, default: 'x', description: 'cache tag' }],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    (context) => ({ value: context.seed.toString() }),
  );
  const workflow = baseWorkflow({
    id: 'wf_cache_nodes',
    nodes: [
      { id: 'a', kind: 'test.seeded_value', params: { tag: 'same' }, position: null },
      { id: 'b', kind: 'test.seeded_value', params: { tag: 'same' }, position: null },
    ],
  });
  const engine = createEngine({ backend: 'inline', seed: 7 });
  const first = await engine.run(workflow);
  const second = await engine.run(workflow);
  assert.equal(first.status, 'ok', JSON.stringify(first.errors));
  assert.equal(second.status, 'ok', JSON.stringify(second.errors));
  // Same type + params + no inputs means the same cache key, but the seeds
  // (and therefore outputs) differ per node.
  assert.notEqual(first.outputs.a.value, first.outputs.b.value);
  assert.equal(second.outputs.a.value, first.outputs.a.value);
  assert.equal(second.outputs.b.value, first.outputs.b.value);
  assert.ok(second.cache.hits >= 2, JSON.stringify(second.cache));
});

test('adopted cache outputs are cloned, not shared', async () => {  registerNode(
    {
      name: 'test.mutable_object',
      version: 1,
      category: 'Custom',
      description: 'Emit a mutable object',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'object' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    () => ({ value: { count: 0 } }),
  );
  const engine = createEngine({ backend: 'inline' });
  const workflow = baseWorkflow({
    id: 'wf_cache_clone',
    nodes: [{ id: 'a', kind: 'test.mutable_object', params: {}, position: null }],
  });
  const first = await engine.run(workflow);
  const second = await engine.run(workflow);
  assert.equal(first.status, 'ok');
  assert.equal(second.status, 'ok');
  assert.ok(second.cache.hits >= 1);
  // Mutating an adopted output must not mutate the session cache.
  second.outputs.a.value.count = 99;
  const third = await engine.run(workflow);
  assert.equal(third.outputs.a.value.count, 0);
});

test('the worker pool uses deterministic job ids and cancels queued jobs', async () => {
  const { NodeWorkerPool } = await import('../src/engine/worker-pool.js');
  const pool = new NodeWorkerPool({ size: 1 });
  const job = (nodeId) => ({
    node: { id: nodeId, kind: 'meta.constant', params: { value: 1 }, position: null },
    nodeType: 'meta.constant',
    version: 1,
    params: { value: 1 },
    inputs: {},
    workflow: { raw_input: null },
    inputValues: {},
    settings: {},
    seed: 1n,
  });
  try {
    const first = pool.run(job('a'));
    const second = pool.run(job('b'));
    assert.equal(first.id, 'job_000001');
    assert.equal(second.id, 'job_000002');
    // The single worker is busy with `first`, so `second` is still queued.
    assert.equal(second.cancel(), true);
    await assert.rejects(second.promise, /cancelled/);
    const outputs = await first.promise;
    assert.deepEqual(outputs, { value: 1 });
  } finally {
    await pool.close();
  }
});

test('executor results are checked against the manifest ports', async () => {
  const manifest = {
    name: 'test.bad_outputs',
    version: 1,
    category: 'Custom',
    description: 'Return the wrong ports',
    inputs: [],
    outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'declared' }],
    params: [{ name: 'mode', type: 'String', required: true, default: 'unknown', description: 'failure mode' }],
    work_budget: { kind: 'Unbounded' },
    cancellation: { kind: 'Unsupported', reason: 'trivial' },
    docs_link: 'test',
  };
  registerNode(manifest, (context) =>
    context.params.mode === 'unknown' ? { other: 1 } : {},
  );
  const workflow = (mode) =>
    baseWorkflow({
      id: `wf_bad_outputs_${mode}`,
      nodes: [{ id: 'a', kind: 'test.bad_outputs', params: { mode }, position: null }],
    });
  const unknown = await runWorkflow(workflow('unknown'), {}, { backend: 'inline' });
  assert.equal(unknown.status, 'error');
  assert.match(unknown.errors[0].message, /unknown output port other/);
  const missing = await runWorkflow(workflow('missing'), {}, { backend: 'inline' });
  assert.equal(missing.status, 'error');
  assert.match(missing.errors[0].message, /missing output ports: value/);
});

test('a non-JSON executor result is a node error, not a rejected run', async () => {
  registerNode(
    {
      name: 'test.non_json_output',
      version: 1,
      category: 'Custom',
      description: 'Emit undefined, which JSON cannot represent',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'bad value' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    () => ({ value: undefined }),
  );
  const result = await runWorkflow(
    baseWorkflow({
      id: 'wf_non_json',
      nodes: [{ id: 'a', kind: 'test.non_json_output', params: {}, position: null }],
    }),
    {},
    { backend: 'inline' },
  );
  assert.equal(result.status, 'error');
  assert.equal(result.errors[0].code, 'NODE_EXECUTION_FAILED');
  assert.match(result.errors[0].message, /not valid JSON/);
});

test('the session cache does not serve outputs from a replaced executor', async () => {
  const manifest = {
    name: 'test.replaced_executor',
    version: 1,
    category: 'Custom',
    description: 'Emit a value that changes when re-registered',
    inputs: [],
    outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'value' }],
    params: [],
    work_budget: { kind: 'Unbounded' },
    cancellation: { kind: 'Unsupported', reason: 'trivial' },
    docs_link: 'test',
  };
  registerNode(manifest, () => ({ value: 1 }));
  const engine = createEngine({ backend: 'inline' });
  const workflow = baseWorkflow({
    id: 'wf_replaced_executor',
    nodes: [{ id: 'a', kind: 'test.replaced_executor', params: {}, position: null }],
  });
  const first = await engine.run(workflow);
  assert.equal(first.status, 'ok', JSON.stringify(first.errors));
  assert.equal(first.outputs.a.value, 1);
  registerNode(manifest, () => ({ value: 2 }));
  const second = await engine.run(workflow);
  assert.equal(second.status, 'ok', JSON.stringify(second.errors));
  // The cache key is unchanged, but the implementation is not: the stale
  // entry must be dropped instead of replayed.
  assert.equal(second.outputs.a.value, 2);
});

test('registerExecutor overrides run in-process even with the worker backend', async () => {
  const original = getExecutor('meta.constant', 1);
  try {
    registerExecutor('meta.constant', 1, (context) => ({ value: `override:${context.params.value}` }));
    const result = await runWorkflow(
      baseWorkflow({
        id: 'wf_executor_override',
        nodes: [{ id: 'a', kind: 'meta.constant', params: { value: 7 }, position: null }],
      }),
      {},
      { backend: 'worker_threads' },
    );
    assert.equal(result.status, 'ok', JSON.stringify(result.errors));
    assert.equal(result.backend, 'worker_threads');
    assert.equal(result.outputs.a.value, 'override:7');
  } finally {
    registerExecutor('meta.constant', 1, original);
  }
});

test('the session cache never replays an older output version downstream', async () => {
  registerNode(
    {
      name: 'test.versioned_source',
      version: 1,
      category: 'Custom',
      description: 'Emit the tag parameter',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'tag' }],
      params: [{ name: 'tag', type: 'String', required: true, default: 'a', description: 'cache tag' }],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    (context) => ({ value: context.params.tag }),
  );
  registerNode(
    {
      name: 'test.versioned_sink',
      version: 1,
      category: 'Custom',
      description: 'Copy the upstream value',
      inputs: [{ name: 'value', type: 'JSON', optional: false, description: 'in' }],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'out' }],
      params: [],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    (context) => ({ value: context.inputs.value }),
  );
  const workflow = (tag) =>
    baseWorkflow({
      id: 'wf_version_replay',
      nodes: [
        { id: 's0', kind: 'test.versioned_source', params: { tag }, position: null },
        { id: 't0', kind: 'test.versioned_sink', params: {}, position: null },
      ],
      edges: [{ id: 'e0', from: { node: 's0', port: 'value' }, to: { node: 't0', port: 'value' } }],
    });
  const engine = createEngine({ backend: 'inline' });
  const first = await engine.run(workflow('a'));
  const second = await engine.run(workflow('b'));
  const third = await engine.run(workflow('a'));
  assert.equal(first.outputs.t0.value, 'a');
  assert.equal(second.outputs.t0.value, 'b');
  // `a` is cached, but its version is older than the current one: replaying
  // it would tell the downstream node to reuse `b`.
  assert.equal(third.outputs.t0.value, 'a');
});

test('RunResult outputs, versions and ports are in deterministic topological order', async () => {
  registerNode(
    {
      name: 'test.ordering_probe',
      version: 1,
      category: 'Custom',
      description: 'Finish after the configured delay',
      inputs: [],
      outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'node id' }],
      params: [{ name: 'delay', type: 'Number', required: true, default: 0, description: 'delay ms' }],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    async (context) => {
      if (context.params.delay > 0) {
        await new Promise((resolve) => setTimeout(resolve, context.params.delay));
      }
      return { value: context.node.id };
    },
  );
  const workflow = baseWorkflow({
    id: 'wf_ordering',
    nodes: [
      { id: 'a', kind: 'test.ordering_probe', params: { delay: 40 }, position: null },
      { id: 'b', kind: 'test.ordering_probe', params: { delay: 0 }, position: null },
    ],
  });
  const result = await runWorkflow(workflow, {}, { backend: 'inline', max_workers: 2 });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  // `b` finishes first, but the public result follows the topological
  // order (a, b), never completion order.
  assert.deepEqual(Object.keys(result.outputs), ['a', 'b']);
  assert.deepEqual(Object.keys(result.outputVersions), ['a', 'b']);
  assert.deepEqual(result.ports.map((item) => item.nodeId), ['a', 'b']);
});

test('user-controlled parameter and port names such as __proto__ stay ordinary keys', async () => {
  registerNode(
    {
      name: 'test.proto_keys',
      version: 1,
      category: 'Custom',
      description: 'Echo a __proto__ parameter through a __proto__ port',
      inputs: [],
      outputs: [{ name: '__proto__', type: 'JSON', optional: false, description: 'proto port' }],
      params: [{ name: '__proto__', type: 'JSON', required: true, default: null, description: 'proto param' }],
      work_budget: { kind: 'Unbounded' },
      cancellation: { kind: 'Unsupported', reason: 'trivial' },
      docs_link: 'test',
    },
    (context) => ({ ['__proto__']: context.params['__proto__'] }),
  );
  const workflow = baseWorkflow({
    id: 'wf_proto_keys',
    // JSON.parse creates an own __proto__ data property, unlike an object
    // literal, which would set the prototype.
    nodes: [
      { id: 'p0', kind: 'test.proto_keys', params: JSON.parse('{"__proto__": 5}'), position: null },
    ],
  });
  const result = await runWorkflow(workflow, {}, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  assert.equal(Object.getPrototypeOf(result.outputs.p0), null);
  assert.equal(Object.prototype.hasOwnProperty.call(result.outputs.p0, '__proto__'), true);
  assert.equal(result.outputs.p0['__proto__'], 5);
  assert.equal(result.ports[0].port, '__proto__');
  assert.equal(result.ports[0].version, 'v1');
  assert.equal(result.outputVersions.p0['__proto__'], 'v1');
});

test('worker_timeout_ms is configurable and 0 disables the worker watchdog', async () => {
  const workflow = baseWorkflow({
    id: 'wf_worker_timeout',
    nodes: [{ id: 'c0', kind: 'meta.constant', params: { value: 1 }, position: null }],
  });
  // One millisecond is far below worker startup, so the first job times out.
  const timedOut = await runWorkflow(workflow, {}, { backend: 'worker_threads', worker_timeout_ms: 1 });
  assert.equal(timedOut.status, 'error');
  assert.ok(timedOut.errors.some((entry) => entry.code === 'WORKER_FAILED'), JSON.stringify(timedOut.errors));
  const noTimeout = await runWorkflow(workflow, {}, { backend: 'worker_threads', worker_timeout_ms: 0 });
  assert.equal(noTimeout.status, 'ok', JSON.stringify(noTimeout.errors));
  assert.throws(() => createEngine({ worker_timeout_ms: -1 }), /worker_timeout_ms/);
});

test('unknown settings keys are rejected, including __proto__, without polluting prototypes', () => {
  assert.throws(
    () => createEngine(JSON.parse('{"__proto__": {"polluted": true}}')),
    /unknown setting __proto__/,
  );
  assert.equal({}.polluted, undefined);
  assert.throws(() => createEngine({ max_worker: 1 }), /unknown setting max_worker/);
  assert.equal(createEngine({ max_workers: 1 }).settings.max_workers, 1);
  assert.equal(Object.getPrototypeOf(createEngine().settings), null);
});

test('settings callbacks and the abort signal are type-checked', () => {
  for (const settings of [
    { signal: 'stop' },
    { signal: { aborted: false } },
    { clock: 5 },
    { onLog: 'log' },
  ]) {
    assert.throws(() => createEngine(settings), /engine settings/, JSON.stringify(settings));
  }
  const controller = new AbortController();
  assert.equal(createEngine({ signal: controller.signal }).settings.backend, 'auto');
  assert.equal(createEngine({ clock: () => 0, onLog: () => {} }).settings.seed, 42);
});
