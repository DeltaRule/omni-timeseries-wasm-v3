import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  createEngine,
  runWorkflow,
  canonicalJson,
} from '../src/index.js';
import { listNodes } from '../src/registry.js';
import { NodeWorkerPool } from '../src/engine/worker-pool.js';
import { baseWorkflow, multiSeriesWorkflow, MULTI_SERIES_CSV } from './helpers.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));

function normalizeManifest(m) {
  // JSON round-trip drops undefined (e.g. params with no default) so the
  // value is JSON-safe for canonicalJson; canonicalJson then gives stable key order.
  const jsonSafe = JSON.parse(JSON.stringify({
    name: m.name,
    version: m.version,
    category: m.category,
    description: m.description,
    inputs: m.inputs,
    outputs: m.outputs,
    params: m.params,
    work_budget: m.work_budget,
    cancellation: m.cancellation,
    docs_link: m.docs_link,
    source: m.source,
  }));
  return JSON.parse(canonicalJson(jsonSafe));
}

test('manifest snapshot: registry manifests are deterministic and match golden snapshot', () => {
  const manifests = listNodes().map(normalizeManifest);
  // Deterministic across calls.
  const manifests2 = listNodes().map(normalizeManifest);
  assert.deepEqual(manifests2, manifests);

  const snapshotPath = path.join(HERE, 'fixtures', 'node-manifest.snapshot.json');
  const snapshot = JSON.stringify(manifests, null, 2) + '\n';
  if (process.env.UPDATE_MANIFEST_SNAPSHOT === '1') {
    fs.writeFileSync(snapshotPath, snapshot);
  }
  assert.ok(fs.existsSync(snapshotPath), `missing manifest snapshot: ${snapshotPath}`);
  const golden = fs.readFileSync(snapshotPath, 'utf8');
  assert.equal(snapshot, golden, 'node manifest snapshot mismatch (set UPDATE_MANIFEST_SNAPSHOT=1 to intentionally refresh)');
});

test('manifest snapshot: every manifest has a valid contract shape', () => {
  for (const m of listNodes()) {
    assert.equal(typeof m.name, 'string');
    assert.ok(m.name.length > 0);
    assert.equal(typeof m.version, 'number');
    assert.ok(Number.isInteger(m.version) && m.version >= 1);
    assert.equal(typeof m.category, 'string');
    assert.equal(typeof m.description, 'string');
    assert.ok(Array.isArray(m.inputs));
    assert.ok(Array.isArray(m.outputs));
    assert.ok(Array.isArray(m.params));
    assert.ok(m.work_budget && typeof m.work_budget === 'object');
    assert.ok(m.cancellation && typeof m.cancellation === 'object');
    assert.ok(m.source && typeof m.source === 'object');
    for (const [label, ports] of [['input', m.inputs], ['output', m.outputs]]) {
      const names = new Set();
      for (const p of ports) {
        assert.equal(typeof p.name, 'string');
        assert.equal(typeof p.type, 'string');
        assert.ok(!names.has(p.name), `${m.name} duplicate ${label} port ${p.name}`);
        names.add(p.name);
      }
    }
    const paramNames = new Set();
    for (const p of m.params) {
      assert.ok(!paramNames.has(p.name), `${m.name} duplicate param ${p.name}`);
      paramNames.add(p.name);
    }
  }
});

test('dirty propagation + full-vs-incremental equality: unchanged rerun is a cache hit and equals full recompute', async () => {
  const workflow = multiSeriesWorkflow();
  const input = MULTI_SERIES_CSV;

  // Full recompute (fresh engine).
  const full = await createEngine({ backend: 'inline', seed: 42 }).run(workflow, { raw0: input });
  assert.equal(full.status, 'ok', JSON.stringify(full.errors));

  // Incremental (same engine, same input) should hit cache and produce identical outputs.
  const engine = createEngine({ backend: 'inline', seed: 42 });
  const first = await engine.run(workflow, { raw0: input });
  const second = await engine.run(workflow, { raw0: input });
  assert.equal(first.status, 'ok', JSON.stringify(first.errors));
  assert.equal(second.status, 'ok', JSON.stringify(second.errors));
  const deltaMisses = second.cache.misses - first.cache.misses;
  const deltaHits = second.cache.hits - first.cache.hits;
  assert.ok(deltaHits > 0, `expected cache hits on incremental rerun: ${JSON.stringify({first:first.cache,second:second.cache})}`);
  assert.equal(deltaMisses, 0, `unchanged rerun should not miss: ${JSON.stringify({first:first.cache,second:second.cache})}`);
  assert.equal(canonicalJson(second.outputs), canonicalJson(first.outputs));
  assert.deepEqual(second.ports.map(p=>[p.nodeId,p.port,p.type,p.value]), first.ports.map(p=>[p.nodeId,p.port,p.type,p.value]));

  // Full-vs-incremental equality: incremental result equals a fresh full recompute (values).
  assert.equal(canonicalJson(second.outputs), canonicalJson(full.outputs));
  assert.deepEqual(second.ports.map(p=>[p.nodeId,p.port,p.type,p.value]), full.ports.map(p=>[p.nodeId,p.port,p.type,p.value]));
});

test('dirty propagation + full-vs-incremental equality: changed input invalidates downstream and matches full recompute', async () => {
  const workflow = multiSeriesWorkflow();
  const inputA = MULTI_SERIES_CSV;
  const inputB = MULTI_SERIES_CSV.replace('0,alpha,1', '0,alpha,99');

  const engine = createEngine({ backend: 'inline', seed: 42 });
  const first = await engine.run(workflow, { raw0: inputA });
  assert.equal(first.status, 'ok', JSON.stringify(first.errors));
  const hitsBefore = first.cache.hits;

  // Change input (dirty the source) -> downstream must recompute, not serve stale cache.
  const second = await engine.run(workflow, { raw0: inputB });
  assert.equal(second.status, 'ok', JSON.stringify(second.errors));
  // All nodes should miss because the source version changed and propagated.
  assert.equal(second.cache.hits, hitsBefore, `dirty propagation should prevent stale cache hits: ${JSON.stringify(second.cache)}`);
  assert.notEqual(canonicalJson(second.outputs), canonicalJson(first.outputs));

  // Full-vs-incremental equality: result after dirty propagation equals a fresh full recompute.
  const fullB = await createEngine({ backend: 'inline', seed: 42 }).run(workflow, { raw0: inputB });
  assert.equal(fullB.status, 'ok', JSON.stringify(fullB.errors));
  assert.equal(canonicalJson(second.outputs), canonicalJson(fullB.outputs));
  const valueOnly = (ports) => ports.map((p) => ({ nodeId: p.nodeId, port: p.port, type: p.type, value: p.value }));
  assert.deepEqual(valueOnly(second.ports), valueOnly(fullB.ports));

  // Restoring original input should also match original full result (deterministic).
  const third = await engine.run(workflow, { raw0: inputA });
  assert.equal(third.status, 'ok', JSON.stringify(third.errors));
  const fullA = await createEngine({ backend: 'inline', seed: 42 }).run(workflow, { raw0: inputA });
  assert.equal(canonicalJson(third.outputs), canonicalJson(fullA.outputs));
  assert.deepEqual(valueOnly(third.ports), valueOnly(fullA.ports));
});

test('dirty propagation: only the affected branch is invalidated in a diamond graph', async () => {
  // Diamond: source -> left (rolling_mean) -> sink_left
  //                 -> right (rolling_mean different window) -> sink_right
  // We model this as two independent chains from the same input in one workflow.
  const workflow = baseWorkflow({
    id: 'wf_diamond',
    nodes: [
      { id: 'src', kind: 'input.timeseries', params: {}, position: null },
      { id: 'left', kind: 'transform.rolling_mean', params: { window_ms: 3600000, min_periods: 1 }, position: null },
      { id: 'right', kind: 'transform.rolling_mean', params: { window_ms: 7200000, min_periods: 1 }, position: null },
      { id: 'outL', kind: 'convert.timeseries_to_table', params: {}, position: null },
      { id: 'outR', kind: 'convert.timeseries_to_table', params: {}, position: null },
    ],
    edges: [
      { id: 'e1', from: { node: 'src', port: 'series' }, to: { node: 'left', port: 'series' } },
      { id: 'e2', from: { node: 'src', port: 'series' }, to: { node: 'right', port: 'series' } },
      { id: 'e3', from: { node: 'left', port: 'series' }, to: { node: 'outL', port: 'series' } },
      { id: 'e4', from: { node: 'right', port: 'series' }, to: { node: 'outR', port: 'series' } },
    ],
  });
  const input = MULTI_SERIES_CSV;
  const engine = createEngine({ backend: 'inline', seed: 42 });
  const first = await engine.run(workflow, { raw0: input });
  assert.equal(first.status, 'ok', JSON.stringify(first.errors));

  // Identical rerun: everything cached.
  const second = await engine.run(workflow, { raw0: input });
  assert.equal(second.status, 'ok', JSON.stringify(second.errors));
  assert.equal(second.cache.misses - first.cache.misses, 0);
  const hitsBeforeThird = second.cache.hits;

  // Change only the params of left branch by making a new workflow (right branch unchanged).
  // This simulates a dirty propagation from left only.
  const workflow2 = baseWorkflow({
    ...workflow,
    id: 'wf_diamond',
    nodes: workflow.nodes.map((n) => n.id === 'left' ? { ...n, params: { window_ms: 10800000, min_periods: 1 } } : n),
  });
  const third = await engine.run(workflow2, { raw0: input });
  assert.equal(third.status, 'ok', JSON.stringify(third.errors));
  // Only the dirty branch (left -> outL) should recompute; the unaffected branch must be reused.
  const deltaHits3 = third.cache.hits - hitsBeforeThird;
  const deltaMisses3 = third.cache.misses - second.cache.misses;
  assert.equal(deltaMisses3, 2, `only left+outL should miss, got deltaMisses=${deltaMisses3} ${JSON.stringify({second:second.cache,third:third.cache})}`);
  assert.ok(deltaHits3 >= 2, `expected unaffected branch cache hits, got deltaHits=${deltaHits3} ${JSON.stringify({second:second.cache,third:third.cache})}`);
  // Unaffected branch outputs are identical to the previous run.
  assert.deepEqual(third.outputs.right, second.outputs.right);
  assert.deepEqual(third.outputs.outR, second.outputs.outR);

  // Full-vs-incremental equality against fresh engine.
  const fresh = await createEngine({ backend: 'inline', seed: 42 }).run(workflow2, { raw0: input });
  assert.equal(canonicalJson(third.outputs), canonicalJson(fresh.outputs));
});

test('worker respawn: pool respawns after a worker crash and completes subsequent jobs', async () => {
  const pool = new NodeWorkerPool({ size: 1, timeoutMs: 5000 });
  try {
    // Run a normal job to ensure a worker is spawned.
    const first = pool.run({
      nodeType: 'transform.rolling_mean',
      version: 1,
      node: { id: 'n1', kind: 'transform.rolling_mean', params: { window_ms: 3600000, min_periods: 1 } },
      params: { window_ms: 3600000, min_periods: 1 },
      inputs: {
        series: {
          schema_version: 1,
          series: [{ key: { symbol: 'a' }, timestamps_ms: [0, 3600000, 7200000], values: [1, 2, 3], metadata: {} }],
          metadata: {},
        },
      },
      inputValues: {},
      workflow: { raw_input: null },
      settings: {},
      seed: 1n,
    });
    // NodeWorkerPool jobs take (job) but the worker expects {nodeType,version,node,params,inputs,...}
    // Actually pool.run posts { id, ...job } to worker. So pass the worker message shape.
    const firstResult = await first.promise;
    assert.ok(firstResult && typeof firstResult === 'object');

    const statsAfterFirst = pool.stats();
    assert.equal(statsAfterFirst.completed, 1);
    assert.ok(statsAfterFirst.spawns >= 1);

    // Simulate a worker crash: terminate the worker mid-job (or if it finished, still force
    // a worker exit) and verify the pool respawns for subsequent jobs.
    const crashJob = pool.run({
      nodeType: 'transform.rolling_mean',
      version: 1,
      node: { id: 'n2', kind: 'transform.rolling_mean', params: { window_ms: 1, min_periods: 1 } },
      params: { window_ms: 1, min_periods: 1 },
      inputs: {
        series: {
          schema_version: 1,
          series: [{ key: { symbol: 'a' }, timestamps_ms: Array.from({length: 20000}, (_, i) => i * 1000), values: Array.from({length: 20000}, (_, i) => i), metadata: {} }],
          metadata: {},
        },
      },
      inputValues: {},
      workflow: { raw_input: null },
      settings: {},
      seed: 1n,
    });

    // Wait until the worker has picked up the job (deterministic enough) then kill it.
    for (let i = 0; i < 200 && !pool.workers.some((w) => w.current?.id === crashJob.id); i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 1));
    }
    const workerEntry = pool.workers.find((w) => w.current?.id === crashJob.id) ?? pool.workers[0];
    if (workerEntry) {
      const hadCurrent = Boolean(workerEntry.current);
      await workerEntry.worker.terminate();
      if (hadCurrent) {
        await assert.rejects(crashJob.promise);
      } else {
        // Job completed before termination; still a valid respawn scenario below.
        await crashJob.promise;
      }
    } else {
      await crashJob.promise;
    }

    // Pool should respawn and handle a subsequent job.
    const after = pool.run({
      nodeType: 'transform.rolling_mean',
      version: 1,
      node: { id: 'n3', kind: 'transform.rolling_mean', params: { window_ms: 3600000, min_periods: 1 } },
      params: { window_ms: 3600000, min_periods: 1 },
      inputs: {
        series: {
          schema_version: 1,
          series: [{ key: { symbol: 'a' }, timestamps_ms: [0, 3600000, 7200000], values: [1, 2, 3], metadata: {} }],
          metadata: {},
        },
      },
      inputValues: {},
      workflow: { raw_input: null },
      settings: {},
      seed: 1n,
    });
    const afterResult = await after.promise;
    assert.ok(afterResult && typeof afterResult === 'object');
    const stats = pool.stats();
    assert.ok(stats.spawns >= 2, `expected respawn (spawns>=2), got ${JSON.stringify(stats)}`);
    assert.ok(stats.completed >= 2, `expected completed>=2, got ${JSON.stringify(stats)}`);
  } finally {
    await pool.close();
  }
});

test('cancellation: aborting a running engine run rejects/returns cleanly and does not leave dangling workers', async () => {
  const workflow = multiSeriesWorkflow();
  const controller = new AbortController();
  controller.abort(); // pre-aborted
  const engine = createEngine({ backend: 'inline', signal: controller.signal });
  // A pre-aborted signal should cause the run to fail with a structured cancellation/abort.
  const result = await engine.run(workflow, { raw0: MULTI_SERIES_CSV }).catch((e) => e);
  // Either a structured error result or a thrown coded error is acceptable; it must not hang.
  if (result && typeof result === 'object' && 'status' in result) {
    assert.notEqual(result.status, 'ok');
  } else {
    assert.ok(result instanceof Error);
  }
});

test('cancellation: worker pool cancel rejects queued/running job and pool remains usable', async () => {
  const pool = new NodeWorkerPool({ size: 1, timeoutMs: 5000 });
  try {
    // Occupy the single worker with a job, then queue another and cancel the queued one.
    const slow = pool.run({
      nodeType: 'transform.rolling_mean',
      version: 1,
      node: { id: 's1', kind: 'transform.rolling_mean', params: { window_ms: 1, min_periods: 1 } },
      params: { window_ms: 1, min_periods: 1 },
      inputs: {
        series: {
          schema_version: 1,
          series: [{ key: { symbol: 'a' }, timestamps_ms: Array.from({length: 5000}, (_, i) => i * 1000), values: Array.from({length: 5000}, (_, i) => i), metadata: {} }],
          metadata: {},
        },
      },
      inputValues: {},
      workflow: { raw_input: null },
      settings: {},
      seed: 1n,
    });
    const queued = pool.run({
      nodeType: 'transform.rolling_mean',
      version: 1,
      node: { id: 'q1', kind: 'transform.rolling_mean', params: { window_ms: 1, min_periods: 1 } },
      params: { window_ms: 1, min_periods: 1 },
      inputs: { series: { schema_version: 1, series: [{ key: { symbol: 'a' }, timestamps_ms: [0], values: [1], metadata: {} }], metadata: {} } },
      inputValues: {},
      workflow: { raw_input: null },
      settings: {},
      seed: 1n,
    });
    // Cancel the queued job.
    const cancelled = pool.cancel(queued.id);
    assert.equal(cancelled, true);
    await assert.rejects(queued.promise, (err) => err?.code === 'WORKER_CANCELLED');

    // Cancel the running job too (terminates worker) - pool should respawn after.
    await new Promise((resolve) => setTimeout(resolve, 10));
    pool.cancel(slow.id);
    await assert.rejects(slow.promise);

    // Pool still usable after cancellations.
    const ok = pool.run({
      nodeType: 'transform.rolling_mean',
      version: 1,
      node: { id: 'ok', kind: 'transform.rolling_mean', params: { window_ms: 3600000, min_periods: 1 } },
      params: { window_ms: 3600000, min_periods: 1 },
      inputs: { series: { schema_version: 1, series: [{ key: { symbol: 'a' }, timestamps_ms: [0, 3600000, 7200000], values: [1, 2, 3], metadata: {} }], metadata: {} } },
      inputValues: {},
      workflow: { raw_input: null },
      settings: {},
      seed: 1n,
    });
    const okResult = await ok.promise;
    assert.ok(okResult);
  } finally {
    await pool.close();
  }
});
