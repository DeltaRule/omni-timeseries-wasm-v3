import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createEngine,
  runWorkflow,
  validateWorkflow,
  migrateWorkflow,
  listNodes,
  getNodeManifest,
  registerNode,
} from '../src/index.js';
import { baseWorkflow, multiSeriesWorkflow, MULTI_SERIES_CSV } from './helpers.js';

test('programmatic API: validateWorkflow / migrateWorkflow / load-shaped run', async () => {
  const workflow = multiSeriesWorkflow();
  const validation = validateWorkflow(workflow);
  assert.equal(validation.valid, true);
  assert.deepEqual(validation.errors, []);
  assert.equal(validation.workflow.schema_version, 1);

  // v0 migration path.
  const v0 = {
    ...workflow,
    schema_version: 0,
    nodes: workflow.nodes.map((n) => ({ ...n, kind: undefined, type: n.kind })),
  };
  const migrated = migrateWorkflow(v0);
  assert.equal(migrated.schema_version, 1);
  assert.equal(migrated.nodes[0].kind, 'input.timeseries');
});

test('programmatic API: listNodes/getNodeManifest and runWorkflow', async () => {
  const manifests = listNodes({ category: 'Transform' });
  assert.ok(manifests.length > 0);
  assert.ok(manifests.every((m) => m.category === 'Transform'));

  const manifest = getNodeManifest('transform.rolling_mean');
  assert.equal(manifest.name, 'transform.rolling_mean');
  assert.equal(manifest.version, 1);

  const engine = createEngine({ backend: 'inline' });
  const result = await engine.run(multiSeriesWorkflow(), { raw0: MULTI_SERIES_CSV });
  assert.equal(result.status, 'ok');

  const convenience = await runWorkflow(multiSeriesWorkflow(), { raw0: MULTI_SERIES_CSV }, { backend: 'inline' });
  assert.equal(convenience.status, 'ok');
});

test('programmatic API: custom node registration and validation', async () => {
  const manifest = {
    name: 'custom.api.scale',
    version: 1,
    category: 'Custom',
    description: 'Scale a numeric JSON value',
    inputs: [{ name: 'value', type: 'JSON', optional: false, description: 'input value' }],
    outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'scaled value' }],
    params: [{ name: 'factor', type: 'Number', required: true, default: 1, description: 'factor' }],
    work_budget: { kind: 'Unbounded' },
    cancellation: { kind: 'Unsupported', reason: 'trivial' },
    docs_link: 'README.md',
    source: { kind: 'Custom' },
  };

  // invalid manifest is rejected
  assert.throws(
    () => registerNode({ ...manifest, name: 'bad name' }, (ctx) => ({ value: ctx.inputs.value })),
    (error) => error.code === 'CUSTOM_NODE_INVALID',
  );
  // invalid executor is rejected
  assert.throws(
    () => registerNode(manifest, null),
    (error) => error.code === 'CUSTOM_NODE_INVALID',
  );

  registerNode(manifest, (ctx) => ({ value: ctx.inputs.value * ctx.params.factor }));

  const workflow = baseWorkflow({
    id: 'wf_api_custom',
    nodes: [
      { id: 'c0', kind: 'meta.constant', params: { value: 3 }, position: null },
      { id: 's0', kind: 'custom.api.scale', params: { factor: 4 }, position: null },
    ],
    edges: [{ id: 'e0', from: { node: 'c0', port: 'value' }, to: { node: 's0', port: 'value' } }],
  });

  const result = await runWorkflow(workflow, {}, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  assert.equal(result.outputs.s0.value, 12);

  // validation surfaces unknown param
  const bad = validateWorkflow(baseWorkflow({
    id: 'wf_bad',
    nodes: [{ id: 's0', kind: 'custom.api.scale', params: { factor: 2, extra: true }, position: null }],
  }));
  assert.equal(bad.valid, false);
  assert.equal(bad.errors[0].code, 'UNKNOWN_PARAM');
});
