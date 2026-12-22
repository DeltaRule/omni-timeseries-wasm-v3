import test from 'node:test';
import assert from 'node:assert/strict';
import {
  migrateWorkflow,
  validateWorkflow,
  workflowToJsonText,
  topologicalOrder,
} from '../src/schema.js';
import { WorkflowError } from '../src/errors.js';
import { baseWorkflow } from './helpers.js';

function constantWorkflow(overrides = {}) {
  return baseWorkflow({
    id: 'wf_constant',
    name: 'constant',
    nodes: [
      { id: 'c0', kind: 'meta.constant', params: { value: { hello: 'world' } }, position: null },
      { id: 'o0', kind: 'output.download', params: { filename: 'out.json' }, position: null },
    ],
    edges: [{ id: 'e0', from: { node: 'c0', port: 'value' }, to: { node: 'o0', port: 'json' } }],
    ...overrides,
  });
}

test('v1 workflows parse, validate and round-trip canonically', () => {
  const workflow = migrateWorkflow(constantWorkflow());
  assert.equal(workflow.schema_version, 1);
  assert.equal(workflow.raw_input.id, 'raw0');
  assert.deepEqual(topologicalOrder(workflow), ['c0', 'o0']);
  const text = workflowToJsonText(workflow);
  assert.equal(workflowToJsonText(migrateWorkflow(text)), text);
  assert.deepEqual(validateWorkflow(text), { valid: true, errors: [], workflow });
});

test('legacy v0 documents migrate without dropping fields', () => {
  const v0 = {
    schema_version: 0,
    id: 'wf_legacy',
    name: 'legacy',
    input: { id: 'raw0', name: 'in.csv', media_type: 'text/csv', path: null, sha256: null },
    nodes: [
      { id: 'c0', type: 'meta.constant', params: { value: 1 } },
      { id: 'o0', type: 'output.download', params: { filename: 'out.json' } },
    ],
    edges: [{ id: 'e0', from_node: 'c0', from_port: 'value', to_node: 'o0', to_port: 'json' }],
  };
  const workflow = migrateWorkflow(v0);
  assert.equal(workflow.schema_version, 1);
  assert.equal(workflow.nodes[0].kind, 'meta.constant');
  assert.deepEqual(workflow.edges[0].from, { node: 'c0', port: 'value' });
  assert.equal(workflow.seed, 0);
  assert.equal(workflow.raw_input.id, 'raw0');
  assert.equal(validateWorkflow(workflow).valid, true);
});

test('missing and newer schema versions are rejected with the documented code', () => {
  for (const version of [undefined, 2, -1]) {
    const value = { ...constantWorkflow(), schema_version: version };
    if (version === undefined) delete value.schema_version;
    assert.throws(
      () => migrateWorkflow(value),
      (error) => error instanceof WorkflowError && error.code === 'UNSUPPORTED_SCHEMA_VERSION',
    );
  }
});

test('u64 seeds above 2^53 are accepted, out-of-range seeds are rejected', () => {
  const aboveSafe = 2 ** 63;
  assert.equal(migrateWorkflow({ ...constantWorkflow(), seed: aboveSafe }).seed, aboveSafe);
  assert.equal(migrateWorkflow({ ...constantWorkflow(), seed: 2n ** 63n }).seed, aboveSafe);
  for (const seed of [-1, 2 ** 64, 1.5]) {
    assert.throws(
      () => migrateWorkflow({ ...constantWorkflow(), seed }),
      (error) => error.code === 'INVALID_SCHEMA',
    );
  }
});

test('unknown fields are rejected rather than silently dropped', () => {
  assert.throws(
    () => migrateWorkflow({ ...constantWorkflow(), extra: true }),
    (error) => error.code === 'INVALID_SCHEMA' && /extra/.test(error.message),
  );
});

test('graph validation reports unknown nodes, bad ports, duplicates and cycles', () => {
  const unknown = constantWorkflow();
  unknown.nodes[0].kind = 'does.not.exist';
  assert.equal(validateWorkflow(unknown).errors[0].code, 'UNKNOWN_NODE_TYPE');
  assert.match(validateWorkflow(unknown).errors[0].message, /unknown node type/);

  const mismatch = constantWorkflow();
  mismatch.edges[0].to = { node: 'o0', port: 'json' };
  mismatch.nodes[1].params = { filename: 'x' };
  // JSON -> JSON is valid; connect the JSON constant into a typed series instead.
  mismatch.nodes.push({ id: 'd0', kind: 'transform.difference', params: { order: 1 }, position: null });
  mismatch.edges.push({ id: 'e1', from: { node: 'c0', port: 'value' }, to: { node: 'd0', port: 'series' } });
  assert.equal(validateWorkflow(mismatch).errors[0].code, 'PORT_TYPE_MISMATCH');

  const duplicate = constantWorkflow();
  duplicate.nodes.push({ ...duplicate.nodes[0] });
  assert.equal(validateWorkflow(duplicate).errors[0].code, 'DUPLICATE_NODE_ID');

  const cycle = baseWorkflow({
    nodes: [
      { id: 'd0', kind: 'transform.difference', params: { order: 1 }, position: null },
      { id: 'd1', kind: 'transform.difference', params: { order: 1 }, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'd0', port: 'series' }, to: { node: 'd1', port: 'series' } },
      { id: 'e1', from: { node: 'd1', port: 'series' }, to: { node: 'd0', port: 'series' } },
    ],
  });
  assert.equal(validateWorkflow(cycle).errors[0].code, 'CYCLE_DETECTED');
});

test('invalid parameters are rejected at validation time', () => {
  const workflow = constantWorkflow();
  workflow.nodes[0].params.bogus = 1;
  assert.equal(validateWorkflow(workflow).errors[0].code, 'UNKNOWN_PARAM');
  const missing = baseWorkflow({
    nodes: [{ id: 'd0', kind: 'transform.rolling_mean', params: {}, position: null }],
  });
  assert.equal(validateWorkflow(missing).errors[0].code, 'MISSING_PARAM');
});
