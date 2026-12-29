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
  assert.deepEqual(validateWorkflow(text), { valid: true, errors: [], warnings: [], workflow });
});

test('the foundation golden workflow JSON round-trips byte-for-byte', () => {
  // src/workflow/schema.rs::GOLDEN_WORKFLOW_JSON
  const golden =
    '{"created_at_ms":1700000000000,"edges":[{"from":{"node":"n_input","port":"series"},"id":"e0","to":{"node":"n_diff","port":"series"}},{"from":{"node":"n_diff","port":"series"},"id":"e1","to":{"node":"n_out","port":"table"}}],"id":"wf_example","metadata":{"author":"engine"},"name":"example","nodes":[{"id":"n_input","kind":"input.timeseries","params":{},"position":null},{"id":"n_diff","kind":"transform.difference","params":{"order":1},"position":null},{"id":"n_out","kind":"output.table","params":{},"position":null}],"outputs":[{"name":"result","node":"n_diff","port":"series"}],"raw_input":{"id":"raw0","media_type":"text/csv","name":"sales.csv","path":"inputs/sales.csv","sha256":"abababababababababababababababababababababababababababababababab"},"schema_version":1,"seed":42}';
  const workflow = migrateWorkflow(golden);
  assert.equal(workflowToJsonText(workflow), golden);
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

test('u64 seeds above 2^53 stay exact as bigint, out-of-range seeds are rejected', () => {
  const aboveSafe = 2 ** 63;
  assert.equal(migrateWorkflow({ ...constantWorkflow(), seed: aboveSafe }).seed, 2n ** 63n);
  assert.equal(migrateWorkflow({ ...constantWorkflow(), seed: 2n ** 63n }).seed, 2n ** 63n);
  // u64::MAX survives a canonical text round-trip without rounding.
  const max = migrateWorkflow({ ...constantWorkflow(), seed: 2n ** 64n - 1n });
  assert.equal(max.seed, 2n ** 64n - 1n);
  const text = workflowToJsonText(max);
  assert.match(text, /"seed":18446744073709551615/);
  assert.equal(migrateWorkflow(text).seed, 2n ** 64n - 1n);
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
  const cycleReport = validateWorkflow(cycle);
  assert.equal(cycleReport.errors[0].code, 'CYCLE_DETECTED');
  // ValidationError.path is a document path; the cycle path is in the message.
  assert.equal(cycleReport.errors[0].path, '$');
  assert.match(cycleReport.errors[0].message, /d0 -> d1 -> d0/);
});

test('a cycle path contains only the cycle, not downstream nodes', () => {
  const workflow = baseWorkflow({
    nodes: [
      { id: 'a', kind: 'transform.difference', params: { order: 1 }, position: null },
      { id: 'b', kind: 'transform.difference', params: { order: 1 }, position: null },
      { id: 'c', kind: 'transform.difference', params: { order: 1 }, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'a', port: 'series' }, to: { node: 'b', port: 'series' } },
      { id: 'e1', from: { node: 'b', port: 'series' }, to: { node: 'a', port: 'series' } },
      { id: 'e2', from: { node: 'b', port: 'series' }, to: { node: 'c', port: 'series' } },
    ],
  });
  const report = validateWorkflow(workflow);
  assert.equal(report.errors[0].code, 'CYCLE_DETECTED');
  assert.match(report.errors[0].message, /cycle: a -> b -> a$/);
  // The structured detail matches the message and the Rust find_cycle.
  assert.throws(
    () => topologicalOrder(migrateWorkflow(workflow)),
    (error) => {
      assert.equal(error.code, 'CYCLE_DETECTED');
      assert.equal(error.path, '$');
      assert.deepEqual(error.details.cycle, ['a', 'b', 'a']);
      return true;
    },
  );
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

test('unrepresentable JSON parameter values fail validation with a path', () => {
  for (const value of [2n ** 100n, '\ud800']) {
    const workflow = constantWorkflow();
    workflow.nodes[0].params.value = value;
    const report = validateWorkflow(workflow);
    assert.equal(report.valid, false);
    assert.equal(report.errors[0].code, 'JSON_TYPE');
    assert.equal(report.errors[0].path, '$.nodes[0].params.value');
  }
});

test('metadata keys such as __proto__ survive parsing and canonical round-trip', () => {
  const workflow = migrateWorkflow(
    baseWorkflow({
      // JSON.parse creates an own __proto__ data property.
      metadata: JSON.parse('{"__proto__":"p","constructor":"c"}'),
    }),
  );
  assert.equal(Object.getPrototypeOf(workflow.metadata), null);
  assert.equal(workflow.metadata['__proto__'], 'p');
  assert.equal(workflow.metadata.constructor, 'c');
  const text = workflowToJsonText(workflow);
  assert.match(text, /"__proto__":"p"/);
  const again = migrateWorkflow(text);
  assert.equal(again.metadata['__proto__'], 'p');
  assert.equal(again.metadata.constructor, 'c');
});

test('dynamic merge input port names are validated (invalid suffix rejected)', () => {
  const workflow = baseWorkflow({
    nodes: [
      { id: 'a', kind: 'input.timeseries', params: {}, position: null },
      { id: 'b', kind: 'input.timeseries', params: {}, position: null },
      { id: 'm', kind: 'transform.merge', params: { mode: 'join' }, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'a', port: 'series' }, to: { node: 'm', port: 'in_0' } },
      { id: 'e1', from: { node: 'b', port: 'series' }, to: { node: 'm', port: 'in_foo' } },
    ],
  });
  const report = validateWorkflow(workflow);
  assert.equal(report.valid, false);
  assert.equal(report.errors[0].code, 'UNKNOWN_PORT');
});

test('dynamic fold output port names are validated', () => {
  const workflow = baseWorkflow({
    nodes: [
      { id: 'a', kind: 'input.timeseries', params: {}, position: null },
      { id: 's', kind: 'transform.temporal_split', params: { mode: 'kfold', folds: 2 }, position: null },
      { id: 'o', kind: 'output.dataset', params: {}, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'a', port: 'series' }, to: { node: 's', port: 'data' } },
      { id: 'e1', from: { node: 's', port: 'fold_bad_train' }, to: { node: 'o', port: 'dataset' } },
    ],
  });
  const report = validateWorkflow(workflow);
  assert.equal(report.valid, false);
  assert.equal(report.errors[0].code, 'UNKNOWN_PORT');
});

test('stale dynamic ports are rejected when params no longer expose them (split/group/temporal)', () => {
  // split_columns: out:col:humidity is stale when valueColumns only selects temp
  const split = baseWorkflow({
    nodes: [
      { id: 'a', kind: 'input.timeseries', params: {}, position: null },
      { id: 's', kind: 'transform.split_columns', params: { valueColumns: ['temp'] }, position: null },
      { id: 'o', kind: 'output.dataset', params: {}, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'a', port: 'series' }, to: { node: 's', port: 'data' } },
      { id: 'e1', from: { node: 's', port: 'out:col:humidity' }, to: { node: 'o', port: 'dataset' } },
    ],
  });
  const splitReport = validateWorkflow(split);
  assert.equal(splitReport.valid, false);
  assert.equal(splitReport.errors[0].code, 'UNKNOWN_PORT');

  // group_by_key: stale selected key output is rejected
  const group = baseWorkflow({
    nodes: [
      { id: 'a', kind: 'input.timeseries', params: {}, position: null },
      { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region'], selectedKeys: ['US'] }, position: null },
      { id: 'o', kind: 'output.dataset', params: {}, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'a', port: 'series' }, to: { node: 'g', port: 'data' } },
      { id: 'e1', from: { node: 'g', port: 'out:series:region%3DEU' }, to: { node: 'o', port: 'dataset' } },
    ],
  });
  const groupReport = validateWorkflow(group);
  assert.equal(groupReport.valid, false);
  assert.equal(groupReport.errors[0].code, 'UNKNOWN_PORT');

  // temporal_split: fold ports invalid when mode/folds do not expose them
  const temporal = baseWorkflow({
    nodes: [
      { id: 'a', kind: 'input.timeseries', params: {}, position: null },
      { id: 't', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8 }, position: null },
      { id: 'o', kind: 'output.dataset', params: {}, position: null },
    ],
    edges: [
      { id: 'e0', from: { node: 'a', port: 'series' }, to: { node: 't', port: 'data' } },
      { id: 'e1', from: { node: 't', port: 'fold_0_train' }, to: { node: 'o', port: 'dataset' } },
    ],
  });
  const temporalReport = validateWorkflow(temporal);
  assert.equal(temporalReport.valid, false);
  assert.equal(temporalReport.errors[0].code, 'UNKNOWN_PORT');
});
