import test from 'node:test';
import assert from 'node:assert/strict';
import {
  listNodes,
  getNodeManifest,
  registerNode,
  getExecutor,
  effectiveParams,
} from '../src/registry.js';

test('the registry lists the curated catalogue with filters', () => {
  const all = listNodes();
  const curated = all.filter((n) => n.source?.kind === 'Curated');
  const raw = all.filter((n) => n.source?.kind === 'RawWasm');
  assert.equal(curated.length, 40);
  assert.equal(raw.length, 91, 'raw WASM nodes are generated into the registry');
  assert.equal(all.length, curated.length + raw.length);
  // New core data/date/cleaning/feature nodes
  for (const name of [
    'input.table','transform.add_dates','clean.remove_nans','feature.select',
    'transform.select_rename_role','transform.sort_dedupe','transform.filter_rows',
    'transform.resample','transform.normalize','transform.rolling_lag',
  ]) {
    assert.ok(getNodeManifest(name), name);
  }
  // Structural nodes
  for (const name of [
    'transform.split_columns','transform.group_by_key','transform.temporal_split','transform.merge',
  ]) {
    assert.ok(getNodeManifest(name), name);
  }
  assert.ok(listNodes({ category: 'Transform' }).every((item) => item.category === 'Transform'));
  const rolling = listNodes({ search: 'rolling mean' });
  // Includes curated transform + any raw WASM exports whose names/descriptions match.
  const rollingNames = rolling.map((item) => item.name);
  assert.ok(rollingNames.includes('transform.rolling_mean'));
  assert.ok(rollingNames.every((name) => name.toLowerCase().includes('rolling') || name.includes('transform.rolling_mean')));
  assert.equal(listNodes({ category: 'nope' }).length, 0);
});

test('getNodeManifest returns the highest version by default', () => {
  const manifest = getNodeManifest('input.timeseries');
  assert.equal(manifest.name, 'input.timeseries');
  assert.equal(manifest.version, 1);
  assert.equal(getNodeManifest('input.timeseries', 1), manifest);
  assert.equal(getNodeManifest('input.timeseries', 99), undefined);
  assert.equal(getNodeManifest('missing.node'), undefined);
});

test('effectiveParams applies defaults and validates values', () => {
  const rolling = getNodeManifest('transform.rolling_mean');
  assert.throws(() => effectiveParams(rolling, {}, 'n1'), (error) => error.code === 'MISSING_PARAM');
  const effective = effectiveParams(rolling, { window_ms: 1000 }, 'n1');
  assert.equal(effective.min_periods, 1);
  assert.throws(() => effectiveParams(rolling, { window_ms: 1000, nope: 1 }, 'n1'), (error) => error.code === 'UNKNOWN_PARAM');
  assert.throws(() => effectiveParams(rolling, { window_ms: 'wide' }, 'n1'), (error) => error.code === 'INVALID_PARAM');
  assert.throws(() => effectiveParams(getNodeManifest('transform.sort'), { direction: 'sideways' }, 'n1'), (error) => error.code === 'INVALID_PARAM');
});

test('registerNode validates manifests and executors', () => {
  const manifest = {
    name: 'test.double',
    version: 1,
    category: 'Custom',
    description: 'Double a number',
    inputs: [{ name: 'value', type: 'Number', optional: false, description: 'in' }],
    outputs: [{ name: 'value', type: 'Number', optional: false, description: 'out' }],
    params: [],
    work_budget: { kind: 'Unbounded' },
    cancellation: { kind: 'Unsupported', reason: 'trivial' },
    docs_link: 'test',
    source: { kind: 'Custom' },
  };
  assert.throws(() => registerNode(manifest, 'not a function'), (error) => error.code === 'CUSTOM_NODE_INVALID');
  assert.throws(
    () => registerNode({ ...manifest, inputs: [{ name: 'p', type: 'Any', optional: false, description: '' }] }, () => ({})),
    (error) => error.code === 'CUSTOM_NODE_INVALID',
  );
  const executor = () => ({ value: 1 });
  registerNode(manifest, executor);
  assert.equal(getNodeManifest('test.double').source.kind, 'Custom');
  assert.equal(getExecutor('test.double', 1), executor);
  assert.ok(listNodes({ search: 'double' }).some((item) => item.name === 'test.double'));
  // Built-ins cannot be replaced.
  assert.throws(
    () => registerNode({ ...getNodeManifest('meta.constant') }, () => ({})),
    (error) => error.code === 'CUSTOM_NODE_INVALID',
  );
});

test('JSON parameter values and defaults are validated', () => {
  const manifest = {
    name: 'test.json_param',
    version: 1,
    category: 'Custom',
    description: 'Carry one JSON value',
    inputs: [],
    outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'out' }],
    params: [{ name: 'value', type: 'JSON', required: true, default: undefined, description: 'json' }],
    work_budget: { kind: 'Unbounded' },
    cancellation: { kind: 'Unsupported', reason: 'trivial' },
    docs_link: 'test',
  };
  const stored = registerNode(manifest, (context) => ({ value: context.params.value }));
  const params = effectiveParams(stored, { value: { a: [1, true] } }, 'n1');
  // Parameter names are user-controlled, so the result is a null-prototype
  // map: `__proto__` must stay an ordinary key.
  assert.equal(Object.getPrototypeOf(params), null);
  assert.deepEqual({ ...params }, {
    value: { a: [1, true] },
  });
  for (const value of [Infinity, undefined, () => {}, 2n ** 100n, '\ud800']) {
    assert.throws(
      () => effectiveParams(stored, { value }, 'n1'),
      (error) => error.code === 'INVALID_PARAM',
      String(value),
    );
  }
  assert.throws(
    () =>
      registerNode(
        {
          ...manifest,
          name: 'test.bad_json_default',
          params: [{ name: 'value', type: 'JSON', required: true, default: Infinity, description: 'bad' }],
        },
        () => ({}),
      ),
    (error) => error.code === 'CUSTOM_NODE_INVALID',
  );
});

test('registerNode rejects malformed manifest shapes', () => {
  const base = {
    name: 'test.shape',
    version: 1,
    category: 'Custom',
    description: 'Shape probe',
    inputs: [{ name: 'value', type: 'JSON', optional: false, description: 'in' }],
    outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'out' }],
    params: [],
    work_budget: { kind: 'Unbounded' },
    cancellation: { kind: 'Unsupported', reason: 'trivial' },
    docs_link: 'test',
  };
  const invalid = [
    { ...base, unexpected: true },
    { ...base, version: 0 },
    { ...base, inputs: [{ name: 'value', type: 'JSON', optional: 'no', description: 'in' }] },
    { ...base, outputs: [{ name: 'value', type: 'JSON', optional: false }] },
    { ...base, params: [{ name: 'x', type: 'Magic', required: false, description: 'x' }] },
    { ...base, params: [{ name: 'x', type: 'JSON', required: 'yes', description: 'x' }] },
    { ...base, work_budget: { kind: 'Sometimes' } },
    { ...base, work_budget: { kind: 'Explicit', operation: 'op', limit: 0 } },
    { ...base, cancellation: { kind: 'Supported' } },
    { ...base, cancellation: { kind: 'Unsupported', reason: '' } },
  ];
  for (const manifest of invalid) {
    assert.throws(
      () => registerNode(manifest, () => ({ value: 1 })),
      (error) => error.code === 'CUSTOM_NODE_INVALID',
      JSON.stringify(manifest),
    );
  }
});

test('registerNode accepts a required param whose default is undefined', () => {
  const manifest = {
    name: 'test.required_param',
    version: 1,
    category: 'Custom',
    description: 'Required param without a JSON default',
    inputs: [],
    outputs: [{ name: 'value', type: 'JSON', optional: false, description: 'out' }],
    params: [{ name: 'factor', type: 'Number', required: true, default: undefined, description: 'factor' }],
    work_budget: { kind: 'Unbounded' },
    cancellation: { kind: 'Unsupported', reason: 'trivial' },
    docs_link: 'test',
    source: { kind: 'Custom' },
  };
  const stored = registerNode(manifest, (context) => ({ value: context.params.factor }));
  const param = stored.params.find((item) => item.name === 'factor');
  assert.equal(param.default, undefined);
  assert.equal(Object.hasOwn(param, 'default'), false);
  assert.throws(() => effectiveParams(stored, {}, 'n1'), (error) => error.code === 'MISSING_PARAM');
  assert.equal(effectiveParams(stored, { factor: 2 }, 'n1').factor, 2);
});
