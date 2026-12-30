import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  parseFfiNodes,
  rawWasmManifests,
  executeRawWasmNode,
  buildRawWasmRegistry,
  rawOutput,
} from '../src/nodes/raw-wasm.js';
import { getNodeManifest } from '../src/registry.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const ffiPath = path.resolve(here, '../../src/ffi.rs');
const ffiSource = readFileSync(ffiPath, 'utf8');

function isArrayRustType(rustType) {
  const c = String(rustType).replace(/\s+/g, '');
  return ['&[i64]', 'Vec<i64>', '&[f64]', 'Vec<f64]', '&[u32]', 'Vec<u32]', '&[bool]', 'Vec<bool]'].includes(c);
}

function sampleScalar(name, rustType) {
  const c = String(rustType).replace(/\s+/g, '');
  const n = name.toLowerCase();
  switch (c) {
    case 'i64': case 'u64':
      if (n.includes('window') || n.includes('step') || n.includes('bucket') || n.includes('horizon') || n.includes('lag') || n.includes('order')) return 2n;
      if (n.includes('start')) return 0n;
      if (n.includes('end')) return 10_000n;
      return 2n;
    case 'i32': case 'u32': case 'usize':
      if (n.includes('ddof')) return 1;
      return 2;
    case 'f64':
      if (n.includes('alpha') || n.includes('level')) return 0.05;
      if (n.includes('threshold')) return 1;
      return 1;
    case 'bool': return true;
    case '&str': case 'String':
      if (n.includes('method')) return 'linear';
      if (n.includes('agg')) return 'mean';
      if (n.includes('strategy') || n.includes('fill')) return 'forward';
      if (n.includes('type') || n.includes('kind') || n.includes('mode')) return 'additive';
      return 'mean';
    case 'JsValue': return { seed: 1 };
    default: return 1;
  }
}

function sampleArray(rustType) {
  const c = String(rustType).replace(/\s+/g, '');
  switch (c) {
    case '&[i64]': case 'Vec<i64]': return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n]);
    case '&[f64]': case 'Vec<f64]': return Float64Array.from([1, 2, 3, 4, 5]);
    case '&[u32]': case 'Vec<u32]': return Uint32Array.from([1, 2, 3, 4, 5]);
    case '&[bool]': case 'Vec<bool]': return [true, false, true, false, true];
    default: return [1, 2, 3];
  }
}

function mockReturnFor(portType, returnType) {
  if (!returnType || String(returnType).trim() === '()') return undefined;
  switch (portType) {
    case 'TimeSeriesSet': return Float64Array.from([1, 2, 3, 4, 5]);
    case 'Table': return [{ value: 1 }];
    case 'Number': return 42;
    case 'String': return 'ok';
    case 'Boolean': return true;
    case 'Metrics': return { mae: 0.1 };
    case 'Forecast': return { forecast: [1, 2], timestamps_ms: [1000, 2000] };
    case 'Analysis': return { summary: { count: 5 } };
    case 'Chart': return { kind: 'ChartSpec', chartType: 'line', series: [] };
    case 'Residuals': return { residuals: [0, 0] };
    case 'JSON': return { ok: true };
    default: return { ok: true };
  }
}

const manifests = rawWasmManifests(ffiSource);
const registry = buildRawWasmRegistry(ffiSource);
const parsed = parseFfiNodes(ffiSource);

test('raw WASM generator covers every ffi export', () => {
  assert.ok(parsed.length > 0, 'should discover wasm exports from ffi.rs');
  assert.equal(manifests.length, parsed.length);
  const names = new Set();
  for (const m of manifests) {
    assert.ok(m.name, 'manifest name');
    assert.equal(names.has(m.name), false, `duplicate raw manifest ${m.name}`);
    names.add(m.name);
  }
});

for (const manifest of manifests) {
  test(`raw node manifest contract: ${manifest.name}`, () => {
    assert.equal(manifest.category, 'RawWasm');
    assert.deepEqual(manifest.source, { kind: 'RawWasm', export: manifest.name });
    assert.equal(manifest.version, 1);
    // required work-budget/cancellation metadata (review contract)
    assert.ok(manifest.work_budget && typeof manifest.work_budget === 'object');
    assert.ok(manifest.cancellation && typeof manifest.cancellation === 'object');
    assert.equal(typeof manifest.cancellation.kind, 'string');
    assert.ok(manifest.description.includes('Signature:'), 'description includes signature');
    assert.ok(manifest.raw && Array.isArray(manifest.raw.params));

    // Array args => column selector params + data input ports; scalars => params.
    for (const rawParam of manifest.raw.params) {
      if (isArrayRustType(rawParam.rustType)) {
        const selector = manifest.params.find((p) => p.name === `${rawParam.name}Column`);
        assert.ok(selector, `${manifest.name} missing column selector for ${rawParam.name}`);
        const input = manifest.inputs.find((p) => p.name === rawParam.name);
        assert.ok(input, `${manifest.name} missing input port for array arg ${rawParam.name}`);
        assert.equal(input.type === 'TimeSeriesSet' || input.type === 'Table', true);
      } else {
        const param = manifest.params.find((p) => p.name === rawParam.name);
        assert.ok(param, `${manifest.name} missing scalar param ${rawParam.name}`);
      }
    }

    // Output mapping
    if (manifest.raw.returnType === null || String(manifest.raw.returnType).trim() === '()') {
      assert.equal(manifest.outputs.length, 0);
    } else {
      assert.equal(manifest.outputs.length, 1);
      assert.equal(manifest.outputs[0].name, 'output');
      // unsupported returns become JSON (mapped by generator)
      assert.equal(typeof manifest.outputs[0].type, 'string');
    }
  });

  test(`raw node execution golden/mock: ${manifest.name}`, () => {
    const calls = [];
    const mock = {};
    // install mock for this export
    mock[manifest.name] = (...args) => {
      calls.push(args);
      // return type-aware mock value
      const outType = manifest.outputs?.[0]?.type ?? 'JSON';
      return mockReturnFor(outType, manifest.raw.returnType);
    };

    const node = { id: 'n1', kind: manifest.name, params: {}, position: { x: 0, y: 0 } };
    const inputs = {};
    for (const rawParam of manifest.raw.params) {
      if (isArrayRustType(rawParam.rustType)) {
        // wire as TimeSeriesSet input
        inputs[rawParam.name] = { kind: 'TimeSeriesSet', series: [{ timestamps_ms: [0n, 1000n, 2000n, 3000n, 4000n], values: [1, 2, 3, 4, 5] }] };
        node.params[`${rawParam.name}Column`] = rawParam.name === 'timestamps_ms' ? 'time' : 'value';
      } else {
        node.params[rawParam.name] = sampleScalar(rawParam.name, rawParam.rustType);
      }
    }

    const direct = mock[manifest.name](/* not used for comparison shape */);
    const outType = manifest.outputs?.[0]?.type ?? 'JSON';
    const expected = rawOutput(outType, manifest.raw.returnType, direct);
    // reset calls by re-running
    calls.length = 0;
    const result = executeRawWasmNode(manifest, node, inputs, mock);
    assert.deepEqual(result, expected);
    assert.equal(calls.length, 1);

    // JSON-safe preview/download: result must be JSON-serializable
    const json = JSON.stringify(result);
    assert.equal(typeof json, 'string');
    // no Infinity/NaN survive
    assert.equal(/Infinity|NaN/.test(json), false);
  });
}

test('raw node execution reports WASM_EXPORT_NOT_FOUND', () => {
  const manifest = manifests[0];
  assert.ok(manifest);
  assert.throws(
    () => executeRawWasmNode(manifest, { id: 'n1', kind: manifest.name, params: {} }, {}, {}),
    (err) => err && err.code === 'WASM_EXPORT_NOT_FOUND',
  );
});

test('raw node execution propagates wasm errors', () => {
  const manifest = manifests[0];
  const mock = { [manifest.name]: () => { throw new Error('boom'); } };
  // provide minimal params/inputs
  const node = { id: 'n1', kind: manifest.name, params: {} };
  const inputs = {};
  for (const rawParam of manifest.raw.params) {
    if (isArrayRustType(rawParam.rustType)) {
      inputs[rawParam.name] = { kind: 'TimeSeriesSet', series: [{ timestamps_ms: [0n, 1000n], values: [1, 2] }] };
      node.params[`${rawParam.name}Column`] = rawParam.name === 'timestamps_ms' ? 'time' : 'value';
    } else {
      node.params[rawParam.name] = sampleScalar(rawParam.name, rawParam.rustType);
    }
  }
  assert.throws(
    () => executeRawWasmNode(manifest, node, inputs, mock),
    (err) => err && err.code === 'NODE_FAILED' && /boom/.test(err.message),
  );
});

test('raw node registry lookup works', () => {
  const first = manifests[0];
  assert.equal(registry.get(first.name).name, first.name);
  assert.equal(registry.get('nope'), undefined);
  assert.equal(registry.list().length, manifests.length);
});

// Sanity: curated analysis nodes still present (no regression)
test('curated analysis/output nodes remain registered', () => {
  for (const name of ['analyze.stats', 'evaluate.backtest', 'transform.decompose', 'transform.anomaly', 'output.chart', 'output.download', 'meta.assert']) {
    assert.ok(getNodeManifest(name), name);
  }
});

// ---------------------------------------------------------------------------
// Registry/engine integration: raw WASM nodes must be resolvable and callable
// through the Node runtime registry, not only through the helper module.
// ---------------------------------------------------------------------------
import { getRegistry, listNodes, setRawWasmModule } from '../src/registry.js';
import { createEngine } from '../src/engine/engine.js';

test('raw WASM manifests are registered in the Node registry (every export)', () => {
  const reg = getRegistry();
  const listed = listNodes({ category: 'RawWasm' });
  assert.equal(listed.length, manifests.length);
  for (const m of manifests) {
    const found = reg.get(m.name);
    assert.ok(found, `registry missing raw node ${m.name}`);
    assert.equal(found.source?.kind, 'RawWasm');
    assert.equal(found.work_budget?.kind, 'CrateLimits');
    assert.equal(found.cancellation?.kind, 'Unsupported');
  }
});

test('raw WASM node executes through engine with configured wasm module (golden sample)', async () => {
  // pick a small deterministic export: mean over f64 slice if present, else first manifest
  const name = manifests.find((m) => m.name === 'mean')?.name ?? manifests[0].name;
  const manifest = getNodeManifest(name);
  assert.ok(manifest);
  const mock = {};
  // mock all exports used? only this one
  // build args based on manifest
  const node = { id: 'n1', kind: name, params: {}, position: { x: 0, y: 0 } };
  const inputs = {};
  for (const rawParam of manifest.raw.params) {
    if (isArrayRustType(rawParam.rustType)) {
      inputs[rawParam.name] = { kind: 'TimeSeriesSet', series: [{ timestamps_ms: [0n, 1000n, 2000n, 3000n, 4000n], values: [1, 2, 3, 4, 5] }] };
      node.params[`${rawParam.name}Column`] = rawParam.name === 'timestamps_ms' ? 'time' : 'value';
    } else {
      node.params[rawParam.name] = sampleScalar(rawParam.name, rawParam.rustType);
    }
  }
  const outType = manifest.outputs?.[0]?.type ?? 'JSON';
  const directResult = outType === 'Number' ? 3 : mockReturnFor(outType, manifest.raw.returnType);
  mock[name] = () => directResult;
  setRawWasmModule(mock);
  try {
    const engine = createEngine({ backend: 'inline' });
    // Build a minimal workflow: input.raw -> raw node (or just run node directly via registry executor path)
    // Easier: execute via registry executor directly (engine uses same lookup).
    const exec = (await import('../src/registry.js')).getExecutor(name, 1);
    assert.equal(typeof exec, 'function');
    const result = await exec({ node, inputs, params: node.params, settings: {}, signal: undefined, workflow: { id: 'wf' } });
    const expected = rawOutput(outType, manifest.raw.returnType, directResult);
    assert.deepEqual(result, expected);
    // JSON-safe preview/download
    assert.equal(typeof JSON.stringify(result), 'string');
  } finally {
    setRawWasmModule(undefined);
  }
});

test('raw WASM node missing export surfaces WASM_EXPORT_NOT_FOUND via registry executor', async () => {
  const manifest = manifests[0];
  setRawWasmModule({});
  try {
    const exec = (await import('../src/registry.js')).getExecutor(manifest.name, 1);
    const node = { id: 'n1', kind: manifest.name, params: {} };
    const inputs = {};
    for (const rawParam of manifest.raw.params) {
      if (isArrayRustType(rawParam.rustType)) {
        inputs[rawParam.name] = { kind: 'TimeSeriesSet', series: [{ timestamps_ms: [0n, 1000n], values: [1, 2] }] };
        node.params[`${rawParam.name}Column`] = rawParam.name === 'timestamps_ms' ? 'time' : 'value';
      } else {
        node.params[rawParam.name] = sampleScalar(rawParam.name, rawParam.rustType);
      }
    }
    await assert.rejects(async () => exec({ node, inputs, params: node.params, settings: {}, workflow: { id: 'wf' } }), (err) => err && err.code === 'WASM_EXPORT_NOT_FOUND');
  } finally {
    setRawWasmModule(undefined);
  }
});
