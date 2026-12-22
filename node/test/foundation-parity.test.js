// Parity against the actual shared Rust foundation.
//
// wasm-core/ compiles src/workflow to wasm32-unknown-unknown with a tiny
// C ABI; src/wasm/core.js instantiates that exact artifact in both Node
// and the browser. These tests run the WASM foundation directly and
// compare its bytes with the JavaScript facade, so a drift in canonical
// JSON spelling, dataset shape, series ordering or CSV rendering fails
// here instead of only in a review.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  canonicalJson,
  formatRustFloat,
  parseJsonText,
} from '../src/json.js';
import {
  canonicalSeriesKey,
  datasetText,
  labelsOfSeriesKey,
  normalizeDatasetPayload,
  parseDelimitedDataset,
  seriesKeyOf,
} from '../src/dataset.js';
import { serializePayload } from '../src/adapters.js';
import { topologicalOrder, validateWorkflow } from '../src/schema.js';
import * as core from '../src/wasm/core.js';
import { CORE_WASM_BASE64, CORE_WASM_SHA256 } from '../src/wasm/core-bytes.js';

test('the embedded WASM is the shared Rust foundation and runs here', () => {
  assert.match(core.WASM_CORE_SHA256, /^[0-9a-f]{64}$/);
  assert.equal(
    createHash('sha256').update(Buffer.from(CORE_WASM_BASE64, 'base64')).digest('hex'),
    CORE_WASM_SHA256,
    'the embedded bytes match their pinned digest',
  );
  assert.equal(core.canonicalJsonText('{"b":1,"a":2}'), '{"a":2,"b":1}');
});

test('canonical JSON matches the shared core for parsed documents', () => {
  const corpus = [
    '{"a":[1.0,150.0,1e21,-0.0,0.1,1e-7,1e16],"b":1}',
    '[1.5,2.0,1e-5,1e-4,123456789012345680.0]',
    '{"u64":18446744073709551615,"i64":-9223372036854775808}',
    '{"nested":{"x":0.0001,"y":100.0},"z":[0.0,-0.5]}',
    '{"s":"a\\u00e9\\ud83d\\ude00","esc":"line\\nquote\\"tab\\t"}',
    '{"empty":{},"list":[],"null":null,"bool":[true,false]}',
  ];
  for (const text of corpus) {
    assert.equal(
      canonicalJson(parseJsonText(text)),
      core.canonicalJsonText(text),
      `canonical bytes differ for ${text}`,
    );
  }
});

test('float spelling is the Rust Debug form', () => {
  // Values pinned against `format!("{:?}", value)` in the foundation.
  const vectors = [
    [0, '0.0'],
    [-0, '-0.0'],
    [1, '1.0'],
    [150, '150.0'],
    [1.5, '1.5'],
    [0.1, '0.1'],
    [1e-5, '1e-5'],
    [1e-4, '0.0001'],
    [1e15, '1000000000000000.0'],
    [1e16, '1e16'],
    [1.23e20, '1.23e20'],
    [1.23e-7, '1.23e-7'],
    [5e-324, '5e-324'],
    [Number.MAX_VALUE, '1.7976931348623157e308'],
    // Half-way tie cases where V8's toString picks the even digit but
    // Rust's flt2dec rounds away from zero.
    [137839762462415.62, '137839762462415.63'],
    [1239516286386508.2, '1239516286386508.3'],
  ];
  for (const [value, expected] of vectors) {
    assert.equal(formatRustFloat(value), expected, `float ${value}`);
  }
});

test('dataset JSON from text is the foundation canonical shape', () => {
  const csv = 'timestamp,value\n0,1\n1000,2.5\n';
  const js = normalizeDatasetPayload(csv, '$', { mediaType: 'text/csv' });
  const wasm = parseJsonText(core.datasetFromCsvText(csv));
  assert.deepEqual(js, wasm);
  assert.equal(datasetText(js), core.datasetToJsonText(core.datasetFromCsvText(csv)));
});

test('CSV/TSV bytes match the shared adapter exactly', () => {
  const datasetJson = core.datasetFromJsonText(
    '{"dataset":{"timezone":"UTC"},"series":[{"metadata":{"key":[["a","1"]]},"timestamps_ms":[0,1000],"values":[1.0,null]},{"metadata":{"key":[["b","2"]]},"timestamps_ms":[0],"values":["NaN"]}]}',
  );
  const payload = parseJsonText(datasetJson);
  for (const format of ['csv', 'tsv', 'json']) {
    const expected =
      format === 'csv'
        ? core.datasetToCsvText(datasetJson)
        : format === 'tsv'
          ? core.datasetToTsvText(datasetJson)
          : core.datasetToJsonText(datasetJson);
    assert.equal(serializePayload(payload, format), expected, format);
  }
});

test('series order is the structural key order, not percent-encoded text order', () => {
  const datasetJson = core.datasetFromJsonText(
    '{"dataset":{},"series":[{"metadata":{"key":[["a","é"]]},"timestamps_ms":[0],"values":[1]},{"metadata":{"key":[["a","z"]]},"timestamps_ms":[0],"values":[2]}]}',
  );
  const dataset = parseJsonText(datasetJson);
  // Raw scalar order is z < é; percent-encoded text would put %C3%A9 < z.
  assert.deepEqual(dataset.series.map(seriesKeyOf), ['a=z', 'a=%C3%A9']);
  assert.deepEqual(labelsOfSeriesKey('a=%C3%A9'), { a: 'é' });
  assert.equal(canonicalSeriesKey({ a: 'é' }), 'a=%C3%A9');
});

test('workflow validation, canonical form and topological order match the shared core', () => {
  const workflow = {
    schema_version: 1,
    id: 'wf_parity',
    name: 'parity',
    seed: 18446744073709551615n,
    created_at_ms: 1700000000000,
    nodes: [
      { id: 'z', kind: 'meta.constant', params: { value: 1.0 }, position: null },
      { id: 'a', kind: 'meta.constant', params: { value: 2 }, position: null },
      { id: 'm', kind: 'meta.constant', params: { value: { deep: [1.5] } }, position: null },
    ],
    edges: [],
    outputs: [],
    raw_input: null,
    metadata: {},
  };
  // The core sees the exact u64 seed because the JS writer keeps bigint.
  const text = canonicalJson(workflow);
  assert.match(text, /"seed":18446744073709551615/);
  const wasmCanonical = core.validateWorkflowText(text);
  const js = validateWorkflow(workflow);
  assert.equal(js.valid, true, JSON.stringify(js.errors));
  assert.equal(canonicalJson(js.workflow), wasmCanonical);
  // Independent nodes run in smallest-node-id order, not document order.
  assert.deepEqual(topologicalOrder(workflow), ['a', 'm', 'z']);
  assert.deepEqual(topologicalOrder(workflow), JSON.parse(core.topologicalOrderText(text)));
});

test('workflow text keeps the core number spelling through validation', () => {
  const text =
    '{"schema_version":1,"id":"wf","name":"x","seed":0,"created_at_ms":0,"nodes":[{"id":"a","kind":"meta.constant","params":{"value":1.0},"position":null}],"edges":[],"outputs":[],"raw_input":null,"metadata":{}}';
  const js = validateWorkflow(text);
  assert.equal(js.valid, true);
  assert.equal(canonicalJson(js.workflow), core.validateWorkflowText(text));
});

test('malformed delimited input is rejected by both layers', () => {
  for (const text of ['a\n"unterminated\n', 'a\n"b"x\n', 'a,b\n1\n']) {
    let jsCode;
    let wasmCode;
    try {
      parseDelimitedDataset(text);
    } catch (error) {
      jsCode = error.code;
    }
    try {
      core.datasetFromCsvText(text);
    } catch (error) {
      wasmCode = error.code;
    }
    assert.equal(jsCode, 'CSV_ERROR', text);
    assert.equal(wasmCode, 'CSV_ERROR', text);
  }
});

test('workflow positions canonicalise as foundation f64 coordinates', () => {
  const workflow = {
    schema_version: 1,
    id: 'wf_position',
    name: 'position',
    seed: 0,
    created_at_ms: 0,
    nodes: [
      {
        id: 'n0',
        kind: 'meta.constant',
        params: { value: 1 },
        position: { x: 10, y: -4 },
      },
    ],
    edges: [],
    outputs: [],
    raw_input: null,
    metadata: {},
  };
  const js = validateWorkflow(workflow);
  assert.equal(js.valid, true, JSON.stringify(js.errors));
  const text = canonicalJson(js.workflow);
  // The foundation stores coordinates as f64, so integers gain a `.0`.
  assert.match(text, /"position":\{"x":10\.0,"y":-4\.0\}/);
  assert.equal(text, core.validateWorkflowText(canonicalJson(workflow)));
});

test('the WASM table facade rejects lossy column values instead of nulling them', () => {
  const invalid = [
    '{"metadata":null,"columns":[{"name":"x","type":"Int64","values":[1,"nope",null]}],"row_count":3}',
    '{"metadata":null,"columns":[{"name":"x","type":"Float64","values":[18446744073709551615]}],"row_count":1}',
  ];
  for (const text of invalid) {
    assert.throws(
      () => core.tableToCsvText(text),
      (error) => error.code === 'INVALID_TABLE',
      text,
    );
  }
  // Valid values survive: float, null and NaN stay distinct.
  assert.equal(
    core.tableToCsvText(
      '{"metadata":null,"columns":[{"name":"x","type":"Float64","values":[1.5,null,"NaN"]}],"row_count":3}',
    ),
    'x\n1.5\n\nNaN\n',
  );
});
