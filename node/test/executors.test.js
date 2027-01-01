// Focused coverage for the curated executors that no other test exercises:
// transform.sort, evaluate.mae, convert.dataset_to_table,
// convert.table_to_json, meta.series_key, input.dataset, output.table and
// output.dataset.

import test from 'node:test';
import assert from 'node:assert/strict';
import { runWorkflow } from '../src/index.js';
import { baseWorkflow, MULTI_SERIES_CSV } from './helpers.js';

function workflow(nodes, edges = []) {
  return baseWorkflow({ id: 'wf_executor', nodes, edges });
}

function edge(id, fromNode, fromPort, toNode, toPort) {
  return { id, from: { node: fromNode, port: fromPort }, to: { node: toNode, port: toPort } };
}

async function run(input, inputs = {}) {
  const result = await runWorkflow(input, inputs, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  return result;
}

test('transform.sort orders by timestamp and stays stable in both directions', async () => {
  const csv = 'timestamp,series_id,value\n2000,a,3\n0,a,1\n1000,a,2';
  const sortWorkflow = (direction) =>
    workflow(
      [
        { id: 'i0', kind: 'input.timeseries', params: {}, position: null },
        { id: 's0', kind: 'transform.sort', params: direction ? { direction } : {}, position: null },
      ],
      [edge('e0', 'i0', 'series', 's0', 'series')],
    );

  const ascending = await run(sortWorkflow(), { raw0: csv });
  const series = ascending.outputs.s0.series;
  assert.equal(series.kind, 'TimeSeriesSet');
  assert.deepEqual(series.series[0].timestamps_ms, [0, 1000, 2000]);
  assert.deepEqual(series.series[0].values, [1, 2, 3]);

  // Equal timestamps keep their input order: a stable sort compares the
  // direction in the comparator instead of reversing the ascending result.
  const ties = 'timestamp,series_id,value\n0,a,1\n0,a,2\n1000,a,3';
  const descending = await run(sortWorkflow('descending'), { raw0: ties });
  assert.deepEqual(descending.outputs.s0.series.series[0].timestamps_ms, [1000, 0, 0]);
  assert.deepEqual(descending.outputs.s0.series.series[0].values, [3, 1, 2]);

  await assert.rejects(
    runWorkflow(sortWorkflow('sideways'), { raw0: csv }, { backend: 'inline' }),
    (error) => error.code === 'INVALID_PARAM',
  );
});

test('transform.difference keeps gaps instead of bridging them', async () => {
  const differenceWorkflow = (order) =>
    workflow(
      [
        { id: 'i0', kind: 'input.timeseries', params: {}, position: null },
        { id: 'd0', kind: 'transform.difference', params: { order }, position: null },
      ],
      [edge('e0', 'i0', 'series', 'd0', 'series')],
    );
  // The empty CSV cell is an absent sample: differencing must not skip it
  // and subtract 1 from 3 across the gap.
  const csv = 'timestamp,series_id,value\n0,a,1\n1000,a,\n2000,a,3\n3000,a,6';
  const first = await run(differenceWorkflow(1), { raw0: csv });
  const series = first.outputs.d0.series.series[0];
  assert.deepEqual(series.timestamps_ms, [1000, 2000, 3000]);
  assert.deepEqual(series.values, [null, null, 3]);

  const second = await run(differenceWorkflow(2), { raw0: csv });
  assert.deepEqual(second.outputs.d0.series.series[0].timestamps_ms, [2000, 3000]);
  assert.deepEqual(second.outputs.d0.series.series[0].values, [null, null]);
});

test('forecast.ar extrapolates the most recent sampling interval', async () => {
  const forecastWorkflow = () =>
    workflow(
      [
        { id: 'i0', kind: 'input.timeseries', params: {}, position: null },
        { id: 'f0', kind: 'forecast.ar', params: { horizon: 2 }, position: null },
      ],
      [edge('e0', 'i0', 'series', 'f0', 'series')],
    );
  // The cadence changes from 1000 ms to 2000 ms: the forecast continues at
  // the latest cadence (3000 -> 5000 -> 7000), not the first one.
  const csv = 'timestamp,series_id,value\n0,a,1\n1000,a,2\n3000,a,4';
  const result = await run(forecastWorkflow(), { raw0: csv });
  assert.deepEqual(result.outputs.f0.forecast.series[0].timestamps_ms, [5000, 7000]);

  // Timestamps beyond 2^53 stay exact bigints and use the exact interval.
  const exact = {
    series: [
      {
        key: 'a',
        timestamps_ms: ['9007199254740993', '9007199254740995', '9007199254740999'],
        values: [1, 2, 4],
      },
    ],
  };
  const big = await run(forecastWorkflow(), { raw0: exact });
  assert.deepEqual(big.outputs.f0.forecast.series[0].timestamps_ms, [9007199254741003n, 9007199254741007n]);
});

test('evaluate.mae averages the per-series forecast metrics', async () => {
  const result = await run(
    workflow(
      [
        { id: 'i0', kind: 'input.timeseries', params: {}, position: null },
        { id: 'f0', kind: 'forecast.ar', params: { horizon: 2 }, position: null },
        { id: 'm0', kind: 'evaluate.mae', params: {}, position: null },
      ],
      [
        edge('e0', 'i0', 'series', 'f0', 'series'),
        edge('e1', 'f0', 'forecast', 'm0', 'forecast'),
      ],
    ),
    { raw0: MULTI_SERIES_CSV },
  );
  const metrics = result.outputs.m0.metrics;
  assert.equal(metrics.kind, 'Metrics');
  const forecastMetrics = result.outputs.f0.metrics.series;
  assert.equal(metrics.series.length, forecastMetrics.length);
  const expected = forecastMetrics.reduce((sum, item) => sum + item.mae, 0) / forecastMetrics.length;
  assert.equal(metrics.mae, expected);
});

test('convert.dataset_to_table widens a dataset into long rows', async () => {
  const result = await run(
    workflow(
      [
        { id: 'i0', kind: 'input.dataset', params: {}, position: null },
        { id: 'c0', kind: 'convert.dataset_to_table', params: {}, position: null },
      ],
      [edge('e0', 'i0', 'dataset', 'c0', 'dataset')],
    ),
    { raw0: MULTI_SERIES_CSV },
  );
  const table = result.outputs.c0.table;
  assert.equal(table.kind, 'Table');
  assert.deepEqual(
    table.columns.map((column) => column.name),
    ['timestamp', 'series_id', 'value'],
  );
  assert.deepEqual(
    table.columns.map((column) => column.type),
    ['Int64', 'Utf8', 'Float64'],
  );
  assert.equal(table.row_count, 12);
  assert.deepEqual(table.columns[1].values.slice(0, 2), ['series=alpha', 'series=alpha']);
});

test('convert.table_to_json emits one object per table row', async () => {
  const result = await run(
    workflow(
      [
        { id: 'i0', kind: 'input.timeseries', params: {}, position: null },
        { id: 't0', kind: 'convert.timeseries_to_table', params: {}, position: null },
        { id: 'j0', kind: 'convert.table_to_json', params: {}, position: null },
      ],
      [
        edge('e0', 'i0', 'series', 't0', 'series'),
        edge('e1', 't0', 'table', 'j0', 'table'),
      ],
    ),
    { raw0: 'timestamp,series_id,value\n0,a,1\n1000,a,2' },
  );
  // Rows are null-prototype maps so user column names stay ordinary keys;
  // spread them for a plain-object comparison.
  assert.deepEqual(
    result.outputs.j0.json.map((row) => ({ ...row })),
    [
      { timestamp: 0, series_id: 'series=a', value: 1 },
      { timestamp: 1000, series_id: 'series=a', value: 2 },
    ],
  );
});

test('meta.series_key canonicalises and percent-encodes labels', async () => {
  const result = await run(
    workflow([
      { id: 'k0', kind: 'meta.series_key', params: { labels: { b: 'y|z', a: 'x=1' } }, position: null },
    ]),
  );
  assert.equal(result.outputs.k0.key, 'a=x%3D1|b=y%7Cz');

  const invalid = await runWorkflow(
    workflow([{ id: 'k0', kind: 'meta.series_key', params: { labels: [1, 2] }, position: null }]),
    {},
    { backend: 'inline' },
  );
  assert.equal(invalid.status, 'error');
  assert.equal(invalid.errors[0].code, 'NODE_FAILED');
  assert.match(invalid.errors[0].message, /labels must be an object/);
});

test('input.dataset emits a foundation dataset payload', async () => {
  const inputWorkflow = workflow([{ id: 'd0', kind: 'input.dataset', params: {}, position: null }]);
  const result = await run(inputWorkflow, { raw0: MULTI_SERIES_CSV });
  const payload = result.outputs.d0.dataset;
  assert.equal(payload.kind, 'Dataset');
  assert.deepEqual(payload.dataset, { timezone: null, frequency: null, source: null, labels: {} });
  assert.equal(payload.series.length, 2);
  assert.deepEqual(
    payload.series.map((series) => series.metadata.key[0][1]),
    ['alpha', 'beta'],
  );
  for (const series of payload.series) {
    assert.equal(series.timestamps_ms.length, 6);
    assert.equal(series.values.length, 6);
    assert.ok(Array.isArray(series.metadata.key));
  }

  // A malformed input document is an input error (exit 1), never a
  // workflow error: the foundation's INVALID_SCHEMA is wrapped.
  const malformed = await runWorkflow(
    inputWorkflow,
    {
      raw0: JSON.stringify({
        dataset: { timezone: null, frequency: null, source: null, labels: {}, bogus: 1 },
        series: [],
      }),
    },
    { backend: 'inline' },
  );
  assert.equal(malformed.status, 'error');
  assert.equal(malformed.errors[0].code, 'INPUT_PARSE_ERROR');
});

test('output.table and output.dataset record their sinks', async () => {
  const tableResult = await run(
    workflow(
      [
        { id: 'i0', kind: 'input.timeseries', params: {}, position: null },
        { id: 't0', kind: 'convert.timeseries_to_table', params: {}, position: null },
        { id: 'o0', kind: 'output.table', params: {}, position: null },
      ],
      [
        edge('e0', 'i0', 'series', 't0', 'series'),
        edge('e1', 't0', 'table', 'o0', 'table'),
      ],
    ),
    { raw0: MULTI_SERIES_CSV },
  );
  assert.equal(tableResult.sinks.length, 1);
  assert.equal(tableResult.sinks[0].nodeId, 'o0');
  assert.equal(tableResult.sinks[0].nodeType, 'output.table');
  assert.equal(tableResult.sinks[0].value.kind, 'Table');

  const datasetResult = await run(
    workflow(
      [
        { id: 'i0', kind: 'input.dataset', params: {}, position: null },
        { id: 'o0', kind: 'output.dataset', params: {}, position: null },
      ],
      [edge('e0', 'i0', 'dataset', 'o0', 'dataset')],
    ),
    { raw0: MULTI_SERIES_CSV },
  );
  assert.equal(datasetResult.sinks.length, 1);
  assert.equal(datasetResult.sinks[0].nodeId, 'o0');
  assert.equal(datasetResult.sinks[0].nodeType, 'output.dataset');
  assert.equal(datasetResult.sinks[0].value.kind, 'Dataset');
});

test('metrics.summary renders a metrics record as JSON', async () => {
  const result = await run(
    workflow(
      [
        { id: 'i0', kind: 'input.timeseries', params: {}, position: null },
        { id: 'f0', kind: 'forecast.ar', params: { horizon: 2 }, position: null },
        { id: 's0', kind: 'metrics.summary', params: {}, position: null },
      ],
      [
        edge('e0', 'i0', 'series', 'f0', 'series'),
        edge('e1', 'f0', 'metrics', 's0', 'metrics'),
      ],
    ),
    { raw0: MULTI_SERIES_CSV },
  );
  const summary = result.outputs.s0.summary;
  assert.equal(typeof summary, 'object');
  assert.notEqual(summary, null);
  // metrics.summary clones the metrics record verbatim.
  assert.deepEqual(summary, result.outputs.f0.metrics);
});
