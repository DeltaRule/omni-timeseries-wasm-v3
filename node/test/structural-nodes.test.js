// Ticket f4fac82c: structural nodes.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { runWorkflow, validateWorkflow, lintWorkflow, getNodeManifest, getExecutor } from '../src/index.js';
import { baseWorkflow } from './helpers.js';

const FIXTURES = path.resolve(import.meta.dirname, 'fixtures');

function workflow(nodes, edges = []) {
  return baseWorkflow({ id: 'wf_structural', nodes, edges });
}
function edge(id, fromNode, fromPort, toNode, toPort) {
  return { id, from: { node: fromNode, port: fromPort }, to: { node: toNode, port: toPort } };
}
async function runOk(input, inputs = {}) {
  const result = await runWorkflow(input, inputs, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  return result;
}

function mkSeries(key, timestamps, values, extraMeta = {}) {
  return {
    metadata: {
      key: Array.isArray(key) ? key : [['series', String(key)]],
      unit: extraMeta.unit ?? null,
      timezone: extraMeta.timezone ?? null,
      frequency: extraMeta.frequency ?? null,
      source_column: extraMeta.source_column ?? 'value',
      labels: extraMeta.labels ?? {},
    },
    timestamps_ms: timestamps,
    values,
  };
}
function seriesSet(series) { return { kind: 'TimeSeriesSet', series }; }

function tableFromRows(rows, timeCol='time') {
  const cols = Object.keys(rows[0] || {});
  return {
    kind: 'Table',
    row_count: rows.length,
    columns: cols.map(name => ({ name, type: name===timeCol ? 'Int64' : (typeof rows[0][name] === 'number' ? 'Float64' : 'String'), values: rows.map(r => r[name]) })),
    metadata: {},
  };
}

test('split_columns: 3-column split to 3 outputs, deterministic IDs and metadata preserved', async () => {
  const ds = seriesSet([
    mkSeries([['series','value']], [0, 1000, 2000], [1, 2, 3], { source_column: 'value' }),
    mkSeries([['series','temp']], [0, 1000, 2000], [10, 20, 30], { source_column: 'temp' }),
    mkSeries([['series','humidity']], [0, 1000, 2000], [50, 60, 70], { source_column: 'humidity' }),
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['value', 'temp', 'humidity'] }, position: null },
  ], [
    edge('e1', 'in', 'series', 'split', 'data'),
  ]), { raw0: ds });

  const v = result.outputs.split['out:col:value'];
  const t = result.outputs.split['out:col:temp'];
  const h = result.outputs.split['out:col:humidity'];
  assert.ok(v && t && h, 'all three outputs present');
  assert.deepEqual(v.series[0].values, [1, 2, 3]);
  assert.deepEqual(t.series[0].values, [10, 20, 30]);
  assert.deepEqual(h.series[0].values, [50, 60, 70]);
  assert.deepEqual(t.series[0].timestamps_ms, [0, 1000, 2000]);
  assert.equal(v.series[0].metadata.source_column, 'value');
});

test('split_columns: duplicate valueColumns are rejected with DUPLICATE_COLUMN (table and series-set paths)', async () => {
  const table = {
    kind: 'Table',
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1] },
      { name: 'temp', type: 'Float64', values: [10, 20] },
      { name: 'humidity', type: 'Float64', values: [50, 60] },
    ],
    row_count: 2,
  };
  const wf = workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp', 'temp'] }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]);
  const res = await runWorkflow(wf, { raw0: JSON.stringify(table) }, { backend: 'inline' });
  assert.equal(res.status, 'error');
  assert.equal(res.errors[0].code, 'DUPLICATE_COLUMN');

  const ds = seriesSet([mkSeries([['series', 'temp']], [0, 1], [10, 20], { source_column: 'temp' })]);
  const wf2 = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp', 'temp'] }, position: null },
  ], [edge('e1', 'in', 'series', 'split', 'data')]);
  const res2 = await runWorkflow(wf2, { raw0: ds }, { backend: 'inline' });
  assert.equal(res2.status, 'error');
  assert.equal(res2.errors[0].code, 'DUPLICATE_COLUMN');
});

test('split_columns: sharedColumns customization and metadata preservation', async () => {
  const table = {
    kind: 'Table',
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1] },
      { name: 'temp', type: 'Float64', values: [10, 20] },
      { name: 'date_day', type: 'Int64', values: [1, 2] },
      { name: 'date_month', type: 'Int64', values: [1, 1] },
      { name: 'region_code', type: 'Int64', values: [5, 6] },
    ],
    row_count: 2,
  };
  // default sharedColumns: time + date_* (calendar features), so date_* copied, region_code not
  const def = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp'], includeSeriesMetadata: true }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: JSON.stringify(table) });
  const outDef = def.outputs.split['out:col:temp'];
  assert.ok(outDef);
  assert.deepEqual(outDef.series[0].values, [10, 20]);
  assert.deepEqual(outDef.series[0].date_features.date_day, [1, 2]);
  assert.deepEqual(outDef.series[0].date_features.date_month, [1, 1]);
  assert.equal('region_code' in (outDef.series[0].date_features || {}), false);

  // custom sharedColumns: only time + region_code (no date_*)
  const custom = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp'], sharedColumns: ['time', 'region_code'], includeSeriesMetadata: true }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: JSON.stringify(table) });
  const outCustom = custom.outputs.split['out:col:temp'];
  assert.deepEqual(outCustom.series[0].date_features.region_code, [5, 6]);
  assert.equal('date_day' in (outCustom.series[0].date_features || {}), false);
  assert.equal(outCustom.series[0].metadata.source_column, 'temp');
});

test('split_columns: mixed identity+date_feature layout projects all series and errors on missing (no silent drop)', async () => {
  // Mixed layout: one series carries the column as a date_feature, another as identity (source_column).
  // Both must be included in the output (no data drop). Exercises the executor directly because
  // date_features are an extension field not accepted by the strict input.timeseries schema.
  const exec = getExecutor('transform.split_columns', 1);
  const ctx = (valueColumns, data) => ({ node: { id: 'split' }, params: { valueColumns }, inputs: { data }, backend: 'inline', options: {} });

  const mixedOk = seriesSet([
    {
      metadata: { key: [['series', 'wide']], unit: null, timezone: null, frequency: null, source_column: 'pressure', labels: {} },
      timestamps_ms: [0, 1000],
      values: [100, 200],
      date_features: { temp: [10, 20] },
    },
    mkSeries([['series', 'temp']], [0, 1000], [30, 40], { source_column: 'temp' }),
  ]);
  const out = exec(ctx(['temp'], mixedOk))['out:col:temp'];
  assert.equal(out.series.length, 2, 'both series must be projected (no silent drop)');
  const vals = out.series.map((s) => s.values).sort((a, b) => a[0] - b[0]);
  assert.deepEqual(vals, [[10, 20], [30, 40]]);

  // If any series in the mixed layout lacks the column entirely, COLUMN_MISSING (no silent skip).
  const mixedMissing = seriesSet([
    {
      metadata: { key: [['series', 'wide']], unit: null, timezone: null, frequency: null, source_column: 'pressure', labels: {} },
      timestamps_ms: [0, 1000],
      values: [100, 200],
      date_features: { temp: [10, 20] },
    },
    mkSeries([['series', 'temp']], [0, 1000], [30, 40], { source_column: 'temp' }),
    mkSeries([['series', 'other']], [0, 1000], [5, 6], { source_column: 'pressure2' }),
  ]);
  assert.throws(() => exec(ctx(['temp'], mixedMissing)), (err) => err?.code === 'COLUMN_MISSING');
});

test('split_columns: COLUMN_MISSING and DUPLICATE_COLUMN errors', async () => {
  const ds = seriesSet([mkSeries([['series','value']], [0], [1], { source_column: 'value' })]);
  const missing = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['nope'] }, position: null },
  ], [edge('e1', 'in', 'series', 'split', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(missing.status, 'error');
  assert.equal(missing.errors[0].code, 'COLUMN_MISSING');

  const dup = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['value', 'value'] }, position: null },
  ], [edge('e1', 'in', 'series', 'split', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(dup.status, 'error');
  assert.equal(dup.errors[0].code, 'DUPLICATE_COLUMN');
});

test('split_columns: dynamic port validation (wrong prefix rejected)', async () => {
  // dynamic ports are prefix-matched; wrong prefix should fail schema validation
  const bad = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['value'] }, position: null },
    { id: 'out', kind: 'output.table', params: {}, position: null },
  ], [
    edge('e1', 'in', 'series', 'split', 'data'),
    edge('e2', 'split', 'out:other:value', 'out', 'table'),
  ]);
  const badVal = validateWorkflow(bad);
  assert.equal(badVal.valid, false);
  assert.match(JSON.stringify(badVal.errors), /UNKNOWN_PORT|out:other:value/);
});

test('split_columns: selection change invalidates removed ports but keeps surviving IDs (edges preserved)', async () => {
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['a', 'b', 'c'] }, position: null },
    { id: 'oa', kind: 'output.table', params: {}, position: null },
    { id: 'ob', kind: 'output.table', params: {}, position: null },
    { id: 'oc', kind: 'output.table', params: {}, position: null },
  ], [
    edge('e1', 'in', 'series', 'split', 'data'),
    edge('ea', 'split', 'out:col:a', 'oa', 'table'),
    edge('eb', 'split', 'out:col:b', 'ob', 'table'),
    edge('ec', 'split', 'out:col:c', 'oc', 'table'),
  ]);
  const ok = validateWorkflow(wf);
  assert.equal(ok.valid, true, JSON.stringify(ok.errors));

  // Simulate selection change: remove "b", keep "a" and "c" (surviving IDs must remain stable).
  wf.nodes.find((n) => n.id === 'split').params.valueColumns = ['a', 'c'];
  const bad = validateWorkflow(wf);
  assert.equal(bad.valid, false);
  // Removed port becomes invalid.
  assert.match(JSON.stringify(bad.errors), /out:col:b/);
  // Surviving ports are still valid (no errors mentioning them).
  assert.doesNotMatch(JSON.stringify(bad.errors), /out:col:a/);
  assert.doesNotMatch(JSON.stringify(bad.errors), /out:col:c/);
  // Edge object is preserved for undo (not silently deleted).
  assert.ok(wf.edges.find((e) => e.id === 'eb'), 'removed edge should be preserved');
});

test('group_by_key: partitions long-format series and exposes selected keys', async () => {
  const ds = seriesSet([
    mkSeries([['series_id', 'A']], [0, 1], [1, 2]),
    mkSeries([['series_id', 'B']], [0, 1], [3, 4]),
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['series_id'], selectedKeys: 'all', maxDynamicOutputs: 50 }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds });
  const part = result.outputs.g.partitioned;
  assert.equal(part.series.length, 2);
  const aKey = 'out:series:' + encodeURIComponent('series_id=A');
  const bKey = 'out:series:' + encodeURIComponent('series_id=B');
  assert.ok(result.outputs.g[aKey]);
  assert.ok(result.outputs.g[bKey]);
  assert.equal(result.outputs.g[aKey].series.length, 1);
});

test('group_by_key: TOO_MANY_SERIES when all exceeds maxDynamicOutputs', async () => {
  const series = [];
  for (let i = 0; i < 3; i++) series.push(mkSeries([['series_id', String(i)]], [0], [i]));
  const ds = seriesSet(series);
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['series_id'], selectedKeys: 'all', maxDynamicOutputs: 2 }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.equal(result.errors[0].code, 'TOO_MANY_SERIES');
});

test('group_by_key: duplicate keyColumns rejected (no silent semantic change)', async () => {
  const ds = seriesSet([mkSeries([['series_id', 'A']], [0, 1], [1, 2])]);
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['series_id', 'series_id'] }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.equal(result.errors[0].code, 'DUPLICATE_COLUMN');
});

test('temporal_split: fraction mode produces train/test with splitRole', async () => {
  const ds = seriesSet([mkSeries('a', [0, 1, 2, 3, 4], [10, 20, 30, 40, 50])]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.6 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  const train = result.outputs.sp.train;
  const test = result.outputs.sp.test;
  assert.deepEqual(train.series[0].values, [10, 20, 30]);
  assert.deepEqual(test.series[0].values, [40, 50]);
  assert.equal(train.series[0].metadata.labels.splitRole, 'train');
  assert.equal(test.series[0].metadata.labels.splitRole, 'test');
});

test('temporal_split: cutoff mode named outputs and deterministic split', async () => {
  const ds = seriesSet([mkSeries('a', [100, 200, 300, 400], [1, 2, 3, 4])]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'cutoff', cutoffTime: 300 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  assert.deepEqual(result.outputs.sp.train.series[0].timestamps_ms, [100, 200]);
  assert.deepEqual(result.outputs.sp.test.series[0].timestamps_ms, [300, 400]);
});

test('temporal_split: fraction mode respects explicit testHorizon', async () => {
  const ds = seriesSet([mkSeries('a', [0, 1, 2, 3, 4, 5], [10, 20, 30, 40, 50, 60])]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.2, testHorizon: 2 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  assert.deepEqual(result.outputs.sp.train.series[0].values, [10, 20, 30, 40]);
  assert.deepEqual(result.outputs.sp.test.series[0].values, [50, 60]);
  assert.equal(result.outputs.sp.train.series[0].metadata.labels.splitRole, 'train');
  assert.equal(result.outputs.sp.test.series[0].metadata.labels.splitRole, 'test');
});

test('temporal_split: kfold/rolling produce fold_*_train/test outputs', async () => {
  const ds = seriesSet([mkSeries('a', [0,1,2,3,4,5,6,7,8,9], [0,1,2,3,4,5,6,7,8,9])]);
  const kfold = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'kfold', folds: 3 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  assert.ok(kfold.outputs.sp.fold_0_train);
  assert.ok(kfold.outputs.sp.fold_0_test);
  assert.ok(kfold.outputs.sp.fold_2_train);
  assert.ok(kfold.outputs.sp.fold_2_test);
  assert.ok(kfold.outputs.sp.train);
  assert.ok(kfold.outputs.sp.test);

  const rolling = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'rolling', folds: 2 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  assert.ok(rolling.outputs.sp.fold_0_train);
  assert.ok(rolling.outputs.sp.fold_1_test);
});

test('temporal_split: rolling mode respects explicit testHorizon', async () => {
  const ds = seriesSet([mkSeries('a', [0,1,2,3,4,5,6,7,8,9], [0,1,2,3,4,5,6,7,8,9])]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'rolling', folds: 2, testHorizon: 2 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  assert.deepEqual(result.outputs.sp.fold_0_test.series[0].values, [3, 4]);
  assert.deepEqual(result.outputs.sp.fold_1_test.series[0].values, [6, 7]);
  assert.deepEqual(result.outputs.sp.fold_0_train.series[0].values, [0, 1, 2]);
  assert.deepEqual(result.outputs.sp.fold_1_train.series[0].values, [0, 1, 2, 3, 4, 5]);
});

test('temporal_split: global kfold/rolling does not drop tail rows for series longer than reference', async () => {
  // Reference series (first by canonical key sort) has 5 points; another has 8.
  // Global boundaries come from the reference, so the longer series must not lose its tail.
  const ds = seriesSet([
    mkSeries('a_ref', [0,1,2,3,4], [0,1,2,3,4]),
    mkSeries('b_long', [0,1,2,3,4,5,6,7], [10,11,12,13,14,15,16,17]),
  ]);

  const kfold = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'kfold', folds: 2, seriesMode: 'global' }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });

  // Overall (last fold) must cover every row of the longer series (no silent tail drop).
  const kTrainLong = kfold.outputs.sp.train.series.find((s) => s.metadata.key[0][1] === 'b_long');
  const kTestLong = kfold.outputs.sp.test.series.find((s) => s.metadata.key[0][1] === 'b_long');
  const kAllTs = [...kTrainLong.timestamps_ms, ...kTestLong.timestamps_ms].sort((a,b)=>a-b);
  assert.deepEqual(kAllTs, [0,1,2,3,4,5,6,7]);
  const kTrainSet = new Set(kTrainLong.timestamps_ms);
  for (const t of kTestLong.timestamps_ms) assert.equal(kTrainSet.has(t), false, 'kfold overlap');
  // ref series should also be fully covered
  const kTrainRef = kfold.outputs.sp.train.series.find((s) => s.metadata.key[0][1] === 'a_ref');
  const kTestRef = kfold.outputs.sp.test.series.find((s) => s.metadata.key[0][1] === 'a_ref');
  assert.deepEqual([...kTrainRef.timestamps_ms, ...kTestRef.timestamps_ms].sort((a,b)=>a-b), [0,1,2,3,4]);

  const rolling = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'rolling', folds: 2, seriesMode: 'global' }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });

  const rTrainLong = rolling.outputs.sp.train.series.find((s) => s.metadata.key[0][1] === 'b_long');
  const rTestLong = rolling.outputs.sp.test.series.find((s) => s.metadata.key[0][1] === 'b_long');
  const rAllTs = [...rTrainLong.timestamps_ms, ...rTestLong.timestamps_ms].sort((a,b)=>a-b);
  assert.deepEqual(rAllTs, [0,1,2,3,4,5,6,7]);
  const rTrainSet = new Set(rTrainLong.timestamps_ms);
  for (const t of rTestLong.timestamps_ms) assert.equal(rTrainSet.has(t), false, 'rolling overlap');

  // rolling with explicit horizon can also leave a tail on the last fold; it must not be dropped.
  const rollingH = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'rolling', folds: 2, testHorizon: 1, seriesMode: 'global' }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  const rhTrainLong = rollingH.outputs.sp.train.series.find((s) => s.metadata.key[0][1] === 'b_long');
  const rhTestLong = rollingH.outputs.sp.test.series.find((s) => s.metadata.key[0][1] === 'b_long');
  const rhAllTs = [...rhTrainLong.timestamps_ms, ...rhTestLong.timestamps_ms].sort((a,b)=>a-b);
  assert.deepEqual(rhAllTs, [0,1,2,3,4,5,6,7]);
});

test('temporal_split: group mode splits by groupColumn (from table date_features)', async () => {
  const table = tableFromRows([
    { time: 0, value: 1, region: 1 },
    { time: 1, value: 2, region: 1 },
    { time: 2, value: 3, region: 2 },
    { time: 3, value: 4, region: 2 },
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'time', valueColumns: ['value'] }, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'group', groupColumn: 'region', trainFraction: 0.5 }, position: null },
  ], [edge('e1', 'in', 'data', 'sp', 'data')]), { raw0: JSON.stringify(table) });
  assert.deepEqual(result.outputs.sp.train.series[0].values, [1,2]);
  assert.deepEqual(result.outputs.sp.test.series[0].values, [3,4]);
});

test('merge: join outer coalesces same-name columns (canonical exog merge)', async () => {
  const left = seriesSet([mkSeries('a', [0, 1000, 2000], [1, null, 3], { source_column: 'temp', unit: null, timezone: 'UTC', frequency: '1000ms' })]);
  const right = seriesSet([mkSeries('a', [0, 1000, 2000], [1, 2, null], { source_column: 'temp', unit: null, timezone: 'UTC', frequency: '1000ms' })]);
  const result = await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'coalesce' }, position: null },
  ], [
    edge('e1', 'l', 'series', 'm', 'in_0'),
    edge('e2', 'r', 'series', 'm', 'in_1'),
  ]), { l: left, r: right });
  const out = result.outputs.m.data;
  assert.deepEqual(out.series[0].timestamps_ms, [0,1000,2000]);
  assert.deepEqual(out.series[0].values, [1, 2, 3]);
});

test('merge: inner/left/right join types', async () => {
  const left = seriesSet([mkSeries('a', [0, 1000, 2000], [1,2,3], { source_column: 'v' })]);
  const right = seriesSet([mkSeries('a', [1000, 2000, 3000], [20,30,40], { source_column: 'w' })]);
  const runJoin = async (joinType) => (await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType, columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]), { l: left, r: right })).outputs.m.data.series[0].timestamps_ms;

  assert.deepEqual(await runJoin('inner'), [1000,2000]);
  assert.deepEqual(await runJoin('left'), [0,1000,2000]);
  assert.deepEqual(await runJoin('right'), [1000,2000,3000]);
});

test('merge: concat mode and series key collision policies', async () => {
  const a = seriesSet([mkSeries([['series_id','A']], [0],[1])]);
  const b = seriesSet([mkSeries([['series_id','B']], [0],[2])]);
  const cat = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: a, b: b });
  assert.equal(cat.outputs.m.data.series.length, 2);

  const collision = seriesSet([mkSeries([['series_id','A']], [1],[9])]);
  const err = await runWorkflow(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat', seriesKeyCollisionPolicy: 'error' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: a, b: collision }, { backend: 'inline' });
  assert.equal(err.status, 'error');
  assert.equal(err.errors[0].code, 'SERIES_KEY_COLLISION');

  const renamed = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat', seriesKeyCollisionPolicy: 'rename' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: a, b: collision });
  assert.equal(renamed.outputs.m.data.series.length, 2);
});

test('merge: concat allows different source_column series (schema compat by structure)', async () => {
  const a = seriesSet([mkSeries([['series_id','A']], [0,1], [10,20], { source_column: 'temp' })]);
  const b = seriesSet([mkSeries([['series_id','B']], [0,1], [30,40], { source_column: 'humidity' })]);
  const result = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a, b });
  assert.equal(result.outputs.m.data.series.length, 2);
  assert.deepEqual(result.outputs.m.data.series.map((s)=>s.metadata.source_column).sort(), ['humidity','temp']);
});

test('merge: inner/left/right joins do not emit spurious empty series for non-matching keys', async () => {
  const left = seriesSet([
    mkSeries([['series_id','A']], [0,1], [1,2], { source_column: 'v' }),
    mkSeries([['series_id','LEFT_ONLY']], [0,1], [9,9], { source_column: 'v' }),
  ]);
  const right = seriesSet([
    mkSeries([['series_id','A']], [1,2], [10,20], { source_column: 'w' }),
    mkSeries([['series_id','RIGHT_ONLY']], [1,2], [8,8], { source_column: 'w' }),
  ]);
  const runJoin = async (joinType) => (await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType, columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]), { l: left, r: right })).outputs.m.data.series;

  const inner = await runJoin('inner');
  assert.deepEqual(inner.map((s)=>s.metadata.key).map((k)=>JSON.stringify(k)), [JSON.stringify([['series_id','A']])]);
  assert.deepEqual(inner[0].timestamps_ms, [1]);

  const leftRes = await runJoin('left');
  assert.deepEqual(leftRes.map((s)=>JSON.stringify(s.metadata.key)).sort(), [JSON.stringify([['series_id','A']]), JSON.stringify([['series_id','LEFT_ONLY']])].sort());
  const leftOnly = leftRes.find((s)=>s.metadata.key[0][1]==='LEFT_ONLY');
  assert.deepEqual(leftOnly.timestamps_ms, [0,1]);

  const rightRes = await runJoin('right');
  assert.deepEqual(rightRes.map((s)=>JSON.stringify(s.metadata.key)).sort(), [JSON.stringify([['series_id','A']]), JSON.stringify([['series_id','RIGHT_ONLY']])].sort());
});

test('merge: resample uses shared origin across inputs (alignment not per-series minT)', async () => {
  // left starts at 0, right starts at 500ms; 1s resample should align on same grid (0,1000,...) not right's own 500-origin.
  const left = seriesSet([mkSeries('a', [0, 1000, 2000], [1, 2, 3], { source_column: 'v', frequency: '1000ms' })]);
  const right = seriesSet([mkSeries('a', [500, 1500, 2500], [10, 20, 30], { source_column: 'w', frequency: '1000ms' })]);
  const result = await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', fill: 'resample', resampleFrequency: '1000ms', resampleAggregation: 'last', columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]), { l: left, r: right });
  const out = result.outputs.m.data.series[0];
  // Shared origin 0 => buckets 0,1000,2000. Right's 500 falls into bucket 0, 1500->1000, 2500->2000.
  assert.deepEqual(out.timestamps_ms, [0, 1000, 2000]);
  assert.deepEqual(out.values, [1,2,3]);
  // suffix policy: right value column becomes w__in1
  assert.deepEqual(out.date_features.w__in1 ?? out.date_features.w, [10,20,30]);
});

test('merge: unknown joinKeys rejected (no silent ignore)', async () => {
  const left = seriesSet([mkSeries('a', [0], [1])]);
  const right = seriesSet([mkSeries('a', [0], [2])]);
  const result = await runWorkflow(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinKeys: ['time', 'bogus'] }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]), { l: left, r: right }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.match(String(result.errors[0].code), /MERGE_SCHEMA_MISMATCH|INVALID/);
});

test('merge: leading-zero dynamic input port is rejected by validation', async () => {
  const bad = workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join' }, position: null },
  ], [edge('e1','l','series','m','in_00'), edge('e2','r','series','m','in_1')]);
  const val = validateWorkflow(bad);
  assert.equal(val.valid, false);
  assert.match(JSON.stringify(val.errors), /UNKNOWN_PORT|in_00/);
});

test('temporal_split: invalid param types are rejected (no silent coercion)', async () => {
  const ds = seriesSet([mkSeries('a', [0,1,2,3], [1,2,3,4])]);
  try {
    const bad = await runWorkflow(workflow([
      { id: 'in', kind: 'input.timeseries', params: {}, position: null },
      { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.5, folds: '3' }, position: null },
    ], [edge('e1','in','series','sp','data')]), { raw0: ds }, { backend: 'inline' });
    assert.equal(bad.status, 'error');
    assert.match(String(bad.errors[0].code), /TEMPORAL_SPLIT_INVALID|INVALID_PARAM/);
  } catch (e) {
    assert.match(String(e.code || e.message), /TEMPORAL_SPLIT_INVALID|INVALID_PARAM|expected an integer/);
  }
});

test('split_columns manifest declares TimeSeriesSet input (ticket contract)', () => {
  const m = getNodeManifest('transform.split_columns');
  assert.equal(m.inputs[0].type, 'TimeSeriesSet');
});

test('multi-series fixture: group_by_key + temporal_split + merge edge cases', async () => {
  // Build a multi-series long-format dataset (like fixture shape) as TimeSeriesSet.
  // alpha: 0,1000,2000,3000 / 1,2,4,7 ; beta: 0,1000,2000,3000 / 10,20,40,70
  const ds = seriesSet([
    mkSeries([['series_id', 'alpha']], [0,1000,2000,3000], [1,2,4,7], { source_column: 'value', frequency: '1000ms', timezone: 'UTC' }),
    mkSeries([['series_id', 'beta']], [0,1000,2000,3000], [10,20,40,70], { source_column: 'value', frequency: '1000ms', timezone: 'UTC' }),
  ]);
  // group by series_id
  const grouped = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['series_id'], selectedKeys: 'all', maxDynamicOutputs: 50 }, position: null },
  ], [edge('e1','in','series','g','data')]), { raw0: ds });
  assert.equal(grouped.outputs.g.partitioned.series.length, 2);
  const alphaPort = 'out:series:' + encodeURIComponent('series_id=alpha');
  const betaPort = 'out:series:' + encodeURIComponent('series_id=beta');
  assert.ok(grouped.outputs.g[alphaPort]);
  assert.ok(grouped.outputs.g[betaPort]);

  // temporal split on grouped partitioned data (perSeries) preserves both series
  const split = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.5, seriesMode: 'perSeries' }, position: null },
  ], [edge('e1','in','series','sp','data')]), { raw0: grouped.outputs.g.partitioned });
  assert.equal(split.outputs.sp.train.series.length, 2);
  assert.equal(split.outputs.sp.test.series.length, 2);
  for (const s of split.outputs.sp.train.series) assert.equal(s.metadata.labels.splitRole, 'train');
  for (const s of split.outputs.sp.test.series) assert.equal(s.metadata.labels.splitRole, 'test');

  // merge the two per-key outputs back (concat) - different keys ok
  const merged = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: grouped.outputs.g[alphaPort], b: grouped.outputs.g[betaPort] });
  assert.equal(merged.outputs.m.data.series.length, 2);
});

test('weather-shaped edge case: split_columns and merge handle multi-column null/missing series', async () => {
  // Weather-shaped data: 3 columns as separate series (one per column), with null edge cases.
  // Same unit/zone so merge is allowed (unit mismatch is tested separately).
  const ds = seriesSet([
    mkSeries([['city','A'], ['col','temperature_c']], [0,3600000,7200000], [5.1,5.4,6.0], { source_column: 'temperature_c', unit: 'C', timezone: 'UTC' }),
    mkSeries([['city','A'], ['col','dewpoint_c']], [0,3600000,7200000], [2.0,null,2.5], { source_column: 'dewpoint_c', unit: 'C', timezone: 'UTC' }),
    mkSeries([['city','A'], ['col','feelslike_c']], [0,3600000,7200000], [4.0,4.2,null], { source_column: 'feelslike_c', unit: 'C', timezone: 'UTC' }),
  ]);
  // split_columns selects 3 columns
  const split = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temperature_c','dewpoint_c','feelslike_c'] }, position: null },
  ], [edge('e1','in','series','split','data')]), { raw0: ds });
  assert.deepEqual(split.outputs.split['out:col:temperature_c'].series[0].values, [5.1,5.4,6.0]);
  assert.deepEqual(split.outputs.split['out:col:dewpoint_c'].series[0].values, [2.0,null,2.5]);

  // merge join outer by time aligns on time for same-entity series (same key) from separate inputs.
  const left = seriesSet([mkSeries([['city','A']], [0,3600000,7200000], [5.1,5.4,6.0], { source_column: 'temperature_c', unit: 'C', timezone: 'UTC' })]);
  const right = seriesSet([mkSeries([['city','A']], [0,3600000,7200000], [2.0,null,2.5], { source_column: 'dewpoint_c', unit: 'C', timezone: 'UTC' })]);
  const merged = await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]), { l: left, r: right });
  const out = merged.outputs.m.data.series[0];
  assert.deepEqual(out.timestamps_ms, [0,3600000,7200000]);
  assert.deepEqual(out.values, [5.1,5.4,6.0]); // temperature_c primary (left)
  const dp = out.date_features?.dewpoint_c ?? out.date_features?.dewpoint_c__in1;
  assert.deepEqual(dp, [2.0,null,2.5]);
});

test('merge: fill options ffill/bfill/linear/nearest/asof/extrapolate/none', async () => {
  const left = () => seriesSet([mkSeries('a', [0,1000,2000,3000], [1,null,null,4], { source_column: 'v' })]);
  const right = () => seriesSet([mkSeries('a', [0,1000,2000,3000], [null,null,3,null], { source_column: 'w' })]);
  const base = (fill, extra={}) => workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'suffix', fill, ...extra }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]);

  const none = await runOk(base('none'), { l: left(), r: right() });
  assert.equal(none.outputs.m.data.series[0].values[1], null);
  // fill_report is present and reports null counts when no fill applied
  assert.ok(none.outputs.m.data.merge_report);
  assert.ok(Array.isArray(none.outputs.m.data.merge_report.fill));
  const noneReport = none.outputs.m.data.merge_report.fill[0];
  assert.ok(noneReport && typeof noneReport === 'object');
  assert.equal(noneReport.v.nulls, 2);
  assert.equal(noneReport.v.filled, 0);

  const ffill = await runOk(base('ffill'), { l: left(), r: right() });
  assert.deepEqual(ffill.outputs.m.data.series[0].values, [1,1,1,4]);
  const ffillReport = ffill.outputs.m.data.merge_report.fill[0];
  assert.equal(ffillReport.v.filled, 2);
  assert.equal(ffillReport.v.nulls, 0);

  const bfill = await runOk(base('bfill'), { l: left(), r: right() });
  assert.deepEqual(bfill.outputs.m.data.series[0].values, [1,4,4,4]);
  const bfillReport = bfill.outputs.m.data.merge_report.fill[0];
  assert.equal(bfillReport.v.filled, 2);
  assert.equal(bfillReport.v.nulls, 0);

  const linear = await runOk(base('linear'), { l: left(), r: right() });
  assert.equal(linear.outputs.m.data.series[0].values[1], 2);
  assert.equal(linear.outputs.m.data.series[0].values[2], 3);
  const linearReport = linear.outputs.m.data.merge_report.fill[0];
  assert.equal(linearReport.v.filled, 2);
  assert.equal(linearReport.v.nulls, 0);

  const nearest = await runOk(base('nearest'), { l: left(), r: right() });
  assert.deepEqual(nearest.outputs.m.data.series[0].values, [1,1,4,4]);

  const asof = await runOk(base('asof', { asofToleranceMs: 5000 }), { l: left(), r: right() });
  assert.deepEqual(asof.outputs.m.data.series[0].values, [1,1,1,4]);

  const extrap = await runOk(base('extrapolate'), { l: seriesSet([mkSeries('a',[0,1000,2000,3000],[null,1,2,null],{source_column:'v'})]), r: seriesSet([mkSeries('a',[0,1000,2000,3000],[null,null,null,null],{source_column:'w'})]) });
  assert.deepEqual(extrap.outputs.m.data.series[0].values, [0,1,2,3]);
  const extrapReport = extrap.outputs.m.data.merge_report.fill[0];
  assert.equal(extrapReport.v.filled, 2);
  assert.equal(extrapReport.v.nulls, 0);
});

test('merge: hard errors for mismatched frequency/units/timezones unless explicit conversion', async () => {
  const a = seriesSet([mkSeries('a',[0],[1], { frequency:'1h', unit:'C', timezone:'UTC', source_column:'v' })]);
  const bFreq = seriesSet([mkSeries('a',[0],[2], { frequency:'1d', unit:'C', timezone:'UTC', source_column:'v' })]);
  const bUnit = seriesSet([mkSeries('a',[0],[2], { frequency:'1h', unit:'F', timezone:'UTC', source_column:'v' })]);
  const bTz = seriesSet([mkSeries('a',[0],[2], { frequency:'1h', unit:'C', timezone:'America/New_York', source_column:'v' })]);

  const mk = (b, params = {}) => workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', ...params }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]);

  for (const [name, b, code] of [['freq', bFreq, 'FREQUENCY_MISMATCH'], ['unit', bUnit, 'UNIT_MISMATCH'], ['tz', bTz, 'TIMEZONE_MISMATCH']]) {
    const res = await runWorkflow(mk(b), { a: a, b: b }, { backend: 'inline' });
    assert.equal(res.status, 'error', name);
    assert.equal(res.errors[0].code, code, name);
  }

  // Frequency: explicit Resample option resolves.
  const resolvedFreq = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', fill: 'resample', resampleFrequency: '1h', columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: a, b: bFreq });
  assert.equal(resolvedFreq.status, 'ok');

  // Unit: explicit allow keeps mixed units (no conversion) and proceeds.
  const allowedUnit = await runOk(mk(bUnit, { unitMismatch: 'allow', columnCollisionPolicy: 'suffix' }), { a, b: bUnit });
  assert.equal(allowedUnit.status, 'ok');
  assert.equal(allowedUnit.outputs.m.data.series[0].values[0], 1); // no numeric conversion

  // Unit: explicit Convert resolution path resolves (metadata adopts first input unit; no numeric value conversion).
  const resolvedUnit = await runOk(mk(bUnit, { unitMismatch: 'convert', columnCollisionPolicy: 'suffix' }), { a, b: bUnit });
  assert.equal(resolvedUnit.status, 'ok');
  assert.equal(resolvedUnit.outputs.m.data.series.length, 1);
  assert.equal(resolvedUnit.outputs.m.data.series[0].metadata.unit, 'C', 'convert adopts canonical (first input) unit metadata');
  assert.equal(resolvedUnit.outputs.m.data.series[0].values[0], 1, 'convert does not change numeric values');

  // Timezone: explicit allow keeps mixed timezones (no alignment) and proceeds.
  const allowedTz = await runOk(mk(bTz, { timezoneMismatch: 'allow', columnCollisionPolicy: 'suffix' }), { a, b: bTz });
  assert.equal(allowedTz.status, 'ok');

  // Timezone: explicit Align resolution path resolves (metadata adopts first input timezone; timestamps remain epoch ms).
  const resolvedTz = await runOk(mk(bTz, { timezoneMismatch: 'align', columnCollisionPolicy: 'suffix' }), { a, b: bTz });
  assert.equal(resolvedTz.status, 'ok');
  assert.equal(resolvedTz.outputs.m.data.series.length, 1);
  assert.equal(resolvedTz.outputs.m.data.series[0].metadata.timezone, 'UTC', 'align adopts canonical (first input) timezone metadata');
  assert.deepEqual(resolvedTz.outputs.m.data.series[0].timestamps_ms, [0], 'align keeps epoch-ms timestamps unchanged');
});

test('merge: deterministic by input port index and fill report counts present', async () => {
  const a = seriesSet([mkSeries('a',[0,1000],[1,null], { source_column:'v' })]);
  const b = seriesSet([mkSeries('a',[0,1000],[null,2], { source_column:'w' })]);
  const wf = workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'suffix', fill: 'ffill' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]);
  const r1 = await runOk(wf, { a: a, b: b });
  const r2 = await runOk(wf, { a: a, b: b });
  assert.deepEqual(r1.outputs.m.data, r2.outputs.m.data);
  // fill report contract: per-series column fill counts
  const report = r1.outputs.m.data.merge_report;
  assert.ok(report && Array.isArray(report.fill), 'merge_report.fill must be an array');
  assert.equal(report.fill.length, 1);
  const seriesReport = report.fill[0];
  // v: [1, null] -> ffill => [1,1] (1 filled, 0 remaining nulls)
  assert.deepEqual(seriesReport.v, { filled: 1, nulls: 0 });
  // w: [null, 2] -> ffill cannot fill leading null (0 filled, 1 remaining null)
  assert.deepEqual(seriesReport.w, { filled: 0, nulls: 1 });
});

test('temporal_split: invalid params produce TEMPORAL_SPLIT_INVALID', async () => {
  const ds = seriesSet([mkSeries('a',[0,1,2],[1,2,3])]);
  // cutoff mode requires cutoffTime -> runtime validation
  const bad = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'cutoff' }, position: null },
  ], [edge('e1','in','series','sp','data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(bad.status, 'error');
  assert.equal(bad.errors[0].code, 'TEMPORAL_SPLIT_INVALID');
});

test('temporal_split: non-integer numeric cutoffTime is rejected (no silent truncation)', async () => {
  const ds = seriesSet([mkSeries('a',[0,1000,2000,3000],[1,2,3,4])]);
  const bad = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'cutoff', cutoffTime: 1500.5 }, position: null },
  ], [edge('e1','in','series','sp','data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(bad.status, 'error');
  assert.equal(bad.errors[0].code, 'TEMPORAL_SPLIT_INVALID');
});


test('temporal_split: kfold/rolling do not leak future data into train', async () => {
  const ds = seriesSet([mkSeries('a', [0,1,2,3,4,5,6,7,8,9], [0,1,2,3,4,5,6,7,8,9])]);
  for (const mode of ['kfold', 'rolling']) {
    const res = await runOk(workflow([
      { id: 'in', kind: 'input.timeseries', params: {}, position: null },
      { id: 'sp', kind: 'transform.temporal_split', params: { mode, folds: 3, gap: 0 }, position: null },
    ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
    for (let f = 0; f < 3; f++) {
      const train = res.outputs.sp[`fold_${f}_train`].series[0].timestamps_ms;
      const test = res.outputs.sp[`fold_${f}_test`].series[0].timestamps_ms;
      if (train.length === 0 || test.length === 0) continue;
      const maxTrain = Math.max(...train.map(Number));
      const minTest = Math.min(...test.map(Number));
      assert.ok(maxTrain < minTest, `${mode} fold ${f} leaks future into train: maxTrain=${maxTrain} minTest=${minTest}`);
      // no overlap
      const testSet = new Set(test.map(String));
      for (const t of train) assert.ok(!testSet.has(String(t)), `${mode} fold ${f} overlaps at ${t}`);
    }
  }
});

test('temporal_split: gap is respected (no train samples inside gap before test)', async () => {
  const ds = seriesSet([mkSeries('a', [0,1,2,3,4,5,6,7,8,9], [0,1,2,3,4,5,6,7,8,9])]);
  const res = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.7, gap: 2 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds });
  const train = res.outputs.sp.train.series[0].timestamps_ms.map(Number);
  const test = res.outputs.sp.test.series[0].timestamps_ms.map(Number);
  const minTest = Math.min(...test);
  for (const t of train) {
    assert.ok(t < minTest, `train sample ${t} is not before test start ${minTest}`);
  }
  // gap means last 2 before split boundary are excluded
  assert.deepEqual(train, [0,1,2,3,4]);
  assert.deepEqual(test, [7,8,9]);
});

test('leakage lint: warns when fit-dependent node consumes full data before temporal split or test data', async () => {
  // Case 1: normalize consumes full data (upstream of split) while a temporal split exists.
  const wf1 = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'norm', kind: 'transform.normalize', params: { fitOn: 'full' }, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8 }, position: null },
  ], [
    edge('e1', 'in', 'series', 'norm', 'data'),
    edge('e2', 'norm', 'data', 'sp', 'data'),
  ]);
  const v1 = validateWorkflow(wf1);
  assert.equal(v1.valid, true);
  const warnings1 = (v1.warnings || []).filter(w => w.code === 'LEAKAGE_RISK');
  assert.ok(warnings1.length >= 1, 'expected LEAKAGE_RISK warning for normalize before split');
  assert.ok(warnings1.some(w => w.nodeId === 'norm' || w.details?.nodeId === 'norm'));

  // Case 2: feature.select consumes test split output -> leakage.
  const wf2 = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8 }, position: null },
    { id: 'sel', kind: 'feature.select', params: { target: 'value' }, position: null },
  ], [
    edge('e1', 'in', 'series', 'sp', 'data'),
    edge('e2', 'sp', 'test', 'sel', 'data'),
  ]);
  const v2 = validateWorkflow(wf2);
  assert.equal(v2.valid, true);
  const warnings2 = (v2.warnings || []).filter(w => w.code === 'LEAKAGE_RISK');
  assert.ok(warnings2.some(w => w.nodeId === 'sel'), 'expected LEAKAGE_RISK for feature.select on test data');

  // Case 3: normalize fitOn=train consuming train split is safe (no warning for that reason).
  const wf3 = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8 }, position: null },
    { id: 'norm', kind: 'transform.normalize', params: { fitOn: 'train' }, position: null },
  ], [
    edge('e1', 'in', 'series', 'sp', 'data'),
    edge('e2', 'sp', 'train', 'norm', 'data'),
  ]);
  const v3 = validateWorkflow(wf3);
  const warnings3 = (v3.warnings || []).filter(w => w.code === 'LEAKAGE_RISK' && w.nodeId === 'norm');
  assert.equal(warnings3.length, 0, 'fitOn=train on train split should not be flagged');
});

test('leakage lint: imputation is linted and Predict internal holdout is exempt', () => {
  // Imputation consuming full/pre-split data before temporal split must be flagged.
  const imputeBeforeSplit = {
    nodes: [
      { id: 'in', kind: 'input.timeseries', params: {}, position: null },
      { id: 'imp', kind: 'clean.impute', params: {}, position: null },
      { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8 }, position: null },
    ],
    edges: [
      { id: 'e1', from: { node: 'in', port: 'series' }, to: { node: 'imp', port: 'data' } },
      { id: 'e2', from: { node: 'imp', port: 'data' }, to: { node: 'sp', port: 'data' } },
    ],
  };
  const w1 = lintWorkflow(imputeBeforeSplit).filter(w => w.code === 'LEAKAGE_RISK');
  assert.ok(w1.some(w => w.nodeId === 'imp'), 'expected LEAKAGE_RISK for imputation on full/pre-split data');

  // Imputation consuming test split output must be flagged.
  const imputeOnTest = {
    nodes: [
      { id: 'in', kind: 'input.timeseries', params: {}, position: null },
      { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8 }, position: null },
      { id: 'imp', kind: 'transform.impute', params: {}, position: null },
    ],
    edges: [
      { id: 'e1', from: { node: 'in', port: 'series' }, to: { node: 'sp', port: 'data' } },
      { id: 'e2', from: { node: 'sp', port: 'test' }, to: { node: 'imp', port: 'data' } },
    ],
  };
  const w2 = lintWorkflow(imputeOnTest).filter(w => w.code === 'LEAKAGE_RISK');
  assert.ok(w2.some(w => w.nodeId === 'imp' && String(w.message).includes('test')), 'expected LEAKAGE_RISK for imputation on test data');

  // Predict internal holdout is exempt (must not be flagged even when fed full/pre-split data).
  const predictExempt = {
    nodes: [
      { id: 'in', kind: 'input.timeseries', params: {}, position: null },
      { id: 'pred', kind: 'model.predict', params: {}, position: null },
      { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8 }, position: null },
    ],
    edges: [
      { id: 'e1', from: { node: 'in', port: 'series' }, to: { node: 'pred', port: 'data' } },
      { id: 'e2', from: { node: 'in', port: 'series' }, to: { node: 'sp', port: 'data' } },
    ],
  };
  const w3 = lintWorkflow(predictExempt).filter(w => w.code === 'LEAKAGE_RISK' && w.nodeId === 'pred');
  assert.equal(w3.length, 0, 'Predict internal holdout must be exempt from leakage lint');
});

test('merge/join determinism property: same inputs produce identical outputs across random cases', async () => {
  // small deterministic PRNG (mulberry32)
  function rng(seed) {
    let t = seed >>> 0;
    return () => { t += 0x6D2B79F5; let x = Math.imul(t ^ (t >>> 15), 1 | t); x ^= x + Math.imul(x ^ (x >>> 7), 61 | x); return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
  }
  const rand = rng(42);
  for (let i = 0; i < 25; i++) {
    const n = 5 + Math.floor(rand() * 10);
    const mk = (offset, name) => {
      const ts=[]; const vs=[];
      for (let j=0;j<n;j++){ ts.push(j*1000); const v = rand() < 0.2 ? null : Math.round((rand()*100 + offset)*100)/100; vs.push(v); }
      return seriesSet([mkSeries('s', ts, vs, { source_column: name })]);
    };
    const left = mk(0,'v');
    const right = mk(10,'w');
    const wf = workflow([
      { id: 'l', kind: 'input.timeseries', params: {}, position: null },
      { id: 'r', kind: 'input.timeseries', params: {}, position: null },
      { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'suffix', fill: i % 2 === 0 ? 'ffill' : 'linear' }, position: null },
    ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]);
    const r1 = await runOk(wf, { l: left, r: right });
    const r2 = await runOk(wf, { l: left, r: right });
    assert.deepEqual(r1.outputs.m.data, r2.outputs.m.data);
  }
});


test('split_columns: sharedColumns defaults include time + date_* and customization works', async () => {
  // Table path: date_ columns default-shared, custom sharedColumns respected.
  const table = {
    kind: 'Table',
    row_count: 2,
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1000] },
      { name: 'temp', type: 'Float64', values: [10, 20] },
      { name: 'humidity', type: 'Float64', values: [50, 60] },
      { name: 'date_day', type: 'Int64', values: [1, 2] },
      { name: 'date_month', type: 'Int64', values: [1, 1] },
      { name: 'sensor', type: 'String', values: ['a', 'a'] },
    ],
    metadata: {},
  };
  // default sharedColumns (null) => time + date_* shared into every output
  const def = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp', 'humidity'] }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: JSON.stringify(table) });
  const tOut = def.outputs.split['out:col:temp'];
  const hOut = def.outputs.split['out:col:humidity'];
  assert.deepEqual(tOut.series[0].timestamps_ms, [0, 1000]);
  assert.deepEqual(tOut.series[0].date_features.date_day, [1, 2]);
  assert.deepEqual(tOut.series[0].date_features.date_month, [1, 1]);
  assert.equal(tOut.series[0].date_features.sensor, undefined, 'non-date shared col not included by default');
  // humidity should not be duplicated as a date_feature on temp output
  assert.equal(tOut.series[0].date_features.humidity, undefined);

  // customization: share sensor explicitly, do not share date_month
  const custom = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp'], sharedColumns: ['time', 'date_day', 'sensor'] }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: JSON.stringify(table) });
  const cOut = custom.outputs.split['out:col:temp'];
  assert.deepEqual(cOut.series[0].date_features.date_day, [1, 2]);
  assert.deepEqual(cOut.series[0].date_features.sensor, ['a', 'a']);
  assert.equal(cOut.series[0].date_features.date_month, undefined, 'custom sharedColumns excludes date_month');
});

test('split_columns: table heuristic does not pick date_* as timestamp source', async () => {
  const table = {
    kind: 'Table',
    row_count: 3,
    columns: [
      { name: 'date_day', type: 'Int64', values: [1, 2, 3] },
      { name: 'ts', type: 'Int64', values: [100, 200, 300] },
      { name: 'value', type: 'Float64', values: [10, 20, 30] },
    ],
    metadata: {},
  };
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['value'] }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: JSON.stringify(table) });
  const out = result.outputs.split['out:col:value'];
  assert.deepEqual(out.series[0].timestamps_ms, [100, 200, 300], 'must use ts, not date_day');
});

test('split_columns + group_by_key: dynamic ports can be wired and executed through schema/engine', async () => {
  const table = {
    kind: 'Table',
    row_count: 4,
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1, 0, 1] },
      { name: 'temp', type: 'Float64', values: [10, 20, 30, 40] },
      { name: 'humidity', type: 'Float64', values: [1, 2, 3, 4] },
      { name: 'date_day', type: 'Int64', values: [1, 1, 2, 2] },
    ],
    metadata: {},
  };
  // Wire split dynamic output into a real downstream node (output.table accepts Table; TimeSeriesSet is accepted by Table port compatibility).
  const wf = workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp', 'humidity'] }, position: null },
    { id: 'outT', kind: 'output.table', params: {}, position: null },
  ], [
    edge('e1', 'in', 'data', 'split', 'data'),
    edge('e2', 'split', 'out:col:temp', 'outT', 'table'),
  ]);
  const v = validateWorkflow(wf);
  assert.equal(v.valid, true, JSON.stringify(v.errors));
  const result = await runOk(wf, { raw0: JSON.stringify(table) });
  // dynamic port was accepted by schema and executed end-to-end (sink ran)
  const temp = result.outputs.split['out:col:temp'];
  assert.ok(temp);
  assert.deepEqual(temp.series[0].values, [10, 20, 30, 40]);
  assert.deepEqual(temp.series[0].date_features.date_day, [1, 1, 2, 2]);
  // humidity output also produced with preserved metadata
  const hum = result.outputs.split['out:col:humidity'];
  assert.deepEqual(hum.series[0].values, [1, 2, 3, 4]);
});

test('group_by_key: selectedKeys array path and non-series_id keyColumns normalization', async () => {
  // multi-series weather-like fixture: group by region (not series_id)
  const ds = seriesSet([
    mkSeries([['region', 'US'], ['kind', 'temp']], [0, 1], [10, 11]),
    mkSeries([['region', 'EU'], ['kind', 'temp']], [0, 1], [20, 21]),
    mkSeries([['region', 'US'], ['kind', 'rain']], [0, 1], [1, 2]),
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region'], selectedKeys: ['US'] }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds });
  const usKey = 'out:series:' + encodeURIComponent('region=US');
  assert.ok(result.outputs.g[usKey], 'US output present');
  assert.equal(result.outputs.g[usKey].series.length, 2);
  // EU not selected as dynamic port but partitioned contains all
  assert.equal(result.outputs.g.partitioned.series.length, 3);

  // canonical key also accepted
  const result2 = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region'], selectedKeys: ['region=EU'] }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds });
  const euKey = 'out:series:' + encodeURIComponent('region=EU');
  assert.ok(result2.outputs.g[euKey]);
  assert.equal(result2.outputs.g[euKey].series.length, 1);
});

test('group_by_key: missing selected key errors explicitly (no silent empty output)', async () => {
  const ds = seriesSet([mkSeries([['region', 'US']], [0], [1])]);
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region'], selectedKeys: ['EU'] }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.equal(result.errors[0].code, 'COLUMN_MISSING');
});

test('group_by_key: dynamic series output can be wired through schema/engine', async () => {
  const ds = seriesSet([
    mkSeries([['region', 'US']], [0, 1], [10, 11]),
    mkSeries([['region', 'EU']], [0, 1], [20, 21]),
  ]);
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region'], selectedKeys: ['US'] }, position: null },
    { id: 'out', kind: 'output.table', params: {}, position: null },
  ], [
    edge('e1', 'in', 'series', 'g', 'data'),
    edge('e2', 'g', 'out:series:' + encodeURIComponent('region=US'), 'out', 'table'),
  ]);
  const v = validateWorkflow(wf);
  assert.equal(v.valid, true, JSON.stringify(v.errors));
  const result = await runOk(wf, { raw0: ds });
  assert.equal(result.outputs.g['out:series:' + encodeURIComponent('region=US')].series.length, 1);
});

test('merge: resample fill aligns mismatched frequencies and aggregates', async () => {
  // Two series with different step sizes; explicit resample resolves frequency mismatch.
  const left = seriesSet([mkSeries('a', [0, 1000, 2000, 3000], [1, 2, 3, 4], { source_column: 'v', frequency: '1000ms', timezone: 'UTC', unit: 'u' })]);
  const right = seriesSet([mkSeries('a', [0, 2000], [10, 30], { source_column: 'w', frequency: '2000ms', timezone: 'UTC', unit: 'u' })]);
  const result = await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', fill: 'resample', resampleFrequency: 2000, resampleAggregation: 'mean', columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]), { l: left, r: right });
  const out = result.outputs.m.data.series[0];
  // resampled to 2000ms buckets: 0->mean(1,2)=1.5, 2000->mean(3,4)=3.5
  assert.deepEqual(out.timestamps_ms, [0, 2000]);
  assert.deepEqual(out.values, [1.5, 3.5]);
  // right side resampled: 0->10, 2000->30
  assert.deepEqual(out.date_features.w, [10, 30]);
});

test('merge: concat allows different source_column series and supports columnUnion flag', async () => {
  // Different source_column names are not a schema mismatch for concat (they are series metadata).
  const a = seriesSet([mkSeries([['series_id','A']], [0],[1], { source_column: 'temp' })]);
  const b = seriesSet([mkSeries([['series_id','B']], [0],[2], { source_column: 'humidity' })]);

  const ok = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a, b });
  assert.equal(ok.outputs.m.data.series.length, 2);

  // columnUnion also accepted
  const ok2 = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat', columnUnion: true }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a, b });
  assert.equal(ok2.outputs.m.data.series.length, 2);
});

test('merge: frequency mismatch is a hard error without explicit resample', async () => {
  const left = seriesSet([mkSeries('a', [0, 1000], [1,2], { frequency: '1000ms' })]);
  const right = seriesSet([mkSeries('a', [0, 2000], [1,2], { frequency: '2000ms' })]);
  const err = await runWorkflow(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer' }, position: null },
  ], [edge('e1','l','series','m','in_0'), edge('e2','r','series','m','in_1')]), { l: left, r: right }, { backend: 'inline' });
  assert.equal(err.status, 'error');
  assert.equal(err.errors[0].code, 'FREQUENCY_MISMATCH');
});

test('merge join collision policy error on real collision', () => {
  const execMerge = getExecutor('transform.merge', 1);
  const ctx = (inputs, params={}) => ({ node: { id: 'm', kind: 'transform.merge' }, inputs, params, workflow: { nodes: [] } });
  const left = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1,2], values:[10,20], date_features:{} }] };
  const right = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1,2], values:[1,2], date_features:{} }] };
  assert.throws(
    () => execMerge(ctx({ in_0: left, in_1: right }, { mode:'join', columnCollisionPolicy:'error', joinKeys:['time'] })),
    (err) => err.code === 'MERGE_SCHEMA_MISMATCH'
  );
});

test('merge join collision policy suffix on real collision', () => {
  const execMerge = getExecutor('transform.merge', 1);
  const ctx = (inputs, params={}) => ({ node: { id: 'm', kind: 'transform.merge' }, inputs, params, workflow: { nodes: [] } });
  const left = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1,2], values:[10,20], date_features:{} }] };
  const right = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1,2], values:[1,2], date_features:{} }] };
  const r = execMerge(ctx({ in_0: left, in_1: right }, { mode:'join', columnCollisionPolicy:'suffix', joinKeys:['time'] }));
  const s = r.data.series[0];
  assert.deepEqual(s.values, [10,20]); // left primary
  const dfKeys = Object.keys(s.date_features || {});
  const suffixed = dfKeys.find((k) => k.includes('__in1'));
  assert.ok(suffixed, `expected suffixed collision column, got ${JSON.stringify(dfKeys)}`);
  assert.deepEqual(s.date_features[suffixed], [1,2]);
});

test('merge: unknown non-in_* ports are rejected when in_* ports are present', () => {
  const execMerge = getExecutor('transform.merge', 1);
  const ctx = (inputs, params={}) => ({ node: { id: 'm', kind: 'transform.merge' }, inputs, params, workflow: { nodes: [] } });
  const a = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1], values:[1], date_features:{} }] };
  const b = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1], values:[2], date_features:{} }] };
  assert.throws(
    () => execMerge(ctx({ in_0: a, in_1: b, data: a }, { mode:'join', joinKeys:['time'] })),
    (err) => err.code === 'INPUT_PARSE_ERROR' && /unknown input port/.test(err.message)
  );
});

test('merge join coalesce conflicting non-null keeps deterministic left value', () => {
  const execMerge = getExecutor('transform.merge', 1);
  const ctx = (inputs, params={}) => ({ node: { id: 'm', kind: 'transform.merge' }, inputs, params, workflow: { nodes: [] } });
  const left = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1,2], values:[10,null], date_features:{} }] };
  const right = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'value',labels:{}}, timestamps_ms:[1,2], values:[99,2], date_features:{} }] };
  const r = execMerge(ctx({ in_0: left, in_1: right }, { mode:'join', columnCollisionPolicy:'coalesce', joinKeys:['time'] }));
  const s = r.data.series[0];
  assert.deepEqual(s.values, [10,2]);
});

test('merge join aligns multi-series by series key and time', () => {
  const execMerge = getExecutor('transform.merge', 1);
  const ctx = (inputs, params={}) => ({ node: { id: 'm', kind: 'transform.merge' }, inputs, params, workflow: { nodes: [] } });
  const a = { kind:'TimeSeriesSet', series: [
    { metadata:{key:[['id','A']],source_column:'x',labels:{}}, timestamps_ms:[1,2], values:[1,2], date_features:{} },
    { metadata:{key:[['id','B']],source_column:'x',labels:{}}, timestamps_ms:[1,2], values:[10,20], date_features:{} },
  ]};
  const b = { kind:'TimeSeriesSet', series: [
    { metadata:{key:[['id','A']],source_column:'y',labels:{}}, timestamps_ms:[2,3], values:[200,300], date_features:{} },
    { metadata:{key:[['id','B']],source_column:'y',labels:{}}, timestamps_ms:[2,3], values:[2000,3000], date_features:{} },
  ]};
  const r = execMerge(ctx({ in_0: a, in_1: b }, { mode:'join', joinType:'outer', joinKeys:['time'] }));
  assert.equal(r.data.series.length, 2);
  const sA = r.data.series.find((s) => s.metadata.key[0][1] === 'A');
  const sB = r.data.series.find((s) => s.metadata.key[0][1] === 'B');
  assert.deepEqual(sA.timestamps_ms, [1,2,3]);
  assert.deepEqual(sA.values, [1,2,null]);
  assert.deepEqual(sA.date_features.y, [null,200,300]);
  assert.deepEqual(sB.timestamps_ms, [1,2,3]);
  assert.deepEqual(sB.values, [10,20,null]);
  assert.deepEqual(sB.date_features.y, [null,2000,3000]);
});

test('merge rejects invalid dynamic input port name (no silent drop)', () => {
  const execMerge = getExecutor('transform.merge', 1);
  const ctx = (inputs, params={}) => ({ node: { id: 'm', kind: 'transform.merge' }, inputs, params, workflow: { nodes: [] } });
  const s = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'v',labels:{}}, timestamps_ms:[1], values:[1], date_features:{} }] };
  assert.throws(
    () => execMerge(ctx({ in_0: s, in_1: s, in_foo: s }, { mode:'join' })),
    (err) => err.code === 'INPUT_PARSE_ERROR'
  );
});

test('merge rejects invalid fill gap params', () => {
  const execMerge = getExecutor('transform.merge', 1);
  const ctx = (inputs, params={}) => ({ node: { id: 'm', kind: 'transform.merge' }, inputs, params, workflow: { nodes: [] } });
  const s = { kind:'TimeSeriesSet', series: [{ metadata:{key:[['id','s']],source_column:'v',labels:{}}, timestamps_ms:[1], values:[1], date_features:{} }] };
  assert.throws(
    () => execMerge(ctx({ in_0: s, in_1: s }, { mode:'join', fill:'ffill', ffillMaxGap:-1 })),
    (err) => err.code === 'FILL_INVALID'
  );
});

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines[0].split(',');
  return lines.slice(1).filter(Boolean).map((line) => {
    const cols = line.split(',');
    const out = {};
    headers.forEach((h, i) => out[h] = cols[i] ?? '');
    return out;
  });
}

test('fixtures/multi-series.csv: group_by_key and temporal_split operate on real fixture data', async () => {
  const rows = parseCsv(fs.readFileSync(path.join(FIXTURES, 'multi-series.csv'), 'utf8'));
  const byId = new Map();
  for (const r of rows) {
    const id = r.series_id;
    if (!byId.has(id)) byId.set(id, { ts: [], v: [] });
    byId.get(id).ts.push(Number(r.timestamp));
    byId.get(id).v.push(Number(r.value));
  }
  const ds = seriesSet([...byId.entries()].map(([id, d]) => mkSeries([['series_id', id]], d.ts, d.v, { source_column: 'value' })));
  const grouped = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['series_id'], selectedKeys: 'all' }, position: null },
  ], [edge('e1','in','series','g','data')]), { raw0: ds });
  assert.equal(grouped.outputs.g.partitioned.series.length, 2);
  assert.ok(grouped.outputs.g['out:series:' + encodeURIComponent('series_id=alpha')]);
  assert.ok(grouped.outputs.g['out:series:' + encodeURIComponent('series_id=beta')]);

  const split = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.5 }, position: null },
  ], [edge('e1','in','series','sp','data')]), { raw0: grouped.outputs.g.partitioned });
  assert.equal(split.outputs.sp.train.series.length, 2);
  assert.equal(split.outputs.sp.test.series.length, 2);
});

test('fixtures/dirty-weather.csv: split_columns/merge edge case on real weather-shaped fixture', async () => {
  const csv = fs.readFileSync(path.join(FIXTURES, 'dirty-weather.csv'), 'utf8');
  // Real fixture path: parse actual CSV through input.table, then split real weather columns.
  const split = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp' }, position: null },
    { id: 's', kind: 'transform.split_columns', params: { valueColumns: ['temperature_c', 'humidity_pct', 'wind_kph'] }, position: null },
  ], [edge('e1', 'in', 'data', 's', 'data')]), { raw0: csv });

  const temp = split.outputs.s['out:col:temperature_c'];
  const hum = split.outputs.s['out:col:humidity_pct'];
  const wind = split.outputs.s['out:col:wind_kph'];
  assert.ok(temp && hum && wind);
  // Fixture has 6 rows (including NA/NaN/empty/not_a_number/missing-time gap) -> all preserved as rows.
  assert.equal(temp.series[0].timestamps_ms.length, 6);
  assert.deepEqual(temp.series[0].timestamps_ms, hum.series[0].timestamps_ms);
  assert.deepEqual(temp.series[0].timestamps_ms, wind.series[0].timestamps_ms);
  // Edge-case values from real fixture: numeric parsed; NA/empty become null; NaN/not_a_number preserved as sentinels/strings per parser.
  assert.equal(temp.series[0].values[0], 5.1);
  assert.equal(temp.series[0].values[1], 5.4);
  assert.equal(temp.series[0].values[2], null);      // empty
  assert.equal(temp.series[0].values[3], 6.0);
  assert.equal(temp.series[0].values[4], 'not_a_number'); // unparseable string preserved (no silent coercion)
  assert.equal(temp.series[0].values[5], 6.8);
  assert.equal(hum.series[0].values[0], 80);
  assert.equal(hum.series[0].values[1], null);       // NA
  assert.equal(hum.series[0].values[3], 77);
  // wind_kph has NaN literal in fixture -> preserved as NaN sentinel ('NaN') or null depending on parser; assert it's not a finite number
  const w2 = wind.series[0].values[2];
  assert.ok(w2 === null || w2 === 'NaN' || (typeof w2 === 'number' && Number.isNaN(w2)));

  // Merge two real weather column outputs back together (concat) — real fixture-derived series.
  const mergeExec = getExecutor('transform.merge', 1);
  const merged = await mergeExec({
    inputs: { in_0: temp, in_1: hum },
    params: { mode: 'concat', columnUnion: true },
    node: { id: 'm', kind: 'transform.merge' },
  });
  assert.equal(merged.data.series.length, 2);
  const byCol = new Map(merged.data.series.map((s) => [s.metadata.source_column, s]));
  assert.deepEqual(byCol.get('temperature_c').values, temp.series[0].values);
  assert.deepEqual(byCol.get('humidity_pct').values, hum.series[0].values);
  assert.deepEqual(byCol.get('temperature_c').timestamps_ms, temp.series[0].timestamps_ms);
});

test('merge: join with >2 dynamic inputs (in_0..in_2) coalesces deterministically', async () => {
  const a = seriesSet([mkSeries([['city','A']], [0, 1000], [1, null], { source_column: 'temp', unit: null, timezone: 'UTC' })]);
  const b = seriesSet([mkSeries([['city','A']], [0, 1000], [null, 2], { source_column: 'temp', unit: null, timezone: 'UTC' })]);
  const c = seriesSet([mkSeries([['city','A']], [0, 1000], [null, 3], { source_column: 'humidity', unit: null, timezone: 'UTC' })]);
  const result = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'c', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'coalesce' }, position: null },
  ], [
    edge('e1','a','series','m','in_0'),
    edge('e2','b','series','m','in_1'),
    edge('e3','c','series','m','in_2'),
  ]), { a, b, c });
  const out = result.outputs.m.data.series[0];
  assert.deepEqual(out.timestamps_ms, [0, 1000]);
  assert.deepEqual(out.values, [1, 2]); // temp coalesced across in_0/in_1
  assert.deepEqual(out.date_features.humidity, [null, 3]); // from in_2
});

test('split_columns: Table-path preserves dataset metadata and splitRole/stats', async () => {
  const table = {
    kind: 'Table',
    row_count: 2,
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1000] },
      { name: 'temp', type: 'Float64', values: [10, 20] },
      { name: 'humidity', type: 'Float64', values: [50, 60] },
      { name: 'date_day', type: 'Int64', values: [1, 2] },
    ],
    metadata: { source: 'weather', labels: { splitRole: 'train' } },
    stats: { rows: 2 },
  };
  const exec = getExecutor('transform.split_columns', 1);
  const out = await exec({
    inputs: { data: table },
    params: { valueColumns: ['temp', 'humidity'] },
    node: { id: 'split', kind: 'transform.split_columns' },
  });
  const temp = out['out:col:temp'];
  const hum = out['out:col:humidity'];
  assert.ok(temp);
  assert.ok(hum);
  assert.equal(temp.kind, 'TimeSeriesSet');
  assert.deepEqual(temp.dataset, { source: 'weather', labels: { splitRole: 'train' } });
  assert.equal(temp.series[0].metadata.labels.splitRole, 'train');
  assert.deepEqual(temp.series[0].stats, { rows: 2 });
  assert.deepEqual(temp.series[0].values, [10, 20]);
  assert.deepEqual(temp.series[0].date_features.date_day, [1, 2]);
  assert.deepEqual(hum.series[0].values, [50, 60]);
  assert.equal(hum.series[0].metadata.source_column, 'humidity');
});

test('temporal_split: shuffle uses seed deterministically (fraction)', async () => {
  const ds = seriesSet([mkSeries('a', [0,1,2,3,4,5,6,7,8,9], [0,1,2,3,4,5,6,7,8,9])]);
  const mk = (seed) => workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.6, shuffle: true, seed }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]);
  const a = await runOk(mk(42), { raw0: ds });
  const b = await runOk(mk(42), { raw0: ds });
  const c = await runOk(mk(7), { raw0: ds });
  assert.deepEqual(a.outputs.sp.train.series[0].values, b.outputs.sp.train.series[0].values);
  assert.deepEqual(a.outputs.sp.test.series[0].values, b.outputs.sp.test.series[0].values);
  assert.notDeepEqual(a.outputs.sp.train.series[0].values, c.outputs.sp.train.series[0].values);
  // not the contiguous prefix (shuffle actually applied)
  assert.notDeepEqual(a.outputs.sp.train.series[0].values, [0,1,2,3,4,5]);
  const all = [...a.outputs.sp.train.series[0].values, ...a.outputs.sp.test.series[0].values].sort((x,y)=>x-y);
  assert.deepEqual(all, [0,1,2,3,4,5,6,7,8,9]);
});

test('merge: no false collision when source_column also appears in date_features', async () => {
  const s = mkSeries('a', [0, 1000], [1, 2], { source_column: 'value' });
  s.date_features = { value: [1, 2], temp: [5, 6] };
  const left = seriesSet([s]);
  const right = seriesSet([mkSeries('a', [0, 1000], [9, 9], { source_column: 'temp2' })]);
  const exec = getExecutor('transform.merge', 1);
  const result = await exec({
    inputs: { in_0: left, in_1: right },
    params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'error' },
    node: { id: 'm', kind: 'transform.merge' },
  });
  const out = result.data.series[0];
  assert.deepEqual(out.values, [1, 2]);
  assert.deepEqual(out.date_features.temp, [5, 6]);
  assert.deepEqual(out.date_features.temp2, [9, 9]);
});

test('merge: join deterministic across repeated runs', async () => {
  const a = seriesSet([mkSeries([['id','A']], [0,1000,2000], [1,null,3], { source_column: 'temp', unit: null, timezone: 'UTC' })]);
  const b = seriesSet([mkSeries([['id','A']], [0,1000,2000], [null,2,null], { source_column: 'temp', unit: null, timezone: 'UTC' })]);
  const c = seriesSet([mkSeries([['id','A']], [0,1000,2000], [5,6,7], { source_column: 'hum', unit: null, timezone: 'UTC' })]);
  const wf = workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'c', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', columnCollisionPolicy: 'coalesce' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1'), edge('e3','c','series','m','in_2')]);
  const r1 = await runOk(wf, { a, b, c });
  const r2 = await runOk(wf, { a, b, c });
  assert.deepEqual(r1.outputs.m.data, r2.outputs.m.data);
});


test('split_columns: sharedColumns defaults to time+date_* and custom sharedColumns honored (Table path)', async () => {
  const table = {
    kind: 'Table',
    row_count: 3,
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1000, 2000] },
      { name: 'temp', type: 'Float64', values: [10, 20, 30] },
      { name: 'humidity', type: 'Float64', values: [50, 60, 70] },
      { name: 'date_hour', type: 'Int64', values: [0, 1, 2] },
      { name: 'date_dow', type: 'Int64', values: [1, 1, 1] },
      { name: 'region', type: 'String', values: ['a','a','a'] },
    ],
    metadata: {},
  };
  // default sharedColumns: time + date_*
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp', 'humidity'] }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: table });
  const t = result.outputs.split['out:col:temp'];
  assert.deepEqual(t.series[0].timestamps_ms, [0,1000,2000]);
  assert.deepEqual(t.series[0].date_features.date_hour, [0,1,2]);
  assert.deepEqual(t.series[0].date_features.date_dow, [1,1,1]);
  assert.equal(Object.prototype.hasOwnProperty.call(t.series[0].date_features || {}, 'region'), false);

  // custom sharedColumns
  const result2 = await runOk(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp'], sharedColumns: ['time', 'region'] }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: table });
  const t2 = result2.outputs.split['out:col:temp'];
  assert.deepEqual(t2.series[0].date_features?.region, ['a','a','a']);
  assert.equal(Object.prototype.hasOwnProperty.call(t2.series[0].date_features || {}, 'date_hour'), false);
});

test('split_columns: encodes special chars in column names safely', async () => {
  const ds = seriesSet([
    mkSeries([['series','profit!']], [0, 1], [1, 2], { source_column: 'profit!' }),
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['profit!'] }, position: null },
  ], [edge('e1', 'in', 'series', 'split', 'data')]), { raw0: ds });
  const port = Object.keys(result.outputs.split).find((k) => k.startsWith('out:col:'));
  assert.ok(port);
  assert.equal(port.includes('!'), false); // encoded
  assert.deepEqual(result.outputs.split[port].series[0].values, [1,2]);
  // port name must be schema-valid
  const { validatePortName } = await import('../src/ids.js');
  assert.equal(validatePortName(port), null);
});

test('group_by_key: selectedKeys array path with non-default keyColumns', async () => {
  const ds = seriesSet([
    mkSeries([['region','US'], ['product','A']], [0, 1], [1, 2], { source_column: 'value' }),
    mkSeries([['region','EU'], ['product','A']], [0, 1], [3, 4], { source_column: 'value' }),
    mkSeries([['region','US'], ['product','B']], [0, 1], [5, 6], { source_column: 'value' }),
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region'], selectedKeys: ['US'] }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds });
  const keys = Object.keys(result.outputs.g).filter((k) => k.startsWith('out:series:'));
  assert.equal(keys.length, 1);
  assert.match(keys[0], /region%3DUS/);
  const out = result.outputs.g[keys[0]];
  assert.equal(out.series.length, 2); // both US series
});

test('group_by_key: ambiguous raw selectedKey for multi-column key errors clearly', async () => {
  const ds = seriesSet([
    mkSeries([['region','US'], ['product','A']], [0], [1], { source_column: 'value' }),
    mkSeries([['region','EU'], ['product','US']], [0], [2], { source_column: 'value' }),
  ]);
  const res = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region','product'], selectedKeys: ['US'] }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(res.status, 'error');
  assert.match(res.errors[0].message, /ambiguous|canonical/);
});

test('merge: 3-input join is deterministic and ordered by input port index', async () => {
  const a = seriesSet([mkSeries([['series','x']], [0, 1000], [1, 2], { source_column: 'a', frequency: '1s' })]);
  const b = seriesSet([mkSeries([['series','x']], [0, 1000], [10, 20], { source_column: 'b', frequency: '1s' })]);
  const c = seriesSet([mkSeries([['series','x']], [0, 1000], [100, 200], { source_column: 'c', frequency: '1s' })]);
  const result = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'c', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', joinKeys: ['time'], fill: 'none' }, position: null },
  ], [
    edge('e0', 'a', 'series', 'm', 'in_0'),
    edge('e1', 'b', 'series', 'm', 'in_1'),
    edge('e2', 'c', 'series', 'm', 'in_2'),
  ]), { a, b, c });
  const out = result.outputs.m.data;
  assert.equal(out.series.length, 1);
  assert.deepEqual(out.series[0].timestamps_ms, [0, 1000]);
  assert.deepEqual(out.series[0].values, [1, 2]); // primary from in_0 (a)
  assert.deepEqual(out.series[0].date_features.b, [10, 20]);
  assert.deepEqual(out.series[0].date_features.c, [100, 200]);
});

test('merge: resample fill aligns grids and reports resampled frequency', async () => {
  const a = seriesSet([mkSeries([['series','x']], [0, 2000], [1, 3], { source_column: 'a', frequency: '2s' })]);
  const b = seriesSet([mkSeries([['series','x']], [0, 1000, 2000], [10, 20, 30], { source_column: 'b', frequency: '1s' })]);
  const result = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', joinKeys: ['time'], fill: 'resample', resampleFrequency: 1000, resampleAggregation: 'mean' }, position: null },
  ], [
    edge('e0', 'a', 'series', 'm', 'in_0'),
    edge('e1', 'b', 'series', 'm', 'in_1'),
  ]), { a, b });
  const s = result.outputs.m.data.series[0];
  assert.deepEqual(s.timestamps_ms, [0, 1000, 2000]);
  // a was resampled to 1s grid: 0->1, 1000->null, 2000->3
  assert.deepEqual(s.values, [1, null, 3]);
  assert.deepEqual(s.date_features.b, [10, 20, 30]);
  assert.equal(s.metadata.frequency, 1000);
});

test('merge: concat columnUnion unions differing date_feature schemas', async () => {
  const tableA = { kind:'Table', row_count:1, columns:[{name:'time',type:'Int64',values:[0]},{name:'value',type:'Float64',values:[1]},{name:'temp',type:'Float64',values:[10]}], metadata:{} };
  const tableB = { kind:'Table', row_count:1, columns:[{name:'time',type:'Int64',values:[1]},{name:'value',type:'Float64',values:[2]},{name:'humidity',type:'Float64',values:[50]}], metadata:{} };
  // build two series sets with different date_feature schemas via split_columns
  const prep = await runOk(workflow([
    { id: 'ta', kind: 'input.table', params: {}, position: null },
    { id: 'tb', kind: 'input.table', params: {}, position: null },
    { id: 'sa', kind: 'transform.split_columns', params: { valueColumns: ['value'], sharedColumns: ['time','temp'] }, position: null },
    { id: 'sb', kind: 'transform.split_columns', params: { valueColumns: ['value'], sharedColumns: ['time','humidity'] }, position: null },
  ], [
    edge('e1','ta','data','sa','data'),
    edge('e2','tb','data','sb','data'),
  ]), { ta: tableA, tb: tableB });
  const a = prep.outputs.sa['out:col:value'];
  const b = prep.outputs.sb['out:col:value'];
  // give them distinct series keys to avoid collision confusion
  a.series[0].metadata.key = [['series','a']];
  b.series[0].metadata.key = [['series','b']];

  const exec = getExecutor('transform.merge', 1);
  // without union -> schema mismatch
  assert.throws(
    () => exec({ node:{id:'m',kind:'transform.merge',params:{ mode:'concat', columnUnion:false }}, params:{ mode:'concat', columnUnion:false }, inputs:{ in_0:a, in_1:b } }),
    (e) => e?.code === 'MERGE_SCHEMA_MISMATCH'
  );

  const ok = exec({ node:{id:'m',kind:'transform.merge',params:{ mode:'concat', columnUnion:true, seriesKeyCollisionPolicy:'error' }}, params:{ mode:'concat', columnUnion:true, seriesKeyCollisionPolicy:'error' }, inputs:{ in_0:a, in_1:b } });
  const out = ok.data.series;
  assert.equal(out.length, 2);
  assert.deepEqual(out[0].date_features.temp, [10]);
  assert.deepEqual(out[0].date_features.humidity, [null]);
  assert.deepEqual(out[1].date_features.temp, [null]);
  assert.deepEqual(out[1].date_features.humidity, [50]);
});

test('merge: column collision policies (error/suffix/coalesce) and coalesce winner is deterministic', async () => {
  const left = seriesSet([mkSeries([['series','x']], [0, 1000], [1, null], { source_column: 'v', frequency: '1s' })]);
  const right = seriesSet([mkSeries([['series','x']], [0, 1000], [999, 2], { source_column: 'v', frequency: '1s' })]);

  // coalesce (default): left wins when both non-null, right fills nulls
  const coalesced = await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', joinKeys: ['time'], columnCollisionPolicy: 'coalesce' }, position: null },
  ], [edge('e0','l','series','m','in_0'), edge('e1','r','series','m','in_1')]), { l: left, r: right });
  assert.deepEqual(coalesced.outputs.m.data.series[0].values, [1, 2]); // left non-null kept at t=0, right fills t=1000

  // suffix
  const suffixed = await runOk(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', joinKeys: ['time'], columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e0','l','series','m','in_0'), edge('e1','r','series','m','in_1')]), { l: left, r: right });
  const sfx = suffixed.outputs.m.data.series[0];
  assert.deepEqual(sfx.values, [1, null]); // left kept as primary
  assert.deepEqual(sfx.date_features['v__in1'], [999, 2]);

  // error
  const err = await runWorkflow(workflow([
    { id: 'l', kind: 'input.timeseries', params: {}, position: null },
    { id: 'r', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', joinKeys: ['time'], columnCollisionPolicy: 'error' }, position: null },
  ], [edge('e0','l','series','m','in_0'), edge('e1','r','series','m','in_1')]), { l: left, r: right }, { backend: 'inline' });
  assert.equal(err.status, 'error');
  assert.equal(err.errors[0].code, 'MERGE_SCHEMA_MISMATCH');
});

test('merge: inner/left/right do not emit spurious empty series for non-matching keys', async () => {
  const a = seriesSet([mkSeries([['series','A']], [0, 1000], [1, 2], { source_column: 'v', frequency: '1s' })]);
  const b = seriesSet([mkSeries([['series','B']], [0, 1000], [10, 20], { source_column: 'v', frequency: '1s' })]);
  const inner = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'inner', joinKeys: ['time','seriesKey'] }, position: null },
  ], [edge('e0','a','series','m','in_0'), edge('e1','b','series','m','in_1')]), { a, b });
  assert.equal(inner.outputs.m.data.series.length, 0);

  const left = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'left', joinKeys: ['time','seriesKey'] }, position: null },
  ], [edge('e0','a','series','m','in_0'), edge('e1','b','series','m','in_1')]), { a, b });
  assert.equal(left.outputs.m.data.series.length, 1);
  assert.equal(left.outputs.m.data.series[0].metadata.key[0][1], 'A');
});

test('merge: invalid fill params and duplicate timestamps are rejected', async () => {
  const a = seriesSet([mkSeries([['series','x']], [0, 1000], [1, 2], { source_column: 'v' })]);
  const b = seriesSet([mkSeries([['series','x']], [0, 1000], [3, 4], { source_column: 'v2' })]);
  const badGap = await runWorkflow(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', fill: 'ffill', ffillMaxGap: -1 }, position: null },
  ], [edge('e0','a','series','m','in_0'), edge('e1','b','series','m','in_1')]), { a, b }, { backend: 'inline' });
  assert.equal(badGap.status, 'error');
  assert.equal(badGap.errors[0].code, 'FILL_INVALID');

  const dup = seriesSet([mkSeries([['series','x']], [0, 0], [1, 2], { source_column: 'v' })]);
  const dupRes = await runWorkflow(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer' }, position: null },
  ], [edge('e0','a','series','m','in_0'), edge('e1','b','series','m','in_1')]), { a: dup, b }, { backend: 'inline' });
  assert.equal(dupRes.status, 'error');
});

test('merge: concat collision rename keeps key and labels consistent', async () => {
  const a = seriesSet([mkSeries([['series','x']], [0], [1], { source_column: 'v' })]);
  const b = seriesSet([mkSeries([['series','x']], [1], [2], { source_column: 'v' })]);
  const res = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat', seriesKeyCollisionPolicy: 'rename' }, position: null },
  ], [edge('e0','a','series','m','in_0'), edge('e1','b','series','m','in_1')]), { a, b });
  const renamed = res.outputs.m.data.series.find((s) => (s.metadata.labels || {}).__input === '1');
  const labels = renamed.metadata.labels || {};
  const keyPairs = renamed.metadata.key || [];
  // every key pair should be reflected in labels
  for (const [k,v] of keyPairs) {
    assert.equal(String(labels[k]), String(v));
  }
  assert.equal(labels.__input, '1');
});

test('multi-series fixture: group_by_key partitions by series_id and merge joins deterministically', async () => {
  const csv = fs.readFileSync(path.join(FIXTURES, 'multi-series.csv'), 'utf8');
  const ds = await runOk(workflow([
    { id: 'd', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['series_id'], selectedKeys: 'all' }, position: null },
  ], [edge('e1','d','series','g','data')]), { raw0: csv });
  const grouped = ds.outputs.g;
  assert.ok(grouped.partitioned.series.length >= 2);
  const keys = Object.keys(grouped).filter(k => k.startsWith('out:series:')).sort();
  assert.ok(keys.length >= 2);

  // merge back two groups deterministically
  const seriesKeys = Object.keys(grouped).filter((k) => k.startsWith('out:series:')).sort();
  assert.ok(seriesKeys.length >= 2);
  // use the partitioned output through a merge as a 2-input concat smoke test over real fixture data
  const sA = grouped[seriesKeys[0]];
  const sB = grouped[seriesKeys[1]];
  const merged = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat', columnUnion: true, seriesKeyCollisionPolicy: 'rename' }, position: null },
  ], [edge('e0','a','series','m','in_0'), edge('e1','b','series','m','in_1')]), { a: sA, b: sB });
  assert.equal(merged.outputs.m.data.series.length, sA.series.length + sB.series.length);
});

test('dirty-weather fixture: split_columns exposes selected weather columns', async () => {
  const csv = fs.readFileSync(path.join(FIXTURES, 'dirty-weather.csv'), 'utf8');
  const res = await runOk(workflow([
    { id: 'd', kind: 'input.table', params: { timeColumn: 'timestamp' }, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temperature_c', 'humidity_pct'] }, position: null },
  ], [edge('e1','d','data','split','data')]), { raw0: csv });
  const t = res.outputs.split['out:col:temperature_c'];
  const h = res.outputs.split['out:col:humidity_pct'];
  assert.ok(t);
  assert.ok(h);
  assert.ok(t.series[0].timestamps_ms.length > 0);
  assert.deepEqual(t.series[0].timestamps_ms, h.series[0].timestamps_ms);
});

test('split_columns: rejects malformed table input instead of throwing raw errors', async () => {
  const badTables = [
    { kind: 'Table', columns: 'nope' },
    { kind: 'Table', columns: [null] },
    { kind: 'Table', columns: [{ name: 'time', values: [1] }, { name: 'time', values: [2] }] },
    { kind: 'Table', columns: [{ name: 'x', values: {} }] },
    { kind: 'Table', row_count: 2, columns: [{ name: 'time', values: [1] }] },
  ];
  for (const raw0 of badTables) {
    const result = await runWorkflow(workflow([
      { id: 'in', kind: 'input.timeseries', params: {}, position: null },
      { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['x'] }, position: null },
    ], [edge('e1', 'in', 'series', 'split', 'data')]), { raw0 }, { backend: 'inline' });
    assert.equal(result.status, 'error');
    assert.ok(result.errors?.length > 0);
    // should be a structured error code, not an uncaught TypeError
    assert.match(String(result.errors[0].code), /INPUT_PARSE|DUPLICATE_COLUMN|INVALID_/);
  }
});

test('split_columns: lone-surrogate column name does not throw raw URIError', async () => {
  const lone = 'bad\uD800col';
  const ds = {
    kind: 'Table',
    row_count: 2,
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1] },
      { name: lone, type: 'Float64', values: [10, 20] },
    ],
    metadata: {},
  };
  // valueColumns omitted so the lone-surrogate column is selected by default and encoded into a port name.
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: {}, position: null },
  ], [edge('e1', 'in', 'series', 'split', 'data')]), { raw0: ds }, { backend: 'inline' });
  // Must not crash the process with URIError; should return structured error.
  assert.equal(result.status, 'error');
  assert.ok(result.errors?.length > 0);
  assert.notEqual(result.errors[0].code, undefined);
});

test('group_by_key: lone-surrogate key does not throw raw URIError', async () => {
  const lone = 'x\uD800y';
  const ds = seriesSet([
    mkSeries([['series_id', lone]], [0, 1], [1, 2], { source_column: 'value' }),
  ]);
  // selectedKeys=all exposes the key derived from data; key contains lone surrogate.
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['series_id'], selectedKeys: 'all' }, position: null },
  ], [edge('e1', 'in', 'series', 'g', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.ok(result.errors?.length > 0);
});

test('temporal_split: cutoff+shuffle is rejected explicitly (unsupported combo)', async () => {
  const ds = seriesSet([mkSeries([['series','value']], [0, 1, 2, 3], [10, 20, 30, 40])]);
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'ts', kind: 'transform.temporal_split', params: { mode: 'cutoff', cutoffTime: 2, shuffle: true }, position: null },
  ], [edge('e1', 'in', 'series', 'ts', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.equal(result.errors?.[0]?.code, 'TEMPORAL_SPLIT_INVALID');
  assert.match(String(result.errors?.[0]?.message || ''), /shuffle|cutoff/i);
});

test('temporal_split: global fraction with uneven series lengths uses global reference index', async () => {
  const ds = seriesSet([
    mkSeries([['series','a']], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [0,1,2,3,4,5,6,7,8,9]),
    mkSeries([['series','b']], [0, 1, 2, 3, 4], [10,11,12,13,14]),
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'ts', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.8, seriesMode: 'global' }, position: null },
  ], [edge('e1', 'in', 'series', 'ts', 'data')]), { raw0: ds });
  const train = result.outputs.ts.train;
  const test = result.outputs.ts.test;
  // Reference series has length 10, global index = floor(10*0.8)=8.
  // Series a (len 10) should get 8 train / 2 test.
  // Series b (len 5) should be clamped to global index 8 => 5 train / 0 test (not per-series 4/1).
  const aTrain = train.series.find(s => String(s.metadata.key).includes('a'));
  const aTest = test.series.find(s => String(s.metadata.key).includes('a'));
  const bTrain = train.series.find(s => String(s.metadata.key).includes('b'));
  const bTest = test.series.find(s => String(s.metadata.key).includes('b'));
  assert.equal(aTrain.values.length, 8);
  assert.equal(aTest.values.length, 2);
  assert.equal(bTrain.values.length, 5);
  assert.equal(bTest.values.length, 0);
});

test('temporal_split: group mode rejects gap and groupColumn length mismatch', async () => {
  const exec = getExecutor('transform.temporal_split', 1);
  const node = { id: 'ts', kind: 'transform.temporal_split' };
  const ds = seriesSet([
    { ...mkSeries([['series','value']], [0,1,2], [1,2,3]), date_features: { grp: ['a','a'] } }, // length mismatch
  ]);
  await assert.rejects(
    async () => exec({ node, params: { mode: 'group', groupColumn: 'grp' }, inputs: { data: ds } }),
    { code: 'TEMPORAL_SPLIT_INVALID' }
  );

  const ds2 = seriesSet([
    { ...mkSeries([['series','value']], [0,1,2,3], [1,2,3,4]), date_features: { grp: ['a','a','b','b'] } },
  ]);
  await assert.rejects(
    async () => exec({ node, params: { mode: 'group', groupColumn: 'grp', gap: 1 }, inputs: { data: ds2 } }),
    { code: 'TEMPORAL_SPLIT_INVALID' }
  );
});

test('merge: resample preserves bigint timestamps', async () => {
  const exec = getExecutor('transform.merge', 1);
  const a = seriesSet([mkSeries([['series','a']], [0n, 10n, 20n], [1, 2, 3], { source_column: 'a', frequency: '10ms' })]);
  const b = seriesSet([mkSeries([['series','b']], [0n, 10n, 20n], [4, 5, 6], { source_column: 'b', frequency: '10ms' })]);
  const out = await exec({
    params: { mode: 'join', joinType: 'outer', joinKeys: ['time'], fill: 'resample', resampleFrequency: '10ms', resampleAggregation: 'last' },
    inputs: { in_0: a, in_1: b },
  });
  const ts = out.data.series[0].timestamps_ms;
  assert.ok(ts.length > 0);
  assert.equal(typeof ts[0], 'bigint');
  assert.deepEqual(ts, [0n, 10n, 20n]);
});

test('merge: suffix collision on same-input duplicate members does not silently overwrite', async () => {
  // Bypass input validation to simulate same-input duplicate members contributing same column name.
  const exec = getExecutor('transform.merge', 1);
  const mk = (vals) => ({ kind: 'TimeSeriesSet', series: [{ metadata: { key: [['series','s1']], unit: null, timezone: null, frequency: null, source_column: 'v', labels: {} }, timestamps_ms: [0,1], values: vals }] });
  const ctx = {
    params: { mode: 'join', joinType: 'outer', joinKeys: ['time'], columnCollisionPolicy: 'suffix' },
    inputs: {
      in_0: { kind: 'TimeSeriesSet', series: [mk([1,2]).series[0], mk([3,4]).series[0]] },
      in_1: mk([5,6]),
    },
  };
  const out = await exec(ctx);
  const s = out.data.series[0];
  const df = s.date_features || {};
  const keys = Object.keys(df);
  assert.ok(keys.length >= 2, `expected >=2 suffixed columns, got ${JSON.stringify(keys)}`);
  const allVals = [s.values, ...keys.map(k => df[k])];
  const serialized = JSON.stringify(allVals);
  assert.ok(serialized.includes('3'));
  assert.ok(serialized.includes('4'));
  assert.ok(serialized.includes('5'));
  assert.ok(serialized.includes('6'));
});

test('split_columns: explicit sharedColumns missing column errors', async () => {
  const table = {
    kind: 'Table',
    row_count: 2,
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1] },
      { name: 'temp', type: 'Float64', values: [10, 20] },
    ],
    metadata: {},
  };
  const r1 = await runWorkflow(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp'], sharedColumns: ['time', 'missing_col'] }, position: null },
  ], [edge('e1', 'in', 'data', 'split', 'data')]), { raw0: table }, { backend: 'inline' });
  assert.equal(r1.status, 'error');
  assert.match(String(r1.errors[0].code), /COLUMN_MISSING/);

  const ds = seriesSet([mkSeries('a', [0,1], [10,20], { source_column: 'value', date_features: { date_day: [1,2] } })]);
  const r2 = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['value'], sharedColumns: ['time', 'date_missing'] }, position: null },
  ], [edge('e1', 'in', 'series', 'split', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(r2.status, 'error');
  assert.match(String(r2.errors[0].code), /COLUMN_MISSING/);
});

test('merge: joinKeys aliases are normalized (series_key/key accepted as seriesKey)', async () => {
  const a = seriesSet([mkSeries('s1', [0,1], [1,2])]);
  const b = seriesSet([mkSeries('s1', [0,1], [10,20])]);
  for (const alias of ['series_key', 'key', 'seriesKey']) {
    const res = await runOk(workflow([
      { id: 'ia', kind: 'input.timeseries', params: {}, position: null },
      { id: 'ib', kind: 'input.timeseries', params: {}, position: null },
      { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'inner', joinKeys: ['time', alias] }, position: null },
    ], [edge('e1','ia','series','m','in_0'), edge('e2','ib','series','m','in_1')]), { raw0: a, raw1: b });
    assert.equal(res.outputs.m.data.series.length, 1);
    assert.deepEqual(res.outputs.m.data.series[0].timestamps_ms.map(Number), [0,1]);
  }
});

test('temporal_split: shuffle with gap is rejected as ambiguous', async () => {
  const ds = seriesSet([mkSeries('a', [0,1,2,3,4,5], [0,1,2,3,4,5])]);
  const r = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.7, gap: 1, shuffle: true }, position: null },
  ], [edge('e1','in','series','sp','data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(r.status, 'error');
  assert.match(String(r.errors[0].code), /TEMPORAL_SPLIT_INVALID/);
});

test('merge: explicit empty joinKeys array is rejected', async () => {
  const a = seriesSet([mkSeries('s1', [0,1], [1,2])]);
  const b = seriesSet([mkSeries('s1', [0,1], [10,20])]);
  const r = await runWorkflow(workflow([
    { id: 'ia', kind: 'input.timeseries', params: {}, position: null },
    { id: 'ib', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinKeys: [] }, position: null },
  ], [edge('e1','ia','series','m','in_0'), edge('e2','ib','series','m','in_1')]), { raw0: a, raw1: b }, { backend: 'inline' });
  assert.equal(r.status, 'error');
  assert.match(String(r.errors[0].code), /INPUT_PARSE_ERROR/);
});

test('group_by_key: duplicate selectedKeys are rejected', async () => {
  const ds = seriesSet([
    mkSeries([['region', 'US']], [0,1], [1,2], { labels: { region: 'US' } }),
    mkSeries([['region', 'EU']], [0,1], [3,4], { labels: { region: 'EU' } }),
  ]);
  const r = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'g', kind: 'transform.group_by_key', params: { keyColumns: ['region'], selectedKeys: ['US', 'US'] }, position: null },
  ], [edge('e1','in','series','g','data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(r.status, 'error');
  assert.match(String(r.errors[0].code), /DUPLICATE_COLUMN|INPUT_PARSE_ERROR/);
});

test('merge: absurd resampleFrequency is rejected cleanly (DoS guard)', async () => {
  const a = seriesSet([mkSeries('s1', [0, 1000], [1, 2])]);
  const b = seriesSet([mkSeries('s1', [0, 1000], [10, 20])]);
  const hugeFreq = '9'.repeat(400) + 'd';
  const r = await runWorkflow(workflow([
    { id: 'ia', kind: 'input.timeseries', params: {}, position: null },
    { id: 'ib', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', fill: 'resample', resampleFrequency: hugeFreq }, position: null },
  ], [edge('e1', 'ia', 'series', 'm', 'in_0'), edge('e2', 'ib', 'series', 'm', 'in_1')]), { raw0: a, raw1: b }, { backend: 'inline' });
  assert.equal(r.status, 'error');
  assert.match(String(r.errors[0].code || r.errors[0].message), /RESAMPLE_FREQUENCY_INVALID|INPUT_PARSE_ERROR/);
});

test('temporal_split: overly long cutoffTime string is rejected (DoS guard)', async () => {
  const ds = seriesSet([mkSeries('a', [0, 1, 2], [1, 2, 3])]);
  const r = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'cutoff', cutoffTime: '1'.repeat(200) }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(r.status, 'error');
  assert.match(String(r.errors[0].code || r.errors[0].message), /TEMPORAL_SPLIT_INVALID/);
});

test('structural nodes reject invalid timestamp values (NaN) in input series', async () => {
  const bad = seriesSet([{ metadata: { key: [['series', 'a']], labels: { series: 'a' }, source_column: 'value' }, timestamps_ms: [0, NaN], values: [1, 2] }]);
  const r = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'fraction', trainFraction: 0.5 }, position: null },
  ], [edge('e1', 'in', 'series', 'sp', 'data')]), { raw0: bad }, { backend: 'inline' });
  assert.equal(r.status, 'error');
  assert.match(String(r.errors[0].code || r.errors[0].message), /INPUT_PARSE_ERROR|NODE_EXECUTION_FAILED/);
});
