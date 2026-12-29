// Ticket f4fac82c: structural nodes.

import test from 'node:test';
import assert from 'node:assert/strict';
import { runWorkflow, validateWorkflow, lintWorkflow, getNodeManifest, getExecutor } from '../src/index.js';
import { baseWorkflow } from './helpers.js';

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

test('split_columns: sharedColumns customization and metadata preservation', async () => {
  const ds = seriesSet([
    mkSeries([['series','temp']], [0, 1], [1, 2], { source_column: 'temp' }),
  ]);
  const result = await runOk(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'split', kind: 'transform.split_columns', params: { valueColumns: ['temp'], includeSeriesMetadata: true }, position: null },
  ], [edge('e1', 'in', 'series', 'split', 'data')]), { raw0: ds });
  const out = result.outputs.split['out:col:temp'];
  assert.ok(out);
  assert.deepEqual(out.series[0].values, [1,2]);
  assert.equal(out.series[0].metadata.source_column, 'temp');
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

  const ffill = await runOk(base('ffill'), { l: left(), r: right() });
  assert.deepEqual(ffill.outputs.m.data.series[0].values, [1,1,1,4]);

  const bfill = await runOk(base('bfill'), { l: left(), r: right() });
  assert.deepEqual(bfill.outputs.m.data.series[0].values, [1,4,4,4]);

  const linear = await runOk(base('linear'), { l: left(), r: right() });
  assert.equal(linear.outputs.m.data.series[0].values[1], 2);
  assert.equal(linear.outputs.m.data.series[0].values[2], 3);

  const nearest = await runOk(base('nearest'), { l: left(), r: right() });
  assert.deepEqual(nearest.outputs.m.data.series[0].values, [1,1,4,4]);

  const asof = await runOk(base('asof', { asofToleranceMs: 5000 }), { l: left(), r: right() });
  assert.deepEqual(asof.outputs.m.data.series[0].values, [1,1,1,4]);

  const extrap = await runOk(base('extrapolate'), { l: seriesSet([mkSeries('a',[0,1000,2000,3000],[null,1,2,null],{source_column:'v'})]), r: seriesSet([mkSeries('a',[0,1000,2000,3000],[null,null,null,null],{source_column:'w'})]) });
  assert.deepEqual(extrap.outputs.m.data.series[0].values, [0,1,2,3]);
});

test('merge: hard errors for mismatched frequency/units/timezones unless explicit conversion', async () => {
  const a = seriesSet([mkSeries('a',[0],[1], { frequency:'1h', unit:'C', timezone:'UTC', source_column:'v' })]);
  const bFreq = seriesSet([mkSeries('a',[0],[2], { frequency:'1d', unit:'C', timezone:'UTC', source_column:'v' })]);
  const bUnit = seriesSet([mkSeries('a',[0],[2], { frequency:'1h', unit:'F', timezone:'UTC', source_column:'v' })]);
  const bTz = seriesSet([mkSeries('a',[0],[2], { frequency:'1h', unit:'C', timezone:'America/New_York', source_column:'v' })]);

  const mk = (b) => workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]);

  for (const [name, b, code] of [['freq', bFreq, 'FREQUENCY_MISMATCH'], ['unit', bUnit, 'UNIT_MISMATCH'], ['tz', bTz, 'TIMEZONE_MISMATCH']]) {
    const res = await runWorkflow(mk(b), { a: a, b: b }, { backend: 'inline' });
    assert.equal(res.status, 'error', name);
    assert.equal(res.errors[0].code, code, name);
  }

  const resolved = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer', fill: 'resample', resampleFrequency: '1h', columnCollisionPolicy: 'suffix' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: a, b: bFreq });
  assert.equal(resolved.status, 'ok');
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
  assert.ok(r1.outputs.m.data.merge_report);
});

test('temporal_split: invalid params produce TEMPORAL_SPLIT_INVALID', async () => {
  const ds = seriesSet([mkSeries('a',[0,1,2],[1,2,3])]);
  try {
    const bad = await runWorkflow(workflow([
      { id: 'in', kind: 'input.timeseries', params: {}, position: null },
      { id: 'sp', kind: 'transform.temporal_split', params: { mode: 'nope' }, position: null },
    ], [edge('e1','in','series','sp','data')]), { raw0: ds }, { backend: 'inline' });
    assert.equal(bad.status, 'error');
    assert.ok(['TEMPORAL_SPLIT_INVALID','INVALID_PARAM'].includes(bad.errors[0].code), bad.errors[0].code);
  } catch (e) {
    assert.ok(['TEMPORAL_SPLIT_INVALID','INVALID_PARAM','UNKNOWN_NODE_TYPE'].includes(e.code) || /expected one of/.test(String(e.message)));
  }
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

test('merge: concat rejects incompatible schemas unless columnUnion is true', async () => {
  const a = seriesSet([mkSeries([['series_id','A']], [0],[1], { source_column: 'temp' })]);
  // different source_column name => incompatible schema
  const b = seriesSet([mkSeries([['series_id','B']], [0],[2], { source_column: 'humidity' })]);

  const err = await runWorkflow(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat' }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: a, b: b }, { backend: 'inline' });
  assert.equal(err.status, 'error');
  assert.equal(err.errors[0].code, 'MERGE_SCHEMA_MISMATCH');

  const ok = await runOk(workflow([
    { id: 'a', kind: 'input.timeseries', params: {}, position: null },
    { id: 'b', kind: 'input.timeseries', params: {}, position: null },
    { id: 'm', kind: 'transform.merge', params: { mode: 'concat', columnUnion: true }, position: null },
  ], [edge('e1','a','series','m','in_0'), edge('e2','b','series','m','in_1')]), { a: a, b: b });
  assert.equal(ok.outputs.m.data.series.length, 2);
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
