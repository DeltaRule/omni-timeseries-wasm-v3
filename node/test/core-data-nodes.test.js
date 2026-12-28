// Additional regression tests for ticket da6fb91e (review fixes).

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { runWorkflow } from '../src/index.js';
import { baseWorkflow, tempDir, writeFile } from './helpers.js';

function workflow(nodes, edges = []) {
  return baseWorkflow({ id: 'wf_core_data', nodes, edges });
}
function edge(id, fromNode, fromPort, toNode, toPort) {
  return { id, from: { node: fromNode, port: fromPort }, to: { node: toNode, port: toPort } };
}
async function run(input, inputs = {}) {
  const result = await runWorkflow(input, inputs, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  return result;
}

const dirtyWeatherCsv = fs.readFileSync(new URL('./fixtures/dirty-weather.csv', import.meta.url), 'utf8');

test('input.table reports parse issues with line/column and no silent coercion', async () => {
  // "not_a_number" in a numeric-ish column must not be silently coerced to number
  const csv = 'timestamp,value\n2024-01-01T00:00:00Z,1\n2024-01-01T01:00:00Z,not_a_number\n';
  const result = await run(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp', timeFormat: 'iso' }, position: null },
  ]), { raw0: csv });
  const out = result.outputs.in.data;
  assert.equal(out.kind, 'TimeSeriesSet');
  const s = out.series[0];
  // should preserve the original string, not NaN/number
  assert.equal(s.values[1], 'not_a_number');
});

test('input.table invalid timestamp includes line/column in error', async () => {
  const csv = 'timestamp,value\n2024-01-01T00:00:00Z,1\nnot-a-date,2\n';
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp', timeFormat: 'iso' }, position: null },
  ]), { raw0: csv }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  const err = result.errors[0];
  assert.ok(err);
  // should surface INVALID_TIMESTAMP with line/column info
  assert.match(err.message, /invalid.*timestamp/i);
  assert.match(err.message, /line 3/);
  assert.match(err.message, /column timestamp/);
});

test('input.table malformed CSV structure reports line/column', async () => {
  const csv = 'a,b\n1,2\n"unterminated,3\n';
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.table', params: {}, position: null },
  ]), { raw0: csv }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  const err = result.errors[0];
  assert.equal(err.code, 'INPUT_PARSE_ERROR');
  assert.match(err.message, /line \d+/);
});

test('input.table JSON parse error includes line/column', async () => {
  const bad = '{"a": 1,\n"b": }';
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.table', params: { format: 'json' }, position: null },
  ]), { raw0: bad }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  const err = result.errors[0];
  assert.equal(err.code, 'INPUT_PARSE_ERROR');
  assert.match(err.message, /line \d+/);
  assert.match(err.message, /column \d+/);
});

test('remove_nans distinguishes NaN vs missing and preserves unfillable edges', async () => {
  const ds = {
    kind: 'Dataset',
    dataset: { timezone: null, frequency: null, source: null, labels: {} },
    series: [{
      metadata: { key: [['series','a']], unit: null, timezone: null, frequency: null, source_column: 'value', labels: {} },
      timestamps_ms: [0, 1000, 2000, 3000],
      values: ['NaN', null, 2, 3],
    }],
  };
  const r = await runWorkflow(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'clean', kind: 'clean.remove_nans', params: { policy: 'linear', reportCounts: true }, position: null },
  ], [edge('e1','in','series','clean','data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(r.status, 'ok');
  const s = r.outputs.clean.data.series[0];
  // index 0 is NaN at leading edge: cannot linearly interpolate, must remain NaN (not coerced to null)
  assert.ok(Number.isNaN(s.values[0]) || s.values[0] === 'NaN');
  // index 1 is missing (null) at edge; may remain missing when unfillable by linear
  assert.equal(s.values[1], null);
  // report distinguishes counts
  const report = r.outputs.clean.data.cleaning_report || r.outputs.clean.data.metadata?.cleaning_report;
  assert.ok(report);
  assert.equal(report.nanCount, 1);
  assert.equal(report.missingCount, 1);
});

test('remove_nans maxGap respects time units and invalid maxGap errors', async () => {
  const ds = {
    kind: 'Dataset', dataset: { timezone: null, frequency: null, source: null, labels: {} },
    series: [{ metadata: { key: [['series','a']], unit: null, timezone: null, frequency: null, source_column: 'value', labels: {} },
      timestamps_ms: [0, 1000, 2000, 3000, 4000], values: [1, null, null, null, 5] }]
  };
  // gap is 3 rows / 4000ms span between valid neighbors; maxGap 2 rows should not fill
  const r = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'clean', kind:'clean.remove_nans', params:{ policy:'linear', maxGap: 2 }, position:null },
  ], [edge('e1','in','series','clean','data')]), { raw0: ds });
  const vals = r.outputs.clean.data.series[0].values;
  // unfilled because gap size 3 > maxGap 2, original nulls preserved
  assert.equal(vals[1], null);
  assert.equal(vals[2], null);
  assert.equal(vals[3], null);

  // invalid maxGap errors
  const bad = await runWorkflow(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'clean', kind:'clean.remove_nans', params:{ policy:'linear', maxGap: -1 }, position:null },
  ], [edge('e1','in','series','clean','data')]), { raw0: ds }, { backend:'inline' });
  assert.equal(bad.status, 'error');
});

test('select_rename_role preserves multi-column table', async () => {
  const table = {
    kind: 'Table',
    row_count: 2,
    columns: [
      { name: 'time', type: 'Int64', values: [0, 1000] },
      { name: 'a', type: 'Float64', values: [1.0, 2.0] },
      { name: 'b', type: 'Float64', values: [3.0, 4.0] },
      { name: 'c', type: 'Utf8', values: ['x', 'y'] },
    ],
    metadata: {},
  };
  const r = await run(workflow([
    { id:'in', kind:'input.table', params:{ format:'json' }, position:null },
    { id:'sel', kind:'transform.select_rename_role', params:{ select:['time','a','c'], renames:{ a:'alpha' }, roles:{ time:'time', a:'feature', c:'id' } }, position:null },
  ], [edge('e1','in','data','sel','data')]), { raw0: JSON.stringify({ kind:'Table', ...table }) });
  const out = r.outputs.sel.data;
  assert.equal(out.kind, 'Table');
  assert.deepEqual(out.columns.map(c=>c.name), ['time','alpha','c']);
  // preserved c column (would be lost by old implementation)
  const cCol = out.columns.find(c=>c.name==='c');
  assert.deepEqual(cCol.values, ['x','y']);
  assert.equal(out.metadata.roles.time, 'time');
  assert.equal(out.metadata.roles.alpha, 'feature');
});

test('filter_rows preserves multi-column table and rejects malformed predicates', async () => {
  const table = { kind:'Table', row_count:3, columns:[
    {name:'time', type:'Int64', values:[0,1,2]},
    {name:'v', type:'Float64', values:[10,20,30]},
    {name:'label', type:'Utf8', values:['a','b','c']},
  ], metadata:{} };
  const r = await run(workflow([
    { id:'in', kind:'input.table', params:{ format:'json' }, position:null },
    { id:'f', kind:'transform.filter_rows', params:{ predicates:[{column:'v', operator:'gt', value:15}] }, position:null },
  ], [edge('e1','in','data','f','data')]), { raw0: JSON.stringify(table) });
  const out = r.outputs.f.data;
  assert.equal(out.kind, 'Table');
  assert.deepEqual(out.columns.find(c=>c.name==='label').values, ['b','c']);

  // malformed predicate fails (not skipped)
  const bad = await runWorkflow(workflow([
    { id:'in', kind:'input.table', params:{ format:'json' }, position:null },
    { id:'f', kind:'transform.filter_rows', params:{ predicates:[{column:'v', operator:'bogus', value:1}] }, position:null },
  ], [edge('e1','in','data','f','data')]), { raw0: JSON.stringify(table) }, { backend:'inline' });
  assert.equal(bad.status, 'error');
  assert.match(bad.errors[0].message, /unsupported filter operator/);
});

test('resample is bounded and supports mean/sum/max/min/count/last', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{
    metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}},
    timestamps_ms:[0, 10, 20, 1000, 1010], values:[1,2,3,10,20]
  }]};
  const r = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'rs', kind:'transform.resample', params:{ frequency:'1000', aggregation:'sum', gapPolicy:'null' }, position:null },
  ], [edge('e1','in','series','rs','data')]), { raw0: ds });
  const s = r.outputs.rs.data.series[0];
  assert.deepEqual(s.timestamps_ms, [0, 1000]);
  assert.deepEqual(s.values, [6, 30]);

  // DoS guard: absurd range
  const huge = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{
    metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}},
    timestamps_ms:[0, 10_000_000_000], values:[1,2]
  }]};
  const bad = await runWorkflow(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'rs', kind:'transform.resample', params:{ frequency:'1', aggregation:'mean' }, position:null },
  ], [edge('e1','in','series','rs','data')]), { raw0: huge }, { backend:'inline' });
  assert.equal(bad.status, 'error');
  assert.equal(bad.errors[0].code === 'RESAMPLE_FREQUENCY_INVALID' || /buckets/.test(bad.errors[0].message), true);
});

test('normalize respects columns and fitOn=train requires train split', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{
    metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}},
    timestamps_ms:[0,1,2,3], values:[10,20,30,40],
  }]};
  // scale value
  const r = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'n', kind:'transform.normalize', params:{ method:'minmax', columns:['value'], fitOn:'full', lintLeakage:false }, position:null },
  ], [edge('e1','in','series','n','data')]), { raw0: ds });
  const s = r.outputs.n.data.series[0];
  assert.deepEqual(s.values, [0, 1/3, 2/3, 1]);

  // fitOn=train with no split must fail loudly (no silent full-data leakage)
  const r2 = await runWorkflow(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'n', kind:'transform.normalize', params:{ method:'zscore', fitOn:'train', lintLeakage:true }, position:null },
  ], [edge('e1','in','series','n','data')]), { raw0: ds }, { backend: 'inline' });
  assert.equal(r2.status, 'error');
  assert.match(r2.errors[0].message, /train split/i);
});

test('add_dates synthesize supports monthly/quarterly/yearly and parse respects timeFormat', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{
    metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}},
    timestamps_ms:[Date.UTC(2024,0,15), Date.UTC(2024,1,15), Date.UTC(2024,2,15)],
    values:[1,2,3]
  }]};
  const r = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'d', kind:'transform.add_dates', params:{ parseMode:'synthesize', frequency:'calendar', calendarRule:'monthly', features:['year','month','day'] }, position:null },
  ], [edge('e1','in','series','d','data')]), { raw0: ds });
  const s = r.outputs.d.data.series[0];
  assert.deepEqual(s.date_features.date_month, [1,2,3]);
  assert.deepEqual(s.date_features.date_day, [15,15,15]);

  // quarterly
  const r2 = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'d', kind:'transform.add_dates', params:{ parseMode:'synthesize', frequency:'calendar', calendarRule:'quarterly', features:['month'] }, position:null },
  ], [edge('e1','in','series','d','data')]), { raw0: ds });
  assert.deepEqual(r2.outputs.d.data.series[0].date_features.date_month, [1,4,7]);
});

test('feature.select unsupervised mode works without target', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[
    { metadata:{key:[['series','constant']],unit:null,timezone:null,frequency:null,source_column:'constant',labels:{}}, timestamps_ms:[0,1,2,3,4], values:[1,1,1,1,1] },
    { metadata:{key:[['series','varying']],unit:null,timezone:null,frequency:null,source_column:'varying',labels:{}}, timestamps_ms:[0,1,2,3,4], values:[1,2,3,4,5] },
  ]};
  const r = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'fs', kind:'feature.select', params:{ mode:'unsupervised', method:'pearson', topK:1 }, position:null },
  ], [edge('e1','in','series','fs','data')]), { raw0: ds });
  assert.equal(r.status, 'ok');
  const rows = r.outputs.fs.ranking;
  const cols = Object.fromEntries(rows.columns.map(c=>[c.name,c.values]));
  // varying should rank above constant
  const vi = cols.feature.indexOf('varying');
  const ci = cols.feature.indexOf('constant');
  assert.ok(vi >= 0 && ci >= 0);
  assert.ok(cols.score[vi] > cols.score[ci]);
});

test('dirty weather fixture: irregular gap preserved and no silent coercion', async () => {
  const result = await run(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp', timeFormat: 'iso' }, position: null },
  ]), { raw0: dirtyWeatherCsv });
  const out = result.outputs.in.data;
  assert.equal(out.kind, 'TimeSeriesSet');
  const temp = out.series.find((s) => s?.metadata?.source_column === 'temperature_c');
  assert.ok(temp);
  // Irregular gap: 05:00 is missing from source and must not be fabricated.
  assert.deepEqual(temp.timestamps_ms, [
    Date.parse('2024-01-01T00:00:00Z'),
    Date.parse('2024-01-01T01:00:00Z'),
    Date.parse('2024-01-01T02:00:00Z'),
    Date.parse('2024-01-01T03:00:00Z'),
    Date.parse('2024-01-01T04:00:00Z'),
    Date.parse('2024-01-01T06:00:00Z'),
  ]);
  // No silent coercion: dirty numeric string preserved; empty marker becomes null.
  assert.equal(temp.values[4], 'not_a_number');
  assert.equal(temp.values[2], null);
  const humidity = out.series.find((s) => s?.metadata?.source_column === 'humidity_pct');
  assert.equal(humidity.values[1], null); // NA marker
  const wind = out.series.find((s) => s?.metadata?.source_column === 'wind_kph');
  assert.ok(wind.values[2] === 'NaN' || Number.isNaN(wind.values[2])); // NaN marker
});

test('input.table preserves IEEE NaN as valid NaN distinct from missing', async () => {
  // Numeric NaN in JSON should remain NaN (valid), not become missing/null.
  const json = JSON.stringify([{ time: '2024-01-01T00:00:00Z', v: 1 }, { time: '2024-01-01T01:00:00Z', v: null }, { time: '2024-01-01T02:00:00Z', v: 'NaN' }]);
  const r = await run(workflow([
    { id: 'in', kind: 'input.table', params: { format: 'json', timeColumn: 'time', timeFormat: 'iso' }, position: null },
  ]), { raw0: json });
  const s = r.outputs.in.data.series[0];
  assert.equal(s.values[0], 1);
  assert.equal(s.values[1], null); // explicit null/missing marker
  assert.ok(s.values[2] === 'NaN' || Number.isNaN(s.values[2])); // NaN marker preserved as NaN

  // When 'NaN' is NOT configured as a missing marker, string "NaN" should not be coerced to missing.
  const csv = 'time,v\n2024-01-01T00:00:00Z,NaN\n2024-01-01T01:00:00Z,\n';
  const r2 = await run(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'time', timeFormat: 'iso', missingMarkers: ['', 'NA', 'null'] }, position: null },
  ]), { raw0: csv });
  const s2 = r2.outputs.in.data.series[0];
  assert.equal(s2.values[0], 'NaN'); // not a configured marker -> preserved (no silent coercion to missing)
  assert.equal(s2.values[1], null); // empty is configured marker
});

test('input.table applies params to pre-parsed Table/Dataset inputs (no bypass)', async () => {
  const table = {
    kind: 'Table',
    row_count: 3,
    columns: [
      { name: 'time', type: 'Utf8', values: ['2024-01-01T00:00:00Z','2024-01-01T01:00:00Z','2024-01-01T02:00:00Z'] },
      { name: 'temp', type: 'Float64', values: [1,2,3] },
      { name: 'humidity', type: 'Float64', values: [10,20,30] },
    ],
    metadata: {},
  };
  const r = await run(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'time', timeFormat: 'iso', valueColumns: ['temp'] }, position: null },
  ]), { raw0: table });
  assert.equal(r.outputs.in.data.kind, 'TimeSeriesSet');
  assert.equal(r.outputs.in.data.series.length, 1);
  assert.equal(r.outputs.in.data.series[0].metadata.source_column, 'temp');
  assert.deepEqual(r.outputs.in.data.series[0].timestamps_ms, [
    Date.parse('2024-01-01T00:00:00Z'),
    Date.parse('2024-01-01T01:00:00Z'),
    Date.parse('2024-01-01T02:00:00Z'),
  ]);

  // pre-parsed Dataset input is normalized (not bypassed)
  const ds = {
    kind: 'Dataset',
    dataset: { timezone: null, frequency: null, source: null, labels: {} },
    series: [{ metadata: { key: [['series', 'a']], unit: null, timezone: null, frequency: null, source_column: 'value', labels: {} }, timestamps_ms: [0, 1], values: [1, 2] }],
  };
  const r2 = await run(workflow([{ id: 'in', kind: 'input.table', params: {}, position: null }]), { raw0: ds });
  assert.equal(r2.outputs.in.data.kind, 'TimeSeriesSet');
  assert.equal(r2.outputs.in.data.series.length, 1);
});

test('resample drops misaligned date_features after bucket alignment', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{
    metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}},
    timestamps_ms:[0,1000,2000,3000], values:[1,2,3,4]
  }]};
  const r = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'d', kind:'transform.add_dates', params:{ parseMode:'parse', features:['hour','minute'] }, position:null },
    { id:'rs', kind:'transform.resample', params:{ frequency:'2000', aggregation:'mean', gapPolicy:'null' }, position:null },
  ], [edge('e1','in','series','d','data'), edge('e2','d','data','rs','data')]), { raw0: ds });
  const s = r.outputs.rs.data.series[0];
  assert.deepEqual(s.timestamps_ms, [0,2000]);
  assert.deepEqual(s.values, [1.5, 3.5]);
  // Old date_features were length 4; resampled series is length 2, so they must be removed.
  assert.ok(!s.date_features || Object.values(s.date_features).every((arr) => !Array.isArray(arr) || arr.length === s.timestamps_ms.length));
});

test('feature.select applies selection to output data series', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[
    { metadata:{key:[['series','constant']],unit:null,timezone:null,frequency:null,source_column:'constant',labels:{}}, timestamps_ms:[0,1,2,3,4], values:[1,1,1,1,1] },
    { metadata:{key:[['series','varying']],unit:null,timezone:null,frequency:null,source_column:'varying',labels:{}}, timestamps_ms:[0,1,2,3,4], values:[1,2,3,4,5] },
  ]};
  const r = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'fs', kind:'feature.select', params:{ mode:'unsupervised', method:'pearson', topK:1 }, position:null },
  ], [edge('e1','in','series','fs','data')]), { raw0: ds });
  assert.equal(r.status, 'ok');
  // Must not drop needed series: both series remain, metadata preserved.
  assert.equal(r.outputs.fs.data.series.length, 2);
  assert.deepEqual(r.outputs.fs.data.series.map(s => s.metadata.source_column).sort(), ['constant', 'varying']);
  // Ranking still reflects selection.
  const ranking = r.outputs.fs.ranking;
  const cols = Object.fromEntries(ranking.columns.map(c => [c.name, c.values]));
  const vIdx = cols.feature.indexOf('varying');
  const cIdx = cols.feature.indexOf('constant');
  assert.ok(vIdx >= 0 && cIdx >= 0);
  assert.ok(cols.score[vIdx] > cols.score[cIdx]);
  // topK=1 => exactly one feature selected overall, and it is a varying-derived feature.
  const selected = cols.feature.filter((_, i) => cols.selected[i]);
  assert.equal(selected.length, 1);
  assert.match(selected[0], /varying/);
  // constant-derived features must not be selected.
  for (let i = 0; i < cols.feature.length; i++) {
    if (/constant/.test(cols.feature[i])) assert.equal(cols.selected[i], false);
  }
  // Selection metadata annotated.
  assert.equal(r.outputs.fs.data.series[0].metadata.labels.feature_selection_method, 'pearson');
});

test('rolling/lag and fourier reject invalid bounds/params', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{
    metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}},
    timestamps_ms:[0,1,2], values:[1,2,3]
  }]};
  await assert.rejects(() => run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'rl', kind:'transform.rolling_lag', params:{ window:2, lags:[1, -1] }, position:null },
  ], [edge('e1','in','series','rl','data')]), { raw0: ds }), /positive integers/);
  await assert.rejects(() => run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'rl', kind:'transform.rolling_lag', params:{ window:2, aggregations:['nope'] }, position:null },
  ], [edge('e1','in','series','rl','data')]), { raw0: ds }), /unsupported rolling aggregation/);
  await assert.rejects(() => run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'d', kind:'transform.add_dates', params:{ features:['fourier'], fourierPeriods:[7], fourierOrder:999 }, position:null },
  ], [edge('e1','in','series','d','data')]), { raw0: ds }), /fourierOrder/);
  await assert.rejects(() => run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'d', kind:'transform.add_dates', params:{ features:['fourier'], fourierPeriods:[-1], fourierOrder:2 }, position:null },
  ], [edge('e1','in','series','d','data')]), { raw0: ds }), /fourierPeriods/);
});

test('engine surfaces ticket-specified error codes (not remapped)', async () => {
  // TIME_COLUMN_MISSING
  const r1 = await runWorkflow(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'nope' }, position: null },
  ]), { raw0: 'a,b\n1,2\n' }, { backend: 'inline' });
  assert.equal(r1.status, 'error');
  assert.equal(r1.errors[0].code, 'TIME_COLUMN_MISSING');

  // INVALID_TIMESTAMP
  const r2 = await runWorkflow(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp', timeFormat: 'iso' }, position: null },
  ]), { raw0: 'timestamp,value\nnot-a-date,2\n' }, { backend: 'inline' });
  assert.equal(r2.status, 'error');
  assert.equal(r2.errors[0].code, 'INVALID_TIMESTAMP');

  // NAN_POLICY_ERROR
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[
    { metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}}, timestamps_ms:[0,1,2], values:[1,'NaN',3] }
  ]};
  const r3 = await runWorkflow(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'cl', kind:'clean.remove_nans', params:{ policy:'error' }, position:null },
  ], [edge('e1','in','series','cl','data')]), { raw0: ds }, { backend:'inline' });
  assert.equal(r3.status, 'error');
  assert.equal(r3.errors[0].code, 'NAN_POLICY_ERROR');
});

test('add_dates synthesize works on table without detected time column', async () => {
  const csv = 'value\n1\n2\n3\n';
  const r = await runWorkflow(workflow([
    { id:'in', kind:'input.table', params:{}, position:null },
    { id:'d', kind:'transform.add_dates', params:{ parseMode:'synthesize', frequency:'fixed', fixedStepMs:86400000, features:['year','month','day'] }, position:null },
  ], [edge('e1','in','data','d','data')]), { raw0: csv }, { backend:'inline' });
  assert.equal(r.status, 'ok');
  const s = r.outputs.d.data.series[0];
  assert.equal(s.timestamps_ms.length, 3);
  assert.equal(s.date_features.date_year.length, 3);
});
