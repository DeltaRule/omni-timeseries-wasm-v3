// Regression tests for core data/date/cleaning/feature nodes (ticket da6fb91e).

import test from 'node:test';
import assert from 'node:assert/strict';
import { runWorkflow } from '../src/index.js';
import { baseWorkflow } from './helpers.js';

function workflow(nodes, edges = []) {
  return baseWorkflow({ id: 'wf_core_nodes', nodes, edges });
}
function edge(id, fromNode, fromPort, toNode, toPort) {
  return { id, from: { node: fromNode, port: fromPort }, to: { node: toNode, port: toPort } };
}
async function run(input, inputs = {}) {
  const result = await runWorkflow(input, inputs, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  return result;
}

test('input.table parses wide CSV and emits series set with detected time column', async () => {
  const csv = [
    'timestamp,temperature,humidity',
    '2024-01-01T00:00:00Z,10,50',
    '2024-01-01T01:00:00Z,11,51',
    '2024-01-01T02:00:00Z,,52',
  ].join('\n');
  const result = await run(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp', timeFormat: 'iso' }, position: null },
  ]), { raw0: csv });
  const out = result.outputs.in.data;
  assert.equal(out.kind, 'TimeSeriesSet');
  assert.equal(out.series.length, 2);
  const temp = out.series.find(s => s.metadata.source_column === 'temperature');
  const hum = out.series.find(s => s.metadata.source_column === 'humidity');
  assert.ok(temp);
  assert.ok(hum);
  assert.deepEqual(temp.timestamps_ms, [1704067200000, 1704070800000, 1704074400000]);
  assert.deepEqual(temp.values, [10, 11, null]); // missing marker -> null
  assert.deepEqual(hum.values, [50, 51, 52]);
});

test('input.table parses long format and preserves series keys', async () => {
  const csv = [
    'timestamp,city,value',
    '2024-01-01T00:00:00Z,NY,1',
    '2024-01-01T01:00:00Z,NY,2',
    '2024-01-01T00:00:00Z,LA,10',
    '2024-01-01T01:00:00Z,LA,11',
  ].join('\n');
  const result = await run(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp', timeFormat: 'iso', wideOrLong: 'long', seriesKeyColumns: ['city'], valueColumns: ['value'] }, position: null },
  ]), { raw0: csv });
  const out = result.outputs.in.data;
  assert.equal(out.kind, 'TimeSeriesSet');
  assert.equal(out.series.length, 2);
  const keys = out.series.map(s => JSON.stringify(s.metadata.key));
  assert.ok(keys.some(k => k.includes('NY')));
  assert.ok(keys.some(k => k.includes('LA')));
});

test('input.table reports invalid timestamp as INPUT_PARSE_ERROR/INVALID_TIMESTAMP', async () => {
  const csv = 'timestamp,value\nnot-a-date,1\n';
  const result = await runWorkflow(workflow([
    { id: 'in', kind: 'input.table', params: { timeColumn: 'timestamp', timeFormat: 'iso' }, position: null },
  ]), { raw0: csv }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.ok(result.errors.length > 0);
  assert.ok(['INVALID_TIMESTAMP','INPUT_PARSE_ERROR','NODE_EXECUTION_FAILED'].includes(result.errors[0].code) || /invalid timestamp/i.test(result.errors[0].message));
});

test('remove_nans supports each cleaning policy', async () => {
  const make = (policy, maxGap) => workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'clean', kind: 'clean.remove_nans', params: { policy, ...(maxGap !== undefined ? { maxGap } : {}) }, position: null },
  ], [edge('e1','in','series','clean','data')]);

  // Build a dataset input with a gap
  const ds = {
    kind: 'Dataset',
    dataset: { timezone: null, frequency: null, source: null, labels: {} },
    series: [{
      metadata: { key: [['series','a']], unit: null, timezone: null, frequency: null, source_column: 'value', labels: {} },
      timestamps_ms: [0, 1000, 2000, 3000, 4000],
      values: [1, null, null, 4, 5],
    }],
  };

  // linear
  {
    const r = await run(make('linear'), { raw0: ds });
    const vals = r.outputs.clean.data.series[0].values;
    assert.equal(vals[0], 1);
    assert.equal(vals[3], 4);
    assert.ok(Math.abs(vals[1] - 2) < 1e-6);
    assert.ok(Math.abs(vals[2] - 3) < 1e-6);
  }
  // ffill
  {
    const r = await run(make('ffill'), { raw0: ds });
    const vals = r.outputs.clean.data.series[0].values;
    assert.deepEqual(vals, [1, 1, 1, 4, 5]);
  }
  // bfill
  {
    const r = await run(make('bfill'), { raw0: ds });
    const vals = r.outputs.clean.data.series[0].values;
    assert.deepEqual(vals, [1, 4, 4, 4, 5]);
  }
  // zero
  {
    const r = await run(make('zero'), { raw0: ds });
    const vals = r.outputs.clean.data.series[0].values;
    assert.deepEqual(vals, [1, 0, 0, 4, 5]);
  }
  // mean
  {
    const r = await run(make('mean'), { raw0: ds });
    const vals = r.outputs.clean.data.series[0].values;
    assert.ok(Math.abs(vals[1] - (10/3)) < 1e-6);
  }
  // nearest
  {
    const r = await run(make('nearest'), { raw0: ds });
    const vals = r.outputs.clean.data.series[0].values;
    // index 1 is closer to left (0->1 dist 1) than right (3 dist 2) => 1; index 2 closer to right (3 dist 1)
    assert.equal(vals[1], 1);
    assert.equal(vals[2], 4);
  }
  // dropRows
  {
    const r = await run(make('dropRows'), { raw0: ds });
    const s = r.outputs.clean.data.series[0];
    assert.deepEqual(s.values, [1, 4, 5]);
    assert.deepEqual(s.timestamps_ms, [0, 3000, 4000]);
  }
  // dropSeries
  {
    const r = await run(make('dropSeries'), { raw0: ds });
    assert.equal(r.outputs.clean.data.series.length, 0);
  }
  // error
  {
    const result = await runWorkflow(make('error'), { raw0: ds }, { backend: 'inline' });
    assert.equal(result.status, 'error');
    assert.ok(result.errors[0].message.includes('missing') || result.errors[0].code === 'NAN_POLICY_ERROR' || result.errors[0].code === 'NODE_EXECUTION_FAILED');
  }
});

test('add_dates produces canonical date features and fourier/holiday columns', async () => {
  const ds = {
    kind: 'Dataset',
    dataset: { timezone: 'UTC', frequency: null, source: null, labels: {} },
    series: [{
      metadata: { key: [['series','a']], unit: null, timezone: 'UTC', frequency: null, source_column: 'value', labels: {} },
      timestamps_ms: [Date.UTC(2024,0,1,0,0,0), Date.UTC(2024,0,2,0,0,0), Date.UTC(2024,0,3,0,0,0)],
      values: [1,2,3],
    }],
  };
  const result = await run(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'dates', kind: 'transform.add_dates', params: { features: ['year','month','day','dayOfWeek','isWeekend','fourier','holiday'], fourierPeriods: [7], fourierOrder: 1, holidayRegion: 'US' }, position: null },
  ], [edge('e1','in','series','dates','data')]), { raw0: ds });
  const s = result.outputs.dates.data.series[0];
  assert.deepEqual(s.date_features.date_year, [2024,2024,2024]);
  assert.deepEqual(s.date_features.date_month, [1,1,1]);
  assert.deepEqual(s.date_features.date_day, [1,2,3]);
  // 2024-01-01 is a Monday (1)
  assert.equal(s.date_features.date_day_of_week[0], 1);
  assert.equal(s.date_features.date_is_weekend[0], 0);
  // fourier
  assert.ok('date_fourier_7_1_sin' in s.date_features);
  assert.ok('date_fourier_7_1_cos' in s.date_features);
  assert.equal(s.date_features.date_fourier_7_1_sin.length, 3);
  // holiday
  assert.ok('date_holiday_US' in s.date_features);
  assert.equal(s.date_features.date_holiday_US[0], 1); // Jan 1
  assert.equal(s.date_features.date_holiday_US[1], 0);
});

test('feature.select ranks features and preserves metadata', async () => {
  // Two series: target and a correlated feature. Use add_dates + feature.select flow
  // via internal payload (no extra fields on normalized input).
  const ds = {
    kind: 'Dataset',
    dataset: { timezone: null, frequency: null, source: null, labels: { owner: 'test' } },
    series: [
      {
        metadata: { key: [['series','target']], unit: null, timezone: null, frequency: null, source_column: 'target', labels: { sensor: 'x' } },
        timestamps_ms: [0,1,2,3,4,5,6,7],
        values: [1,2,3,4,5,6,7,8],
      },
      {
        metadata: { key: [['series','good']], unit: null, timezone: null, frequency: null, source_column: 'good', labels: {} },
        timestamps_ms: [0,1,2,3,4,5,6,7],
        values: [1,2,3,4,5,6,7,8],
      },
      {
        metadata: { key: [['series','flat']], unit: null, timezone: null, frequency: null, source_column: 'flat', labels: {} },
        timestamps_ms: [0,1,2,3,4,5,6,7],
        values: [1,1,1,1,1,1,1,1],
      },
    ],
  };
  const result = await run(workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'fs', kind: 'feature.select', params: { target: 'target', method: 'pearson', topK: 1 }, position: null },
  ], [edge('e1','in','series','fs','data')]), { raw0: ds });
  const ranking = result.outputs.fs.ranking;
  assert.equal(ranking.kind, 'Table');
  const cols = Object.fromEntries(ranking.columns.map(c => [c.name, c.values]));
  assert.ok(cols.feature.length >= 2);
  const goodIdx = cols.feature.indexOf('series_series_good');
  const flatIdx = cols.feature.indexOf('series_series_flat');
  assert.ok(goodIdx >= 0);
  assert.ok(flatIdx >= 0);
  assert.ok(cols.score[goodIdx] > cols.score[flatIdx]);
  // metadata preserved
  const allLabels = result.outputs.fs.data.series.map(s => s?.metadata?.labels || {});
  assert.ok(allLabels.some(l => l.sensor === 'x'));

});

test('feature.select errors on missing target and unsupported method', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{ metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}}, timestamps_ms:[0,1,2], values:[1,2,3] }] };
  const base = (params) => workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'fs', kind:'feature.select', params, position:null },
  ], [edge('e1','in','series','fs','data')]);

  const missing = await runWorkflow(base({ method:'pearson' }), { raw0: ds }, { backend:'inline' });
  assert.equal(missing.status, 'error');

  // bad method may fail at param validation (INVALID_PARAM) or node execution
  await assert.rejects(
    () => runWorkflow(base({ target:'value', method:'nope' }), { raw0: ds }, { backend:'inline' }),
    (err) => err.code === 'INVALID_PARAM' || err.code === 'FEATURE_METHOD_UNSUPPORTED'
  );
});

test('sort_dedupe errors on duplicates by default and can aggregate', async () => {
  const ds = {
    kind:'TimeSeriesSet',
    series:[{ metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}}, timestamps_ms:[0,1000,1000,2000], values:[1,2,4,3] }]
  };
  const w = (duplicatePolicy) => workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'s', kind:'transform.sort_dedupe', params:{ sortBy:['time'], duplicatePolicy }, position:null },
  ], [edge('e1','in','series','s','data')]);

  const err = await runWorkflow(w('error'), { raw0: { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series: ds.series } }, { backend:'inline' });
  assert.equal(err.status, 'error');

  const mean = await run(w('mean'), { raw0: { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series: ds.series } });
  const out = mean.outputs.s.data;
  // Table output (preserves columns) is expected for table ops
  assert.equal(out.kind, 'Table');
  const timeCol = out.columns.find(c=>c.name==='time');
  const valCol = out.columns.find(c=>c.name==='value');
  assert.equal(out.row_count, 3);
  assert.equal(timeCol.values.length, 3);
  // the duplicate at 1000 should be mean of 2 and 4 = 3
  assert.ok(valCol.values.includes(3));
});

test('rolling_lag creates named columns and warns on leads', async () => {
  const ds = { kind:'Dataset', dataset:{timezone:null,frequency:null,source:null,labels:{}}, series:[{ metadata:{key:[['series','a']],unit:null,timezone:null,frequency:null,source_column:'value',labels:{}}, timestamps_ms:[0,1,2,3,4], values:[1,2,3,4,5] }] };
  const result = await run(workflow([
    { id:'in', kind:'input.timeseries', params:{}, position:null },
    { id:'rl', kind:'transform.rolling_lag', params:{ window:2, aggregations:['mean'], lags:[1], leads:[1] }, position:null },
  ], [edge('e1','in','series','rl','data')]), { raw0: ds });
  const s = result.outputs.rl.data.series[0];
  assert.ok(s.date_features['value_lag_1']);
  assert.deepEqual(s.date_features['value_lag_1'], [null,1,2,3,4]);
  assert.ok(s.date_features['value_lead_1']);
  assert.deepEqual(s.date_features['value_lead_1'], [2,3,4,5,null]);
  assert.ok(s.date_features['value_roll_mean_2']);
  // warnings
  assert.ok((result.outputs.rl.data.warnings || []).some(w => w.code === 'LEAKAGE_WARNING'));
});
