// Ticket 11f74345: analysis/output node behavior regressions.

import test from 'node:test';
import assert from 'node:assert/strict';
import { getExecutor } from '../src/index.js';

function seriesSet(series) {
  return { kind: 'TimeSeriesSet', series };
}
function mkSeries(key, timestamps, values, extraMeta = {}) {
  return {
    metadata: {
      key: Array.isArray(key) ? key : [['series', String(key)]],
      source_column: extraMeta.source_column ?? 'value',
      ...(extraMeta || {}),
    },
    timestamps_ms: timestamps,
    values,
  };
}

function tableRows(table) {
  if (!table || !Array.isArray(table.columns)) return [];
  const cols = table.columns;
  const n = table.row_count ?? Math.max(0, ...cols.map((c) => (c.values || []).length));
  const rows = [];
  for (let i = 0; i < n; i++) {
    const row = {};
    for (const c of cols) row[c.name] = c.values ? c.values[i] : undefined;
    rows.push(row);
  }
  return rows;
}

test('analyze.stats groupBySeries=false aggregates across series (no duplicate all rows)', () => {
  const exec = getExecutor('analyze.stats', 1);
  assert.equal(typeof exec, 'function');
  const input = seriesSet([
    mkSeries('a', [1, 2, 3], [1, 2, 3]),
    mkSeries('b', [1, 2, 3], [10, 20, 30]),
  ]);
  const out = exec({
    node: { id: 's1', kind: 'analyze.stats' },
    inputs: { data: input },
    params: { stats: ['mean', 'count', 'sum', 'missing'], groupBySeries: false, perSeries: false },
  });
  const rows = tableRows(out.summary);
  // One row per stat per column when aggregated across all series.
  const meanRows = rows.filter((r) => r.stat === 'mean');
  assert.equal(meanRows.length, 1);
  assert.equal(meanRows[0].seriesKey, 'all');
  assert.equal(meanRows[0].column, 'value');
  assert.equal(meanRows[0].value, 11); // (1+2+3+10+20+30)/6
  const countRows = rows.filter((r) => r.stat === 'count');
  assert.equal(countRows.length, 1);
  assert.equal(countRows[0].value, 6);
  const sumRows = rows.filter((r) => r.stat === 'sum');
  assert.equal(sumRows.length, 1);
  assert.equal(sumRows[0].value, 66);
  const missingRows = rows.filter((r) => r.stat === 'missing');
  assert.equal(missingRows.length, 1);
  assert.equal(missingRows[0].value, 0);
  // No per-series duplication.
  assert.equal(rows.length, 4);
  assert.equal(out.analysis.groupBySeries, false);
  assert.deepEqual(out.analysis.perSeries, []);
});

test('analyze.stats groupBySeries=true keeps per-series rows', () => {
  const exec = getExecutor('analyze.stats', 1);
  const input = seriesSet([
    mkSeries('a', [1, 2], [1, 2]),
    mkSeries('b', [1, 2], [10, 20]),
  ]);
  const out = exec({
    node: { id: 's1', kind: 'analyze.stats' },
    inputs: { data: input },
    params: { stats: ['mean'], groupBySeries: true, perSeries: true },
  });
  const rows = tableRows(out.summary);
  assert.equal(rows.length, 2);
  const keys = rows.map((r) => r.seriesKey).sort();
  // seriesKeyOf returns canonical key format (e.g. series=a)
  assert.deepEqual(keys, ['series=a', 'series=b']);
  assert.equal(out.analysis.perSeries.length, 2);
});

test('analyze.stats trend slope uses original index basis (missing values do not compress indices)', () => {
  const exec = getExecutor('analyze.stats', 1);
  const input = seriesSet([
    mkSeries('a', [0, 1, 2], [1, null, 3]),
  ]);
  const out = exec({
    node: { id: 's1', kind: 'analyze.stats' },
    inputs: { data: input },
    params: { stats: ['mean'], groupBySeries: true, perSeries: true },
  });
  assert.equal(out.analysis.perSeries.length, 1);
  const slope = out.analysis.perSeries[0].trend.slope;
  // Original-index basis: points (0,1) and (2,3) => slope 1.0.
  // Compressed-index would incorrectly yield 2.0.
  assert.equal(slope, 1);
});

test('evaluate.backtest returns null MAPE/sMAPE with warnings when actual contains zero', () => {
  const exec = getExecutor('evaluate.backtest', 1);
  assert.equal(typeof exec, 'function');
  const out = exec({
    node: { id: 'b1', kind: 'evaluate.backtest' },
    inputs: {
      actual: seriesSet([mkSeries('actual', [1, 2, 3], [0, 2, 4])]),
      predicted: seriesSet([mkSeries('predicted', [1, 2, 3], [1, 2, 5])]),
    },
    params: { metrics: ['mae', 'mape', 'smape', 'rmse'], evaluation: 'holdout' },
  });
  const metrics = out.metrics;
  assert.equal(metrics.kind, 'Metrics');
  assert.equal(metrics.values.mape, null);
  assert.ok(Array.isArray(metrics.warnings));
  assert.ok(metrics.warnings.some((w) => /MAPE/i.test(String(w)) && /zero/i.test(String(w))));
  // sMAPE: |0|+|1| != 0 so sMAPE should be defined here
  assert.equal(typeof metrics.values.smape, 'number');
  assert.ok(metrics.warnings.length >= 1);
  assert.equal(metrics.evaluation, 'holdout');
  // Contract: metrics are in values (no top-level spread duplication).
  assert.equal(Object.prototype.hasOwnProperty.call(metrics, 'mape'), false);

  // Residuals payload contract + content.
  const residuals = out.residuals;
  assert.equal(residuals.kind, 'Residuals');
  assert.deepEqual(residuals.actual, [0, 2, 4]);
  assert.deepEqual(residuals.predicted, [1, 2, 5]);
  assert.deepEqual(residuals.values, [-1, 0, -1]); // actual - predicted
  assert.equal(residuals.values.length, residuals.actual.length);
  assert.equal(residuals.values.length, residuals.predicted.length);
});

test('evaluate.backtest returns null sMAPE with warning when |actual|+|predicted| is zero', () => {
  const exec = getExecutor('evaluate.backtest', 1);
  const out = exec({
    node: { id: 'b2', kind: 'evaluate.backtest' },
    inputs: {
      actual: seriesSet([mkSeries('actual', [1, 2], [0, 1])]),
      predicted: seriesSet([mkSeries('predicted', [1, 2], [0, 2])]),
    },
    params: { metrics: ['mape', 'smape'] },
  });
  const metrics = out.metrics;
  // MAPE undefined because actual has 0
  assert.equal(metrics.values.mape, null);
  // sMAPE undefined because first pair is (0,0)
  assert.equal(metrics.values.smape, null);
  assert.ok(metrics.warnings.some((w) => /MAPE/i.test(String(w))));
  assert.ok(metrics.warnings.some((w) => /sMAPE/i.test(String(w))));

  const residuals = out.residuals;
  assert.equal(residuals.kind, 'Residuals');
  assert.deepEqual(residuals.actual, [0, 1]);
  assert.deepEqual(residuals.predicted, [0, 2]);
  assert.deepEqual(residuals.values, [0, -1]);
});

test('evaluate.backtest rejects when same series/column is passed to both inputs', () => {
  const exec = getExecutor('evaluate.backtest', 1);
  const same = seriesSet([mkSeries('actual', [1, 2, 3], [1, 2, 3])]);
  assert.throws(() => exec({
    node: { id: 'b_same', kind: 'evaluate.backtest' },
    inputs: { actual: same, predicted: same },
    params: {},
  }), (err) => err && err.code === 'BACKTEST_MISMATCH');
});

test('output.download CSV uses series_id column for TimeSeriesSet', () => {
  const exec = getExecutor('output.download', 1) ?? getExecutor('download', 1);
  assert.equal(typeof exec, 'function');
  const out = exec({
    node: { id: 'd1', kind: 'output.download' },
    inputs: { data: seriesSet([mkSeries('temp', [1000, 2000], [10, 20])]) },
    params: { format: 'csv', fileName: 'out' },
  });
  const content = out.download.content;
  assert.match(content, /timestamp,series_id,value/);
  assert.match(content, /1000,series=temp,10/);
});

test('output.download CSV respects includeMetadata=false for TimeSeriesSet', () => {
  const exec = getExecutor('output.download', 1) ?? getExecutor('download', 1);
  assert.equal(typeof exec, 'function');
  const out = exec({
    node: { id: 'd2', kind: 'output.download' },
    inputs: { data: seriesSet([mkSeries('temp', [1000, 2000], [10, 20])]) },
    params: { format: 'csv', fileName: 'out', includeMetadata: false },
  });
  const content = out.download.content;
  const header = content.split('\n')[0];
  assert.equal(header.includes('series_id'), false);
  assert.match(content, /timestamp,value/);
  assert.match(content, /1000,10/);
});

test('output.download CSV shapes predict-style Metrics (series rows) as per-series metric rows', () => {
  const exec = getExecutor('output.download', 1) ?? getExecutor('download', 1);
  assert.equal(typeof exec, 'function');
  const metrics = {
    kind: 'Metrics',
    mae: 0.5,
    rmse: 0.7,
    mape: null,
    smape: null,
    bias: 0.1,
    r2: 0.9,
    aic: null,
    bic: null,
    nTrain: 10,
    nTest: 2,
    nHorizon: 3,
    series: [
      { key: 'series=a', mae: 0.5, rmse: 0.7, mape: null, smape: null, bias: 0.1, r2: 0.9, aic: null, bic: null, nTrain: 10, nTest: 2, nHorizon: 3 },
    ],
    warnings: [],
  };
  const out = exec({
    node: { id: 'dm', kind: 'output.download' },
    inputs: { data: metrics },
    params: { format: 'csv', fileName: 'metrics' },
  });
  const content = out.download.content;
  const header = content.split('\n')[0];
  assert.match(header, /key/);
  assert.match(header, /mae/);
  assert.match(content, /series=a/);
  // Should not be mis-shaped as timestamp/value timeseries rows.
  assert.doesNotMatch(header, /timestamp,series_id,value/);
});

test('output.download CSV shapes Forecast payload series (lower/upper) as rows', () => {
  const exec = getExecutor('output.download', 1) ?? getExecutor('download', 1);
  const forecast = {
    kind: 'Forecast',
    horizon: 2,
    series: [{ key: 's', timestamps_ms: [1000, 2000], values: [1.1, 1.2], lower: [0.9, 1.0], upper: [1.3, 1.4] }],
  };
  const out = exec({
    node: { id: 'df', kind: 'output.download' },
    inputs: { data: forecast },
    params: { format: 'csv', fileName: 'fc' },
  });
  const content = out.download.content;
  const header = content.split('\n')[0];
  assert.match(header, /timestamp/);
  assert.match(header, /value/);
  assert.match(header, /lower/);
  assert.match(header, /upper/);
  assert.match(content, /1000/);
});


test('transform.decompose adds trend/seasonal/residual columns (classical additive)', () => {
  const exec = getExecutor('transform.decompose', 1);
  assert.equal(typeof exec, 'function');
  const values = [1,2,3,4,5,6,1,2,3,4,5,6];
  const out = exec({
    node: { id: 'dec1', kind: 'transform.decompose' },
    inputs: { data: seriesSet([mkSeries('s', values.map((_,i)=>i+1), values)]) },
    params: { targetColumn: 'value', method: 'additive', period: 6, model: 'classical' },
  });
  const s = out.data.series[0];
  assert.ok(Array.isArray(s.date_features.value_trend));
  assert.ok(Array.isArray(s.date_features.value_seasonal));
  assert.ok(Array.isArray(s.date_features.value_residual));
  assert.equal(s.date_features.value_trend.length, values.length);
  // residual should reconstruct: value ~= trend + seasonal + residual where defined
  for (let i = 0; i < values.length; i++) {
    const t = s.date_features.value_trend[i];
    const se = s.date_features.value_seasonal[i];
    const r = s.date_features.value_residual[i];
    if (t === null || se === null || r === null) continue;
    assert.ok(Math.abs((t + se + r) - values[i]) < 1e-9);
  }
});

test('transform.decompose even period uses centered 2xP moving average (no off-by-window error)', () => {
  const exec = getExecutor('transform.decompose', 1);
  // period 4 (even). For a simple linear ramp 1..8, centered 2x4 MA trend should be defined at interior points.
  const values = [1,2,3,4,5,6,7,8];
  const out = exec({
    node: { id: 'dec2', kind: 'transform.decompose' },
    inputs: { data: seriesSet([mkSeries('s', values.map((_,i)=>i+1), values)]) },
    params: { method: 'additive', period: 4, model: 'classical' },
  });
  const trend = out.data.series[0].date_features.value_trend;
  // For even period=4, centered 2x4 MA yields trend at indices 2..5 (0-based) for length 8
  assert.equal(trend[0], null);
  assert.equal(trend[1], null);
  assert.notEqual(trend[2], null);
  assert.notEqual(trend[5], null);
  assert.equal(trend[6], null);
  assert.equal(trend[7], null);
  // linear ramp => trend should equal the value at centered positions
  assert.ok(Math.abs(trend[2] - 3) < 1e-9);
  assert.ok(Math.abs(trend[3] - 4) < 1e-9);
  assert.ok(Math.abs(trend[4] - 5) < 1e-9);
  assert.ok(Math.abs(trend[5] - 6) < 1e-9);
});

test('transform.decompose invalid period throws DECOMPOSE_INVALID_PERIOD', () => {
  const exec = getExecutor('transform.decompose', 1);
  assert.throws(() => exec({
    node: { id: 'dec3', kind: 'transform.decompose' },
    inputs: { data: seriesSet([mkSeries('s', [1,2,3], [1,2,3])]) },
    params: { method: 'additive', period: 1, model: 'classical' },
  }), (err) => err && err.code === 'DECOMPOSE_INVALID_PERIOD');
});

test('transform.anomaly zscore flags outlier and adds columns', () => {
  const exec = getExecutor('transform.anomaly', 1);
  assert.equal(typeof exec, 'function');
  const values = [1,1,1,1,100,1,1,1];
  const out = exec({
    node: { id: 'a1', kind: 'transform.anomaly' },
    inputs: { data: seriesSet([mkSeries('s', values.map((_,i)=>i+1), values)]) },
    params: { targetColumn: 'value', method: 'zscore', threshold: 2 },
  });
  const s = out.data.series[0];
  assert.ok(Array.isArray(s.date_features.value_anomaly_score));
  assert.ok(Array.isArray(s.date_features.value_anomaly));
  assert.equal(s.date_features.value_anomaly[4], 1);
  assert.equal(s.date_features.value_anomaly[0], 0);
});

test('transform.anomaly invalid threshold throws ANOMALY_THRESHOLD_INVALID', () => {
  const exec = getExecutor('transform.anomaly', 1);
  assert.throws(() => exec({
    node: { id: 'a2', kind: 'transform.anomaly' },
    inputs: { data: seriesSet([mkSeries('s', [1,2,3], [1,2,3])]) },
    params: { method: 'zscore', threshold: 0 },
  }), (err) => err && err.code === 'ANOMALY_THRESHOLD_INVALID');
});

test('output.chart returns Chart spec and validates columns', () => {
  const exec = getExecutor('output.chart', 1);
  assert.equal(typeof exec, 'function');
  const out = exec({
    node: { id: 'c1', kind: 'output.chart' },
    inputs: { data: seriesSet([mkSeries('s', [1,2,3], [10,20,30])]) },
    params: { chartType: 'line', xColumn: 'time', yColumns: ['value'] },
  });
  assert.equal(out.chart.kind, 'Chart');
  assert.equal(out.chart.chartType, 'line');
  // rows/series are present depending on input shape; rows should contain the plotted data.
  assert.ok(Array.isArray(out.chart.rows) || Array.isArray(out.chart.series));
  const rows = out.chart.rows || [];
  assert.ok(rows.length >= 1);
});

test('output.chart missing column throws CHART_COLUMN_MISSING', () => {
  const exec = getExecutor('output.chart', 1);
  assert.throws(() => exec({
    node: { id: 'c2', kind: 'output.chart' },
    inputs: { data: seriesSet([mkSeries('s', [1,2,3], [10,20,30])]) },
    params: { chartType: 'line', xColumn: 'nope', yColumns: ['value'] },
  }), (err) => err && err.code === 'CHART_COLUMN_MISSING');
});

test('meta.assert passes and fails with ASSERTION_FAILED', () => {
  const exec = getExecutor('meta.assert', 1) ?? getExecutor('assert', 1);
  assert.equal(typeof exec, 'function');
  const ok = exec({
    node: { id: 'as1', kind: 'meta.assert' },
    inputs: { data: { kind: 'Table', row_count: 2, columns: [{ name: 'a', type: 'Float64', values: [1, 2] }], metadata: {} } },
    params: { assertions: [{ column: 'a', operator: 'notNull' }], logLevel: 'info' },
  });
  assert.equal(ok.status.ok, true);

  assert.throws(() => exec({
    node: { id: 'as2', kind: 'meta.assert' },
    inputs: { data: { kind: 'Table', row_count: 2, columns: [{ name: 'a', type: 'Float64', values: [1, null] }], metadata: {} } },
    params: { assertions: [{ column: 'a', operator: 'notNull' }], logLevel: 'error' },
  }), (err) => err && err.code === 'ASSERTION_FAILED');
});
