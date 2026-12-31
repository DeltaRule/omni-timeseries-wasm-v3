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
  assert.equal(metrics.values.mape, null);
  assert.equal(metrics.mape, null);
  assert.ok(Array.isArray(metrics.warnings));
  assert.ok(metrics.warnings.some((w) => /MAPE/i.test(String(w)) && /zero/i.test(String(w))));
  // sMAPE: |0|+|1| != 0 so sMAPE should be defined here
  assert.equal(typeof metrics.values.smape, 'number');
  assert.ok(metrics.warnings.length >= 1);
  assert.equal(metrics.evaluation, 'holdout');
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
