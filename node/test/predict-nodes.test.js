import test from 'node:test';
import assert from 'node:assert/strict';
import { runWorkflow } from '../src/index.js';
import { baseWorkflow } from './helpers.js';

function workflow(nodes, edges = []) {
  return baseWorkflow({ id: 'wf_predict', nodes, edges });
}
function edge(id, fromNode, fromPort, toNode, toPort) {
  return { id, from: { node: fromNode, port: fromPort }, to: { node: toNode, port: toPort } };
}
async function runOk(wf, inputs = {}) {
  const result = await runWorkflow(wf, inputs, { backend: 'inline' });
  assert.equal(result.status, 'ok', JSON.stringify(result.errors));
  return result;
}

test('predict: basic univariate forecast produces forecast and metrics', async () => {
  const ds = {
    kind: 'TimeSeriesSet',
    series: [{
      metadata: { key: [['series', 'temperature']], unit: null, timezone: null, frequency: null, source_column: 'temperature', labels: {} },
      timestamps_ms: [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000],
      values: [10, 11.2, 12.1, 13.3, 14.0, 15.2, 16.1, 17.4],
    }],
  };
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'pred', kind: 'model.predict', params: { targetColumn: 'temperature', model: 'arima', horizon: 3 }, position: null },
  ], [edge('e1', 'in', 'series', 'pred', 'data')]);
  const r = await runOk(wf, { raw0: ds });
  const out = r.outputs.pred;
  assert.equal(out.forecast.kind, 'Forecast');
  assert.equal(out.forecast.series[0].values.length, 3);
  assert.equal(out.metrics.nHorizon, 3);
});

test('predict: holdout evaluation refits and reports nTest', async () => {
  const ds = {
    kind: 'TimeSeriesSet',
    series: [{
      metadata: { key: [['series', 'temperature']], unit: null, timezone: null, frequency: null, source_column: 'temperature', labels: {} },
      timestamps_ms: [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000],
      values: [10, 11.2, 12.1, 13.3, 14.0, 15.2, 16.1, 17.4, 18.0, 19.1],
    }],
  };
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'pred', kind: 'model.predict', params: { targetColumn: 'temperature', model: 'arima', horizon: 2, evaluation: { enabled: true, holdoutFraction: 0.2, minTrainRows: 4, minTestRows: 2 } }, position: null },
  ], [edge('e1', 'in', 'series', 'pred', 'data')]);
  const r = await runOk(wf, { raw0: ds });
  const out = r.outputs.pred;
  assert.ok(out.metrics.nTest > 0);
  assert.equal(out.residuals.series[0].values.length, out.metrics.nTest);
});

test('predict: missing future exog is a hard error', async () => {
  const ds = {
    kind: 'TimeSeriesSet',
    series: [
      { metadata: { key: [['series', 'temperature']], unit: null, timezone: null, frequency: null, source_column: 'temperature', labels: {} }, timestamps_ms: [0, 1000, 2000, 3000], values: [10, 11, 12, null] },
      { metadata: { key: [['series', 'humidity']], unit: null, timezone: null, frequency: null, source_column: 'humidity', labels: { splitRole: 'exog' } }, timestamps_ms: [0, 1000, 2000, 3000], values: [50, 51, 52, null] },
    ],
  };
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'pred', kind: 'model.predict', params: { targetColumn: 'temperature', exogColumns: ['humidity'], model: 'arx', horizon: 1 }, position: null },
  ], [edge('e1', 'in', 'series', 'pred', 'data')]);
  const result = await runWorkflow(wf, { raw0: ds }, { backend: 'inline' });
  assert.equal(result.status, 'error');
  assert.ok(result.errors.some((e) => e.code === 'MISSING_FUTURE_EXOG'));
});

test('predict: bigint timestamps are preserved', async () => {
  const base = 9007199254740992n;
  const ts = Array.from({ length: 8 }, (_, i) => base + BigInt(i * 1000));
  const ds = {
    kind: 'TimeSeriesSet',
    series: [{
      metadata: { key: [['series', 'temperature']], unit: null, timezone: null, frequency: null, source_column: 'temperature', labels: {} },
      timestamps_ms: ts,
      values: [10, 11.2, 12.1, 13.3, 14.0, 15.2, 16.1, 17.4],
    }],
  };
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'pred', kind: 'model.predict', params: { targetColumn: 'temperature', model: 'arima', horizon: 2 }, position: null },
  ], [edge('e1', 'in', 'series', 'pred', 'data')]);
  const r = await runOk(wf, { raw0: ds });
  const tsOut = r.outputs.pred.forecast.series[0].timestamps_ms;
  assert.ok(tsOut.every((t) => typeof t === 'bigint'));
});

test('predict: constant forecast emits CONSTANT_FORECAST warning', async () => {
  const ds = {
    kind: 'TimeSeriesSet',
    series: [{
      metadata: { key: [['series', 'temperature']], unit: null, timezone: null, frequency: null, source_column: 'temperature', labels: {} },
      timestamps_ms: [0, 1000, 2000, 3000, 4000, 5000],
      values: [5, 5, 5, 5, 5, 5],
    }],
  };
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'pred', kind: 'model.predict', params: { targetColumn: 'temperature', model: 'ses', horizon: 2, evaluation: { enabled: false } }, position: null },
  ], [edge('e1', 'in', 'series', 'pred', 'data')]);
  const r = await runOk(wf, { raw0: ds });
  const warnings = r.outputs.pred.metrics.warnings || [];
  // Either CONSTANT_FORECAST or model-specific flat label is acceptable.
  assert.ok(warnings.some((w) => /CONSTANT_FORECAST|FLAT|SES_FLAT/i.test(w.code)));
});

test('predict: exogenous chain via ordinary nodes', async () => {
  const temps = [10, 11.2, 12.1, 13.3, 14.0, 15.2, 16.1, 17.4, null, null, null];
  const hums = [50, 52, 51, 53, 55, 54, 56, 58];
  const ts = Array.from({ length: 8 }, (_, i) => i * 1000);
  const tsFuture = Array.from({ length: 11 }, (_, i) => i * 1000);
  const ds = {
    kind: 'TimeSeriesSet',
    series: [
      { metadata: { key: [['series', 'temperature']], unit: null, timezone: null, frequency: null, source_column: 'temperature', labels: {} }, timestamps_ms: tsFuture, values: temps },
      { metadata: { key: [['series', 'humidity']], unit: null, timezone: null, frequency: null, source_column: 'humidity', labels: {} }, timestamps_ms: ts, values: hums },
    ],
  };
  const wf = workflow([
    { id: 'in', kind: 'input.timeseries', params: {}, position: null },
    { id: 'predHum', kind: 'model.predict', params: { targetColumn: 'humidity', exogColumns: [], model: 'arima', horizon: 3 }, position: null },
    { id: 'mergeHum', kind: 'transform.merge', params: { mode: 'join', joinType: 'outer' }, position: null },
    { id: 'predTemp', kind: 'model.predict', params: { targetColumn: 'temperature', exogColumns: ['humidity'], model: 'arx', horizon: 3 }, position: null },
  ], [
    edge('e1', 'in', 'series', 'predHum', 'data'),
    edge('e2', 'in', 'series', 'mergeHum', 'in_0'),
    edge('e3', 'predHum', 'forecast', 'mergeHum', 'in_1'),
    edge('e4', 'mergeHum', 'data', 'predTemp', 'data'),
  ]);
  const r = await runOk(wf, { raw0: ds });
  const fc = r.outputs.predTemp.forecast.series[0];
  assert.equal(fc.values.length, 3);
});
