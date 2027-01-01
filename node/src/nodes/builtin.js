// Executors for the curated semantic nodes. Every executor is a pure
// function of its context: no wall clock, no ambient entropy and no
// platform API, so the same code runs in a browser worker and in a Node
// worker_thread.

import {
  canonicalSeriesKey,
  datasetToTable,
  emptyDatasetMetadata,
  normalizeDatasetPayload,
  seriesKeyOf,
  labelsOfSeriesKey,
  tableToJsonRows,
} from '../dataset.js';
import { ERROR_CODES, WorkflowError } from '../errors.js';
import { decodeUtf8, parseJsonText } from '../json.js';
import { registerExecutor, sealCuratedExecutors } from '../registry.js';
import * as core from '../wasm/core.js';

function nodeFailed(context, message, details = {}) {
  return new WorkflowError(ERROR_CODES.NODE_FAILED, `${context.node.kind}: ${message}`, {
    nodeId: context.node.id,
    nodeType: context.node.kind,
    ...details,
  });
}

function seriesOf(value) {
  if (!value || !Array.isArray(value.series)) throw new Error('expected a series or dataset payload');
  return value.series;
}

function datasetOf(value) {
  if (value?.kind === 'Dataset' && Array.isArray(value.series)) {
    return { dataset: value.dataset ?? emptyDatasetMetadata(), series: value.series };
  }
  return { dataset: emptyDatasetMetadata(), series: seriesOf(value) };
}

function withSeries(value, series) {
  if (value?.kind === 'Dataset') {
    return { ...value, series };
  }
  return { kind: 'TimeSeriesSet', series };
}

function numberParam(params, name, fallback) {
  let value = params[name] ?? fallback;
  if (typeof value === 'bigint') value = Number(value);
  if (!Number.isInteger(value)) throw new Error(`parameter ${name} must be an integer`);
  return value;
}

/** Foundation sample as a number: null is absent, "NaN" is NaN. */
function sampleNumber(value) {
  if (value === null || value === undefined) return null;
  if (value === 'NaN') return Number.NaN;
  if (typeof value === 'bigint') return Number(value);
  return value;
}

function sampleJson(value) {
  if (value === null || value === undefined) return null;
  if (Number.isNaN(value)) return 'NaN';
  return value;
}

/** Numeric timestamp for arithmetic; the stored timestamp stays exact. */
function timestampNumber(value) {
  return typeof value === 'bigint' ? Number(value) : value;
}

function compareTimestamps(left, right) {
  if (typeof left === 'bigint' && typeof right === 'bigint') return left < right ? -1 : left > right ? 1 : 0;
  const a = Number(left);
  const b = Number(right);
  return a < b ? -1 : a > b ? 1 : 0;
}

function safeClone(value) {
  if (value === null || value === undefined) return value;
  try { return structuredClone(value); } catch (e) {}
  try { return JSON.parse(JSON.stringify(value)); } catch (e) {}
  if (Array.isArray(value)) return value.slice();
  if (typeof value === 'object') return { ...value };
  return value;
}

function checkSeries(series, context, { requireOrder = true } = {}) {
  for (const item of series) {
    if (!Array.isArray(item.timestamps_ms) || !Array.isArray(item.values)) {
      throw nodeFailed(context, 'series payload needs timestamps_ms and values arrays');
    }
    if (item.timestamps_ms.length !== item.values.length) {
      throw nodeFailed(context, 'timestamps and values must have equal length');
    }
    for (let index = 0; index < item.timestamps_ms.length; index += 1) {
      const t = item.timestamps_ms[index];
      const ok = (typeof t === 'bigint') || (typeof t === 'number' && Number.isFinite(t));
      if (!ok) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `series ${seriesKeyOf(item)} has invalid timestamp at index ${index}`, { series: seriesKeyOf(item), index, timestamp: t });
      }
    }
    if (requireOrder) {
      for (let index = 1; index < item.timestamps_ms.length; index += 1) {
        if (compareTimestamps(item.timestamps_ms[index], item.timestamps_ms[index - 1]) <= 0) {
          throw nodeFailed(
            context,
            `series ${seriesKeyOf(item)} is not strictly increasing in time`,
          );
        }
      }
    }
  }
}

/** Present finite samples as parallel timestamp/value arrays. */
function finiteSamples(item) {
  const timestamps = [];
  const values = [];
  item.timestamps_ms.forEach((time, index) => {
    const value = sampleNumber(item.values[index]);
    if (value === null || !Number.isFinite(value)) return;
    timestamps.push(time);
    values.push(value);
  });
  return { timestamps, values };
}

function resolveInput(context, reference) {
  const inputs = context.inputValues ?? {};
  const raw = context.workflow.raw_input;
  const candidates = [];
  if (reference !== undefined) candidates.push(String(reference));
  if (raw) {
    candidates.push(raw.id, raw.name);
    if (raw.path) candidates.push(raw.path);
  }
  candidates.push(context.node.id);
  for (const candidate of candidates) {
    if (candidate !== undefined && Object.prototype.hasOwnProperty.call(inputs, candidate)) {
      return inputs[candidate];
    }
  }
  const keys = Object.keys(inputs);
  if (keys.length === 1) return inputs[keys[0]];
  throw new WorkflowError(
    ERROR_CODES.INPUT_NOT_FOUND,
    `no input value for node ${context.node.id} (looked for ${candidates.join(', ') || 'any input'})`,
    { nodeId: context.node.id },
  );
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

// The raw-input reference records the media type; a tab-separated file
// must not be decoded as CSV just because it arrived as bytes.
function datasetOptions(context) {
  const mediaType = context.workflow?.raw_input?.media_type;
  return typeof mediaType === 'string' ? { mediaType } : {};
}

// Decode one input value as a dataset, reporting malformed input as an
// input problem (exit 1) rather than a node execution failure (exit 2).
// The shared core can raise foundation codes such as INVALID_SCHEMA for a
// bad input document; those say nothing about the workflow, so they must
// not surface as WORKFLOW_INVALID in the CLI.
function normalizedInput(context, reference) {
  const source = resolveInput(context, reference);
  try {
    return normalizeDatasetPayload(source, `inputs.${context.node.id}`, datasetOptions(context));
  } catch (error) {
    throw new WorkflowError(
      ERROR_CODES.INPUT_PARSE_ERROR,
      `input for ${context.node.id} is not a valid dataset: ${error.message}`,
      { nodeId: context.node.id },
    );
  }
}

function inputTimeseries(context) {
  const dataset = normalizedInput(context, context.params.reference);
  if (dataset.series.length === 0) throw nodeFailed(context, 'input contains no series');
  return { series: { kind: 'TimeSeriesSet', series: dataset.series } };
}

function inputDataset(context) {
  const dataset = normalizedInput(context, context.params.reference);
  return { dataset: { kind: 'Dataset', ...dataset } };
}

function inputRaw(context) {
  const source = resolveInput(context, context.params.reference);
  if (typeof source === 'string' || source instanceof Uint8Array) {
    try {
      const text = typeof source === 'string' ? source : decodeUtf8(source);
      return { raw: parseJsonText(text) };
    } catch (error) {
      // A malformed input document is an input problem (exit 1), not a node
      // execution failure (exit 2), and must match the other input nodes.
      throw new WorkflowError(
        ERROR_CODES.INPUT_PARSE_ERROR,
        `raw input is not JSON: ${error.message}`,
        { nodeId: context.node.id },
      );
    }
  }
  return { raw: source };
}

// ---------------------------------------------------------------------------
// Transforms
// ---------------------------------------------------------------------------

function difference(context) {
  const order = numberParam(context.params, 'order', 1);
  if (order < 1) throw nodeFailed(context, 'order must be >= 1');
  const input = context.inputs.series;
  const series = seriesOf(input);
  checkSeries(series, context);
  const output = series.map((item) => {
    // Absent samples stay as placeholders: dropping them would difference
    // across a gap and pretend the two neighbours are adjacent. A null on
    // either side of a difference makes that difference null too, so a gap
    // widens by one sample per order instead of disappearing.
    let points = item.timestamps_ms.map((time, index) => ({
      time,
      value: sampleNumber(item.values[index]),
    }));
    for (let step = 0; step < order; step += 1) {
      points = points.slice(1).map((point, index) => ({
        time: point.time,
        value:
          point.value === null || points[index].value === null
            ? null
            : point.value - points[index].value,
      }));
    }
    return {
      metadata: item.metadata,
      timestamps_ms: points.map((point) => point.time),
      values: points.map((point) => sampleJson(point.value)),
    };
  });
  return { series: withSeries(input, output) };
}

function rollingMean(context) {
  const windowMs = numberParam(context.params, 'window_ms', undefined);
  const minPeriods = numberParam(context.params, 'min_periods', 1);
  if (!Number.isInteger(windowMs) || windowMs <= 0) throw nodeFailed(context, 'window_ms must be > 0');
  if (minPeriods < 1) throw nodeFailed(context, 'min_periods must be >= 1');
  const input = context.inputs.series;
  const series = seriesOf(input);
  checkSeries(series, context);
  const output = series.map((item) => {
    const timestamps = [];
    const values = [];
    let start = 0;
    let sum = 0;
    let count = 0;
    for (let end = 0; end < item.timestamps_ms.length; end += 1) {
      const time = timestampNumber(item.timestamps_ms[end]);
      const value = sampleNumber(item.values[end]);
      if (value !== null && Number.isFinite(value)) {
        sum += value;
        count += 1;
      }
      while (start <= end && timestampNumber(item.timestamps_ms[start]) <= time - windowMs) {
        const dropped = sampleNumber(item.values[start]);
        if (dropped !== null && Number.isFinite(dropped)) {
          sum -= dropped;
          count -= 1;
        }
        start += 1;
      }
      if (count >= minPeriods) {
        timestamps.push(item.timestamps_ms[end]);
        values.push(sum / count);
      }
    }
    return { metadata: item.metadata, timestamps_ms: timestamps, values };
  });
  return { series: withSeries(input, output) };
}

function sortSeries(context) {
  const direction = context.params.direction ?? 'ascending';
  if (direction !== 'ascending' && direction !== 'descending') {
    throw nodeFailed(context, `unknown sort direction ${direction}`);
  }
  const input = context.inputs.series;
  const series = seriesOf(input);
  // Compare with the direction built in: sorting ascending and reversing
  // would also reverse equal timestamps, but the manifest promises a
  // stable sort.
  const order = direction === 'descending' ? -1 : 1;
  const output = series.map((item) => {
    const pairs = item.timestamps_ms.map((time, index) => [time, item.values[index]]);
    pairs.sort((left, right) => order * compareTimestamps(left[0], right[0]));
    return {
      metadata: item.metadata,
      timestamps_ms: pairs.map((pair) => pair[0]),
      values: pairs.map((pair) => pair[1]),
    };
  });
  return { series: withSeries(input, output) };
}

// ---------------------------------------------------------------------------
// Models and forecasts
// ---------------------------------------------------------------------------

function solveLinearSystem(matrix, vector) {
  const size = vector.length;
  const a = matrix.map((row) => row.slice());
  const b = vector.slice();
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(a[row][column]) > Math.abs(a[pivot][column])) pivot = row;
    }
    if (Math.abs(a[pivot][column]) < 1e-12) throw new Error('singular design matrix');
    [a[column], a[pivot]] = [a[pivot], a[column]];
    [b[column], b[pivot]] = [b[pivot], b[column]];
    for (let row = column + 1; row < size; row += 1) {
      const factor = a[row][column] / a[column][column];
      for (let k = column; k < size; k += 1) a[row][k] -= factor * a[column][k];
      b[row] -= factor * b[column];
    }
  }
  const solution = new Array(size).fill(0);
  for (let row = size - 1; row >= 0; row -= 1) {
    let sum = b[row];
    for (let column = row + 1; column < size; column += 1) sum -= a[row][column] * solution[column];
    solution[row] = sum / a[row][row];
  }
  return solution;
}

function fitAr(values, order) {
  if (values.length <= order) throw new Error(`need more than ${order} observations to fit AR(${order})`);
  const rows = [];
  const targets = [];
  for (let index = order; index < values.length; index += 1) {
    const row = [1];
    for (let lag = 1; lag <= order; lag += 1) row.push(values[index - lag]);
    rows.push(row);
    targets.push(values[index]);
  }
  const width = order + 1;
  const xtx = Array.from({ length: width }, () => new Array(width).fill(0));
  const xty = new Array(width).fill(0);
  for (let row = 0; row < rows.length; row += 1) {
    for (let left = 0; left < width; left += 1) {
      xty[left] += rows[row][left] * targets[row];
      for (let right = 0; right < width; right += 1) {
        xtx[left][right] += rows[row][left] * rows[row][right];
      }
    }
  }
  const solution = solveLinearSystem(xtx, xty);
  const intercept = solution[0];
  const coefficients = solution.slice(1);
  const fitted = [];
  const residuals = [];
  for (let row = 0; row < rows.length; row += 1) {
    const prediction = rows[row].reduce((sum, value, index) => sum + value * solution[index], 0);
    fitted.push(prediction);
    residuals.push(targets[row] - prediction);
  }
  return { order, intercept, coefficients, fitted, residuals, targets };
}

function metricsOf(actual, predicted) {
  let absolute = 0;
  let squared = 0;
  let percentage = 0;
  let percentageCount = 0;
  for (let index = 0; index < actual.length; index += 1) {
    const error = actual[index] - predicted[index];
    absolute += Math.abs(error);
    squared += error * error;
    if (actual[index] !== 0) {
      percentage += Math.abs(error / actual[index]);
      percentageCount += 1;
    }
  }
  const count = actual.length;
  return {
    kind: 'Metrics',
    count,
    mae: count === 0 ? 0 : absolute / count,
    rmse: count === 0 ? 0 : Math.sqrt(squared / count),
    mape: percentageCount === 0 ? 0 : (percentage / percentageCount) * 100,
  };
}

function modelAr(context) {
  const order = numberParam(context.params, 'order', undefined);
  if (order < 1) throw nodeFailed(context, 'order must be >= 1');
  const series = seriesOf(context.inputs.series);
  if (series.length === 0) throw nodeFailed(context, 'no series');
  const fitted = [];
  for (const item of series) {
    try {
      const model = fitAr(finiteSamples(item).values, order);
      fitted.push({
        key: seriesKeyOf(item),
        order,
        intercept: model.intercept,
        coefficients: model.coefficients,
        residual_variance:
          model.residuals.length === 0
            ? 0
            : model.residuals.reduce((sum, value) => sum + value * value, 0) / model.residuals.length,
        metrics: metricsOf(model.targets, model.fitted),
      });
    } catch (error) {
      throw nodeFailed(context, `series ${seriesKeyOf(item)}: ${error.message}`);
    }
  }
  return { model: { kind: 'Model', model: 'ar', series: fitted } };
}

function forecastAr(context) {
  const horizon = numberParam(context.params, 'horizon', undefined);
  if (horizon < 1) throw nodeFailed(context, 'horizon must be >= 1');
  const series = seriesOf(context.inputs.series);
  const provided = context.inputs.model;
  const models = new Map((provided?.series ?? []).map((item) => [item.key, item]));
  const forecasts = [];
  const metrics = [];
  for (const item of series) {
    const key = seriesKeyOf(item);
    const samples = finiteSamples(item);
    let model = models.get(key);
    if (!model) {
      try {
        const fit = fitAr(samples.values, 1);
        model = {
          key,
          order: fit.order,
          intercept: fit.intercept,
          coefficients: fit.coefficients,
          // The interval width reads this: without it a refit forecast
          // would report lower == upper == point.
          residual_variance:
            fit.residuals.length === 0
              ? 0
              : fit.residuals.reduce((sum, value) => sum + value * value, 0) /
                fit.residuals.length,
          metrics: metricsOf(fit.targets, fit.fitted),
        };
      } catch (error) {
        throw nodeFailed(context, `series ${key}: ${error.message}`);
      }
    }
    const history = samples.values.slice();
    const coefficients = model.coefficients ?? [];
    if (history.length === 0) {
      throw nodeFailed(context, `series ${key}: no finite samples to forecast`);
    }
    if (history.length < coefficients.length) {
      throw nodeFailed(
        context,
        `series ${key}: need at least ${coefficients.length} finite samples for AR(${coefficients.length}), got ${history.length}`,
      );
    }
    const values = [];
    const lastIndex = samples.timestamps.length - 1;
    const lastTime = samples.timestamps[lastIndex];
    // Extrapolate with the most recent sampling interval, not the first:
    // irregular series would otherwise drift away from their cadence.
    let step = 1;
    if (lastIndex > 0) {
      const previousTime = samples.timestamps[lastIndex - 1];
      step =
        typeof lastTime === 'bigint'
          ? lastTime - (typeof previousTime === 'bigint' ? previousTime : BigInt(previousTime))
          : timestampNumber(lastTime) - timestampNumber(previousTime);
    }
    for (let index = 0; index < horizon; index += 1) {
      let prediction = model.intercept;
      for (let lag = 0; lag < coefficients.length; lag += 1) {
        prediction += coefficients[lag] * history[history.length - 1 - lag];
      }
      history.push(prediction);
      values.push(prediction);
    }
    let residualVariance =
      typeof model.residual_variance === 'number' && Number.isFinite(model.residual_variance)
        ? model.residual_variance
        : null;
    if (residualVariance === null) {
      // A hand-supplied model descriptor may omit the variance: estimate
      // it from one-step residuals over the history instead of claiming
      // a zero-width interval.
      let squared = 0;
      let count = 0;
      for (let index = coefficients.length; index < samples.values.length; index += 1) {
        let prediction = model.intercept ?? 0;
        for (let lag = 0; lag < coefficients.length; lag += 1) {
          prediction += coefficients[lag] * samples.values[index - 1 - lag];
        }
        const error = samples.values[index] - prediction;
        squared += error * error;
        count += 1;
      }
      residualVariance = count === 0 ? 0 : squared / count;
    }
    const width = 1.96 * Math.sqrt(residualVariance * (1 + 1 / Math.max(1, samples.values.length)));
    forecasts.push({
      key,
      timestamps_ms: values.map((_, index) =>
        typeof lastTime === 'bigint'
          ? lastTime + step * BigInt(index + 1)
          : lastTime + Number(step) * (index + 1),
      ),
      values,
      lower: values.map((value) => value - width),
      upper: values.map((value) => value + width),
    });
    metrics.push(model.metrics ?? { kind: 'Metrics', mae: 0, rmse: 0, mape: 0, count: 0 });
  }
  return {
    forecast: {
      kind: 'Forecast',
      horizon,
      series: forecasts,
      metrics: { kind: 'Metrics', series: metrics },
    },
    metrics: { kind: 'Metrics', series: metrics },
  };
}

function evaluateMae(context) {
  const forecast = context.inputs.forecast;
  const metrics = forecast?.metrics?.series ?? [];
  if (metrics.length === 0) throw nodeFailed(context, 'forecast has no metrics');
  const mae = metrics.reduce((sum, item) => sum + item.mae, 0) / metrics.length;
  return { metrics: { kind: 'Metrics', mae, series: metrics } };
}

function metricsSummary(context) {
  return { summary: structuredClone(context.inputs.metrics) };
}

// ---------------------------------------------------------------------------
// Conversions and outputs
// ---------------------------------------------------------------------------

function datasetToTableNode(context) {
  return { table: { kind: 'Table', ...datasetToTable(datasetOf(context.inputs.dataset)) } };
}

function timeseriesToTable(context) {
  const series = seriesOf(context.inputs.series);
  return {
    table: {
      kind: 'Table',
      ...datasetToTable({ dataset: emptyDatasetMetadata(), series }),
    },
  };
}

function tableToJson(context) {
  return { json: tableToJsonRows(context.inputs.table) };
}

function sink(context, port) {
  context.sink?.(context.inputs[port]);
  return {};
}

function constant(context) {
  return { value: structuredClone(context.params.value) };
}

function seriesKey(context) {
  const labels = context.params.labels;
  if (labels === null || typeof labels !== 'object' || Array.isArray(labels)) {
    throw nodeFailed(context, 'labels must be an object');
  }
  return { key: canonicalSeriesKey(labels) };
}


// ---------------------------------------------------------------------------
// Core data / date / cleaning / feature nodes
// ---------------------------------------------------------------------------

const ERROR_INPUT_PARSE = 'INPUT_PARSE_ERROR';
const ERROR_TIME_COLUMN_MISSING = 'TIME_COLUMN_MISSING';
const ERROR_INVALID_TIMESTAMP = 'INVALID_TIMESTAMP';
const ERROR_SERIES_KEY_MISSING = 'SERIES_KEY_MISSING';
const ERROR_NAN_POLICY = 'NAN_POLICY_ERROR';
const ERROR_FEATURE_TARGET_MISSING = 'FEATURE_TARGET_MISSING';
const ERROR_FEATURE_METHOD_UNSUPPORTED = 'FEATURE_METHOD_UNSUPPORTED';
const ERROR_RESAMPLE_FREQUENCY_INVALID = 'RESAMPLE_FREQUENCY_INVALID';
const WARN_LEAKAGE = 'LEAKAGE_WARNING';
const ERROR_COLUMN_MISSING = 'COLUMN_MISSING';
const ERROR_DUPLICATE_COLUMN = 'DUPLICATE_COLUMN';
const ERROR_TOO_MANY_SERIES = 'TOO_MANY_SERIES';
const ERROR_TEMPORAL_SPLIT_INVALID = 'TEMPORAL_SPLIT_INVALID';
const ERROR_LEAKAGE_RISK = 'LEAKAGE_RISK';
const ERROR_MERGE_SCHEMA_MISMATCH = 'MERGE_SCHEMA_MISMATCH';
const ERROR_FREQUENCY_MISMATCH = 'FREQUENCY_MISMATCH';
const ERROR_UNIT_MISMATCH = 'UNIT_MISMATCH';
const ERROR_TIMEZONE_MISMATCH = 'TIMEZONE_MISMATCH';
const ERROR_SERIES_KEY_COLLISION = 'SERIES_KEY_COLLISION';
const ERROR_FILL_INVALID = 'FILL_INVALID';
const ERROR_TARGET_COLUMN_MISSING = 'TARGET_COLUMN_MISSING';
const ERROR_TIME_COLUMN_MISSING_LOCAL = 'TIME_COLUMN_MISSING';
const ERROR_FUTURE_ROWS_INVALID = 'FUTURE_ROWS_INVALID';
const ERROR_MISSING_FUTURE_EXOG = 'MISSING_FUTURE_EXOG';
const ERROR_MODEL_UNSUPPORTED = 'MODEL_UNSUPPORTED';
const ERROR_MODEL_FAILED = 'MODEL_FAILED';
const ERROR_INSUFFICIENT_HISTORY = 'INSUFFICIENT_HISTORY';
const ERROR_INSUFFICIENT_HOLDOUT = 'INSUFFICIENT_HOLDOUT';
const ERROR_CONSTANT_FORECAST = 'CONSTANT_FORECAST';
const ERROR_PARTIAL_OUTPUT = 'PARTIAL_OUTPUT';
const ERROR_PARAMS_INVALID = 'PARAMS_INVALID';

const ERROR_STATS_UNSUPPORTED = 'STATS_UNSUPPORTED';
const ERROR_BACKTEST_MISMATCH = 'BACKTEST_MISMATCH';
const ERROR_DECOMPOSE_INVALID_PERIOD = 'DECOMPOSE_INVALID_PERIOD';
const ERROR_ANOMALY_THRESHOLD_INVALID = 'ANOMALY_THRESHOLD_INVALID';
const ERROR_CHART_COLUMN_MISSING = 'CHART_COLUMN_MISSING';
const ERROR_DOWNLOAD_FORMAT_INVALID = 'DOWNLOAD_FORMAT_INVALID';
const ERROR_ASSERTION_FAILED = 'ASSERTION_FAILED';

function nodeFailCode(context, code, message, details = {}) {
  return new WorkflowError(code, `${context.node.kind}: ${message}`, {
    nodeId: context.node.id,
    nodeType: context.node.kind,
    ...details,
  });
}

function isMissingValue(v) {
  return v === null || v === undefined;
}
function isNaNValue(v) {
  return typeof v === 'number' && Number.isNaN(v);
}
function isAbsent(v) {
  return isMissingValue(v) || isNaNValue(v);
}

function toNum(v) {
  if (v === null || v === undefined) return null;
  if (v === 'NaN') return NaN;
  if (typeof v === 'bigint') return Number(v);
  const n = Number(v);
  return Number.isFinite(n) ? n : (Number.isNaN(n) ? NaN : null);
}

function parseTimestampValue(raw, timeFormat, context, line, columnName) {
  const where = { line, column: columnName };
  if (raw === null || raw === undefined || raw === '') {
    throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `missing timestamp at line ${line}${columnName ? ` column ${columnName}` : ''}`, where);
  }
  const fmt = timeFormat || 'auto';
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    if (fmt === 'epoch_s') return Math.round(raw * 1000);
    if (fmt === 'epoch_ms') return Math.round(raw);
    if (fmt === 'iso' || fmt === 'custom') {
      throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `expected ISO timestamp string at line ${line}${columnName ? ` column ${columnName}` : ''}`, { ...where, value: raw });
    }
    // auto: treat big values as ms
    return Math.abs(raw) >= 1e12 ? Math.round(raw) : (Math.abs(raw) >= 1e9 ? Math.round(raw * 1000) : Math.round(raw));
  }
  if (typeof raw === 'bigint') {
    const n = Number(raw);
    if (fmt === 'epoch_s') return Math.round(n * 1000);
    if (fmt === 'epoch_ms' || fmt === 'auto') return Math.round(n);
    throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `expected ISO timestamp string at line ${line}${columnName ? ` column ${columnName}` : ''}`, { ...where, value: String(raw) });
  }
  const s = String(raw).trim();
  if (s === '') throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `missing timestamp at line ${line}${columnName ? ` column ${columnName}` : ''}`, where);
  if (fmt === 'epoch_s' || fmt === 'epoch_ms') {
    if (!/^[-+]?\d+(\.\d+)?$/.test(s)) {
      throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `invalid numeric timestamp "${s}" at line ${line}${columnName ? ` column ${columnName}` : ''}`, { ...where, value: s });
    }
    const n = Number(s);
    if (!Number.isFinite(n)) throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `invalid numeric timestamp "${s}" at line ${line}${columnName ? ` column ${columnName}` : ''}`, { ...where, value: s });
    return fmt === 'epoch_s' ? Math.round(n * 1000) : Math.round(n);
  }
  // ISO / custom / auto
  const isIsoLike = /^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/.test(s);
  if (fmt === 'iso' && !isIsoLike) {
    throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `invalid ISO timestamp "${s}" at line ${line}${columnName ? ` column ${columnName}` : ''}`, { ...where, value: s });
  }
  let iso = s;
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) iso = s + 'T00:00:00Z';
  else if (/^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$/.test(s) && !/[zZ]|[+-]\d{2}:?\d{2}$/.test(s)) {
    iso = s.replace(' ', 'T') + 'Z';
  } else if (/^\d{4}-\d{2}-\d{2}[ T]/.test(s) && !/[zZ]|[+-]\d{2}:?\d{2}$/.test(s)) {
    iso = s.replace(' ', 'T') + 'Z';
  }
  const t = Date.parse(iso);
  if (Number.isFinite(t)) return t;
  if (fmt === 'iso' || fmt === 'custom') {
    throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `invalid timestamp "${s}" at line ${line}${columnName ? ` column ${columnName}` : ''}`, { ...where, value: s });
  }
  // auto fallback: numeric
  if (/^[-+]?\d+(\.\d+)?$/.test(s)) {
    const n = Number(s);
    if (Number.isFinite(n)) {
      return Math.abs(n) >= 1e12 ? Math.round(n) : (Math.abs(n) >= 1e9 ? Math.round(n * 1000) : Math.round(n));
    }
  }
  throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `invalid timestamp "${s}" at line ${line}${columnName ? ` column ${columnName}` : ''}`, { ...where, value: s });
}

function parseDelimitedText(text, delimiter) {
  // simple CSV/TSV parser with quotes
  const rows = [];
  let i = 0;
  let field = '';
  let row = [];
  let inQuotes = false;
  let line = 1;
  let col = 1;
  let quoteStartLine = 1;
  let quoteStartCol = 1;
  while (i < text.length) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i += 2; col += 2; continue; }
        inQuotes = false; i++; col++; continue;
      }
      if (ch === '\n') { field += ch; i++; line++; col = 1; continue; }
      if (ch === '\r') { field += ch; i++; if (text[i] === '\n') { field += '\n'; i++; } line++; col = 1; continue; }
      field += ch; i++; col++; continue;
    }
    if (ch === '"') { inQuotes = true; quoteStartLine = line; quoteStartCol = col; i++; col++; continue; }
    if (ch === delimiter) { row.push(field); field = ''; i++; col++; continue; }
    if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      // skip entirely empty trailing line
      if (!(row.length === 1 && row[0] === '' && i >= text.length - 1)) rows.push(row);
      row = []; i++; line++; col = 1; continue;
    }
    field += ch; i++; col++;
  }
  if (inQuotes) {
    const err = new Error(`Unterminated quoted field at line ${quoteStartLine} column ${quoteStartCol}`);
    err.line = quoteStartLine; err.column = quoteStartCol;
    throw err;
  }
  // last field
  if (field !== '' || row.length > 0) { row.push(field); rows.push(row); }
  // remove a single trailing empty row
  if (rows.length > 0) {
    const last = rows[rows.length - 1];
    if (last.length === 1 && last[0] === '' && rows.length > 1) rows.pop();
  }
  return rows;
}

function detectDelimiter(text) {
  const first = (text.split(/\r?\n/).find(l => l.trim() !== '') || '');
  const candidates = [',', '\t', ';'];
  let best = ',';
  let bestCount = -1;
  for (const c of candidates) {
    const count = first.split(c).length - 1;
    if (count > bestCount) { bestCount = count; best = c; }
  }
  return best;
}

function isProbablyJson(text) {
  const s = text.trim();
  return s.startsWith('{') || s.startsWith('[');
}

function coerceCellValue(raw, missingMarkers) {
  const markers = Array.isArray(missingMarkers) ? missingMarkers : [];
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') {
    if (Number.isNaN(raw)) {
      // IEEE NaN is a valid float64 distinct from null/missing. Preserve it.
      // Use string sentinel 'NaN' to survive JSON cloning/transport used by the runtime.
      return 'NaN';
    }
    if (!Number.isFinite(raw)) return null;
    return raw;
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (markers.includes(trimmed)) {
      // Missing markers become null (validity 0), except explicit 'NaN' marker
      // may become a valid NaN when configured.
      if (trimmed === 'NaN') return 'NaN';
      return null;
    }
    if (trimmed === '') return markers.includes('') ? null : '';
    // Do not silently coerce: parse numbers only when the full string is numeric.
    const n = Number(trimmed);
    if (Number.isFinite(n) && /^[-+]?(?:\d+\.?\d*|\d*\.?\d+)(?:[eE][-+]?\d+)?$/.test(trimmed)) return n;
    // 'NaN' literal when not configured as a marker: keep as string (no silent coercion).
    if (trimmed === 'NaN' && !markers.includes('NaN')) return trimmed;
    return raw;
  }
  if (typeof raw === 'boolean') return raw;
  return raw;
}

function normalizeTableMarkers(table, missingMarkers) {
  if (!table || !Array.isArray(table.columns)) return table;
  return {
    ...table,
    row_count: table.row_count ?? table.columns[0]?.values?.length ?? 0,
    columns: table.columns.map((col) => ({
      ...col,
      values: Array.isArray(col.values) ? col.values.map((v) => coerceCellValue(v, missingMarkers)) : [],
    })),
    metadata: table.metadata ? safeClone(table.metadata) : {},
  };
}

function tableFromRowsObjects(headers, rows) {
  const columns = headers.map((name) => ({ name, type: 'Any', values: [] }));
  for (const row of rows) {
    for (let i = 0; i < headers.length; i++) {
      columns[i].values.push(row[i] !== undefined ? row[i] : null);
    }
  }
  // infer types
  for (const col of columns) {
    let hasFloat = false, hasInt = false, hasStr = false, hasBool = false, hasOther = false;
    for (const v of col.values) {
      if (v === null || v === undefined || v === 'NaN') continue;
      if (typeof v === 'boolean') { hasBool = true; continue; }
      if (typeof v === 'number') { if (Number.isInteger(v)) hasInt = true; else hasFloat = true; continue; }
      if (typeof v === 'string') { hasStr = true; continue; }
      hasOther = true;
    }
    if (hasStr || hasOther || (hasBool && (hasInt || hasFloat))) col.type = 'Utf8';
    else if (hasFloat) col.type = 'Float64';
    else if (hasInt) col.type = 'Int64';
    else if (hasBool) col.type = 'Boolean';
    else col.type = 'Float64';
  }
  return { kind: 'Table', row_count: rows.length, columns, metadata: {} };
}

function asTable(value) {
  if (!value) return null;
  if (value.kind === 'Table' && Array.isArray(value.columns)) return value;
  // Try to convert dataset/timeseries to a long-ish table for processing
  if ((value.kind === 'Dataset' || value.kind === 'TimeSeriesSet') && Array.isArray(value.series)) {
    // Long-form table. Preserve date_features (and extra per-series columns)
    // so table-oriented nodes do not silently drop data.
    const rows = [];
    const extraNames = [];
    const seenExtra = new Set();
    const collectExtraName = (name) => {
      if (!name || name === 'time' || name === 'series_id' || name === 'value') return;
      if (seenExtra.has(name)) return;
      seenExtra.add(name);
      extraNames.push(name);
    };
    for (const s of value.series) {
      if (s.date_features && typeof s.date_features === 'object' && !Array.isArray(s.date_features)) {
        for (const name of Object.keys(s.date_features)) collectExtraName(name);
      }
      if (Array.isArray(s.columns)) {
        for (const c of s.columns) collectExtraName(c?.name);
      }
    }
    for (const s of value.series) {
      const key = seriesKeyOf(s) || 'series=0';
      const n = (s.timestamps_ms || []).length;
      for (let i = 0; i < n; i++) {
        const row = [s.timestamps_ms[i], key, s.values?.[i] ?? null];
        for (const name of extraNames) {
          let v = null;
          if (s.date_features && Object.prototype.hasOwnProperty.call(s.date_features, name)) {
            v = (s.date_features[name] || [])[i];
          } else if (Array.isArray(s.columns)) {
            const col = s.columns.find(c => c?.name === name);
            v = col?.values?.[i];
          }
          row.push(v === undefined ? null : v);
        }
        rows.push(row);
      }
    }
    return tableFromRowsObjects(['time', 'series_id', 'value', ...extraNames], rows);
  }
  return null;
}

function tableToSeriesSet(table, context, options = {}) {
  // Convert a table with time/value/series columns into TimeSeriesSet payload.
  // Respects explicit timeColumn/timeFormat when provided; otherwise uses safe heuristics.
  const cols = table.columns || [];
  const byName = new Map(cols.map(c => [c.name, c]));
  const explicitTimeColumn = options.timeColumn ?? options.time_column ?? null;
  const timeFormat = options.timeFormat ?? options.time_format ?? 'auto';
  let timeCol = null;
  if (explicitTimeColumn) {
    timeCol = byName.get(explicitTimeColumn) || null;
    if (!timeCol) {
      throw nodeFailCode(context || { node: { id: 'input.table' } }, ERROR_TIME_COLUMN_MISSING, `time column "${explicitTimeColumn}" not found`, { column: explicitTimeColumn });
    }
  } else {
    timeCol = byName.get('time') || byName.get('timestamp') || byName.get('timestamps_ms') || cols.find(c => c.type === 'Int64' && /time|date/i.test(c.name)) || null;
  }
  const seriesCol = byName.get('series_id') || byName.get('series') || byName.get('key');
  const valueCol = byName.get('value') || cols.find(c => c.type === 'Float64' && c.name !== (timeCol||{}).name);
  const n = table.row_count ?? (cols[0]?.values?.length ?? 0);
  const extraCols = cols.filter(c => c !== timeCol && c !== seriesCol && c !== valueCol);
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const key = seriesCol ? String(seriesCol.values[i] ?? 'series=0') : 'series=0';
    if (!groups.has(key)) groups.set(key, { timestamps_ms: [], values: [], extras: new Map(extraCols.map(c => [c.name, []])) });
    const g = groups.get(key);
    let t;
    if (timeCol) {
      const rawT = timeCol.values[i];
      try {
        t = parseTimestampValue(rawT, timeFormat, context || { node: { id: 'input.table' } }, i + 2, timeCol.name);
      } catch (e) {
        if (e instanceof WorkflowError) throw e;
        throw nodeFailCode(context || { node: { id: 'input.table' } }, ERROR_INVALID_TIMESTAMP, String(e?.message || e), { line: i + 2, column: timeCol.name });
      }
    } else {
      t = i;
    }
    g.timestamps_ms.push(t);
    const v = valueCol ? valueCol.values[i] : (cols.find(c => c !== timeCol && c !== seriesCol)?.values[i] ?? null);
    g.values.push(v === undefined ? null : v);
    for (const c of extraCols) {
      if (!g.extras.has(c.name)) g.extras.set(c.name, []);
      g.extras.get(c.name).push(c.values[i] === undefined ? null : c.values[i]);
    }
  }
  const series = [];
  for (const [key, g] of groups) {
    const dateFeatures = Object.create(null);
    for (const [name, vals] of g.extras.entries()) dateFeatures[name] = vals;
    series.push({
      metadata: { key: key.includes('=') ? key.split('|').map(p => { const idx=p.indexOf('='); return idx>=0?[p.slice(0,idx), p.slice(idx+1)]:['series',p]; }) : [['series', key]], unit: null, timezone: null, frequency: null, source_column: valueCol?.name ?? null, labels: {} },
      timestamps_ms: g.timestamps_ms,
      values: g.values,
      ...(Object.keys(dateFeatures).length ? { date_features: dateFeatures } : {}),
    });
  }
  return { kind: 'TimeSeriesSet', series };
}

function forecastToSeriesSet(value) {
  const series = (value?.series || []).map((fs) => {
    const labels = (typeof fs.key === 'string') ? labelsOfSeriesKey(fs.key) : {};
    const keyPairs = Object.entries(labels).sort(([a],[b]) => (a < b ? -1 : a > b ? 1 : 0));
    const sourceColumn = (keyPairs.find(([k]) => k === 'series')?.[1]) || (typeof fs.key === 'string' ? fs.key : 'value');
    return {
      metadata: {
        key: keyPairs.length ? keyPairs : [['series', String(fs.key ?? '0')]],
        unit: null,
        timezone: null,
        frequency: null,
        source_column: sourceColumn,
        labels: {},
      },
      timestamps_ms: (fs.timestamps_ms || []).slice(),
      values: (fs.values || []).slice(),
    };
  });
  return { kind: 'TimeSeriesSet', series };
}

function ensureSeriesSet(value, context) {
  if (!value) throw nodeFailed(context, 'missing input data');
  if (value.kind === 'Forecast' && Array.isArray(value.series)) return forecastToSeriesSet(value);
  if ((value.kind === 'TimeSeriesSet' || value.kind === 'Dataset') && Array.isArray(value.series)) return value;
  if (value.kind === 'Table') return tableToSeriesSet(value, context);
  // maybe a raw table-like object
  if (Array.isArray(value.columns)) return tableToSeriesSet({ kind: 'Table', ...value }, context);
  throw nodeFailed(context, 'expected Table or TimeSeriesSet input');
}

function ensureTable(value, context) {
  if (!value) throw nodeFailed(context, 'missing input data');
  if (value.kind === 'Table' && Array.isArray(value.columns)) return value;
  if ((value.kind === 'Dataset' || value.kind === 'TimeSeriesSet') && Array.isArray(value.series)) {
    return asTable(value);
  }
  if (Array.isArray(value.columns)) return { kind: 'Table', row_count: value.row_count ?? value.columns[0]?.values?.length ?? 0, columns: value.columns, metadata: value.metadata ?? {} };
  throw nodeFailed(context, 'expected Table or TimeSeriesSet input');
}

function cloneSeriesSet(payload) {
  if (payload === null || payload === undefined) return payload;
  try {
    return structuredClone(payload);
  } catch (_e) {
    // Fallback: preserve as much as possible; bigint precision may be lost here.
    return JSON.parse(JSON.stringify(payload, (k, v) => {
      if (typeof v === 'bigint') return v.toString();
      if (typeof v === 'number' && Number.isNaN(v)) return 'NaN';
      return v;
    }));
  }
}

function getSeriesValueColumns(seriesItem) {
  // Our series shape has a single values array; treat "value" as the column name.
  // For multi-column cases stored differently, fall back to ["value"].
  if (Array.isArray(seriesItem.columns)) return seriesItem.columns.map(c => c.name);
  return ['value'];
}

function collectAllSeriesValues(seriesItem) {
  // returns array of {name, values[]} where values are aligned to timestamps
  if (Array.isArray(seriesItem.columns)) return seriesItem.columns.map(c => ({ name: c.name, values: c.values.slice() }));
  return [{ name: seriesItem?.metadata?.source_column || 'value', values: (seriesItem.values || []).slice() }];
}

function setSeriesValues(seriesItem, nameValues) {
  if (Array.isArray(seriesItem.columns)) {
    for (const nv of nameValues) {
      const col = seriesItem.columns.find(c => c.name === nv.name);
      if (col) col.values = nv.values; else seriesItem.columns.push({ name: nv.name, type: 'Float64', values: nv.values });
    }
    return;
  }
  // single value array
  const main = nameValues.find(nv => nv.name === (seriesItem?.metadata?.source_column || 'value')) || nameValues[0];
  if (main) seriesItem.values = main.values;
}

function inputTable(context) {
  const source = resolveInput(context);
  let text;
  let mediaType = context.workflow?.raw_input?.media_type || '';
  if (source instanceof Uint8Array) text = decodeUtf8(source);
  else if (typeof source === 'string') text = source;
  else if (source && typeof source === 'object') {
    // Already-parsed JSON payload; normalize
    if (Array.isArray(source)) {
      // array of rows
      try {
        const rows = source;
        if (rows.length === 0) return { data: { kind: 'Table', row_count: 0, columns: [], metadata: {} } };
        const headerSet = new Set();
        for (const r of rows) {
          if (r && typeof r === 'object' && !Array.isArray(r)) {
            for (const k of Object.keys(r)) headerSet.add(k);
          }
        }
        const headers = [...headerSet];
        const missingMarkers = context.params.missingMarkers ?? ['', 'NA', 'NaN', 'null'];
        const outRows = rows.map(r => headers.map(h => (r && typeof r === 'object' && Object.prototype.hasOwnProperty.call(r, h)) ? coerceCellValue(r[h], missingMarkers) : null));
        const table = tableFromRowsObjects(headers, outRows);
        return { data: maybeSeriesFromTable(table, context.params || {}, context) };
      } catch (e) {
        if (e instanceof WorkflowError) throw e;
        throw nodeFailCode(context, ERROR_INPUT_PARSE, e.message);
      }
    }
    if (source.kind === 'Table') {
      const params = context.params || {};
      const missingMarkers = params.missingMarkers ?? ['', 'NA', 'NaN', 'null'];
      const normalized = normalizeTableMarkers(source, missingMarkers);
      return { data: maybeSeriesFromTable(normalized, params, context) };
    }
    if (source.kind === 'TimeSeriesSet') {
      return { data: source };
    }
    if (source.kind === 'Dataset') {
      const ds = normalizeDatasetPayload(source, `inputs.${context.node.id}`);
      return { data: { kind: 'TimeSeriesSet', series: ds.series } };
    }
    if (source.columns && Array.isArray(source.columns)) {
      const params = context.params || {};
      const missingMarkers = params.missingMarkers ?? ['', 'NA', 'NaN', 'null'];
      const table = { kind: 'Table', row_count: source.row_count ?? source.columns[0]?.values?.length ?? 0, columns: source.columns, metadata: source.metadata ?? {} };
      const normalized = normalizeTableMarkers(table, missingMarkers);
      return { data: maybeSeriesFromTable(normalized, params, context) };
    }
    // try as dataset payload
    try {
      const ds = normalizeDatasetPayload(source, `inputs.${context.node.id}`);
      // emit as TimeSeriesSet-like table? The contract says Table or TimeSeriesSet.
      // Prefer TimeSeriesSet when series detected.
      return { data: { kind: 'TimeSeriesSet', series: ds.series } };
    } catch (e) {
      // fallthrough
    }
    // generic object
    text = JSON.stringify(source);
    mediaType = 'application/json';
  } else {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'unsupported input value type');
  }

  const params = context.params || {};
  const format = params.format || 'auto';
  const delimiterParam = params.delimiter ?? 'auto';
  const hasHeader = params.hasHeader !== false;
  const missingMarkers = params.missingMarkers ?? ['', 'NA', 'NaN', 'null'];
  const timeColumn = params.timeColumn ?? null;
  const timeFormat = params.timeFormat || 'auto';
  const wideOrLong = params.wideOrLong || 'auto';

  try {
    let useFormat = format;
    if (useFormat === 'auto') {
      if (isProbablyJson(text) || /json/i.test(mediaType)) useFormat = 'json';
      else if (/\t/.test((text.split(/\r?\n/)[0] || '')) || /tsv/i.test(mediaType)) useFormat = 'tsv';
      else useFormat = 'csv';
    }

    if (useFormat === 'json') {
      let parsed;
      try {
        parsed = parseJsonText(text);
      } catch (e) {
        const msg = e && e.message ? e.message : String(e);
        // try to extract position from JSON.parse error
        const m = msg.match(/(?:position|byte)\s+(\d+)/i);
        let line; let column;
        if (m) {
          const pos = Number(m[1]);
          const upto = text.slice(0, pos);
          line = (upto.match(/\n/g) || []).length + 1;
          column = pos - (upto.lastIndexOf('\n') + 1) + 1;
        } else {
          // fallback: try to locate by attempting JSON.parse and using v8 message snippet
          const lineMatch = msg.match(/line\s+(\d+)\s+column\s+(\d+)/i);
          if (lineMatch) { line = Number(lineMatch[1]); column = Number(lineMatch[2]); }
        }
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `Invalid JSON: ${msg}${line ? ` at line ${line} column ${column}` : ''}`, { line, column });
      }
      if (Array.isArray(parsed)) {
        if (parsed.length === 0) return { data: { kind: 'Table', row_count: 0, columns: [], metadata: {} } };
        const first = parsed[0];
        if (first === null || typeof first !== 'object' || Array.isArray(first)) {
          throw nodeFailCode(context, ERROR_INPUT_PARSE, 'JSON array input must contain row objects', { line: 1, column: 1 });
        }
        const headerSet = new Set();
        for (const r of parsed) {
          if (r && typeof r === 'object' && !Array.isArray(r)) {
            for (const k of Object.keys(r)) headerSet.add(k);
          }
        }
        const headers = [...headerSet];
        const outRows = parsed.map((r, idx) => {
          if (r === null || typeof r !== 'object' || Array.isArray(r)) {
            throw nodeFailCode(context, ERROR_INPUT_PARSE, `JSON row ${idx + 1} must be an object`, { line: idx + 1, column: 1 });
          }
          return headers.map(h => Object.prototype.hasOwnProperty.call(r, h) ? coerceCellValue(r[h], missingMarkers) : null);
        });
        const table = tableFromRowsObjects(headers, outRows);
        return { data: maybeSeriesFromTable(table, params, context) };
      }
      if (parsed && typeof parsed === 'object') {
        if (parsed.kind === 'Dataset' || parsed.kind === 'TimeSeriesSet' || Array.isArray(parsed.series)) {
          const ds = normalizeDatasetPayload(parsed, `inputs.${context.node.id}`);
          return { data: { kind: 'TimeSeriesSet', series: ds.series } };
        }
        if (Array.isArray(parsed.columns)) {
          const params = context.params || {};
          const missingMarkers = params.missingMarkers ?? ['', 'NA', 'NaN', 'null'];
          const table = { kind: 'Table', row_count: parsed.row_count ?? parsed.columns[0]?.values?.length ?? 0, columns: parsed.columns, metadata: safeClone(parsed.metadata ?? {}) };
          const normalized = normalizeTableMarkers(table, missingMarkers);
          return { data: maybeSeriesFromTable(normalized, params, context) };
        }
      }
      throw nodeFailCode(context, ERROR_INPUT_PARSE, 'JSON input must be an array of objects or a dataset payload', { line: 1, column: 1 });
    }

    let delim = delimiterParam;
    if (delim === 'auto') delim = useFormat === 'tsv' ? '\t' : detectDelimiter(text);
    if (delim === '\\t') delim = '\t';
    let rows;
    try {
      rows = parseDelimitedText(text, delim);
    } catch (e) {
      const msg = e && e.message ? e.message : String(e);
      // parseDelimitedText may throw with line info
      const m = msg.match(/line\s+(\d+)/i);
      const cm = msg.match(/column\s+(\d+)/i);
      throw nodeFailCode(context, ERROR_INPUT_PARSE, msg, { line: m ? Number(m[1]) : undefined, column: cm ? Number(cm[1]) : undefined });
    }
    if (rows.length === 0) return { data: { kind: 'Table', row_count: 0, columns: [], metadata: {} } };

    let headers;
    let dataRows;
    if (hasHeader) {
      headers = rows[0].map(h => String(h).trim());
      dataRows = rows.slice(1);
    } else {
      const ncols = rows[0].length;
      headers = Array.from({ length: ncols }, (_, i) => `col_${i + 1}`);
      dataRows = rows;
    }
    // validate column count - report line/column on mismatch
    for (let r = 0; r < dataRows.length; r++) {
      if (dataRows[r].length !== headers.length) {
        const line = hasHeader ? r + 2 : r + 1;
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `Column count mismatch at line ${line}: expected ${headers.length} columns, got ${dataRows[r].length}`, { line, column: 1, expected: headers.length, got: dataRows[r].length });
      }
    }
    const outRows = dataRows.map((row) => row.map((cell) => coerceCellValue(cell, missingMarkers)));
    const table = tableFromRowsObjects(headers, outRows);
    return { data: maybeSeriesFromTable(table, params, context) };
  } catch (e) {
    if (e instanceof WorkflowError) throw e;
    const msg = e && e.message ? e.message : String(e);
    const m = msg.match(/line\s+(\d+)/i);
    const cm = msg.match(/column\s+(\d+)/i);
    throw nodeFailCode(context, ERROR_INPUT_PARSE, msg, { line: m ? Number(m[1]) : undefined, column: cm ? Number(cm[1]) : undefined, cause: msg });
  }
}

function maybeSeriesFromTable(table, params, context) {
  const timeColumn = params.timeColumn;
  const wideOrLong = params.wideOrLong || 'auto';
  const cols = table.columns || [];
  if (!timeColumn) {
    // no time column: return table as-is
    return table;
  }
  const timeCol = cols.find(c => c.name === timeColumn);
  if (!timeCol) {
    // if explicitly set, error
    throw nodeFailCode(context, ERROR_TIME_COLUMN_MISSING, `time column "${timeColumn}" not found`, { column: timeColumn });
  }
  const timeFormat = params.timeFormat || 'auto';
  const seriesKeyColumns = Array.isArray(params.seriesKeyColumns) ? params.seriesKeyColumns : [];
  const valueColumns = Array.isArray(params.valueColumns) ? params.valueColumns : [];
  const n = table.row_count ?? cols[0]?.values?.length ?? 0;

  const nonKeyNonTimeCols = cols.filter(c => c.name !== timeColumn && !seriesKeyColumns.includes(c.name)).map(c => c.name);
  if (wideOrLong === 'long' && seriesKeyColumns.length === 0) {
    throw nodeFailCode(context, ERROR_SERIES_KEY_MISSING, 'seriesKeyColumns is required for long layout', { seriesKeyColumns });
  }
  const isLong = wideOrLong === 'long' || (wideOrLong === 'auto' && seriesKeyColumns.length > 0 && nonKeyNonTimeCols.length > 0);
  if (isLong) {
    // long format: seriesKeyColumns + timeColumn + value column(s)
    const keyCols = seriesKeyColumns.map(name => cols.find(c => c.name === name)).filter(Boolean);
    if (seriesKeyColumns.length > 0 && keyCols.length !== seriesKeyColumns.length) {
      const missing = seriesKeyColumns.find(name => !cols.find(c => c.name === name));
      throw nodeFailCode(context, ERROR_SERIES_KEY_MISSING, `series key column "${missing}" not found`, { column: missing });
    }
    const valCols = (valueColumns.length > 0 ? valueColumns : cols.filter(c => c.name !== timeColumn && !seriesKeyColumns.includes(c.name)).map(c => c.name));
    const valueColObjs = valCols.map(name => cols.find(c => c.name === name)).filter(Boolean);
    const extraCols = cols.filter(c => c.name !== timeColumn && !seriesKeyColumns.includes(c.name) && !valCols.includes(c.name));
    const groups = new Map();
    for (let i = 0; i < n; i++) {
      let t;
      try { t = parseTimestampValue(timeCol.values[i], timeFormat, context, i + 2, timeColumn); }
      catch (e) { throw e; }
      const keyParts = keyCols.length > 0 ? keyCols.map(c => [c.name, String(c.values[i] ?? '')]) : [['series', 'series_0']];
      const keyText = keyParts.map(([k,v]) => `${k}=${v}`).join('|');
      for (const vc of valueColObjs) {
        const gkey = keyText + '||' + vc.name;
        if (!groups.has(gkey)) groups.set(gkey, { keyParts, valueName: vc.name, timestamps_ms: [], values: [], extras: new Map(extraCols.map(c => [c.name, []])) });
        const g = groups.get(gkey);
        g.timestamps_ms.push(t);
        const v = vc.values[i];
        // Values were already normalized by coerceCellValue() using missingMarkers.
        // Do not re-coerce empty strings here (would silently override marker config).
        g.values.push(v === undefined ? null : v);
        for (const c of extraCols) {
          if (!g.extras.has(c.name)) g.extras.set(c.name, []);
          g.extras.get(c.name).push(c.values[i] === undefined ? null : c.values[i]);
        }
      }
    }
    const series = [];
    for (const g of groups.values()) {
      const dateFeatures = Object.create(null);
      for (const [name, vals] of g.extras.entries()) dateFeatures[name] = vals;
      series.push({
        metadata: { key: g.keyParts, unit: null, timezone: params.timezone || 'UTC', frequency: null, source_column: g.valueName, labels: {} },
        timestamps_ms: g.timestamps_ms,
        values: g.values,
        ...(Object.keys(dateFeatures).length ? { date_features: dateFeatures } : {}),
      });
    }
    return { kind: 'TimeSeriesSet', series };
  }

  // wide format: time column + one or more value columns
  const valCols = (valueColumns.length > 0 ? valueColumns : cols.filter(c => c.name !== timeColumn && !seriesKeyColumns.includes(c.name)).map(c => c.name));
  const extraCols = cols.filter(c => c.name !== timeColumn && !seriesKeyColumns.includes(c.name) && !valCols.includes(c.name));
  const series = [];
  for (const name of valCols) {
    const vc = cols.find(c => c.name === name);
    if (!vc) continue;
    const timestamps_ms = [];
    const values = [];
    const extras = new Map(extraCols.map(c => [c.name, []]));
    for (let i = 0; i < n; i++) {
      let t;
      try { t = parseTimestampValue(timeCol.values[i], timeFormat, context, i + 2, timeColumn); }
      catch (e) { throw e; }
      timestamps_ms.push(t);
      const v = vc.values[i];
      // Values were already normalized by coerceCellValue() using missingMarkers.
      values.push(v === undefined ? null : v);
      for (const c of extraCols) {
        if (!extras.has(c.name)) extras.set(c.name, []);
        extras.get(c.name).push(c.values[i] === undefined ? null : c.values[i]);
      }
    }
    const dateFeatures = Object.create(null);
    for (const [k, vals] of extras.entries()) dateFeatures[k] = vals;
    series.push({
      metadata: { key: [['series', name]], unit: null, timezone: params.timezone || 'UTC', frequency: null, source_column: name, labels: {} },
      timestamps_ms,
      values,
      ...(Object.keys(dateFeatures).length ? { date_features: dateFeatures } : {}),
    });
  }
  if (series.length === 0) {
    // no value columns; return table
    return table;
  }
  return { kind: 'TimeSeriesSet', series };
}

function addCalendarMonths(date, months) {
  const y = date.getUTCFullYear();
  const m = date.getUTCMonth();
  const d = date.getUTCDate();
  const h = date.getUTCHours();
  const mi = date.getUTCMinutes();
  const s = date.getUTCSeconds();
  const ms = date.getUTCMilliseconds();
  const targetMonthIndex = m + months;
  const ty = y + Math.floor(targetMonthIndex / 12);
  const tm = ((targetMonthIndex % 12) + 12) % 12;
  const lastDay = new Date(Date.UTC(ty, tm + 1, 0)).getUTCDate();
  const td = Math.min(d, lastDay);
  return new Date(Date.UTC(ty, tm, td, h, mi, s, ms));
}

function addCalendarStep(ms, calendarRule, stepCount) {
  const base = new Date(ms);
  switch (calendarRule) {
    case 'hourly': return ms + stepCount * 3600000;
    case 'daily': return ms + stepCount * 86400000;
    case 'weekly': return ms + stepCount * 604800000;
    case 'monthly': return addCalendarMonths(base, stepCount).getTime();
    case 'quarterly': return addCalendarMonths(base, stepCount * 3).getTime();
    case 'yearly': return addCalendarMonths(base, stepCount * 12).getTime();
    default: return null;
  }
}

function getZonedParts(ms, timezone) {
  const tz = timezone || 'UTC';
  try {
    const fmt = new Intl.DateTimeFormat('en-US', {
      timeZone: tz,
      year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit',
      hourCycle: 'h23', weekday: 'short',
    });
    const parts = fmt.formatToParts(new Date(ms));
    const out = {};
    for (const p of parts) out[p.type] = p.value;
    const year = Number(out.year);
    const month = Number(out.month);
    const day = Number(out.day);
    const hour = Number(out.hour);
    const minute = Number(out.minute);
    const second = Number(out.second);
    const wd = out.weekday || '';
    const dayOfWeekMap = { Sun: 0, Mon: 1, Tue: 2, Wed: 3, Thu: 4, Fri: 5, Sat: 6 };
    const dayOfWeek = dayOfWeekMap[wd] ?? new Date(ms).getUTCDay();
    return { year, month, day, hour, minute, second, dayOfWeek };
  } catch {
    const d = new Date(ms);
    return {
      year: d.getUTCFullYear(), month: d.getUTCMonth() + 1, day: d.getUTCDate(),
      hour: d.getUTCHours(), minute: d.getUTCMinutes(), second: d.getUTCSeconds(),
      dayOfWeek: d.getUTCDay(),
    };
  }
}

function isoWeekNumber(year, month, day) {
  const tmp = new Date(Date.UTC(year, month - 1, day));
  const dayNum = tmp.getUTCDay() || 7;
  tmp.setUTCDate(tmp.getUTCDate() + 4 - dayNum);
  const yearStart = new Date(Date.UTC(tmp.getUTCFullYear(), 0, 1));
  return Math.ceil((((tmp - yearStart) / 86400000) + 1) / 7);
}

function dayOfYearFromYmd(year, month, day) {
  const startOfYear = Date.UTC(year, 0, 1);
  return Math.floor((Date.UTC(year, month - 1, day) - startOfYear) / 86400000) + 1;
}

function addDates(context) {
  const rawInput = context.inputs.data;
  const params = context.params || {};
  const parseMode = params.parseMode || 'parse';
  let input;
  if (rawInput && rawInput.kind === 'Table') {
    const timeColumn = params.timeColumn ?? params.time_column ?? undefined;
    if (parseMode === 'synthesize') {
      // Synthesize mode: build a series set preserving raw timestamps (if present)
      // and value columns; invalid/missing timestamps are handled by synthesize.
      const table = rawInput;
      const cols = table.columns || [];
      const byName = new Map(cols.map(c => [c.name, c]));
      const n = table.row_count ?? (cols[0]?.values?.length ?? 0);
      if (timeColumn && !byName.has(timeColumn)) {
        throw nodeFailCode(context, ERROR_TIME_COLUMN_MISSING, `time column "${timeColumn}" not found`, { column: timeColumn });
      }
      const timeCol = timeColumn
        ? byName.get(timeColumn)
        : (byName.get('time') || byName.get('timestamp') || byName.get('timestamps_ms') || cols.find(c => c.type === 'Int64' && /time|date/i.test(c.name)));
      const seriesCol = byName.get('series_id') || byName.get('series') || byName.get('key');
      const valueCols = (Array.isArray(params.valueColumns) && params.valueColumns.length > 0)
        ? params.valueColumns.map(name => byName.get(name)).filter(Boolean)
        : cols.filter(c => c !== timeCol && c !== seriesCol);
      const groups = new Map();
      for (let i = 0; i < n; i++) {
        const key = seriesCol ? String(seriesCol.values[i] ?? 'series=0') : 'series=0';
        for (const vc of (valueCols.length ? valueCols : [null])) {
          const gkey = key + '||' + (vc ? vc.name : 'value');
          if (!groups.has(gkey)) groups.set(gkey, { key, valueName: vc?.name ?? 'value', timestamps_ms: [], values: [] });
          const g = groups.get(gkey);
          const t = timeCol ? timeCol.values[i] : i;
          g.timestamps_ms.push(t === undefined ? null : t);
          g.values.push(vc ? (vc.values[i] === undefined ? null : vc.values[i]) : null);
        }
      }
      input = {
        kind: 'TimeSeriesSet',
        series: Array.from(groups.values()).map(g => ({
          metadata: { key: g.key.includes('=') ? g.key.split('|').map(p => { const idx=p.indexOf('='); return idx>=0?[p.slice(0,idx), p.slice(idx+1)]:['series',p]; }) : [['series', g.key]], unit: null, timezone: params.timezone || 'UTC', frequency: null, source_column: g.valueName, labels: {} },
          timestamps_ms: g.timestamps_ms,
          values: g.values,
        })),
      };
      input = ensureSeriesSet(input, context);
    } else {
      input = maybeSeriesFromTable(rawInput, { ...params, timeColumn, timeFormat: params.timeFormat ?? params.time_format ?? 'auto' }, context);
      if (input && input.kind === 'Table') {
        const tc = timeColumn;
        if (tc) throw nodeFailCode(context, ERROR_TIME_COLUMN_MISSING, `time column "${tc}" not found`, { column: tc });
        throw nodeFailCode(context, ERROR_TIME_COLUMN_MISSING, 'timeColumn is required when adding dates to a table without detected timestamps', { column: 'timeColumn' });
      }
      input = ensureSeriesSet(input, context);
    }
  } else {
    input = ensureSeriesSet(rawInput, context);
  }
  const timeColumn = params.timeColumn ?? 'time';
  const timeFormat = params.timeFormat || 'auto';
  if (parseMode !== 'parse' && parseMode !== 'synthesize') {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported parseMode "${parseMode}"`, { parseMode });
  }
  const timezone = params.timezone || 'UTC';
  try { new Intl.DateTimeFormat('en-US', { timeZone: timezone }); } catch (e) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `invalid timezone "${timezone}"`, { timezone });
  }
  const features = Array.isArray(params.features) ? params.features : ['year','month','week','day','hour','minute','second','dayOfWeek','dayOfYear','isWeekend','isBusinessDay','fourier','holiday'];
  const fourierPeriodsRaw = params.fourierPeriods ?? [];
  if (!Array.isArray(fourierPeriodsRaw)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'fourierPeriods must be an array of positive numbers', { fourierPeriods: fourierPeriodsRaw });
  }
  if (fourierPeriodsRaw.length > 64) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'fourierPeriods has too many entries (max 64)', { count: fourierPeriodsRaw.length });
  }
  const fourierPeriods = fourierPeriodsRaw.map((p) => {
    const n = Number(p);
    if (!Number.isFinite(n) || n <= 0 || n > 1e6) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, 'fourierPeriods entries must be finite numbers > 0 and <= 1000000', { period: p });
    }
    return n;
  });
  const fourierOrderRaw = params.fourierOrder ?? 2;
  const fourierOrder = Number(fourierOrderRaw);
  if (!Number.isInteger(fourierOrder) || fourierOrder < 0 || fourierOrder > 64) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'fourierOrder must be an integer between 0 and 64', { fourierOrder: fourierOrderRaw });
  }
  const holidayRegion = params.holidayRegion || null;
  const fixedStepMs = params.fixedStepMs;
  const calendarRule = params.calendarRule || null;
  const frequency = params.frequency || 'auto';

  const outSeries = [];
  for (const item of (input.series || [])) {
    const ts = (item.timestamps_ms || []).slice();
    if (ts.length === 0) {
      outSeries.push({ ...item, timestamps_ms: [], values: (item.values || []).slice(), date_features: {} });
      continue;
    }

    // Parse timestamps (respect timeColumn/timeFormat). For TimeSeriesSet the timestamps are already canonical
    // but we still validate/parse when strings are present.
    let times;
    if (parseMode === 'synthesize') {
      // Synthesize a grid for present rows only (no future horizon rows).
      // Missing/invalid existing timestamps do not block synthesis.
      const tryParse = (v, i) => {
        try {
          if (v === null || v === undefined || v === '') return null;
          if (typeof v === 'number' && Number.isFinite(v)) return Math.round(v);
          if (typeof v === 'bigint') return Number(v);
          return parseTimestampValue(v, timeFormat || 'auto', context, i + 1, timeColumn);
        } catch {
          return null;
        }
      };
      if (fixedStepMs !== undefined && fixedStepMs !== null) {
        const fsn = Number(fixedStepMs);
        if (!Number.isFinite(fsn) || fsn <= 0) {
          throw nodeFailCode(context, ERROR_INPUT_PARSE, 'fixedStepMs must be a positive number', { fixedStepMs });
        }
      }
      let step = (typeof fixedStepMs === 'number' && Number.isFinite(fixedStepMs) && fixedStepMs > 0) ? fixedStepMs : null;
      const rule = calendarRule || null;
      if (rule && !['hourly','daily','weekly','monthly','quarterly','yearly'].includes(rule)) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported calendarRule "${rule}"`, { calendarRule: rule });
      }
      const useCalendar = (frequency === 'calendar') || (frequency === 'auto' && !!rule && (rule === 'monthly' || rule === 'quarterly' || rule === 'yearly'));
      if (!step && rule && !useCalendar) {
        const ruleMs = { hourly: 3600000, daily: 86400000, weekly: 604800000 };
        if (ruleMs[rule]) step = ruleMs[rule];
      }
      const parsedAnchors = ts.map((v, i) => tryParse(v, i)).filter((v) => typeof v === 'number' && Number.isFinite(v));
      if (!step && !useCalendar) {
        if (frequency === 'fixed' && !(typeof fixedStepMs === 'number' && fixedStepMs > 0)) {
          throw nodeFailCode(context, ERROR_INPUT_PARSE, 'fixedStepMs is required when frequency is fixed', { frequency });
        }
        // infer from existing numeric timestamps when possible
        if (parsedAnchors.length > 1) {
          const diffs = [];
          for (let i = 1; i < parsedAnchors.length; i++) {
            const d = Number(parsedAnchors[i]) - Number(parsedAnchors[i - 1]);
            if (Number.isFinite(d) && d > 0) diffs.push(d);
          }
          diffs.sort((a,b)=>a-b);
          step = diffs.length ? diffs[Math.floor(diffs.length / 2)] : 86400000;
        } else {
          step = 86400000;
        }
      }
      let start = parsedAnchors.length > 0 ? Number(parsedAnchors[0]) : 0;
      if (!Number.isFinite(start)) start = 0;
      if (useCalendar && rule) {
        times = ts.map((_, i) => {
          const t = addCalendarStep(start, rule, i);
          if (t === null) throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported calendarRule "${rule}"`, { calendarRule: rule });
          return t;
        });
      } else {
        times = ts.map((_, i) => start + i * step);
      }
    } else {
      // If we converted from a Table, timestamps are already canonical ms.
      const timestampsAreCanonical = !!(rawInput && rawInput.kind === 'Table');
      times = ts.map((v, i) => {
        if (v === null || v === undefined || v === '') {
          throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `missing timestamp at row ${i + 1} column ${timeColumn}`, { line: i + 1, column: timeColumn });
        }
        if (timestampsAreCanonical && typeof v === 'number' && Number.isFinite(v)) return Math.round(v);
        if (timestampsAreCanonical && typeof v === 'bigint') return Number(v);
        if (typeof v === 'number' && Number.isFinite(v)) {
          // if parseMode parse and format is epoch_s/ms follow parseTimestampValue semantics
          return parseTimestampValue(v, timeFormat, context, i + 1, timeColumn);
        }
        if (typeof v === 'bigint') return parseTimestampValue(v, timeFormat, context, i + 1, timeColumn);
        return parseTimestampValue(v, timeFormat, context, i + 1, timeColumn);
      });
    }

    const values = (item.values || []).slice();
    const dateFeatures = Object.create(null);
    const want = new Set(features);
    const n = times.length;
    const get = (name) => { if (!dateFeatures[name]) dateFeatures[name] = new Array(n).fill(null); return dateFeatures[name]; };

    for (let i = 0; i < n; i++) {
      const ms = Number(times[i]);
      if (!Number.isFinite(ms)) continue;
      const p = getZonedParts(ms, timezone);
      const year = p.year;
      const month = p.month;
      const day = p.day;
      const hour = p.hour;
      const minute = p.minute;
      const second = p.second;
      const dayOfWeek = p.dayOfWeek;
      const dayOfYear = dayOfYearFromYmd(year, month, day);
      const isWeekend = (dayOfWeek === 0 || dayOfWeek === 6) ? 1 : 0;
      const week = isoWeekNumber(year, month, day);

      if (want.has('year')) get('date_year')[i] = year;
      if (want.has('month')) get('date_month')[i] = month;
      if (want.has('week')) get('date_week')[i] = week;
      if (want.has('day')) get('date_day')[i] = day;
      if (want.has('hour')) get('date_hour')[i] = hour;
      if (want.has('minute')) get('date_minute')[i] = minute;
      if (want.has('second')) get('date_second')[i] = second;
      if (want.has('dayOfWeek')) get('date_day_of_week')[i] = dayOfWeek;
      if (want.has('dayOfYear')) get('date_day_of_year')[i] = dayOfYear;
      if (want.has('isWeekend')) get('date_is_weekend')[i] = isWeekend;

      if (want.has('fourier')) {
        for (const period of fourierPeriods) {
          const pnum = Number(period);
          if (!Number.isFinite(pnum) || pnum <= 0) continue;
          for (let k = 1; k <= fourierOrder; k++) {
            const angle = 2 * Math.PI * k * (i / pnum);
            get(`date_fourier_${pnum}_${k}_sin`)[i] = Math.sin(angle);
            get(`date_fourier_${pnum}_${k}_cos`)[i] = Math.cos(angle);
          }
        }
      }

      {
        const region = holidayRegion || 'US';
        const key = `${month}-${day}`;
        const us = new Set(['1-1','7-4','12-25','12-31','11-11','6-19','2-14','1-19','5-25','9-7','11-26']);
        const uk = new Set(['1-1','12-25','12-26']);
        const set = region.toUpperCase() === 'UK' ? uk : us;
        const isHoliday = set.has(key) ? 1 : 0;
        if (want.has('holiday')) get(`date_holiday_${region}`)[i] = isHoliday;
        if (want.has('isBusinessDay')) get('date_is_business_day')[i] = (isWeekend || isHoliday) ? 0 : 1;
      }
    }

    outSeries.push({
      ...item,
      metadata: { ...(item.metadata || {}), timezone },
      timestamps_ms: times,
      values,
      date_features: dateFeatures,
    });
  }

  return { data: { kind: 'TimeSeriesSet', series: outSeries } };
}

function isMissingSentinel(v) {
  return v === null || v === undefined;
}
function isNaNSentinel(v) {
  return v === 'NaN' || (typeof v === 'number' && Number.isNaN(v));
}
function isBadValue(v) {
  return isMissingSentinel(v) || isNaNSentinel(v);
}
function badKind(v) {
  if (isNaNSentinel(v)) return 'nan';
  if (isMissingSentinel(v)) return 'missing';
  return null;
}

function parseMaxGapMs(maxGap) {
  if (maxGap === null || maxGap === undefined) return null;
  if (typeof maxGap === 'number') {
    if (!Number.isFinite(maxGap) || maxGap < 0) return { error: 'maxGap must be a non-negative number' };
    return { rows: maxGap, ms: null };
  }
  if (typeof maxGap === 'string') {
    const s = maxGap.trim();
    if (s === '') return null;
    const m = s.match(/^(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|rows?)$/i);
    if (m) {
      const n = Number(m[1]);
      const u = m[2].toLowerCase();
      if (!Number.isFinite(n) || n < 0) return { error: 'maxGap must be non-negative' };
      if (u === 'row' || u === 'rows') return { rows: n, ms: null };
      const mult = { ms:1, s:1000, sec:1000, secs:1000, second:1000, seconds:1000, m:60000, min:60000, mins:60000, minute:60000, minutes:60000, h:3600000, hr:3600000, hrs:3600000, hour:3600000, hours:3600000, d:86400000, day:86400000, days:86400000 }[u];
      return { rows: null, ms: n * mult };
    }
    if (/^\d+(\.\d+)?$/.test(s)) {
      const n = Number(s); if (n < 0) return { error: 'maxGap must be non-negative' }; return { rows: n, ms: null };
    }
    return { error: `invalid maxGap "${maxGap}"` };
  }
  return { error: 'maxGap must be a number or duration string' };
}

function removeNans(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const policy = params.policy ?? 'linear';
  const allowedPolicies = new Set(['linear','dropRows','dropSeries','ffill','bfill','nearest','zero','mean','error']);
  if (!allowedPolicies.has(policy)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported remove_nans policy "${policy}"`, { policy });
  }
  const reportCounts = params.reportCounts !== false;
  const maxGapSpec = parseMaxGapMs(params.maxGap ?? null);
  if (maxGapSpec && maxGapSpec.error) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, maxGapSpec.error, { maxGap: params.maxGap });
  }
  const maxGapRows = maxGapSpec ? maxGapSpec.rows : null;
  const maxGapMs = maxGapSpec ? maxGapSpec.ms : null;
  const columnsSel = params.columns ?? 'all-value';
  if (columnsSel !== 'all-value' && !(Array.isArray(columnsSel) && columnsSel.every((c) => typeof c === 'string' && c.length > 0))) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'columns must be "all-value" or an array of non-empty strings', { columns: columnsSel });
  }
  const perSeries = params.perSeries !== false; // accepted; per-series is the natural unit
  void perSeries;

  const out = cloneSeriesSet(input);
  let affectedCount = 0, droppedRowCount = 0, droppedSeriesCount = 0, filledCount = 0;
  let missingCount = 0, nanCount = 0;
  const warnings = [];

  const shouldCleanColumn = (name, isValueColumn) => {
    if (columnsSel === 'all-value' || columnsSel === null || columnsSel === undefined) return isValueColumn;
    if (Array.isArray(columnsSel)) return columnsSel.includes(name);
    if (typeof columnsSel === 'string') return columnsSel === name || (columnsSel === 'all-value' && isValueColumn);
    return isValueColumn;
  };

  const keptSeries = [];
  for (const item of (out.series || [])) {
    const n = (item.values || []).length;
    const vals = (item.values || []).slice();
    const times = (item.timestamps_ms || []).slice();
    const valueName = item?.metadata?.source_column || 'value';
    const cleanValue = shouldCleanColumn(valueName, true);

    const featureNames = (item.date_features && typeof item.date_features === 'object') ? Object.keys(item.date_features) : [];
    const cleanFeatureNames = featureNames.filter(name => shouldCleanColumn(name, false));

    // Collect selected columns to clean (value + selected date_features).
    const selectedCols = [];
    if (cleanValue) selectedCols.push({ name: valueName, isValue: true, get: () => vals, set: (arr) => { item.values = arr; } });
    for (const fname of cleanFeatureNames) {
      selectedCols.push({
        name: fname,
        isValue: false,
        get: () => (item.date_features[fname] || []).slice(),
        set: (arr) => { if (!item.date_features) item.date_features = {}; item.date_features[fname] = arr; },
      });
    }

    // Count bads and build row-union mask across all selected columns.
    // affectedCount is row-based (unique rows with any bad value in selected columns)
    // to avoid double-counting when multiple selected columns are bad on the same row.
    const rowBad = new Array(n).fill(false);
    const rowHasMissing = new Array(n).fill(false);
    const rowHasNan = new Array(n).fill(false);
    let seriesBadRowCount = 0;
    let seriesBadCellCount = 0;
    let seriesMissingCount = 0;
    let seriesNanCount = 0;
    for (const col of selectedCols) {
      const arr = col.get();
      for (let i = 0; i < n; i++) {
        const v = arr[i];
        if (!isBadValue(v)) continue;
        const k = badKind(v);
        if (k === 'nan') {
          if (!rowHasNan[i]) { rowHasNan[i] = true; nanCount++; seriesNanCount++; }
        } else {
          if (!rowHasMissing[i]) { rowHasMissing[i] = true; missingCount++; seriesMissingCount++; }
        }
        seriesBadCellCount++;
        if (!rowBad[i]) { rowBad[i] = true; seriesBadRowCount++; }
      }
    }

    if (seriesBadRowCount === 0) { keptSeries.push(item); continue; }
    affectedCount += seriesBadRowCount;

    if (policy === 'error') {
      throw nodeFailCode(context, ERROR_NAN_POLICY, `found ${seriesBadCellCount} missing/NaN values`, { count: seriesBadCellCount, affectedCount: seriesBadRowCount, missingCount: seriesMissingCount, nanCount: seriesNanCount });
    }
    if (policy === 'dropSeries') {
      droppedSeriesCount += 1;
      droppedRowCount += n;
      continue;
    }
    if (policy === 'dropRows') {
      const nv = []; const nt = [];
      const newFeatures = Object.create(null);
      for (const fname of featureNames) newFeatures[fname] = [];
      let newValue = [];
      for (let i = 0; i < n; i++) {
        if (rowBad[i]) { droppedRowCount++; continue; }
        newValue.push((item.values || [])[i]);
        nt.push(times[i]);
        for (const fname of featureNames) newFeatures[fname].push((item.date_features[fname] || [])[i]);
      }
      item.values = newValue;
      item.timestamps_ms = nt;
      if (featureNames.length) item.date_features = newFeatures;
      keptSeries.push(item);
      continue;
    }

    const numericOf = (v) => (typeof v === 'number' ? v : (typeof v === 'bigint' ? Number(v) : (v === 'NaN' ? NaN : Number(v))));
    const isGoodNumeric = (v) => !isBadValue(v) && Number.isFinite(numericOf(v));

    const fillColumn = (sourceArr) => {
      const filledArr = sourceArr.slice();
      const canFillGapAt = (i) => {
        if (maxGapRows === null && maxGapMs === null) return true;
        let gapStart = i; while (gapStart > 0 && isBadValue(sourceArr[gapStart - 1])) gapStart--;
        let gapEnd = i; while (gapEnd < n - 1 && isBadValue(sourceArr[gapEnd + 1])) gapEnd++;
        if (maxGapRows !== null) {
          const gapSizeRows = gapEnd - gapStart + 1;
          if (gapSizeRows > maxGapRows) return false;
        }
        if (maxGapMs !== null) {
          const left = gapStart - 1;
          const right = gapEnd + 1;
          if (left >= 0 && right < n) {
            const gapMs = Number(times[right]) - Number(times[left]);
            if (Number.isFinite(gapMs) && gapMs > maxGapMs) return false;
          } else {
            const leftT = left >= 0 ? Number(times[left]) : null;
            const rightT = right < n ? Number(times[right]) : null;
            const tBad = Number(times[i]);
            if (leftT !== null && Number.isFinite(tBad) && Math.abs(tBad - leftT) > maxGapMs) return false;
            if (rightT !== null && Number.isFinite(tBad) && Math.abs(rightT - tBad) > maxGapMs) return false;
          }
        }
        return true;
      };

      const fillValue = (i) => {
        const v = sourceArr[i];
        if (!isBadValue(v)) return v;
        if (!canFillGapAt(i)) return v; // preserve original NaN/missing
        if (policy === 'zero') return 0;
        if (policy === 'mean') {
          let sum = 0, c = 0;
          for (let j = 0; j < n; j++) {
            const vv = sourceArr[j];
            if (!isBadValue(vv) && Number.isFinite(numericOf(vv))) { sum += numericOf(vv); c++; }
          }
          return c ? sum / c : v;
        }
        if (policy === 'ffill') {
          for (let j = i - 1; j >= 0; j--) if (!isBadValue(sourceArr[j])) return sourceArr[j];
          return v;
        }
        if (policy === 'bfill') {
          for (let j = i + 1; j < n; j++) if (!isBadValue(sourceArr[j])) return sourceArr[j];
          return v;
        }
        if (policy === 'nearest') {
          let left = -1, right = -1;
          for (let j = i - 1; j >= 0; j--) if (!isBadValue(sourceArr[j])) { left = j; break; }
          for (let j = i + 1; j < n; j++) if (!isBadValue(sourceArr[j])) { right = j; break; }
          if (left < 0 && right < 0) return v;
          if (left < 0) return sourceArr[right];
          if (right < 0) return sourceArr[left];
          return (i - left) <= (right - i) ? sourceArr[left] : sourceArr[right];
        }
        if (policy === 'linear') {
          let left = -1, right = -1;
          for (let j = i - 1; j >= 0; j--) if (!isBadValue(sourceArr[j])) { left = j; break; }
          for (let j = i + 1; j < n; j++) if (!isBadValue(sourceArr[j])) { right = j; break; }
          if (left >= 0 && right >= 0 && isGoodNumeric(sourceArr[left]) && isGoodNumeric(sourceArr[right])) {
            const t0 = Number(times[left]); const t1 = Number(times[right]); const t = Number(times[i]);
            const v0 = numericOf(sourceArr[left]); const v1 = numericOf(sourceArr[right]);
            if (!Number.isFinite(t0) || !Number.isFinite(t1) || !Number.isFinite(t)) return v;
            if (t1 === t0) return v0;
            return v0 + (v1 - v0) * ((t - t0) / (t1 - t0));
          }
          return v;
        }
        return v;
      };

      for (let i = 0; i < n; i++) {
        if (!isBadValue(sourceArr[i])) { filledArr[i] = sourceArr[i]; continue; }
        const before = sourceArr[i];
        const fv = fillValue(i);
        filledArr[i] = fv;
        if (fv !== before && !isBadValue(fv)) filledCount++;
      }
      return filledArr;
    };

    for (const col of selectedCols) {
      col.set(fillColumn(col.get()));
    }

    keptSeries.push(item);
  }

  out.series = keptSeries;
  const report = { affectedCount, droppedRowCount, droppedSeriesCount, filledCount, missingCount, nanCount, policy };
  if (reportCounts) {
    out.cleaning_report = report;
    out.metadata = { ...(out.metadata || {}), cleaning_report: report };
    warnings.push({ code: 'CLEANING_REPORT', message: `remove_nans: affected=${affectedCount} filled=${filledCount} droppedRows=${droppedRowCount} droppedSeries=${droppedSeriesCount} missing=${missingCount} nan=${nanCount}`, ...report });
  }
  out.warnings = [...(out.warnings || []), ...warnings];
  return { data: out };
}

function rankPearson(xs, ys) {
  const n = xs.length;
  let sx=0, sy=0, sxx=0, syy=0, sxy=0, c=0;
  for (let i=0;i<n;i++){ const x=xs[i], y=ys[i]; if(!Number.isFinite(x)||!Number.isFinite(y)) continue; sx+=x; sy+=y; sxx+=x*x; syy+=y*y; sxy+=x*y; c++; }
  if (c < 2) return 0;
  const cov = sxy - sx*sy/c;
  const vx = sxx - sx*sx/c;
  const vy = syy - sy*sy/c;
  if (vx <= 0 || vy <= 0) return 0;
  return cov / Math.sqrt(vx*vy);
}
function rankSpearman(xs, ys) {
  const pairs = [];
  for (let i=0;i<xs.length;i++){ if(Number.isFinite(xs[i])&&Number.isFinite(ys[i])) pairs.push([xs[i], ys[i]]); }
  const rank = (arr) => {
    const idx = arr.map((v,i)=>[v,i]).sort((a,b)=>a[0]-b[0]);
    const out = new Array(arr.length);
    for (let i=0;i<idx.length;i++){ out[idx[i][1]] = i+1; }
    return out;
  };
  const rx = rank(pairs.map(p=>p[0]));
  const ry = rank(pairs.map(p=>p[1]));
  return rankPearson(rx, ry);
}
function rankMutualInfo(xs, ys) {
  // simple binned MI estimator
  const pairs = [];
  for (let i=0;i<xs.length;i++){ if(Number.isFinite(xs[i])&&Number.isFinite(ys[i])) pairs.push([xs[i], ys[i]]); }
  const n = pairs.length;
  if (n < 4) return 0;
  const bins = Math.max(2, Math.floor(Math.sqrt(n)));
  const minx=pairs.map(p=>p[0]).reduce((a,b)=>a<b?a:b,pairs[0][0]), maxx=pairs.map(p=>p[0]).reduce((a,b)=>a>b?a:b,pairs[0][0]);
  const miny=pairs.map(p=>p[1]).reduce((a,b)=>a<b?a:b,pairs[0][1]), maxy=pairs.map(p=>p[1]).reduce((a,b)=>a>b?a:b,pairs[0][1]);
  const bx = (v)=> maxx===minx?0:Math.min(bins-1, Math.floor((v-minx)/(maxx-minx)*bins));
  const by = (v)=> maxy===miny?0:Math.min(bins-1, Math.floor((v-miny)/(maxy-miny)*bins));
  const joint = new Map(), mx = new Map(), my = new Map();
  for (const [x,y] of pairs){ const ix=bx(x), iy=by(y); const k=ix+':'+iy; joint.set(k,(joint.get(k)||0)+1); mx.set(ix,(mx.get(ix)||0)+1); my.set(iy,(my.get(iy)||0)+1); }
  let mi=0;
  for (const [k,c] of joint.entries()){ const [ix,iy]=k.split(':').map(Number); const px=mx.get(ix)/n, py=my.get(iy)/n, pxy=c/n; mi += pxy * Math.log((pxy)/(px*py)); }
  return Math.max(0, mi);
}

function featureSelect(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const target = params.target;
  const method = params.method || 'pearson';
  const mode = params.mode || 'supervised';
  const topK = params.topK === null || params.topK === undefined ? null : Number(params.topK);
  const threshold = params.threshold === null || params.threshold === undefined ? null : Number(params.threshold);
  const maxLag = params.maxLag === null || params.maxLag === undefined ? null : Number(params.maxLag);
  const leakageLint = params.leakageLint !== false;
  const warnings = [];

  const supported = new Set(['pearson','spearman','mutualInformation','fRegression','randomForest','rfe']);
  if (!supported.has(method)) {
    throw nodeFailCode(context, ERROR_FEATURE_METHOD_UNSUPPORTED, `unsupported method "${method}"`, { method });
  }
  if (mode !== 'supervised' && mode !== 'unsupervised') {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported mode "${mode}"`, { mode });
  }
  if (mode === 'supervised' && !target) {
    throw nodeFailCode(context, ERROR_FEATURE_TARGET_MISSING, 'target is required in supervised mode');
  }
  if (target !== undefined && target !== null && typeof target !== 'string') {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'target must be a string or null', { target });
  }
  if (topK !== null && (!Number.isInteger(topK) || topK < 0)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'topK must be a non-negative integer or null', { topK: params.topK });
  }
  if (threshold !== null && !Number.isFinite(threshold)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'threshold must be a finite number or null', { threshold: params.threshold });
  }
  if (maxLag !== null && (!Number.isInteger(maxLag) || maxLag < 0)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'maxLag must be a non-negative integer or null', { maxLag: params.maxLag });
  }
  if (params.features !== undefined && !(Array.isArray(params.features) && params.features.every((x) => typeof x === 'string'))) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'features must be an array of strings', { features: params.features });
  }

  // Build a columnar view over the (first) series. For multi-series, use series 0 as reference.
  const series = (input.series || []);
  if (series.length === 0) {
    return { data: input, ranking: { kind: 'Table', row_count: 0, columns: [{name:'feature',type:'Utf8',values:[]},{name:'score',type:'Float64',values:[]},{name:'rank',type:'Int64',values:[]},{name:'selected',type:'Boolean',values:[]}], metadata:{} } };
  }
  // collect numeric columns: value columns from series + date_features
  const base = series[0];
  const columns = Object.create(null);
  // value
  const valName = base?.metadata?.source_column || 'value';
  columns[valName] = (base.values || []).map(v => toNum(v));
  // date features
  if (base.date_features && typeof base.date_features === 'object') {
    for (const [k, arr] of Object.entries(base.date_features)) {
      columns[k] = (arr || []).map(v => toNum(v));
    }
  }
  // expose each series as a column by key/source_column
  for (const s of series) {
    const k = seriesKeyOf(s) || 'series';
    const nm = `series_${k.replace(/[^A-Za-z0-9_]/g,'_')}`;
    columns[nm] = (s.values || []).map(v => toNum(v));
    const sc = s?.metadata?.source_column;
    if (sc) columns[sc] = (s.values || []).map(v => toNum(v));
    // also by last key part
    const keyParts = s?.metadata?.key;
    if (Array.isArray(keyParts) && keyParts.length > 0) {
      const last = keyParts[keyParts.length - 1];
      const labelVal = Array.isArray(last) ? last[1] : null;
      if (labelVal && typeof labelVal === 'string') columns[labelVal] = (s.values || []).map(v => toNum(v));
    }
  }

  const targetName = mode === 'supervised' ? (target || null) : null;
  if (mode === 'supervised') {
    if (!(targetName in columns)) {
      throw nodeFailCode(context, ERROR_FEATURE_TARGET_MISSING, `target column "${targetName}" not found`, { target: targetName });
    }
  }
  const y = (mode === 'supervised' && targetName && (targetName in columns)) ? columns[targetName] : null;

  let candidates = (Array.isArray(params.features) && params.features.length > 0) ? params.features.slice() : Object.keys(columns).filter(k => mode === 'unsupervised' || k !== targetName);
  // leakage lint
  if (leakageLint) {
    const kept = [];
    for (const name of candidates) {
      const lower = name.toLowerCase();
      let leaky = false;
      let reason = null;
      if (mode === 'supervised' && name === targetName) { leaky = true; reason = 'target column'; }
      // lead features
      if (/lead|future|t\+|_lead_/.test(lower)) { leaky = true; reason = 'lead/future feature'; }
      // lag features beyond maxLag (if specified) indicate potential leakage/misalignment for selection
      if (maxLag !== null && /_lag_(\d+)$/.test(lower)) {
        const m = lower.match(/_lag_(\d+)$/);
        const lagN = m ? Number(m[1]) : null;
        if (lagN !== null && Number.isFinite(lagN) && lagN > maxLag) { leaky = true; reason = `lag ${lagN} exceeds maxLag ${maxLag}`; }
      }
      // explicit post-target transform naming
      if (lower.includes('target') && lower !== lower.replace(/target/,'') && name !== targetName) { leaky = true; reason = 'target-derived feature'; }
      if (leaky) {
        warnings.push({ code: WARN_LEAKAGE, message: `Feature "${name}" flagged as potential leakage (${reason})`, feature: name, reason });
      }
      // drop obvious self
      if (mode === 'supervised' && name === targetName) continue;
      kept.push(name);
    }
    candidates = kept;
  }

  const varianceScore = (xs) => {
    const nums = xs.filter(v => Number.isFinite(v));
    if (nums.length < 2) return 0;
    const mean = nums.reduce((a,b)=>a+b,0)/nums.length;
    return nums.reduce((a,b)=>a+(b-mean)*(b-mean),0)/nums.length;
  };

  const scoreFn = (xs, ys) => {
    if (mode === 'unsupervised') {
      // deterministic unsupervised score: variance (higher = more information)
      return varianceScore(xs);
    }
    switch (method) {
      case 'pearson': return Math.abs(rankPearson(xs, ys));
      case 'spearman': return Math.abs(rankSpearman(xs, ys));
      case 'mutualInformation': return rankMutualInfo(xs, ys);
      case 'fRegression': {
        // F-like score: r^2 * (n-2)/(1-r^2)
        const r = rankPearson(xs, ys); const r2 = r*r; const n = xs.length; if (n <= 2) return 0; const denom = Math.max(1e-12, 1-r2); return (r2/denom) * (n-2);
      }
      case 'randomForest':
      case 'rfe': {
        // deterministic fallback: absolute Pearson as importance proxy (keeps interface stable without heavy deps)
        return Math.abs(rankPearson(xs, ys));
      }
      default: return 0;
    }
  };

  const rows = [];
  for (const name of candidates) {
    if (!(name in columns)) continue;
    const score = scoreFn(columns[name], y || []);
    rows.push({ feature: name, score: Number.isFinite(score) ? score : 0 });
  }
  rows.sort((a,b) => b.score - a.score || (a.feature < b.feature ? -1 : a.feature > b.feature ? 1 : 0));
  let rank = 1;
  for (const r of rows) { r.rank = rank++; r.selected = true; }
  if (topK !== null && topK >= 0) {
    for (const r of rows) r.selected = r.rank <= topK;
  }
  if (threshold !== null) {
    for (const r of rows) if (r.score < threshold) r.selected = false;
  }

  const ranking = {
    kind: 'Table',
    row_count: rows.length,
    columns: [
      { name: 'feature', type: 'Utf8', values: rows.map(r=>r.feature) },
      { name: 'score', type: 'Float64', values: rows.map(r=>r.score) },
      { name: 'rank', type: 'Int64', values: rows.map(r=>r.rank) },
      { name: 'selected', type: 'Boolean', values: rows.map(r=>r.selected) },
    ],
    metadata: { warnings },
  };

  // build output data: preserve all series (never drop needed series); filter date_features by selection.
  const selectedNames = new Set(rows.filter(r=>r.selected).map(r=>r.feature));
  const out = cloneSeriesSet(input);
  // preserve metadata; filter date_features and optionally annotate
  const keptSeries = [];
  for (let idx = 0; idx < (out.series || []).length; idx++) {
    const s = out.series[idx];
    if (s.date_features && typeof s.date_features === 'object') {
      const next = Object.create(null);
      for (const [k,v] of Object.entries(s.date_features)) {
        // Keep selected features, target, and any feature not part of the ranking (conservative).
        const ranked = rows.some(r => r.feature === k);
        if (!ranked || selectedNames.has(k) || k === targetName) next[k] = v;
      }
      s.date_features = next;
    }
    s.metadata = { ...(s.metadata || {}), labels: { ...((s.metadata||{}).labels||{}), feature_selection_target: targetName === null ? null : String(targetName), feature_selection_method: method } };
    keptSeries.push(s);
  }
  out.series = keptSeries;
  out.feature_ranking = rows;
  out.warnings = warnings;

  return { data: out, ranking };
}

function cloneTable(table) {
  return {
    kind: 'Table',
    row_count: table.row_count ?? (table.columns?.[0]?.values?.length ?? 0),
    columns: (table.columns || []).map(c => ({ ...c, values: Array.isArray(c.values) ? c.values.slice() : [] })),
    metadata: safeClone(table.metadata ?? {}),
  };
}

function selectRenameRole(context) {
  const input = ensureTable(context.inputs.data, context);
  const params = context.params || {};
  const select = Array.isArray(params.select) ? params.select : [];
  const renames = (params.renames && typeof params.renames === 'object' && !Array.isArray(params.renames)) ? params.renames : {};
  const roles = (params.roles && typeof params.roles === 'object' && !Array.isArray(params.roles)) ? params.roles : {};
  const table = cloneTable(input);
  let cols = table.columns;
  if (select.length > 0) {
    const byName = new Map(cols.map(c => [c.name, c]));
    cols = [];
    for (const name of select) {
      if (!byName.has(name)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `selected column "${name}" not found`, { column: name });
      cols.push(byName.get(name));
    }
  }
  const seenNames = new Set();
  cols = cols.map(c => {
    const name = Object.prototype.hasOwnProperty.call(renames, c.name) ? renames[c.name] : c.name;
    if (typeof name !== 'string' || name.trim() === '') {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `rename for "${c.name}" must be a non-empty string`, { column: c.name });
    }
    if (seenNames.has(name)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `duplicate output column name "${name}"`, { column: name });
    seenNames.add(name);
    return { ...c, name };
  });
  // apply roles as metadata (map old names to new names)
  const meta = { ...(table.metadata || {}) };
  const existingRoles = (meta.roles && typeof meta.roles === 'object' && !Array.isArray(meta.roles)) ? { ...meta.roles } : {};
  for (const [oldName, role] of Object.entries(roles)) {
    const newName = Object.prototype.hasOwnProperty.call(renames, oldName) ? renames[oldName] : oldName;
    existingRoles[newName] = role;
  }
  // remap roles for renamed columns even if not explicitly specified
  for (const [oldName, newName] of Object.entries(renames)) {
    if (Object.prototype.hasOwnProperty.call(existingRoles, oldName) && !Object.prototype.hasOwnProperty.call(roles, oldName)) {
      existingRoles[newName] = existingRoles[oldName];
      delete existingRoles[oldName];
    }
  }
  meta.roles = existingRoles;
  const row_count = cols[0]?.values?.length ?? table.row_count ?? 0;
  return { data: { kind: 'Table', row_count, columns: cols, metadata: meta } };
}

function sortDedupe(context) {
  const input = ensureTable(context.inputs.data, context);
  const params = context.params || {};
  const sortBy = Array.isArray(params.sortBy) && params.sortBy.length ? params.sortBy : ['time'];
  const duplicatePolicy = params.duplicatePolicy ?? 'error';
  const allowed = new Set(['error','dropFirst','dropLast','mean','sum']);
  if (!allowed.has(duplicatePolicy)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported duplicatePolicy "${duplicatePolicy}"`, { duplicatePolicy });
  }
  const table = cloneTable(input);
  const cols = table.columns;
  const n = table.row_count ?? cols[0]?.values?.length ?? 0;
  for (const key of sortBy) {
    if (!cols.find(c => c.name === key)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `sortBy column "${key}" not found`, { column: key });
  }
  const idx = Array.from({length:n}, (_,i)=>i);
  const colByName = new Map(cols.map(c=>[c.name,c]));
  const getVal = (name, i) => { const c = colByName.get(name); return c ? c.values[i] : undefined; };

  idx.sort((a,b) => {
    for (const key of sortBy) {
      const va = getVal(key, a); const vb = getVal(key, b);
      if (va === vb) continue;
      if (va === null || va === undefined) return -1;
      if (vb === null || vb === undefined) return 1;
      if (typeof va === 'number' && typeof vb === 'number') return va - vb;
      if (typeof va === 'bigint' && typeof vb === 'bigint') return va < vb ? -1 : 1;
      return String(va) < String(vb) ? -1 : 1;
    }
    return a - b;
  });

  // group by full key
  const groups = [];
  let current = null;
  let currentKey = null;
  const keyOf = (i) => JSON.stringify(sortBy.map(k => {
    const v = getVal(k, i);
    if (typeof v === 'bigint') return { __bigint__: v.toString() };
    if (typeof v === 'number' && Number.isNaN(v)) return { __nan__: true };
    return v;
  }));
  for (const i of idx) {
    const k = keyOf(i);
    if (currentKey === null || k !== currentKey) {
      current = [i];
      currentKey = k;
      groups.push(current);
    } else {
      current.push(i);
    }
  }

  const outCols = cols.map(c => ({ name: c.name, type: c.type, values: [] }));
  for (const g of groups) {
    if (g.length === 1) {
      for (let ci=0; ci<cols.length; ci++) outCols[ci].values.push(cols[ci].values[g[0]]);
      continue;
    }
    if (duplicatePolicy === 'error') {
      const keyObj = {};
      for (const k of sortBy) keyObj[k] = getVal(k, g[0]);
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `duplicate key for sortBy ${JSON.stringify(sortBy)}`, { sortBy, key: keyObj, count: g.length });
    }
    if (duplicatePolicy === 'dropFirst') {
      const pick = g[g.length - 1];
      for (let ci=0; ci<cols.length; ci++) outCols[ci].values.push(cols[ci].values[pick]);
      continue;
    }
    if (duplicatePolicy === 'dropLast') {
      const pick = g[0];
      for (let ci=0; ci<cols.length; ci++) outCols[ci].values.push(cols[ci].values[pick]);
      continue;
    }
    // mean/sum
    for (let ci=0; ci<cols.length; ci++) {
      const c = cols[ci];
      const vals = g.map(i => c.values[i]);
      const nums = vals.filter(v => typeof v === 'number' && Number.isFinite(v));
      const hasNonNum = vals.some(v => v !== null && v !== undefined && !(typeof v === 'number' && Number.isFinite(v)));
      if (nums.length > 0 && !hasNonNum) {
        const agg = duplicatePolicy === 'sum' ? nums.reduce((a,b)=>a+b,0) : nums.reduce((a,b)=>a+b,0)/nums.length;
        outCols[ci].values.push(agg);
      } else if (nums.length > 0 && hasNonNum) {
        // mixed: aggregate numeric only when column is numeric typed
        if (c.type === 'Float64' || c.type === 'Int64' || c.type === 'Number') {
          const agg = duplicatePolicy === 'sum' ? nums.reduce((a,b)=>a+b,0) : nums.reduce((a,b)=>a+b,0)/nums.length;
          outCols[ci].values.push(agg);
        } else {
          outCols[ci].values.push(vals[0]);
        }
      } else {
        outCols[ci].values.push(vals[0]);
      }
    }
  }
  return { data: { kind: 'Table', row_count: outCols[0]?.values?.length ?? 0, columns: outCols, metadata: { ...(table.metadata||{}) } } };
}

function filterRows(context) {
  const input = ensureTable(context.inputs.data, context);
  const params = context.params || {};
  const predicates = Array.isArray(params.predicates) ? params.predicates : [];
  const table = cloneTable(input);
  const cols = table.columns;
  const n = table.row_count ?? cols[0]?.values?.length ?? 0;
  const byName = new Map(cols.map(c=>[c.name,c]));

  const allowedOps = new Set(['eq','ne','gt','gte','lt','lte','in','notIn','contains','isNull','notNull']);
  for (const p of predicates) {
    if (!p || typeof p !== 'object' || Array.isArray(p)) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, 'each predicate must be an object with column/operator/value', { predicate: p });
    }
    if (typeof p.column !== 'string' || !p.column) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, 'predicate.column must be a non-empty string', { predicate: p });
    }
    if (!byName.has(p.column)) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `filter column "${p.column}" not found`, { column: p.column });
    }
    if (typeof p.operator !== 'string' || !allowedOps.has(p.operator)) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported filter operator "${p.operator}"`, { operator: p.operator, column: p.column });
    }
    if ((p.operator === 'in' || p.operator === 'notIn') && !Array.isArray(p.value)) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `operator "${p.operator}" requires array value`, { operator: p.operator, column: p.column });
    }
  }

  const keep = [];
  for (let i=0;i<n;i++) {
    let ok = true;
    for (const p of predicates) {
      const col = byName.get(p.column);
      const val = col ? col.values[i] : undefined;
      const op = p.operator;
      const target = p.value;
      let pass = true;
      switch (op) {
        case 'eq': pass = val === target; break;
        case 'ne': pass = val !== target; break;
        case 'gt': pass = typeof val === 'number' && typeof target === 'number' && val > target; break;
        case 'gte': pass = typeof val === 'number' && typeof target === 'number' && val >= target; break;
        case 'lt': pass = typeof val === 'number' && typeof target === 'number' && val < target; break;
        case 'lte': pass = typeof val === 'number' && typeof target === 'number' && val <= target; break;
        case 'in': pass = Array.isArray(target) && target.includes(val); break;
        case 'notIn': pass = Array.isArray(target) && !target.includes(val); break;
        case 'contains': pass = typeof val === 'string' && typeof target === 'string' && val.includes(target); break;
        case 'isNull': pass = val === null || val === undefined; break;
        case 'notNull': pass = !(val === null || val === undefined); break;
        default: pass = false;
      }
      if (!pass) { ok = false; break; }
    }
    if (ok) keep.push(i);
  }
  const outCols = cols.map(c => ({ name: c.name, type: c.type, values: keep.map(i => c.values[i]) }));
  const outTable = { kind: 'Table', row_count: keep.length, columns: outCols, metadata: { ...(table.metadata||{}) } };
  return { data: outTable };
}

function parseFrequencyMs(freq) {
  if (freq === null || freq === undefined) return null;
  if (typeof freq === 'number') {
    return (Number.isFinite(freq) && freq > 0) ? freq : null;
  }
  const s = String(freq).trim().toLowerCase();
  if (/^\d+$/.test(s)) {
    const n = Number(s);
    return (Number.isFinite(n) && n > 0) ? n : null;
  }
  const m = s.match(/^(\d+)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)$/);
  if (!m) return null;
  const n = Number(m[1]); const u = m[2];
  const mult = { ms:1, s:1000, sec:1000, secs:1000, second:1000, seconds:1000, m:60000, min:60000, mins:60000, minute:60000, minutes:60000, h:3600000, hr:3600000, hrs:3600000, hour:3600000, hours:3600000, d:86400000, day:86400000, days:86400000 }[u];
  const ms = n * mult;
  return (Number.isFinite(ms) && ms > 0) ? ms : null;
}

function resampleNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const freqMs = parseFrequencyMs(params.frequency);
  if (!freqMs) throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, `invalid frequency "${params.frequency}"`, { frequency: params.frequency });
  const aggregation = params.aggregation || 'mean';
  const allowedAgg = new Set(['mean','sum','min','max','count','last']);
  if (!allowedAgg.has(aggregation)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported aggregation "${aggregation}"`, { aggregation });
  const gapPolicy = params.gapPolicy || 'null';
  const allowedGap = new Set(['null','ffill','bfill','zero','linear','error']);
  if (!allowedGap.has(gapPolicy)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported gapPolicy "${gapPolicy}"`, { gapPolicy });
  const out = cloneSeriesSet(input);
  for (const s of (out.series || [])) {
    const times = (s.timestamps_ms || []).map(Number);
    const vals = (s.values || []).slice();
    if (times.length === 0) continue;
    let minT = Infinity;
    let maxT = -Infinity;
    for (const t of times) {
      if (!Number.isFinite(t)) continue;
      if (t < minT) minT = t;
      if (t > maxT) maxT = t;
    }
    if (!Number.isFinite(minT) || !Number.isFinite(maxT)) continue;
    const bucketCount = Math.floor((maxT - minT) / freqMs) + 1;
    if (bucketCount > 200000) {
      throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, `resample would create ${bucketCount} buckets; choose a coarser frequency or narrower range`, { frequency: params.frequency, bucketCount });
    }
    const buckets = new Map();
    for (let i=0;i<times.length;i++){
      const t = times[i]; const v = vals[i];
      if (!Number.isFinite(t)) continue;
      const b = Math.floor((t - minT) / freqMs) * freqMs + minT;
      if (!buckets.has(b)) buckets.set(b, []);
      buckets.get(b).push(v);
    }
    const newTimes = [];
    const newVals = [];
    for (let bi = 0, t = minT; bi < bucketCount; bi++, t = minT + bi * freqMs) {
      newTimes.push(t);
      const arr = buckets.get(t) || [];
      const nums = [];
      for (const v of arr) { if (typeof v === 'number' && Number.isFinite(v)) nums.push(v); }
      if (arr.length === 0) {
        if (gapPolicy === 'zero') newVals.push(0);
        else if (gapPolicy === 'ffill') newVals.push(newVals.length ? newVals[newVals.length-1] : null);
        else if (gapPolicy === 'bfill') newVals.push(null); // second pass
        else if (gapPolicy === 'error') throw nodeFailCode(context, ERROR_NAN_POLICY, `empty bucket at ${t}`, { timestamp: t });
        else if (gapPolicy === 'linear') newVals.push(null);
        else newVals.push(null);
      } else {
        switch (aggregation) {
          case 'sum': newVals.push(nums.length ? nums.reduce((a,b)=>a+b,0) : null); break;
          case 'min': {
            if (nums.length === 0) { newVals.push(null); break; }
            let m = nums[0]; for (let k=1;k<nums.length;k++) if (nums[k] < m) m = nums[k]; newVals.push(m); break;
          }
          case 'max': {
            if (nums.length === 0) { newVals.push(null); break; }
            let m = nums[0]; for (let k=1;k<nums.length;k++) if (nums[k] > m) m = nums[k]; newVals.push(m); break;
          }
          case 'count': newVals.push(arr.length); break;
          case 'last': newVals.push(arr[arr.length-1] ?? null); break;
          case 'mean': default: newVals.push(nums.length?nums.reduce((a,b)=>a+b,0)/nums.length:null); break;
        }
      }
    }
    // second pass for bfill/linear
    if (gapPolicy === 'bfill') {
      let next = null;
      for (let i=newVals.length-1;i>=0;i--){ if (newVals[i] === null || newVals[i] === undefined) newVals[i]=next; else next=newVals[i]; }
    }
    if (gapPolicy === 'linear') {
      for (let i=0;i<newVals.length;i++){
        if (newVals[i] !== null && newVals[i] !== undefined) continue;
        let l=i-1; while(l>=0 && (newVals[l]===null||newVals[l]===undefined)) l--;
        let r=i+1; while(r<newVals.length && (newVals[r]===null||newVals[r]===undefined)) r++;
        if (l>=0 && r<newVals.length) {
          const t0=newTimes[l], t1=newTimes[r], tcur=newTimes[i];
          const v0=newVals[l], v1=newVals[r];
          newVals[i] = t1===t0 ? v0 : v0 + (v1-v0)*((tcur-t0)/(t1-t0));
        } else if (l>=0) newVals[i]=newVals[l];
        else if (r<newVals.length) newVals[i]=newVals[r];
      }
    }
    s.timestamps_ms = newTimes;
    s.values = newVals;
    if (s.date_features && typeof s.date_features === 'object') {
      // Resampling changes row alignment; existing date_features no longer match.
      delete s.date_features;
    }
  }
  return { data: out };
}

function normalizeNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const method = params.method || 'zscore';
  const allowed = new Set(['zscore','minmax','robust']);
  if (!allowed.has(method)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported normalize method "${method}"`, { method });
  const fitOn = params.fitOn || 'full';
  if (fitOn !== 'full' && fitOn !== 'train') throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported fitOn "${fitOn}"`, { fitOn });
  const lintLeakage = params.lintLeakage !== false;
  const columnsSel = params.columns ?? 'all-value';
  if (columnsSel !== 'all-value' && !(Array.isArray(columnsSel) && columnsSel.every((c) => typeof c === 'string' && c.length > 0))) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'columns must be "all-value" or an array of non-empty strings', { columns: columnsSel });
  }
  const out = cloneSeriesSet(input);
  const warnings = [];
  if (lintLeakage && fitOn === 'full') {
    warnings.push({ code: WARN_LEAKAGE, message: 'normalize fitOn=full may leak future information; prefer fitOn=train' });
  }

  const shouldScale = (name, isValueColumn) => {
    if (columnsSel === 'all-value' || columnsSel === null || columnsSel === undefined) return isValueColumn;
    if (Array.isArray(columnsSel)) return columnsSel.includes(name);
    if (typeof columnsSel === 'string') return columnsSel === name;
    return isValueColumn;
  };

  for (const s of (out.series || [])) {
    const vals = (s.values || []);
    const valueName = s?.metadata?.source_column || 'value';

    const getFitValues = (arr) => {
      if (fitOn !== 'train') return arr.filter(v => typeof v === 'number' && Number.isFinite(v));
      // look for split/partition markers in date_features or metadata
      const split = (s.date_features && (s.date_features.split || s.date_features.partition || s.date_features.is_train)) || null;
      if (Array.isArray(split)) {
        const hasSplit = true;
        const trainVals = [];
        for (let i=0;i<arr.length;i++) {
          const sv = split[i];
          const isTrain = sv === 'train' || sv === 1 || sv === true || sv === 'Train';
          if (isTrain && typeof arr[i] === 'number' && Number.isFinite(arr[i])) trainVals.push(arr[i]);
        }
        if (trainVals.length > 0) return trainVals;
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `normalize fitOn=train requested but no valid training values found for series ${seriesKeyOf(s)}`, { fitOn, series: seriesKeyOf(s) });
      }
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `normalize fitOn=train requested but no train split found for series ${seriesKeyOf(s)}`, { fitOn, series: seriesKeyOf(s) });
    };

    const scaleArray = (arr) => {
      const nums = getFitValues(arr);
      if (nums.length === 0) return arr.slice();
      if (method === 'zscore') {
        const mean = nums.reduce((x,y)=>x+y,0)/nums.length;
        const variance = nums.reduce((x,y)=>x+(y-mean)*(y-mean),0)/nums.length;
        const std = Math.sqrt(variance);
        if (std === 0) return arr.map(v => (typeof v === 'number' && Number.isFinite(v)) ? 0 : v);
        return arr.map(v => (typeof v === 'number' && Number.isFinite(v)) ? (v-mean)/std : v);
      } else if (method === 'minmax') {
        let min = nums[0], max = nums[0];
        for (const v of nums) { if (v < min) min = v; if (v > max) max = v; }
        const denom = (max-min);
        if (denom === 0) return arr.map(v => (typeof v === 'number' && Number.isFinite(v)) ? 0 : v);
        return arr.map(v => (typeof v === 'number' && Number.isFinite(v)) ? (v-min)/denom : v);
      } else if (method === 'robust') {
        const sorted = nums.slice().sort((x,y)=>x-y);
        const q = (p) => { const idx=(sorted.length-1)*p; const lo=Math.floor(idx), hi=Math.ceil(idx); return sorted[lo]+(sorted[hi]-sorted[lo])*(idx-lo); };
        const med = q(0.5); const iqr = (q(0.75)-q(0.25));
        if (iqr === 0) return arr.map(v => (typeof v === 'number' && Number.isFinite(v)) ? 0 : v);
        return arr.map(v => (typeof v === 'number' && Number.isFinite(v)) ? (v-med)/iqr : v);
      }
      return arr.slice();
    };

    if (shouldScale(valueName, true)) {
      s.values = scaleArray(vals);
    }

    if (s.date_features && typeof s.date_features === 'object') {
      for (const [fname, arr] of Object.entries(s.date_features)) {
        if (!Array.isArray(arr)) continue;
        if (shouldScale(fname, false)) {
          s.date_features[fname] = scaleArray(arr);
        }
      }
    }
  }
  if (warnings.length) out.warnings = [...(out.warnings||[]), ...warnings];
  return { data: out };
}

function rollingLagNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const windowRaw = params.window;
  const window = windowRaw === null || windowRaw === undefined ? null : Number(windowRaw);
  if (window !== null && (!Number.isInteger(window) || window <= 0 || window > 100000)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'window must be a positive integer <= 100000', { window: windowRaw });
  }
  const minPeriodsRaw = params.minPeriods;
  const minPeriods = minPeriodsRaw === null || minPeriodsRaw === undefined ? 1 : Number(minPeriodsRaw);
  if (!Number.isInteger(minPeriods) || minPeriods < 1 || minPeriods > 100000) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'minPeriods must be a positive integer <= 100000', { minPeriods: minPeriodsRaw });
  }
  if (window !== null && minPeriods > window) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'minPeriods must be <= window', { minPeriods, window });
  }
  const aggregations = Array.isArray(params.aggregations) ? params.aggregations : ['mean'];
  const allowedAgg = new Set(['mean', 'sum', 'min', 'max', 'std']);
  if (aggregations.length > 16) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many aggregations (max 16)', { count: aggregations.length });
  }
  for (const agg of aggregations) {
    if (typeof agg !== 'string' || !allowedAgg.has(agg)) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported rolling aggregation "${agg}"`, { aggregation: agg });
    }
  }
  const parseStepList = (name, arrRaw, maxCount = 256, maxValue = 100000) => {
    const arr = Array.isArray(arrRaw) ? arrRaw : [];
    if (arr.length > maxCount) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `${name} has too many entries (max ${maxCount})`, { count: arr.length });
    }
    const outList = [];
    for (const v of arr) {
      const n = Number(v);
      if (!Number.isInteger(n) || n <= 0 || n > maxValue) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `${name} entries must be positive integers <= ${maxValue}`, { value: v });
      }
      outList.push(n);
    }
    return outList;
  };
  const lags = parseStepList('lags', params.lags);
  const leads = parseStepList('leads', params.leads);
  const columnsSel = params.columns ?? 'all-value';
  if (columnsSel !== 'all-value' && !(Array.isArray(columnsSel) && columnsSel.every((c) => typeof c === 'string' && c.length > 0))) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'columns must be "all-value" or an array of non-empty strings', { columns: columnsSel });
  }
  const shouldApply = (name) => columnsSel === 'all-value' || (Array.isArray(columnsSel) && columnsSel.includes(name));
  const warnings = [];
  if (leads.length > 0) warnings.push({ code: WARN_LEAKAGE, message: 'Lead features use future values and may cause leakage; use only for analysis, not model inputs.' });
  const out = cloneSeriesSet(input);

  for (const s of (out.series || [])) {
    const rawVals = (s.values || []).slice();
    const vals = rawVals.map(v => toNum(v));
    const nameBase = s?.metadata?.source_column || 'value';
    if (!shouldApply(nameBase)) continue;
    if (!s.date_features) s.date_features = {};
    // lags (preserve NaN sentinels as 'NaN', not numeric NaN)
    for (const L of lags) {
      const arr = new Array(rawVals.length).fill(null);
      for (let i = 0; i < rawVals.length; i++) { const j = i - L; if (j >= 0) arr[i] = rawVals[j] === undefined ? null : rawVals[j]; }
      s.date_features[`${nameBase}_lag_${L}`] = arr;
    }
    // leads
    for (const L of leads) {
      const arr = new Array(rawVals.length).fill(null);
      for (let i = 0; i < rawVals.length; i++) { const j = i + L; if (j < rawVals.length) arr[i] = rawVals[j] === undefined ? null : rawVals[j]; }
      s.date_features[`${nameBase}_lead_${L}`] = arr;
    }
    // rolling
    if (window && window > 0) {
      for (const agg of aggregations) {
        const arr = new Array(vals.length).fill(null);
        for (let i = 0; i < vals.length; i++) {
          const start = Math.max(0, i - window + 1);
          const w = [];
          for (let j = start; j <= i; j++) {
            const v = vals[j];
            if (typeof v === 'number' && Number.isFinite(v)) w.push(v);
          }
          if (w.length < minPeriods) { arr[i] = null; continue; }
          if (agg === 'mean') arr[i] = w.reduce((a, b) => a + b, 0) / w.length;
          else if (agg === 'sum') arr[i] = w.reduce((a, b) => a + b, 0);
          else if (agg === 'min') { let m = w[0]; for (let k = 1; k < w.length; k++) if (w[k] < m) m = w[k]; arr[i] = m; }
          else if (agg === 'max') { let m = w[0]; for (let k = 1; k < w.length; k++) if (w[k] > m) m = w[k]; arr[i] = m; }
          else if (agg === 'std') {
            const m = w.reduce((a, b) => a + b, 0) / w.length;
            arr[i] = Math.sqrt(w.reduce((a, b) => a + (b - m) * (b - m), 0) / w.length);
          }
        }
        s.date_features[`${nameBase}_roll_${agg}_${window}`] = arr;
      }
    }
  }
  if (warnings.length) out.warnings = [...(out.warnings || []), ...warnings];
  return { data: out };
}

function cloneSeriesSetForOutput(input, series, extra = {}) {
  const out = {
    kind: input?.kind === 'Dataset' ? 'Dataset' : 'TimeSeriesSet',
    series,
  };
  if (input?.dataset && typeof input.dataset === 'object') out.dataset = safeClone(input.dataset);
  else if (input?.metadata && typeof input.metadata === 'object') out.dataset = safeClone(input.metadata);
  for (const [k, v] of Object.entries(extra)) out[k] = v;
  return out;
}

function mulberry32(seed) {
  let t = (Number(seed) >>> 0);
  return function rng() {
    t += 0x6D2B79F5;
    let r = Math.imul(t ^ (t >>> 15), t | 1);
    r ^= r + Math.imul(r ^ (r >>> 7), r | 61);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffledIndices(n, seed) {
  const arr = Array.from({ length: n }, (_, i) => i);
  const rand = mulberry32(seed);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

function hasLoneSurrogate(value) {
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code >= 0xD800 && code <= 0xDBFF) {
      const next = value.charCodeAt(i + 1);
      if (!(next >= 0xDC00 && next <= 0xDFFF)) return true;
      i++;
    } else if (code >= 0xDC00 && code <= 0xDFFF) {
      return true;
    }
  }
  return false;
}

function encodePortSegment(value) {
  // encodeURIComponent leaves !'()*~ unescaped, but port names only allow [A-Za-z0-9_.:%-] plus ':' / '%'.
  // It also throws URIError on lone surrogates; reject them explicitly with a clean error.
  const s = String(value);
  if (hasLoneSurrogate(s)) {
    throw new WorkflowError(ERROR_CODES.INPUT_PARSE_ERROR, `invalid dynamic port segment: lone surrogate`);
  }
  try {
    return encodeURIComponent(s).replace(/[!'()*~]/g, (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`);
  } catch (e) {
    if (e instanceof WorkflowError) throw e;
    throw new WorkflowError(ERROR_CODES.INPUT_PARSE_ERROR, `invalid dynamic port segment: ${e?.message || String(e)}`);
  }
}

function isValidEncodedPortSegment(segment) {
  if (typeof segment !== 'string' || segment.length === 0) return false;
  // Only allow chars that validatePortName permits and percent-encoding must be well-formed.
  for (let i = 0; i < segment.length; i++) {
    const ch = segment[i];
    if (ch === '%') {
      if (i + 2 >= segment.length) return false;
      const a = segment[i + 1];
      const b = segment[i + 2];
      if (!/[0-9A-Fa-f]/.test(a) || !/[0-9A-Fa-f]/.test(b)) return false;
      i += 2;
      continue;
    }
    if (!/[A-Za-z0-9_.-]/.test(ch)) return false;
  }
  // Reject malformed UTF-8 / lone surrogate decoded forms.
  try {
    const decoded = decodeURIComponent(segment);
    if (hasLoneSurrogate(decoded)) return false;
  } catch {
    return false;
  }
  return true;
}

function normalizeColumnName(name, context) {
  if (typeof name !== 'string' || name.trim() === '') {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'column name must be a non-empty string', { column: name });
  }
  if (name.length > 1024) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'column name is too long (max 1024 chars)', { columnLength: name.length });
  }
  return name;
}

function uniqueStrings(arr, context, code, label) {
  const seen = new Set();
  for (const item of arr) {
    if (seen.has(item)) throw nodeFailCode(context, code, `duplicate ${label} "${item}"`, { [label]: item });
    seen.add(item);
  }
}

function allDateFeatureNames(seriesList) {
  const names = new Set();
  for (const s of seriesList) {
    const df = s?.date_features && typeof s.date_features === 'object' ? s.date_features : {};
    for (const k of Object.keys(df)) if (k.startsWith('date_')) names.add(k);
  }
  return [...names].sort();
}

function allColumnNamesForSeries(seriesList) {
  // "columns" visible to split: primary value column + date_features keys.
  const names = new Set();
  for (const s of seriesList) {
    const valueName = s?.metadata?.source_column || 'value';
    names.add(valueName);
    const df = s?.date_features && typeof s.date_features === 'object' ? s.date_features : {};
    for (const k of Object.keys(df)) names.add(k);
  }
  return names;
}

function getColumnArray(series, columnName) {
  const valueName = series?.metadata?.source_column || 'value';
  if (columnName === valueName) return series.values || [];
  const df = series?.date_features && typeof series.date_features === 'object' ? series.date_features : null;
  if (df && Object.prototype.hasOwnProperty.call(df, columnName)) return df[columnName];
  return undefined;
}

function setSplitRoleOnSeries(series, role) {
  const out = { ...series };
  const meta = { ...(series?.metadata || {}) };
  const labels = { ...(meta.labels || {}) };
  if (role) labels.splitRole = role;
  meta.labels = labels;
  out.metadata = meta;
  return out;
}

function propagateSplitRole(inputSeries, outputSeries) {
  const role = inputSeries?.metadata?.labels?.splitRole;
  if (!role) return outputSeries;
  return setSplitRoleOnSeries(outputSeries, outputSeries?.metadata?.labels?.splitRole || role);
}

function splitColumnsNode(context) {
  const raw = context.inputs.data;
  if (!raw) throw nodeFailed(context, 'missing input data');
  const params = context.params || {};
  const valueColumnsRaw = params.valueColumns ?? [];
  if (!Array.isArray(valueColumnsRaw)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'valueColumns must be an array of strings', { valueColumns: valueColumnsRaw });
  }
  if (valueColumnsRaw.length > 1000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'valueColumns exceeds maximum of 1000', { count: valueColumnsRaw.length });
  const valueColumns = valueColumnsRaw.map((c) => normalizeColumnName(c, context));
  uniqueStrings(valueColumns, context, ERROR_DUPLICATE_COLUMN, 'column');
  const sharedRaw = params.sharedColumns;
  const includeSeriesMetadata = params.includeSeriesMetadata !== false;

  // Table-native path (preserves multi-column semantics)
  if (raw.kind === 'Table') {
    if (!Array.isArray(raw.columns)) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, 'Table input columns must be an array', { path: 'data.columns' });
    }
    const table = raw;
    const cols = table.columns;
    if (!Array.isArray(cols) || cols.length > 10000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many columns (max 10000)', { count: Array.isArray(cols)?cols.length:0 });
    const seenNames = new Set();
    for (let i = 0; i < cols.length; i++) {
      const c = cols[i];
      if (!c || typeof c !== 'object' || Array.isArray(c)) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `Table column at index ${i} must be an object`, { index: i });
      }
      if (typeof c.name !== 'string' || c.name.trim() === '') {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `Table column at index ${i} must have a non-empty string name`, { index: i });
      }
      if (seenNames.has(c.name)) {
        throw nodeFailCode(context, ERROR_DUPLICATE_COLUMN, `duplicate table column "${c.name}"`, { column: c.name });
      }
      seenNames.add(c.name);
      if (!Array.isArray(c.values)) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `Table column "${c.name}" values must be an array`, { column: c.name });
      }
    }
    const declaredRowCount = table.row_count;
    const n = declaredRowCount ?? (cols[0]?.values?.length ?? 0);
    if (n > 1000000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many rows (max 1000000)', { row_count: n });
    if (declaredRowCount !== undefined && declaredRowCount !== null) {
      if (!Number.isInteger(declaredRowCount) || declaredRowCount < 0) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, 'Table row_count must be a non-negative integer', { row_count: declaredRowCount });
      }
    }
    for (const c of cols) {
      if (c.values.length !== n) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, `Table column "${c.name}" length ${c.values.length} does not match row_count ${n}`, { column: c.name, length: c.values.length, row_count: n });
      }
    }
    const byName = new Map(cols.map((c) => [c.name, c]));
    const names = cols.map((c) => c.name);
    let sharedColumns;
    if (sharedRaw === null || sharedRaw === undefined) {
      // Default: time + all columns whose name starts with date_ (calendar features).
      // The timestamp source column is used for timestamps_ms but is not copied as a date_feature.
      sharedColumns = ['time', ...names.filter((n) => n.startsWith('date_'))];
    } else {
      if (!Array.isArray(sharedRaw)) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'sharedColumns must be an array or null', { sharedColumns: sharedRaw });
      sharedColumns = sharedRaw.map((c) => normalizeColumnName(c, context));
    }
    if (sharedColumns.length > 2000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'sharedColumns exceeds maximum of 2000', { count: sharedColumns.length });
    uniqueStrings(sharedColumns, context, ERROR_DUPLICATE_COLUMN, 'shared column');
    // Validate explicitly requested shared columns exist (except synthesized 'time').
    if (sharedRaw !== null && sharedRaw !== undefined) {
      for (const name of sharedColumns) {
        if (name === 'time') continue;
        if (!byName.has(name)) {
          throw nodeFailCode(context, ERROR_COLUMN_MISSING, `shared column "${name}" not found`, { column: name, available: names });
        }
      }
    }

    // find time column (never treat derived date_* feature columns as the timestamp source)
    let timeCol = byName.get('time') || byName.get('timestamp') || byName.get('timestamps_ms')
      || cols.find((c) => /^(time|timestamp|timestamps_ms|date|datetime|ts)$/i.test(c.name) && !String(c.name).startsWith('date_'))
      || cols.find((c) => c.type === 'Int64' && /time|ts|timestamp|datetime/i.test(c.name) && !String(c.name).startsWith('date_'))
      || null;
    const timeColName = timeCol ? timeCol.name : null;

    let selected = valueColumns;
    const sharedSet = new Set(sharedColumns);
    if (selected.length === 0) {
      selected = names.filter((nm) => !sharedSet.has(nm) && nm !== 'time' && nm !== timeColName);
    }
    uniqueStrings(selected, context, ERROR_DUPLICATE_COLUMN, 'valueColumn');
    for (const col of selected) {
      if (!byName.has(col)) throw nodeFailCode(context, ERROR_COLUMN_MISSING, `column "${col}" not found`, { column: col, available: names });
    }
    if (selected.length > 500) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'split_columns would produce too many outputs (max 500)', { count: selected.length });

    const timestamps = timeCol ? (timeCol.values || []).slice() : Array.from({ length: n }, (_, i) => i);

    const outputs = Object.create(null);
    const tableSplitRole = table?.metadata?.labels?.splitRole ?? table?.metadata?.splitRole ?? null;
    for (const col of selected) {
      const colDef = byName.get(col);
      const vals = (colDef?.values || []).slice();
      const df = Object.create(null);
      for (const name of sharedColumns) {
        if (name === 'time' || name === col) continue;
        const c = byName.get(name);
        if (c) df[name] = (c.values || []).slice();
      }
      // default shared date_ columns even if not explicitly named in sharedColumns when sharedRaw null
      if (sharedRaw === null || sharedRaw === undefined) {
        for (const name of names) {
          if (name.startsWith('date_') && name !== col && !Object.prototype.hasOwnProperty.call(df, name)) {
            const c = byName.get(name);
            if (c) df[name] = (c.values || []).slice();
          }
        }
      }
      const meta = {
        key: [['series', col]],
        unit: null,
        timezone: null,
        frequency: null,
        source_column: col,
        labels: {},
      };
      if (tableSplitRole) meta.labels.splitRole = tableSplitRole;
      const seriesItem = {
        metadata: meta,
        timestamps_ms: timestamps.slice(),
        values: vals,
        ...(Object.keys(df).length ? { date_features: df } : {}),
      };
      // Preserve table-level stats when present (Table path has no per-series stats).
      if (table?.stats !== undefined && includeSeriesMetadata) seriesItem.stats = safeClone(table.stats);
            outputs[`out:col:${encodePortSegment(col)}`] = cloneSeriesSetForOutput(table, [seriesItem]);
    }
    return outputs;
  }

  // TimeSeriesSet path
  const input = ensureSeriesSet(raw, context);
  checkSeries(input.series || [], context, { requireOrder: false });
  const seriesList = input.series || [];
  if (seriesList.length > 10000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many series (max 10000)', { count: seriesList.length });
  for (const s of seriesList) { if ((s?.timestamps_ms || []).length > 1000000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many timestamps (max 1000000)', { count: (s?.timestamps_ms||[]).length }); }
  let sharedColumns;
  if (sharedRaw === null || sharedRaw === undefined) {
    sharedColumns = ['time', ...allDateFeatureNames(seriesList)];
  } else {
    if (!Array.isArray(sharedRaw)) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'sharedColumns must be an array or null', { sharedColumns: sharedRaw });
    sharedColumns = sharedRaw.map((c) => normalizeColumnName(c, context));
  }
  if (sharedColumns.length > 2000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'sharedColumns exceeds maximum of 2000', { count: sharedColumns.length });
  uniqueStrings(sharedColumns, context, ERROR_DUPLICATE_COLUMN, 'shared column');
  const available = allColumnNamesForSeries(seriesList);
  if (sharedRaw !== null && sharedRaw !== undefined) {
    const known = new Set(available);
    known.add('time');
    for (const name of sharedColumns) {
      if (name === 'time') continue;
      if (!known.has(name)) {
        throw nodeFailCode(context, ERROR_COLUMN_MISSING, `shared column "${name}" not found`, { column: name, available: [...known].sort() });
      }
    }
  }
  for (const s of seriesList) { const n=s?.metadata?.source_column; if (n) available.add(n); }
  let selected = valueColumns;
  if (selected.length === 0) {
    const sharedSet = new Set(sharedColumns);
    selected = [...available].filter((n) => !sharedSet.has(n) && n !== 'time').sort();
  }
  uniqueStrings(selected, context, ERROR_DUPLICATE_COLUMN, 'valueColumn');
  for (const col of selected) {
    let found = false;
    for (const s of seriesList) {
      if (getColumnArray(s, col) !== undefined) { found = true; break; }
      if ((s?.metadata?.source_column || 'value') === col) { found = true; break; }
    }
    if (!found) throw nodeFailCode(context, ERROR_COLUMN_MISSING, `column "${col}" not found`, { column: col, available: [...available].sort() });
  }
  if (selected.length > 500) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'split_columns would produce too many outputs (max 500)', { count: selected.length });
  const outputs = Object.create(null);
  const sharedSet = new Set(sharedColumns);
  sharedSet.add('time');
  for (const col of selected) {
    const matchingSeries = seriesList.filter((s) => (s?.metadata?.source_column || 'value') === col);
    // Detect mixed identity+date_feature layout: if any series carries the column as a
    // date_feature, treat as projection across ALL series (every series must provide it;
    // missing => COLUMN_MISSING, no silent drop). Otherwise use pure identity selection
    // (one-series-per-column by source_column).
    const anyHasAsDateFeature = seriesList.some((s) => {
      const df = s?.date_features;
      return df && typeof df === 'object' && Object.prototype.hasOwnProperty.call(df, col);
    });
    const anyHas = anyHasAsDateFeature || seriesList.some((s) => getColumnArray(s, col) !== undefined);

    const projectOne = (s) => {
      const arr = getColumnArray(s, col);
      if (arr === undefined) {
        throw nodeFailCode(context, ERROR_COLUMN_MISSING, `column "${col}" not found in series ${seriesKeyOf(s)}`, { column: col, series: seriesKeyOf(s) });
      }
      const metaBase = includeSeriesMetadata ? safeClone(s.metadata || {}) : { key: safeClone(s?.metadata?.key || [['series', seriesKeyOf(s) || '0']]), unit: null, timezone: null, frequency: null, source_column: col, labels: {} };
      metaBase.source_column = col;
      if (!metaBase.labels) metaBase.labels = {};
      if (s?.metadata?.labels?.splitRole && !metaBase.labels.splitRole) metaBase.labels.splitRole = s.metadata.labels.splitRole;
      const srcDf = (s?.date_features && typeof s.date_features === 'object') ? s.date_features : {};
      const outDf = Object.create(null);
      for (const [name, vals] of Object.entries(srcDf)) {
        if (name === col) continue;
        if (sharedSet.has(name) || (sharedRaw === null || sharedRaw === undefined ? name.startsWith('date_') : false)) {
          outDf[name] = Array.isArray(vals) ? vals.slice() : vals;
        }
      }
      const outS = { metadata: metaBase, timestamps_ms: (s.timestamps_ms || []).slice(), values: Array.isArray(arr) ? arr.slice() : arr };
      if (Object.keys(outDf).length > 0) outS.date_features = outDf;
      if (s.stats !== undefined && includeSeriesMetadata) outS.stats = safeClone(s.stats);
      return outS;
    };

    const identityOne = (s) => {
      const metaBase = includeSeriesMetadata ? safeClone(s.metadata || {}) : { key: safeClone(s?.metadata?.key || [['series', seriesKeyOf(s) || '0']]), unit: null, timezone: null, frequency: null, source_column: col, labels: {} };
      metaBase.source_column = col;
      if (!metaBase.labels) metaBase.labels = {};
      if (s?.metadata?.labels?.splitRole && !metaBase.labels.splitRole) metaBase.labels.splitRole = s.metadata.labels.splitRole;
      const srcDf = (s?.date_features && typeof s.date_features === 'object') ? s.date_features : {};
      const outDf = Object.create(null);
      for (const [name, vals] of Object.entries(srcDf)) {
        if (name === col) continue;
        if (sharedSet.has(name) || (sharedRaw === null || sharedRaw === undefined ? name.startsWith('date_') : false)) outDf[name] = Array.isArray(vals) ? vals.slice() : vals;
      }
      const outS = { metadata: metaBase, timestamps_ms: (s.timestamps_ms || []).slice(), values: (s.values || []).slice() };
      if (Object.keys(outDf).length > 0) outS.date_features = outDf;
      if (s.stats !== undefined && includeSeriesMetadata) outS.stats = safeClone(s.stats);
      return outS;
    };

    let outSeries;
    if (anyHasAsDateFeature) {
      // Projection/mixed layout: project across ALL series; missing column is an error.
      outSeries = seriesList.map(projectOne);
    } else if (matchingSeries.length > 0) {
      // Pure identity layout: one-series-per-column selection by source_column.
      outSeries = matchingSeries.map(identityOne);
    } else if (anyHas) {
      // Fallback (column resolved via getColumnArray but not as date_feature/identity match) - project all.
      outSeries = seriesList.map(projectOne);
    } else {
      throw nodeFailCode(context, ERROR_COLUMN_MISSING, `column "${col}" not found`, { column: col, available: [...available].sort() });
    }
    outputs[`out:col:${encodePortSegment(col)}`] = cloneSeriesSetForOutput(input, outSeries);
  }
  return outputs;
}

function groupByKeyNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  checkSeries(input.series || [], context, { requireOrder: true });
  const params = context.params || {};
  const keyColumns = Array.isArray(params.keyColumns) && params.keyColumns.length > 0 ? params.keyColumns : ['series_id'];
  if (keyColumns.length > 100) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'keyColumns exceeds maximum of 100', { count: keyColumns.length });
  for (const k of keyColumns) normalizeColumnName(k, context);
  uniqueStrings(keyColumns, context, ERROR_DUPLICATE_COLUMN, 'keyColumn');
  const selectedKeys = params.selectedKeys ?? 'all';
  const maxDynamicOutputs = Number.isInteger(params.maxDynamicOutputs) ? params.maxDynamicOutputs : 50;
  if (maxDynamicOutputs < 0 || maxDynamicOutputs > 1000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'maxDynamicOutputs must be between 0 and 1000', { maxDynamicOutputs });

  const seriesList = input.series || [];
  if (seriesList.length > 10000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many series (max 10000)', { count: seriesList.length });
  for (const s of seriesList) { if ((s?.timestamps_ms || []).length > 1000000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many timestamps (max 1000000)', { count: (s?.timestamps_ms||[]).length }); }
  const groups = new Map(); // canonicalKey -> series[]
  for (const s of seriesList) {
    // build key from keyColumns using series metadata key labels
    const labels = Object.create(null);
    const keyPairs = Array.isArray(s?.metadata?.key) ? s.metadata.key : [];
    for (const [k, v] of keyPairs) labels[String(k)] = String(v);
    const picked = Object.create(null);
    for (const col of keyColumns) {
      if (Object.prototype.hasOwnProperty.call(labels, col)) {
        picked[col] = labels[col];
      } else if (col === 'series_id' && keyPairs.length === 1) {
        // common shorthand: single-label key treated as series_id
        picked[col] = String(keyPairs[0][1]);
      } else if (keyPairs.length === 1 && !Object.prototype.hasOwnProperty.call(labels, col)) {
        // Single-label series: allow grouping by that sole label name even if caller named it differently
        // only when unambiguous (one key pair total). Otherwise require explicit label.
        const only = keyPairs[0];
        if (String(only[0]) === col) {
          picked[col] = String(only[1]);
        } else {
          throw nodeFailCode(context, ERROR_COLUMN_MISSING, `key column "${col}" not found on series ${seriesKeyOf(s)}`, { column: col, series: seriesKeyOf(s), availableKeys: keyPairs.map(([k])=>String(k)) });
        }
      } else {
        throw nodeFailCode(context, ERROR_COLUMN_MISSING, `key column "${col}" not found on series ${seriesKeyOf(s)}`, { column: col, series: seriesKeyOf(s), availableKeys: keyPairs.map(([k])=>String(k)) });
      }
    }
    const canonicalKey = canonicalSeriesKey(picked);
    if (!groups.has(canonicalKey)) groups.set(canonicalKey, []);
    groups.get(canonicalKey).push(safeClone(s));
  }

  const sortedKeys = [...groups.keys()].sort();
  const partitionedSeries = [];
  for (const k of sortedKeys) {
    for (const s of groups.get(k)) partitionedSeries.push(propagateSplitRole(s, s));
  }

  let exposeKeys;
  if (selectedKeys === 'all') {
    if (sortedKeys.length > 50 || sortedKeys.length > maxDynamicOutputs) {
      throw nodeFailCode(context, ERROR_TOO_MANY_SERIES, `selectedKeys="all" would produce ${sortedKeys.length} outputs (max ${Math.min(50, maxDynamicOutputs)})`, { count: sortedKeys.length, maxDynamicOutputs: Math.min(50, maxDynamicOutputs) });
    }
    exposeKeys = sortedKeys;
  } else if (Array.isArray(selectedKeys)) {
    if (selectedKeys.length > 1000) throw nodeFailCode(context, ERROR_TOO_MANY_SERIES, `selectedKeys exceeds maximum of 1000`, { count: selectedKeys.length, max: 1000 });
    const seenSelected = new Set();
    exposeKeys = selectedKeys.map((k) => {
      if (typeof k !== 'string') throw nodeFailCode(context, ERROR_INPUT_PARSE, 'selectedKeys entries must be strings', { key: k });
      // Accept canonical key string ("label=value|..." sorted, percent-encoded like dataset keys),
      // or a raw value. For raw values, normalize using configured keyColumns (unambiguous when one key column).
      let normalizedKey;
      if (k.includes('=')) {
        // Accept canonical key string form ("label=value|...") or "label=value,..." (legacy).
        try {
          const sep = k.includes('|') ? '|' : ',';
          const parsed = Object.create(null);
          for (const part of k.split(sep)) {
            if (!part) continue;
            const idx = part.indexOf('=');
            if (idx <= 0) throw new Error('bad');
            const rawK = part.slice(0, idx);
            const rawV = part.slice(idx + 1);
            let label;
            let value;
            try { label = decodeURIComponent(rawK); } catch { label = rawK; }
            try { value = decodeURIComponent(rawV); } catch { value = rawV; }
            parsed[label] = value;
          }
          if (Object.keys(parsed).length === 0) throw new Error('empty');
          normalizedKey = canonicalSeriesKey(parsed);
        } catch {
          normalizedKey = k;
        }
      } else if (keyColumns.length === 1) {
        normalizedKey = canonicalSeriesKey({ [keyColumns[0]]: k });
      } else {
        // Multiple key columns: try to match an existing group by unique raw-value suffix/label; otherwise require canonical key.
        const matches = sortedKeys.filter((gk) => gk.split('|').some((part) => {
          const idx = part.indexOf('=');
          if (idx <= 0) return false;
          const rawV = part.slice(idx + 1);
          let decoded = rawV;
          try { decoded = decodeURIComponent(rawV); } catch { /* keep raw */ }
          return rawV === k || decoded === k || rawV === encodeURIComponent(k);
        }));
        if (matches.length === 1) normalizedKey = matches[0];
        else throw nodeFailCode(context, ERROR_INPUT_PARSE, `selectedKeys entry "${k}" is ambiguous for keyColumns [${keyColumns.join(', ')}]; provide a canonical key like "${keyColumns.map((c)=>`${c}=...`).join('|')}"`, { key: k, keyColumns });
      }
      if (seenSelected.has(normalizedKey)) {
        throw nodeFailCode(context, ERROR_DUPLICATE_COLUMN, `duplicate selectedKey "${k}" (resolves to "${normalizedKey}")`, { key: k, normalizedKey });
      }
      seenSelected.add(normalizedKey);
      return normalizedKey;
    });
  } else {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'selectedKeys must be "all" or an array of strings', { selectedKeys });
  }

  if (exposeKeys.length > maxDynamicOutputs) {
    throw nodeFailCode(context, ERROR_TOO_MANY_SERIES, `selectedKeys would produce ${exposeKeys.length} outputs (max ${maxDynamicOutputs})`, { count: exposeKeys.length, maxDynamicOutputs });
  }
  const outputs = Object.create(null);
  outputs.partitioned = cloneSeriesSetForOutput(input, partitionedSeries);
  for (const key of exposeKeys) {
    const members = groups.get(key);
    if (!members) {
      throw nodeFailCode(context, ERROR_COLUMN_MISSING, `selected key "${key}" not found in grouped series`, { key, availableKeys: sortedKeys, keyColumns });
    }
        const portName = `out:series:${encodePortSegment(key)}`;
    outputs[portName] = cloneSeriesSetForOutput(input, members.map((s) => propagateSplitRole(s, safeClone(s))));
  }
  return outputs;
}

function toTimestampMs(value, context, name) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'bigint') return value;
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || !Number.isInteger(value)) {
      throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `${name} must be a finite integer timestamp (ms)`, { [name]: value });
    }
    return value;
  }
  if (typeof value === 'string') {
    const s = value.trim();
    if (s.length > 64) {
      throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `${name} timestamp string is too long`, { [name]: value });
    }
    if (/^[+-]?\d+$/.test(s)) {
      // Guard against absurdly large integer strings (DoS/memory).
      const digits = s.replace(/^[+-]/, '');
      if (digits.length > 20) {
        try { return BigInt(s); } catch { throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `${name} is not a valid timestamp: ${value}`, { [name]: value }); }
      }
      const n = Number(s);
      if (!Number.isFinite(n) || !Number.isInteger(n)) {
        throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `${name} is not a valid timestamp: ${value}`, { [name]: value });
      }
      return n;
    }
    // Non-integer numeric strings must not be silently interpreted as dates
    // (e.g. "123.5" or "1e3"); only genuine date/time strings reach Date.parse.
    if (Number.isFinite(Number(s))) {
      throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `${name} is not a valid timestamp: ${value}`, { [name]: value });
    }
    const ms = Date.parse(s);
    if (!Number.isFinite(ms)) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `${name} is not a valid timestamp: ${value}`, { [name]: value });
    return Math.trunc(ms);
  }
  throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `${name} must be a timestamp`, { [name]: value });
}

function cmpTs(a, b) {
  if (typeof a === 'bigint' || typeof b === 'bigint') {
    const aa = typeof a === 'bigint' ? a : BigInt(Math.trunc(Number(a)));
    const bb = typeof b === 'bigint' ? b : BigInt(Math.trunc(Number(b)));
    return aa < bb ? -1 : aa > bb ? 1 : 0;
  }
  return Number(a) < Number(b) ? -1 : Number(a) > Number(b) ? 1 : 0;
}

function tsLe(a,b){ return cmpTs(a,b) <= 0; }
function tsLt(a,b){ return cmpTs(a,b) < 0; }

function sliceSeriesByMask(series, mask, role) {
  const timestamps = [];
  const values = [];
  const dfSrc = (series?.date_features && typeof series.date_features === 'object') ? series.date_features : {};
  const dfOut = Object.create(null);
  for (const k of Object.keys(dfSrc)) dfOut[k] = [];
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    timestamps.push(series.timestamps_ms[i]);
    values.push(series.values[i]);
    for (const k of Object.keys(dfSrc)) {
      const arr = dfSrc[k];
      dfOut[k].push(Array.isArray(arr) ? arr[i] : null);
    }
  }
  const out = {
    metadata: safeClone(series.metadata || {}),
    timestamps_ms: timestamps,
    values,
  };
  if (Object.keys(dfOut).length > 0) out.date_features = dfOut;
  if (series.stats !== undefined) out.stats = safeClone(series.stats);
  return setSplitRoleOnSeries(out, role);
}

function temporalSplitNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  checkSeries(input.series || [], context, { requireOrder: true });
  const params = context.params || {};
  const mode = params.mode ?? 'fraction';
  const allowedModes = new Set(['cutoff','fraction','rolling','kfold','group']);
  if (!allowedModes.has(mode)) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `unsupported temporal split mode "${mode}"`, { mode });
  const cutoffTime = toTimestampMs(params.cutoffTime ?? null, context, 'cutoffTime');
  const trainFraction = params.trainFraction ?? 0.8;
  if (params.trainFraction !== undefined && params.trainFraction !== null) {
    if (typeof params.trainFraction !== 'number' || !Number.isFinite(params.trainFraction) || params.trainFraction <= 0 || params.trainFraction >= 1) {
      throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'trainFraction must be a number between 0 and 1 (exclusive)', { trainFraction: params.trainFraction });
    }
  } else if (mode === 'fraction') {
    // default 0.8 is valid
  }
  if (mode === 'fraction') {
    if (typeof trainFraction !== 'number' || !Number.isFinite(trainFraction) || trainFraction <= 0 || trainFraction >= 1) {
      throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'trainFraction must be a number between 0 and 1 (exclusive)', { trainFraction });
    }
  }
  let testHorizon = null;
  if (params.testHorizon !== null && params.testHorizon !== undefined) {
    if (!Number.isInteger(params.testHorizon) || params.testHorizon <= 0) {
      throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'testHorizon must be a positive integer or null', { testHorizon: params.testHorizon });
    }
    testHorizon = params.testHorizon;
  }
  if (params.folds !== undefined && params.folds !== null && !Number.isInteger(params.folds)) {
    throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'folds must be an integer', { folds: params.folds });
  }
  const folds = (params.folds === undefined || params.folds === null) ? 5 : params.folds;
  if (folds <= 0 || folds > 200) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'folds must be a positive integer <= 200', { folds });
  if (params.gap !== undefined && params.gap !== null && !Number.isInteger(params.gap)) {
    throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'gap must be an integer', { gap: params.gap });
  }
  const gap = (params.gap === undefined || params.gap === null) ? 0 : params.gap;
  if (gap < 0) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'gap must be a non-negative integer', { gap });
  const seriesMode = params.seriesMode ?? 'global';
  if (seriesMode !== 'global' && seriesMode !== 'perSeries') throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `unsupported seriesMode "${seriesMode}"`, { seriesMode });
  if (params.seed !== undefined && params.seed !== null && !Number.isInteger(params.seed)) {
    throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'seed must be an integer', { seed: params.seed });
  }
  const seed = (params.seed === undefined || params.seed === null) ? 42 : params.seed;
  if (params.shuffle !== undefined && params.shuffle !== null && typeof params.shuffle !== 'boolean') {
    throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'shuffle must be a boolean', { shuffle: params.shuffle });
  }
  const shuffle = params.shuffle === true;
  const groupColumn = params.groupColumn ?? null;

  const seriesList = input.series || [];
  if (seriesList.length > 10000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many series (max 10000)', { count: seriesList.length });
  for (const s of seriesList) { if ((s?.timestamps_ms || []).length > 1000000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many timestamps (max 1000000)', { count: (s?.timestamps_ms||[]).length }); }
  const warnings = [];
  if (shuffle && mode === 'cutoff') {
    throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'shuffle=true is not supported with cutoff mode; use an explicit fraction/kfold/rolling shuffle or disable shuffle', { mode, shuffle });
  }
  if (shuffle && (mode === 'kfold' || mode === 'rolling' || mode === 'fraction')) {
    // Deterministic shuffle is allowed only when explicitly requested; warn about leakage risk.
    warnings.push({ code: ERROR_LEAKAGE_RISK, message: 'shuffle=true on temporal split can leak future information; ensure this is intentional and deterministic.' });
  }
  if (shuffle && gap > 0) {
    throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'gap is not supported when shuffle=true because the split boundary is not contiguous in time', { gap, shuffle, mode });
  }

  const makeOutput = (seriesOut) => {
    const out = cloneSeriesSetForOutput(input, seriesOut);
    if (warnings.length) out.warnings = [...(out.warnings || []), ...warnings];
    return out;
  };

  const splitOne = (s, splitIndex, splitTs) => {
    const n = (s.timestamps_ms || []).length;
    const trainMask = new Array(n).fill(false);
    const testMask = new Array(n).fill(false);
    if (splitTs !== null && splitTs !== undefined) {
      for (let i = 0; i < n; i++) {
        const t = s.timestamps_ms[i];
        if (tsLt(t, splitTs) || cmpTs(t, splitTs) === 0) trainMask[i] = true;
        else testMask[i] = true;
      }
      // if cutoff is meant as exclusive boundary, adjust? Ticket states "cutoffTime" - common to treat < cutoff as train, >= as test.
      // But we need deterministic reasonable behavior. Use < cutoff for train, >= cutoff for test.
      // Recompute:
      for (let i = 0; i < n; i++) {
        trainMask[i] = tsLt(s.timestamps_ms[i], splitTs);
        testMask[i] = !trainMask[i];
      }
    } else {
      const idx = Math.max(0, Math.min(n, splitIndex));
      for (let i = 0; i < n; i++) {
        if (i < idx) trainMask[i] = true;
        else testMask[i] = true;
      }
      // apply gap: remove last `gap` from train
      if (gap > 0) {
        for (let i = Math.max(0, idx - gap); i < idx; i++) trainMask[i] = false;
      }
    }
    return { trainMask, testMask };
  };

  const allOutputs = Object.create(null);

  const buildGlobalSplitIndex = () => {
    // reference: first series or max length
    const ref = seriesList[0];
    const n = ref ? (ref.timestamps_ms || []).length : 0;
    if (mode === 'cutoff') {
      if (cutoffTime === null) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'cutoff mode requires cutoffTime', { cutoffTime: params.cutoffTime });
      return { splitTs: cutoffTime, splitIndex: null };
    }
    if (mode === 'fraction') {
      if (!(typeof trainFraction === 'number' && Number.isFinite(trainFraction) && trainFraction > 0 && trainFraction < 1)) {
        throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'fraction mode requires trainFraction between 0 and 1 (exclusive)', { trainFraction });
      }
      let idx = Math.floor(n * trainFraction);
      if (testHorizon !== null) idx = Math.max(0, n - testHorizon);
      return { splitTs: null, splitIndex: idx };
    }
    return { splitTs: null, splitIndex: null };
  };

  if (mode === 'group') {
    if (typeof groupColumn !== 'string' || groupColumn === '') throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'group mode requires groupColumn string', { groupColumn });
    if (gap !== 0) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'gap is not supported for group mode', { gap, mode });
    // Split by group column values: deterministic - sort group values, last group(s) become test.
    // Use trainFraction to decide split of groups.
    const groupValues = [];
    const groupSet = new Set();
    for (const s of seriesList) {
      const arr = getColumnArray(s, groupColumn);
      if (!Array.isArray(arr)) throw nodeFailCode(context, ERROR_COLUMN_MISSING, `groupColumn "${groupColumn}" not found`, { column: groupColumn });
      const n = (s.timestamps_ms || []).length;
      if (arr.length !== n) {
        throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `groupColumn "${groupColumn}" length ${arr.length} does not match series length ${n}`, { column: groupColumn, length: arr.length, expected: n, series: seriesKeyOf(s) });
      }
      for (const v of arr) {
        const key = String(v);
        if (!groupSet.has(key)) { groupSet.add(key); groupValues.push(key); }
      }
    }
    const sortedGroups = groupValues.slice().sort();
    const frac = (typeof trainFraction === 'number' && trainFraction > 0 && trainFraction < 1) ? trainFraction : 0.8;
    if (sortedGroups.length < 2) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'group mode requires at least 2 distinct group values', { groupColumn, groupCount: sortedGroups.length });
    const cut = Math.max(1, Math.min(sortedGroups.length - 1, Math.floor(sortedGroups.length * frac)));
    const trainGroups = new Set(sortedGroups.slice(0, cut));
    const testGroups = new Set(sortedGroups.slice(cut));
    const trainSeries = [];
    const testSeries = [];
    for (const s of seriesList) {
      const arr = getColumnArray(s, groupColumn) || [];
      if (!Array.isArray(arr)) throw nodeFailCode(context, ERROR_COLUMN_MISSING, `groupColumn "${groupColumn}" not found`, { column: groupColumn });
      const trainMask = arr.map((v) => trainGroups.has(String(v)));
      const testMask = arr.map((v) => testGroups.has(String(v)));
      trainSeries.push(sliceSeriesByMask(s, trainMask, 'train'));
      testSeries.push(sliceSeriesByMask(s, testMask, 'test'));
    }
    allOutputs.train = makeOutput(trainSeries);
    allOutputs.test = makeOutput(testSeries);
    return allOutputs;
  }

  if (mode === 'cutoff' || mode === 'fraction') {
    const global = (seriesMode === 'global') ? buildGlobalSplitIndex() : null;
    const trainSeries = [];
    const testSeries = [];
    for (let si = 0; si < seriesList.length; si++) {
      const s = seriesList[si];
      const n = (s.timestamps_ms || []).length;
      let splitTs = global ? global.splitTs : null;
      let splitIndex = global ? global.splitIndex : null;
      if (seriesMode === 'perSeries') {
        if (mode === 'cutoff') {
          if (cutoffTime === null) throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'cutoff mode requires cutoffTime', { cutoffTime: params.cutoffTime });
          splitTs = cutoffTime;
        } else {
          if (!(typeof trainFraction === 'number' && Number.isFinite(trainFraction) && trainFraction > 0 && trainFraction < 1)) {
            throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, 'fraction mode requires trainFraction between 0 and 1 (exclusive)', { trainFraction });
          }
          splitIndex = testHorizon !== null ? Math.max(0, n - testHorizon) : Math.floor(n * trainFraction);
        }
      } else if (mode === 'fraction') {
        // seriesMode=global: honor the reference/global split index (clamp to this series length).
        splitIndex = Math.max(0, Math.min(n, global?.splitIndex ?? 0));
      } else if (mode === 'cutoff') {
        // seriesMode=global: same cutoff timestamp applies to all series.
        splitTs = global?.splitTs ?? cutoffTime;
      }

      let trainMask;
      let testMask;
      if (shuffle && (mode === 'fraction' || mode === 'cutoff')) {
        // Deterministic random assignment (seeded). Keeps output row order intact.
        // For cutoff+shuffle we use trainFraction/testHorizon to determine split size.
        const frac = (typeof trainFraction === 'number' && Number.isFinite(trainFraction) && trainFraction > 0 && trainFraction < 1) ? trainFraction : 0.8;
        let idx = testHorizon !== null ? Math.max(0, n - testHorizon) : Math.floor(n * frac);
        if (seriesMode === 'global' && global) {
          if (testHorizon !== null) idx = Math.max(0, Math.min(n, (global.splitIndex ?? idx)));
          else idx = Math.max(0, Math.min(n, (global.splitIndex ?? idx)));
        }
        const order = shuffledIndices(n, seed + (seriesMode === 'perSeries' ? si : 0));
        const trainSet = new Set(order.slice(0, Math.max(0, Math.min(n, idx))));
        trainMask = new Array(n).fill(false);
        testMask = new Array(n).fill(false);
        for (let i = 0; i < n; i++) {
          if (trainSet.has(i)) trainMask[i] = true;
          else testMask[i] = true;
        }
        // gap is not applied to shuffled (non-contiguous) splits.
      } else {
        ({ trainMask, testMask } = splitOne(s, splitIndex, splitTs));
        // gap for cutoff mode: remove gap rows from train tail (by index among train mask)
        if (gap > 0 && splitTs !== null) {
          const trainIdx = [];
          for (let i = 0; i < trainMask.length; i++) if (trainMask[i]) trainIdx.push(i);
          for (let k = 0; k < gap && k < trainIdx.length; k++) trainMask[trainIdx[trainIdx.length - 1 - k]] = false;
        }
      }
      trainSeries.push(sliceSeriesByMask(s, trainMask, 'train'));
      testSeries.push(sliceSeriesByMask(s, testMask, 'test'));
    }
    allOutputs.train = makeOutput(trainSeries);
    allOutputs.test = makeOutput(testSeries);
    return allOutputs;
  }

  if (mode === 'kfold' || mode === 'rolling') {
    // Produce fold_<i>_train/test. Also produce overall train/test as last fold.
    // Both modes are forward-chaining (no future leakage): train is strictly before test.
    // rolling: expanding train origin, fixed-size test window (testHorizon) that slides forward.
    // kfold: K forward-chaining contiguous test blocks; train is all prior data.
    const refN = seriesList.length > 0
      ? (seriesMode === 'global'
        ? (seriesList[0].timestamps_ms || []).length
        : Math.max(0, ...seriesList.map((s) => (s.timestamps_ms || []).length)))
      : 0;
    if (refN === 0 && seriesList.length === 0) {
      allOutputs.train = makeOutput([]);
      allOutputs.test = makeOutput([]);
      return allOutputs;
    }
    const foldCount = folds;
    for (let f = 0; f < foldCount; f++) {
      const trainSeries = [];
      const testSeries = [];
      for (let si = 0; si < seriesList.length; si++) {
        const s = seriesList[si];
        const n = (s.timestamps_ms || []).length;
        const basisN = seriesMode === 'global' ? refN : n;
        const foldSize = Math.max(1, Math.floor(basisN / (foldCount + 1)));
        const horizon = (testHorizon !== null && Number.isInteger(testHorizon) && testHorizon > 0)
          ? testHorizon
          : foldSize;
        let testStart, testEnd;
        if (mode === 'rolling') {
          // Expanding origin: train grows, fixed-size test window slides by horizon.
          testStart = foldSize * (f + 1);
          testEnd = Math.min(basisN, testStart + horizon);
        } else {
          // kfold (time-series): contiguous future test block per fold; train is only prior data.
          testStart = foldSize * (f + 1);
          testEnd = (f === foldCount - 1) ? basisN : Math.min(basisN, testStart + foldSize);
        }
        // Clamp to actual series length (perSeries/global safety).
        const clampedTestStart = Math.max(0, Math.min(n, testStart));
        let clampedTestEnd = Math.max(clampedTestStart, Math.min(n, testEnd));
        // Global mode: when a series is longer than the reference, the last fold must
        // extend to the series tail to avoid silently dropping rows.
        if (seriesMode === 'global' && f === foldCount - 1 && n > refN && clampedTestEnd < n) {
          clampedTestEnd = n;
        }
        const trainEnd = Math.max(0, Math.min(n, clampedTestStart - gap));
        const trainMask = new Array(n).fill(false);
        const testMask = new Array(n).fill(false);

        if (shuffle) {
          // Deterministic shuffled fold assignment (uses seed). Virtual positions are shuffled;
          // masks are applied to original indices, preserving original row order in outputs.
          const order = shuffledIndices(n, seed + (seriesMode === 'perSeries' ? si : 0));
          const posByIndex = new Array(n);
          for (let p = 0; p < order.length; p++) posByIndex[order[p]] = p;
          for (let i = 0; i < n; i++) {
            const p = posByIndex[i];
            if (p >= clampedTestStart && p < clampedTestEnd) { testMask[i] = true; continue; }
            if (p < trainEnd) trainMask[i] = true;
          }
        } else {
          for (let i = 0; i < n; i++) {
            if (i >= clampedTestStart && i < clampedTestEnd) { testMask[i] = true; continue; }
            if (i < trainEnd) trainMask[i] = true; // only past data, never future
          }
        }
        trainSeries.push(sliceSeriesByMask(s, trainMask, 'train'));
        testSeries.push(sliceSeriesByMask(s, testMask, 'test'));
      }
      allOutputs[`fold_${f}_train`] = makeOutput(trainSeries);
      allOutputs[`fold_${f}_test`] = makeOutput(testSeries);
    }
    // overall train/test = last fold (common convention)
    const last = foldCount - 1;
    allOutputs.train = allOutputs[`fold_${last}_train`];
    allOutputs.test = allOutputs[`fold_${last}_test`];
    return allOutputs;
  }

  throw nodeFailCode(context, ERROR_TEMPORAL_SPLIT_INVALID, `unsupported mode ${mode}`, { mode });
}

function collectMergeInputs(context) {
  const inputs = context.inputs || {};
  const entries = [];
  const seenIndices = new Set();
  for (const [name, value] of Object.entries(inputs)) {
    if (!name.startsWith('in_')) continue;
    const m = /^in_(0|[1-9]\d*)$/.exec(name);
    if (!m) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `invalid merge input port "${name}"; expected in_<non-negative integer>`, { port: name });
    }
    const index = Number(m[1]);
    if (!Number.isSafeInteger(index) || index < 0) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `invalid merge input port "${name}"`, { port: name, index });
    }
    if (seenIndices.has(index)) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `duplicate merge input index ${index}`, { index, port: name });
    }
    seenIndices.add(index);
    entries.push({ index, name, value });
  }
  entries.sort((a, b) => a.index - b.index || a.name.localeCompare(b.name));
  if (entries.length > 0) {
    const unknown = Object.keys(inputs).filter((name) => !/^in_(0|[1-9]\d*)$/.test(name));
    if (unknown.length > 0) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `merge received unknown input port(s) alongside in_* inputs: ${unknown.sort().join(', ')}`, { unknownPorts: unknown.sort(), inputPorts: Object.keys(inputs).sort() });
    }
  }
  // fallback: if no in_ ports, accept 'data' or 'left'/'right'
  if (entries.length === 0) {
    if (inputs.left !== undefined || inputs.right !== undefined) {
      if (inputs.left !== undefined) entries.push({ index: 0, name: 'left', value: inputs.left });
      if (inputs.right !== undefined) entries.push({ index: 1, name: 'right', value: inputs.right });
    }
  }
  if (entries.length === 0 && Object.keys(inputs).length > 0) {
    // Unknown inputs were provided but none were recognized merge inputs.
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'merge received no recognized inputs (expected in_0..in_N)', { inputPorts: Object.keys(inputs).sort() });
  }
  return entries;
}

function seriesMetaField(series, field) {
  return series?.metadata?.[field] ?? null;
}

function normalizeFreq(freq) {
  if (freq === null || freq === undefined) return null;
  return String(freq);
}

function checkMergeCompatibility(inputs, params, context) {
  // Check frequency/units/timezone. Hard error unless explicit resolution.
  const seriesLists = inputs.map((e) => (e.value?.series || []));
  const freqs = new Set();
  const units = new Set();
  const tzs = new Set();
  for (const list of seriesLists) {
    for (const s of list) {
      const f = normalizeFreq(s?.metadata?.frequency ?? s?.metadata?.freq ?? null);
      const u = s?.metadata?.unit ?? null;
      const tz = s?.metadata?.timezone ?? null;
      if (f !== null) freqs.add(f);
      if (u !== null) units.add(String(u));
      if (tz !== null) tzs.add(String(tz));
    }
  }
  const explicitResample = params.fill === 'resample' || (params.resampleFrequency !== null && params.resampleFrequency !== undefined);
  const unitMismatch = params.unitMismatch ?? 'error';
  const timezoneMismatch = params.timezoneMismatch ?? 'error';
  if (!['error', 'allow', 'convert'].includes(unitMismatch)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported unitMismatch "${unitMismatch}"`, { unitMismatch });
  }
  if (!['error', 'allow', 'align'].includes(timezoneMismatch)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported timezoneMismatch "${timezoneMismatch}"`, { timezoneMismatch });
  }
  if (freqs.size > 1 && !explicitResample) {
    throw nodeFailCode(context, ERROR_FREQUENCY_MISMATCH, `mismatched frequencies: ${[...freqs].join(', ')}`, { frequencies: [...freqs] });
  }
  if (units.size > 1 && unitMismatch === 'error') {
    throw nodeFailCode(context, ERROR_UNIT_MISMATCH, `mismatched units: ${[...units].join(', ')} (set unitMismatch="allow" to keep mixed units, or "convert" to adopt first input unit metadata with no numeric conversion)`, { units: [...units] });
  }
  if (tzs.size > 1 && timezoneMismatch === 'error') {
    throw nodeFailCode(context, ERROR_TIMEZONE_MISMATCH, `mismatched timezones: ${[...tzs].join(', ')} (set timezoneMismatch="allow" to keep mixed timezones, or "align" to adopt first input timezone metadata; timestamps remain epoch ms)`, { timezones: [...tzs] });
  }
}

function makeFillReport() {
  return { filled: 0, nulls: 0, method: null };
}

function fillNumericArray(values, fill, params, context, timestamps = null) {
  const out = values.slice();
  const report = { filled: 0, nulls: 0 };
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const maxGapOk = (gap, limit) => limit === null || limit === undefined ? true : gap <= Number(limit);
  const tsNum = (i) => {
    if (!timestamps || i < 0 || i >= timestamps.length) return i;
    const t = timestamps[i];
    return typeof t === 'bigint' ? Number(t) : Number(t);
  };

  if (fill === 'none' || fill === null || fill === undefined) {
    for (const v of out) if (v === null || v === undefined) report.nulls++;
    return { values: out, report };
  }
  if (fill === 'ffill') {
    let last = undefined; let gap = 0;
    for (let i = 0; i < out.length; i++) {
      if (isNum(out[i]) || (out[i] === 'NaN')) { last = out[i]; gap = 0; continue; }
      if (out[i] === null || out[i] === undefined) {
        gap++;
        if (last !== undefined && maxGapOk(gap, params.ffillMaxGap)) { out[i] = last; report.filled++; }
      }
    }
  } else if (fill === 'bfill') {
    let next = undefined; let gap = 0;
    for (let i = out.length - 1; i >= 0; i--) {
      if (isNum(out[i]) || (out[i] === 'NaN')) { next = out[i]; gap = 0; continue; }
      if (out[i] === null || out[i] === undefined) {
        gap++;
        if (next !== undefined && maxGapOk(gap, params.bfillMaxGap)) { out[i] = next; report.filled++; }
      }
    }
  } else if (fill === 'zero') {
    for (let i=0;i<out.length;i++) if (out[i] === null || out[i] === undefined) { out[i] = 0; report.filled++; }
  } else if (fill === 'linear') {
    // linear interpolate null gaps between numeric points
    let i = 0;
    while (i < out.length) {
      if (out[i] === null || out[i] === undefined) {
        let j = i; while (j < out.length && (out[j] === null || out[j] === undefined)) j++;
        const left = i - 1;
        const right = j;
        const gap = j - i;
        if (left >= 0 && right < out.length && isNum(out[left]) && isNum(out[right]) && maxGapOk(gap, params.linearMaxGap)) {
          const vL = out[left], vR = out[right];
          for (let k = i; k < j; k++) {
            const t = (k - left) / (right - left);
            out[k] = vL + (vR - vL) * t;
            report.filled++;
          }
        }
        i = j;
      } else i++;
    }
  } else if (fill === 'nearest') {
    // nearest known value (prefer left on tie) - O(n) two-pointer sweep
    const known = [];
    for (let i=0;i<out.length;i++) if (isNum(out[i])) known.push(i);
    if (known.length > 0) {
      let p = 0;
      for (let i=0;i<out.length;i++) {
        if (!(out[i] === null || out[i] === undefined)) continue;
        while (p + 1 < known.length) {
          const dCur = Math.abs(i - known[p]);
          const dNext = Math.abs(i - known[p + 1]);
          if (dNext < dCur || (dNext === dCur && known[p + 1] < known[p])) p++;
          else break;
        }
        let best = known[p];
        let bestDist = Math.abs(i - best);
        if (p > 0) {
          const dPrev = Math.abs(i - known[p - 1]);
          if (dPrev < bestDist || (dPrev === bestDist && known[p - 1] < best)) { best = known[p - 1]; bestDist = dPrev; }
        }
        if (p + 1 < known.length) {
          const dNext = Math.abs(i - known[p + 1]);
          if (dNext < bestDist || (dNext === bestDist && known[p + 1] < best)) { best = known[p + 1]; bestDist = dNext; }
        }
        out[i] = out[best];
        report.filled++;
      }
    }
  } else if (fill === 'asof') {
    // asof: forward fill within tolerance (ms when timestamps provided)
    const tol = params.asofToleranceMs === null || params.asofToleranceMs === undefined ? null : Number(params.asofToleranceMs);
    let last = undefined; let lastIdx = -999999;
    const asofDist = (i, j) => {
      if (!timestamps) return i - j;
      const ti = timestamps[i];
      const tj = timestamps[j];
      if (typeof ti === 'bigint' || typeof tj === 'bigint') {
        const bi = typeof ti === 'bigint' ? ti : BigInt(Math.trunc(Number(ti)));
        const bj = typeof tj === 'bigint' ? tj : BigInt(Math.trunc(Number(tj)));
        const d = bi >= bj ? (bi - bj) : (bj - bi);
        if (tol === null) return 0;
        // Compare bigint distance to numeric tolerance without float precision loss.
        if (!Number.isFinite(tol)) return Number.POSITIVE_INFINITY;
        if (Number.isInteger(tol)) return d <= BigInt(Math.trunc(tol)) ? 0 : Number.POSITIVE_INFINITY;
        return Number(d) <= tol ? 0 : Number.POSITIVE_INFINITY;
      }
      return Math.abs(Number(ti) - Number(tj));
    };
    for (let i=0;i<out.length;i++) {
      if (isNum(out[i])) { last = out[i]; lastIdx = i; continue; }
      if ((out[i] === null || out[i] === undefined) && last !== undefined) {
        const dist = asofDist(i, lastIdx);
        if (tol === null || dist <= tol) { out[i]=last; report.filled++; }
      }
    }
  } else if (fill === 'extrapolate') {
    // linear extrapolation using last two numeric points on edges
    const numIdx = [];
    for (let i=0;i<out.length;i++) if (isNum(out[i])) numIdx.push(i);
    if (numIdx.length >= 2) {
      // left edge
      const i0=numIdx[0], i1=numIdx[1];
      const slopeL = (out[i1]-out[i0]) / (i1-i0);
      for (let i=0;i<i0;i++) {
        const gap = i0-i;
        if (maxGapOk(gap, params.extrapolateMaxGap)) { out[i]=out[i0] + slopeL*(i-i0); report.filled++; }
      }
      // right edge
      const j0=numIdx[numIdx.length-2], j1=numIdx[numIdx.length-1];
      const slopeR = (out[j1]-out[j0]) / (j1-j0);
      for (let i=j1+1;i<out.length;i++) {
        const gap = i-j1;
        if (maxGapOk(gap, params.extrapolateMaxGap)) { out[i]=out[j1] + slopeR*(i-j1); report.filled++; }
      }
    }
  } else if (fill === 'resample') {
    // resample handled at higher level; here just leave nulls
  } else {
    throw nodeFailCode(context, ERROR_FILL_INVALID, `unsupported fill "${fill}"`, { fill });
  }
  for (const v of out) if (v === null || v === undefined) report.nulls++;
  return { values: out, report };
}

function resampleSeriesSetForMerge(seriesSet, params, context, globalOriginMs = null, globalMaxMs = null) {
  const freqMs = parseFrequencyMs(params.resampleFrequency);
  if (!freqMs) {
    throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, `fill="resample" requires a valid resampleFrequency`, { resampleFrequency: params.resampleFrequency });
  }
  const aggregation = params.resampleAggregation || 'mean';
  const allowedAgg = new Set(['mean','sum','min','max','count','last']);
  if (!allowedAgg.has(aggregation)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported resampleAggregation "${aggregation}"`, { aggregation });
  }
  const out = cloneSeriesSet(seriesSet);
  const toNum = (t) => typeof t === 'bigint' ? Number(t) : Number(t);
  const isIntLike = (n) => Number.isFinite(n) && Math.floor(n) === n;
  for (const s of (out.series || [])) {
    const rawTimes = (s.timestamps_ms || []).slice();
    const vals = (s.values || []).slice();
    if (rawTimes.length === 0) continue;
    const useBigInt = rawTimes.some((t) => typeof t === 'bigint')
      && isIntLike(freqMs)
      && rawTimes.every((t) => typeof t === 'bigint' || (Number.isInteger(t) && Number.isFinite(t)))
      && (globalOriginMs === null || globalOriginMs === undefined || typeof globalOriginMs === 'bigint' || isIntLike(Number(globalOriginMs)))
      && (globalMaxMs === null || globalMaxMs === undefined || typeof globalMaxMs === 'bigint' || isIntLike(Number(globalMaxMs)));

    if (useBigInt) {
      const freqB = BigInt(Math.trunc(freqMs));
      if (freqB <= 0n) throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, 'resampleFrequency must be positive', { resampleFrequency: params.resampleFrequency });
      const timesB = rawTimes.map((t) => typeof t === 'bigint' ? t : BigInt(Math.trunc(Number(t))));
      let minT = timesB[0];
      let maxT = timesB[0];
      for (const t of timesB) { if (t < minT) minT = t; if (t > maxT) maxT = t; }
      const originB = (typeof globalOriginMs === 'bigint') ? globalOriginMs
        : (typeof globalOriginMs === 'number' && Number.isFinite(globalOriginMs)) ? BigInt(Math.trunc(globalOriginMs))
        : minT;
      const gMaxB = (typeof globalMaxMs === 'bigint') ? globalMaxMs
        : (typeof globalMaxMs === 'number' && Number.isFinite(globalMaxMs)) ? BigInt(Math.trunc(globalMaxMs))
        : maxT;
      const rangeMax = maxT > gMaxB ? maxT : gMaxB;
      const floorDiv = (a, b) => {
        // floor division for bigint (b > 0)
        if (a >= 0n) return a / b;
        const r = (-a) % b;
        return -((-a) / b) - (r === 0n ? 0n : 1n);
      };
      const startBucket = floorDiv(minT - originB, freqB);
      const endBucket = floorDiv(rangeMax - originB, freqB);
      const bucketCount = endBucket - startBucket + 1n;
      if (bucketCount > 200000n) {
        throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, `resample would create ${bucketCount.toString()} buckets; choose a coarser frequency or narrower range`, { frequency: params.resampleFrequency, bucketCount: bucketCount.toString() });
      }
      const buckets = new Map();
      const dfSrc = (s.date_features && typeof s.date_features === 'object') ? s.date_features : {};
      const dfBuckets = new Map();
      for (const name of Object.keys(dfSrc)) dfBuckets.set(name, new Map());
      for (let i = 0; i < timesB.length; i++) {
        const t = timesB[i];
        const b = floorDiv(t - originB, freqB) * freqB + originB;
        const key = b.toString();
        if (!buckets.has(key)) buckets.set(key, { t: b, vals: [] });
        buckets.get(key).vals.push(vals[i]);
        for (const name of Object.keys(dfSrc)) {
          const arr = Array.isArray(dfSrc[name]) ? dfSrc[name] : [];
          const m = dfBuckets.get(name);
          if (!m.has(key)) m.set(key, []);
          m.get(key).push(arr[i]);
        }
      }
      const newTimes = [];
      const newVals = [];
      const newDf = Object.create(null);
      for (const name of Object.keys(dfSrc)) newDf[name] = [];
      for (let bi = startBucket; bi <= endBucket; bi++) {
        const t = originB + bi * freqB;
        const key = t.toString();
        newTimes.push(t);
        const arr = (buckets.get(key)?.vals) || [];
        const nums = arr.filter((v) => typeof v === 'number' && Number.isFinite(v));
        let outVal = null;
        if (arr.length === 0) outVal = null;
        else {
          switch (aggregation) {
            case 'sum': outVal = nums.length ? nums.reduce((a,b)=>a+b,0) : null; break;
            case 'min': outVal = nums.length ? nums.reduce((a,b)=>a<b?a:b,nums[0]) : null; break;
            case 'max': outVal = nums.length ? nums.reduce((a,b)=>a>b?a:b,nums[0]) : null; break;
            case 'count': outVal = arr.length; break;
            case 'last': { let last = null; for (let j=arr.length-1;j>=0;j--) { if (arr[j]!==null&&arr[j]!==undefined) { last=arr[j]; break; } } outVal = last; break; }
            case 'mean': default: outVal = nums.length ? nums.reduce((a,b)=>a+b,0) / nums.length : null; break;
          }
        }
        newVals.push(outVal);
        for (const name of Object.keys(dfSrc)) {
          const darr = (dfBuckets.get(name)?.get(key)) || [];
          const dnums = darr.filter((v) => typeof v === 'number' && Number.isFinite(v));
          let dv = null;
          if (darr.length === 0) dv = null;
          else if (aggregation === 'count') dv = darr.length;
          else if (aggregation === 'last') { for (let j=darr.length-1;j>=0;j--) { if (darr[j]!==null && darr[j]!==undefined) { dv=darr[j]; break; } } }
          else if (aggregation === 'sum') dv = dnums.length ? dnums.reduce((a,b)=>a+b,0) : null;
          else if (aggregation === 'min') dv = dnums.length ? dnums.reduce((a,b)=>a<b?a:b,dnums[0]) : null;
          else if (aggregation === 'max') dv = dnums.length ? dnums.reduce((a,b)=>a>b?a:b,dnums[0]) : null;
          else dv = dnums.length ? dnums.reduce((a,b)=>a+b,0) / dnums.length : (darr.find((v)=>v!==null&&v!==undefined) ?? null);
          newDf[name].push(dv);
        }
      }
      s.timestamps_ms = newTimes;
      s.values = newVals;
      if (Object.keys(newDf).length > 0) s.date_features = newDf;
      if (s.metadata && typeof s.metadata === 'object') {
        s.metadata = { ...s.metadata, frequency: params.resampleFrequency ?? s.metadata.frequency ?? null };
      }
      continue;
    }

    const times = rawTimes.map(toNum);
    let minT = Infinity;
    let maxT = -Infinity;
    for (const t of times) {
      if (!Number.isFinite(t)) continue;
      if (t < minT) minT = t;
      if (t > maxT) maxT = t;
    }
    if (!Number.isFinite(minT) || !Number.isFinite(maxT)) continue;
    // Use a shared origin across all inputs/series when provided so bucket grids align.
    const origin = (typeof globalOriginMs === 'number' && Number.isFinite(globalOriginMs)) ? globalOriginMs
      : (typeof globalOriginMs === 'bigint') ? Number(globalOriginMs) : minT;
    const rangeMaxRaw = (typeof globalMaxMs === 'number' && Number.isFinite(globalMaxMs)) ? globalMaxMs
      : (typeof globalMaxMs === 'bigint') ? Number(globalMaxMs) : maxT;
    const rangeMax = Math.max(maxT, rangeMaxRaw);
    const startBucket = Math.floor((minT - origin) / freqMs);
    const endBucket = Math.floor((rangeMax - origin) / freqMs);
    const bucketCount = endBucket - startBucket + 1;
    if (bucketCount > 200000) {
      throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, `resample would create ${bucketCount} buckets; choose a coarser frequency or narrower range`, { frequency: params.resampleFrequency, bucketCount });
    }
    const buckets = new Map();
    const dfSrc = (s.date_features && typeof s.date_features === 'object') ? s.date_features : {};
    const dfBuckets = new Map();
    for (const name of Object.keys(dfSrc)) dfBuckets.set(name, new Map());
    for (let i = 0; i < times.length; i++) {
      const t = times[i];
      if (!Number.isFinite(t)) continue;
      const biKey = Math.floor((t - origin) / freqMs);
      const b = origin + biKey * freqMs;
      const key = String(biKey);
      if (!buckets.has(key)) buckets.set(key, { t: b, vals: [] });
      buckets.get(key).vals.push(vals[i]);
      for (const name of Object.keys(dfSrc)) {
        const arr = Array.isArray(dfSrc[name]) ? dfSrc[name] : [];
        const m = dfBuckets.get(name);
        if (!m.has(key)) m.set(key, []);
        m.get(key).push(arr[i]);
      }
    }
    const newTimes = [];
    const newVals = [];
    const newDf = Object.create(null);
    for (const name of Object.keys(dfSrc)) newDf[name] = [];
    for (let bi = startBucket; bi <= endBucket; bi++) {
      const t = origin + bi * freqMs;
      const key = String(bi);
      newTimes.push(t);
      const arr = (buckets.get(key)?.vals) || [];
      const nums = arr.filter((v) => typeof v === 'number' && Number.isFinite(v));
      let outVal = null;
      if (arr.length === 0) {
        outVal = null;
      } else {
        switch (aggregation) {
          case 'sum': outVal = nums.length ? nums.reduce((a,b)=>a+b,0) : null; break;
          case 'min': outVal = nums.length ? nums.reduce((a,b)=>a<b?a:b,nums[0]) : null; break;
          case 'max': outVal = nums.length ? nums.reduce((a,b)=>a>b?a:b,nums[0]) : null; break;
          case 'count': outVal = arr.length; break;
          case 'last': {
            let last = null;
            for (let j = arr.length - 1; j >= 0; j--) { if (arr[j] !== null && arr[j] !== undefined) { last = arr[j]; break; } }
            outVal = last;
            break;
          }
          case 'mean':
          default:
            outVal = nums.length ? nums.reduce((a,b)=>a+b,0) / nums.length : null;
            break;
        }
      }
      newVals.push(outVal);
      for (const name of Object.keys(dfSrc)) {
        const darr = (dfBuckets.get(name)?.get(key)) || [];
        const dnums = darr.filter((v) => typeof v === 'number' && Number.isFinite(v));
        let dv = null;
        if (darr.length === 0) dv = null;
        else if (aggregation === 'count') dv = darr.length;
        else if (aggregation === 'last') { for (let j=darr.length-1;j>=0;j--) { if (darr[j]!==null && darr[j]!==undefined) { dv=darr[j]; break; } } }
        else if (aggregation === 'sum') dv = dnums.length ? dnums.reduce((a,b)=>a+b,0) : null;
        else if (aggregation === 'min') dv = dnums.length ? dnums.reduce((a,b)=>a<b?a:b,dnums[0]) : null;
        else if (aggregation === 'max') dv = dnums.length ? dnums.reduce((a,b)=>a>b?a:b,dnums[0]) : null;
        else dv = dnums.length ? dnums.reduce((a,b)=>a+b,0) / dnums.length : (darr.find((v)=>v!==null&&v!==undefined) ?? null);
        newDf[name].push(dv);
      }
    }
    s.timestamps_ms = newTimes;
    s.values = newVals;
    if (Object.keys(newDf).length > 0) s.date_features = newDf;
    if (s.metadata && typeof s.metadata === 'object') {
      s.metadata = { ...s.metadata, frequency: params.resampleFrequency ?? s.metadata.frequency ?? null };
    }
  }
  return out;
}

function requireFiniteNonNegativeNumber(name, value, context, code = ERROR_INPUT_PARSE) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'boolean' || typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw nodeFailCode(context, code, `${name} must be a non-negative finite number or null`, { [name]: value });
  }
  return value;
}

function resolveMergeMetadataMismatches(inputs, params) {
  const unitMismatch = params.unitMismatch ?? 'error';
  const timezoneMismatch = params.timezoneMismatch ?? 'error';
  const needsUnit = unitMismatch === 'convert';
  const needsTz = timezoneMismatch === 'align';
  if (!needsUnit && !needsTz) return inputs;

  let canonicalUnit;
  let hasUnit = false;
  let canonicalTz;
  let hasTz = false;
  for (const entry of inputs) {
    for (const s of (entry.value?.series || [])) {
      const meta = s?.metadata;
      const u = meta?.unit;
      const tz = meta?.timezone;
      if (!hasUnit && u !== null && u !== undefined) { canonicalUnit = u; hasUnit = true; }
      if (!hasTz && tz !== null && tz !== undefined) { canonicalTz = tz; hasTz = true; }
      if ((!needsUnit || hasUnit) && (!needsTz || hasTz)) break;
    }
    if ((!needsUnit || hasUnit) && (!needsTz || hasTz)) break;
  }

  return inputs.map((entry) => {
    const src = entry.value?.series || [];
    let changed = false;
    const series = src.map((s) => {
      const meta = s?.metadata;
      if (!meta || typeof meta !== 'object') return s;
      const needU = needsUnit && hasUnit && meta.unit !== canonicalUnit;
      const needZ = needsTz && hasTz && meta.timezone !== canonicalTz;
      if (!needU && !needZ) return s;
      changed = true;
      const nextMeta = { ...meta };
      if (needU) nextMeta.unit = canonicalUnit;
      if (needZ) nextMeta.timezone = canonicalTz;
      return { ...s, metadata: nextMeta };
    });
    if (!changed) return entry;
    return { ...entry, value: { ...entry.value, series } };
  });
}

function mergeNode(context) {
  const params = context.params || {};
  const mode = params.mode ?? 'join';
  if (mode !== 'join' && mode !== 'concat') throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported merge mode "${mode}"`, { mode });
  const joinType = params.joinType ?? 'outer';
  if (!['outer','inner','left','right'].includes(joinType)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported joinType "${joinType}"`, { joinType });
  }
  if (params.joinKeys !== undefined && params.joinKeys !== null) {
    if (!Array.isArray(params.joinKeys) || params.joinKeys.length === 0) {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, 'joinKeys must be a non-empty array of strings', { joinKeys: params.joinKeys });
    }
  }
  const rawJoinKeys = Array.isArray(params.joinKeys) && params.joinKeys.length ? params.joinKeys : ['time'];
  if (!rawJoinKeys.every((k) => typeof k === 'string' && k.length > 0)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'joinKeys must be a non-empty array of strings', { joinKeys: params.joinKeys });
  }
  const allowedJoinKeys = new Set(['time', 'seriesKey', 'series_key', 'key']);
  for (const k of rawJoinKeys) {
    if (!allowedJoinKeys.has(k)) {
      throw nodeFailCode(context, ERROR_MERGE_SCHEMA_MISMATCH, `unsupported join key "${k}"`, { joinKeys: rawJoinKeys, allowed: ['time', 'seriesKey'] });
    }
  }
  // Normalize aliases to canonical names.
  const joinKeys = [...new Set(rawJoinKeys.map((k) => (k === 'series_key' || k === 'key') ? 'seriesKey' : k))];
  const fill = params.fill ?? 'none';
  const allowedFill = new Set(['none','ffill','bfill','linear','nearest','asof','extrapolate','resample']);
  if (!allowedFill.has(fill)) throw nodeFailCode(context, ERROR_FILL_INVALID, `unsupported fill "${fill}"`, { fill });
  const allowedResampleAgg = new Set(['mean','sum','min','max','count','last']);
  if (params.resampleAggregation !== undefined && params.resampleAggregation !== null && !allowedResampleAgg.has(params.resampleAggregation)) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported resampleAggregation "${params.resampleAggregation}"`, { resampleAggregation: params.resampleAggregation });
  }
  const columnCollisionPolicy = params.columnCollisionPolicy ?? 'coalesce';
  if (!['error','coalesce','suffix'].includes(columnCollisionPolicy)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported columnCollisionPolicy "${columnCollisionPolicy}"`, { columnCollisionPolicy });
  const seriesKeyCollisionPolicy = params.seriesKeyCollisionPolicy ?? 'error';
  if (!['error','rename'].includes(seriesKeyCollisionPolicy)) throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported seriesKeyCollisionPolicy "${seriesKeyCollisionPolicy}"`, { seriesKeyCollisionPolicy });
  requireFiniteNonNegativeNumber('ffillMaxGap', params.ffillMaxGap ?? null, context, ERROR_FILL_INVALID);
  requireFiniteNonNegativeNumber('bfillMaxGap', params.bfillMaxGap ?? null, context, ERROR_FILL_INVALID);
  requireFiniteNonNegativeNumber('linearMaxGap', params.linearMaxGap ?? null, context, ERROR_FILL_INVALID);
  requireFiniteNonNegativeNumber('asofToleranceMs', params.asofToleranceMs ?? null, context, ERROR_FILL_INVALID);
  requireFiniteNonNegativeNumber('extrapolateMaxGap', params.extrapolateMaxGap ?? null, context, ERROR_FILL_INVALID);
  if (params.resampleFrequency !== null && params.resampleFrequency !== undefined && typeof params.resampleFrequency !== 'string' && typeof params.resampleFrequency !== 'number') {
    throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, 'resampleFrequency must be a string, number, or null', { resampleFrequency: params.resampleFrequency });
  }

  const collected = collectMergeInputs(context);
  if (collected.length < 2) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'merge requires at least 2 inputs (in_0..in_N)', { inputCount: collected.length });
  }
  if (collected.length > 64) {
    throw nodeFailCode(context, ERROR_INPUT_PARSE, 'merge supports at most 64 inputs', { inputCount: collected.length });
  }
  // normalize to series sets
  let inputs = collected.map((e) => {
    const value = ensureSeriesSet(e.value, context);
    checkSeries(value.series || [], context, { requireOrder: true });
    if ((value.series || []).length > 10000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many series (max 10000)', { count: (value.series||[]).length });
    for (const s of (value.series || [])) { if ((s?.timestamps_ms || []).length > 1000000) throw nodeFailCode(context, ERROR_INPUT_PARSE, 'too many timestamps (max 1000000)', { count: (s?.timestamps_ms||[]).length }); }
    return { ...e, value };
  });
  checkMergeCompatibility(inputs, params, context);
  const wantsResample = fill === 'resample' || (params.resampleFrequency !== null && params.resampleFrequency !== undefined);
  if (wantsResample) {
    // Resample is an explicit alignment/conversion step: resample each input before join/concat.
    // Use a shared origin/max across all inputs so bucket grids align across series/inputs.
    let globalOriginMs = null;
    let globalMaxMs = null;
    let sawBigIntTs = false;
    let sawNumberTs = false;
    for (const e of inputs) {
      for (const s of (e.value.series || [])) {
        for (const t of (s.timestamps_ms || [])) {
          if (typeof t === 'bigint') {
            sawBigIntTs = true;
            if (globalOriginMs === null || (typeof globalOriginMs === 'bigint' ? t < globalOriginMs : t < BigInt(Math.trunc(Number(globalOriginMs))))) {
              // store as bigint when any bigint seen
            }
            if (typeof globalOriginMs !== 'bigint') {
              // convert existing numeric origin/max to bigint domain only when safe
              globalOriginMs = (globalOriginMs === null) ? t : (BigInt(Math.trunc(Number(globalOriginMs))) < t ? BigInt(Math.trunc(Number(globalOriginMs))) : t);
              globalMaxMs = (globalMaxMs === null) ? t : (BigInt(Math.trunc(Number(globalMaxMs))) > t ? BigInt(Math.trunc(Number(globalMaxMs))) : t);
            } else {
              if (t < globalOriginMs) globalOriginMs = t;
              if (t > globalMaxMs) globalMaxMs = t;
            }
          } else {
            const n = Number(t);
            if (!Number.isFinite(n)) continue;
            sawNumberTs = true;
            if (sawBigIntTs) {
              // keep bigint min/max; compare as numbers for mixed case
              const bt = BigInt(Math.trunc(n));
              if (typeof globalOriginMs !== 'bigint') { globalOriginMs = bt; globalMaxMs = bt; }
              else { if (bt < globalOriginMs) globalOriginMs = bt; if (bt > globalMaxMs) globalMaxMs = bt; }
            } else {
              if (globalOriginMs === null || n < globalOriginMs) globalOriginMs = n;
              if (globalMaxMs === null || n > globalMaxMs) globalMaxMs = n;
            }
          }
        }
      }
    }
    // Prefer bigint origin/max only when all timestamps were bigint-safe; resample function decides.
    if (sawBigIntTs && !sawNumberTs) {
      // keep bigint
    } else if (sawBigIntTs && sawNumberTs) {
      // mixed: prefer numeric to avoid precision surprises in bigint math
      if (typeof globalOriginMs === 'bigint') globalOriginMs = Number(globalOriginMs);
      if (typeof globalMaxMs === 'bigint') globalMaxMs = Number(globalMaxMs);
    }
    inputs = inputs.map((e) => ({ ...e, value: resampleSeriesSetForMerge(e.value, params, context, globalOriginMs, globalMaxMs) }));
  }

  // Explicit mismatch resolution (metadata-only). "convert"/"align" resolve hard mismatch errors
  // by adopting the first input's unit/timezone metadata; timestamps remain epoch ms and numeric
  // values are not converted.
  inputs = resolveMergeMetadataMismatches(inputs, params);

  if (mode === 'concat') {
    // Concatenate series lists. Schema compatibility: require same column shape or explicit columnUnion.
    const columnUnion = params.columnUnion === true;
    const schemaSig = (s) => {
      const df = (s?.date_features && typeof s.date_features === 'object') ? Object.keys(s.date_features).sort() : [];
      // Schema compatibility for concat: date_feature column shape must match (or be unioned).
      // source_column is per-series metadata, not a structural schema constraint for concatenation.
      return JSON.stringify({ dateFeatures: df });
    };
    const sigs = [];
    for (const entry of inputs) {
      for (const s of (entry.value.series || [])) sigs.push(schemaSig(s));
    }
    const uniqueSigs = [...new Set(sigs)];
    if (uniqueSigs.length > 1 && !columnUnion) {
      throw nodeFailCode(context, ERROR_MERGE_SCHEMA_MISMATCH, 'concat inputs have incompatible schemas; set columnUnion=true to union columns explicitly', { schemas: uniqueSigs });
    }

    // If unioning, compute union of date_feature columns and normalize.
    let unionDfCols = [];
    if (columnUnion) {
      const set = new Set();
      for (const entry of inputs) {
        for (const s of (entry.value.series || [])) {
          const df = (s?.date_features && typeof s.date_features === 'object') ? s.date_features : {};
          for (const k of Object.keys(df)) set.add(k);
        }
      }
      unionDfCols = [...set].sort();
    }

    const outSeries = [];
    const seenKeys = new Map(); // canonicalKey -> count
    for (const entry of inputs) {
      for (const s of (entry.value.series || [])) {
        let copy = safeClone(s);
        if (columnUnion && unionDfCols.length > 0) {
          const df = (copy.date_features && typeof copy.date_features === 'object') ? { ...copy.date_features } : {};
          const n = Array.isArray(copy.timestamps_ms) ? copy.timestamps_ms.length : (Array.isArray(copy.values) ? copy.values.length : 0);
          for (const col of unionDfCols) {
            if (!Object.prototype.hasOwnProperty.call(df, col)) df[col] = Array.from({ length: n }, () => null);
          }
          copy.date_features = df;
        }
        const key = seriesKeyOf(copy) || 'series=0';
        if (seenKeys.has(key)) {
          if (seriesKeyCollisionPolicy === 'error') {
            throw nodeFailCode(context, ERROR_SERIES_KEY_COLLISION, `series key collision on "${key}"`, { key });
          } else {
            const meta = copy.metadata || (copy.metadata = {});
            const baseKey = Array.isArray(meta.key) ? meta.key : [['series', key]];
            let n = (seenKeys.get(key) || 0) + 1;
            let candidate;
            do {
              const disambig = [['__input', String(entry.index)], ['__dup', String(n)]];
              meta.key = [...baseKey, ...disambig];
              const labels = Object.create(null);
            Object.assign(labels, meta.labels || {});
              for (const [k2, v2] of meta.key) labels[String(k2)] = String(v2);
              meta.labels = labels;
              candidate = seriesKeyOf(copy);
              if (seenKeys.has(candidate)) n++;
            } while (seenKeys.has(candidate) && n < 10000);
            if (seenKeys.has(candidate)) throw nodeFailCode(context, ERROR_SERIES_KEY_COLLISION, 'unable to resolve series key collision', { key });
            seenKeys.set(candidate || key, 0);
            outSeries.push(propagateSplitRole(s, copy));
            continue;
          }
        } else {
          seenKeys.set(key, 0);
        }
        outSeries.push(propagateSplitRole(s, copy));
      }
    }
    // Canonical ordering by series key (deterministic, input-independent).
    outSeries.sort((a, b) => {
      const ka = seriesKeyOf(a);
      const kb = seriesKeyOf(b);
      let ca = ka;
      let cb = kb;
      try { if (ka) ca = canonicalSeriesKey(ka); } catch { /* keep raw */ }
      try { if (kb) cb = canonicalSeriesKey(kb); } catch { /* keep raw */ }
      const sa = String(ca);
      const sb = String(cb);
      if (sa < sb) return -1;
      if (sa > sb) return 1;
      return 0;
    });

    const concatReport = outSeries.map((s) => {
      const per = Object.create(null);
      const vals = Array.isArray(s?.values) ? s.values : [];
      let nulls = 0;
      for (const v of vals) if (v === null || v === undefined) nulls++;
      per[s?.metadata?.source_column || 'value'] = { filled: 0, nulls };
      const df = (s?.date_features && typeof s.date_features === 'object') ? s.date_features : {};
      for (const [name, arr] of Object.entries(df)) {
        let dn = 0;
        if (Array.isArray(arr)) for (const v of arr) if (v === null || v === undefined) dn++;
        per[name] = { filled: 0, nulls: dn };
      }
      return per;
    });
    const concatResult = cloneSeriesSetForOutput(inputs[0].value, outSeries);
    concatResult.merge_report = { fill: concatReport };
    return { data: concatResult };
  }

  // JOIN mode
  // We join on timestamps (and optionally seriesKey). Default joinKeys ['time'].
  // For each series identity, align by timestamp.
  const joinOnTime = joinKeys.includes('time');
  const joinOnSeriesKey = joinKeys.includes('seriesKey') || joinKeys.includes('series_key') || joinKeys.includes('key');
  if (!joinOnTime) {
    throw nodeFailCode(context, ERROR_MERGE_SCHEMA_MISMATCH, 'join mode currently requires "time" in joinKeys', { joinKeys });
  }

  // Group series by series key across inputs.
  // Always group by series identity to keep multi-series datasets separate;
  // joinKeys controls row alignment (time/seriesKey columns) within each group.
  const byKey = new Map(); // key -> array of {entryIndex, series}
  const keyOrder = [];
  const keylessCountByEntry = new Map();
  const addSeries = (entryIndex, s) => {
    let k = seriesKeyOf(s);
    if (!k) {
      // Keyless series (missing/empty key) must still join across inputs.
      // Never fall back to per-input index, which splits keyless series.
      const n = keylessCountByEntry.get(entryIndex) || 0;
      keylessCountByEntry.set(entryIndex, n + 1);
      k = `__keyless__${n}`;
    }
    if (!byKey.has(k)) { byKey.set(k, []); keyOrder.push(k); }
    byKey.get(k).push({ entryIndex, series: s });
  };
  inputs.forEach((entry) => {
    const list = entry.value.series || [];
    for (const s of list) addSeries(entry.index, s);
  });
  // No series at all - produce an empty result (do not synthesize a spurious empty series).

  const mergedSeries = [];
  const fillReports = [];

  for (const k of keyOrder) {
    const members = byKey.get(k) || [];
    // Collect all timestamps
    const tsSet = new Map(); // ts string key -> actual ts
    const tsKey = (t) => `t:${String(t)}`;
    const addTs = (t) => { const kk=tsKey(t); if(!tsSet.has(kk)) tsSet.set(kk,t); };
    for (const m of members) for (const t of (m.series.timestamps_ms||[])) addTs(t);

    // Determine sorted timestamps
    let allTs = [...tsSet.values()];
    allTs.sort(cmpTs);

    // Determine which timestamps to keep based on joinType
    const hasIn = (entryIndex) => members.some((m)=>m.entryIndex===entryIndex);
    // For left/right/inner/outer we use presence per side in terms of inputs, not per series.
    // Simplify: left = keep timestamps present in leftmost (smallest entryIndex) member that exists for this key.
    // inner = intersection across all inputs that contribute to this key? Or across all inputs overall.
    // outer = union.
    const presentByInput = new Map();
    for (const m of members) {
      const set = new Set();
      for (const t of (m.series.timestamps_ms||[])) set.add(tsKey(t));
      if (!presentByInput.has(m.entryIndex)) presentByInput.set(m.entryIndex, set);
      else { const ex=presentByInput.get(m.entryIndex); for(const v of set) ex.add(v); }
    }
    const inputIndices = inputs.map((e)=>e.index);
    const leftIndex = inputIndices[0];
    const rightIndex = inputIndices[inputIndices.length-1];
    // Key-level join semantics: do not emit spurious series for keys that do not participate.
    const presentInput = (idx) => members.some((m) => m.entryIndex === idx);
    if (joinType === 'inner' && !inputIndices.every((idx) => presentInput(idx))) continue;
    if (joinType === 'left' && !presentInput(leftIndex)) continue;
    if (joinType === 'right' && !presentInput(rightIndex)) continue;
    const keepTs = allTs.filter((t) => {
      const kk = tsKey(t);
      if (joinType === 'outer') return true;
      if (joinType === 'left') return presentByInput.has(leftIndex) ? presentByInput.get(leftIndex).has(kk) : false;
      if (joinType === 'right') return presentByInput.has(rightIndex) ? presentByInput.get(rightIndex).has(kk) : false;
      if (joinType === 'inner') return inputIndices.every((idx) => presentByInput.has(idx) && presentByInput.get(idx).has(kk));
      return true;
    });

    // Build merged series: base metadata from first member
    const base = members.length ? safeClone(members[0].series) : { metadata: { key: [['series', k]], unit: null, timezone: null, frequency: null, source_column: 'value', labels: {} }, timestamps_ms: [], values: [] };
    const out = { metadata: safeClone(base.metadata || {}), timestamps_ms: keepTs.slice(), values: [] };
    // value column: coalesce by default. We'll track per "named column".
    // Build column maps: main value and date_features.
    const columnValues = new Map(); // colName -> array aligned to keepTs
    const columnSourceCount = new Map();

    const getAligned = (series, colName) => {
      const arr = getColumnArray(series, colName);
      const map = new Map();
      const ts = series.timestamps_ms || [];
      for (let i=0;i<ts.length;i++) map.set(tsKey(ts[i]), Array.isArray(arr) ? arr[i] : null);
      return keepTs.map((t) => map.has(tsKey(t)) ? map.get(tsKey(t)) : null);
    };

    // Determine columns from all members in input order
    for (const m of members.sort((a,b)=>a.entryIndex-b.entryIndex)) {
      const s = m.series;
      const valueName = s?.metadata?.source_column || 'value';
      const df = (s?.date_features && typeof s.date_features === 'object') ? s.date_features : {};
      const colNames = [valueName, ...Object.keys(df)].filter((col, idx, arr) => arr.indexOf(col) === idx);
      for (const col of colNames) {
        const aligned = getAligned(s, col);
        if (!columnValues.has(col)) {
          columnValues.set(col, aligned);
          columnSourceCount.set(col, 1);
        } else {
          const existing = columnValues.get(col);
          const count = columnSourceCount.get(col) || 1;
          if (columnCollisionPolicy === 'error') {
            // only error if both have any non-null at same position? Ticket: "Same-name columns coalesce by default..."
            // error means error on collision
            throw nodeFailCode(context, ERROR_MERGE_SCHEMA_MISMATCH, `column collision on "${col}"`, { column: col });
          } else if (columnCollisionPolicy === 'suffix') {
            let newName = `${col}__in${m.entryIndex}`;
            if (columnValues.has(newName)) {
              let n = 2;
              while (columnValues.has(`${newName}__${n}`)) {
                n++;
                if (n > 10000) throw nodeFailCode(context, ERROR_MERGE_SCHEMA_MISMATCH, 'too many column collisions', { column: col });
              }
              newName = `${newName}__${n}`;
            }
            columnValues.set(newName, aligned);
            columnSourceCount.set(newName, 1);
          } else {
            // coalesce: fill nulls in existing with incoming
            const merged = existing.slice();
            for (let i=0;i<merged.length;i++) {
              const cur = merged[i];
              const inc = aligned[i];
              const curMissing = cur === null || cur === undefined;
              if (curMissing && !(inc === null || inc === undefined)) merged[i] = inc;
              // if both present and different, keep existing (deterministic, left wins) - coalesce semantics
            }
            columnValues.set(col, merged);
            columnSourceCount.set(col, count + 1);
          }
        }
      }
    }

    // Apply fill if requested (and not resample, which is handled separately as a mode hint)
    const fillReport = Object.create(null);
    if (fill !== 'none' && fill !== 'resample') {
      for (const [col, vals] of columnValues.entries()) {
        const r = fillNumericArray(vals, fill, params, context, keepTs);
        columnValues.set(col, r.values);
        fillReport[col] = r.report;
      }
    } else {
      for (const [col, vals] of columnValues.entries()) {
        let nulls = 0; for (const v of vals) if (v === null || v === undefined) nulls++;
        fillReport[col] = { filled: 0, nulls };
      }
    }
    fillReports.push(fillReport);

    // Assemble output series: primary value = base source column or 'value'
    let primaryName = base?.metadata?.source_column || 'value';
    if (!columnValues.has(primaryName)) primaryName = columnValues.keys().next().value || 'value';
    let primaryVals = columnValues.has(primaryName) ? columnValues.get(primaryName) : (columnValues.values().next().value || keepTs.map(()=>null));
    out.values = primaryVals;
    // other columns -> date_features
    const outDf = Object.create(null);
    for (const [col, vals] of columnValues.entries()) {
      if (col === primaryName) continue;
      outDf[col] = vals;
    }
    if (Object.keys(outDf).length > 0) out.date_features = outDf;
    // preserve metadata
    if (!out.metadata) out.metadata = { key: [['series', k === '__all__' ? '0' : k]], unit: null, timezone: null, frequency: null, source_column: primaryName, labels: {} };
    if (k === '__all__') {
      out.metadata.key = [['series', '0']];
      if (out.metadata.labels && typeof out.metadata.labels === 'object') out.metadata.labels.series = '0';
    }
    out.metadata.source_column = primaryName;
    // propagate splitRole if all agree
    const roles = new Set(members.map((m)=>m.series?.metadata?.labels?.splitRole).filter(Boolean));
    if (roles.size === 1) {
      out.metadata.labels = { ...(out.metadata.labels||{}), splitRole: [...roles][0] };
    }
    mergedSeries.push(out);
  }

  const result = cloneSeriesSetForOutput(inputs[0].value, mergedSeries);
  result.merge_report = { fill: fillReports };
  return { data: result };
}

function toNumberTimestamp(v) {
  if (typeof v === 'bigint') return Number(v);
  return Number(v);
}

function seriesByKeyOrColumn(seriesList, name) {
  if (!name) return null;
  for (const s of seriesList) {
    if (s?.metadata?.source_column === name) return s;
    const key = seriesKeyOf(s);
    if (key === name) return s;
  }
  // try key label value
  for (const s of seriesList) {
    const pairs = s?.metadata?.key || [];
    for (const [k, v] of pairs) {
      if (String(v) === String(name)) return s;
    }
  }
  return null;
}

function inferStepMs(timestamps, frequencyMode = 'auto') {
  if (!Array.isArray(timestamps) || timestamps.length < 2) return 1000;
  const gaps = [];
  for (let i = 1; i < timestamps.length; i++) {
    const g = Number(timestamps[i]) - Number(timestamps[i - 1]);
    if (Number.isFinite(g) && g !== 0) gaps.push(g);
  }
  if (!gaps.length) return 1000;
  gaps.sort((a, b) => a - b);
  const median = gaps[Math.floor(gaps.length / 2)];
  if (frequencyMode === 'fixed') return median;
  const allEqual = gaps.every((g) => g === gaps[0]);
  if (allEqual) return gaps[0];
  return median;
}

function detectCalendarRule(timestamps) {
  const ts = (timestamps || []).map((t) => Number(t));
  if (ts.length < 2) return null;
  const dates = ts.map((ms) => new Date(ms));
  // monthly: same day-of-month, month increments by 1
  const daySet = new Set(dates.map((d) => d.getUTCDate()));
  if (daySet.size === 1) {
    let monthly = true;
    for (let i = 1; i < dates.length; i++) {
      const prev = dates[i - 1].getUTCMonth() + dates[i - 1].getUTCFullYear() * 12;
      const cur = dates[i].getUTCMonth() + dates[i].getUTCFullYear() * 12;
      if (cur - prev !== 1) { monthly = false; break; }
    }
    if (monthly && dates.length >= 2) return 'monthly';
    let quarterly = true;
    for (let i = 1; i < dates.length; i++) {
      const prev = dates[i - 1].getUTCMonth() + dates[i - 1].getUTCFullYear() * 12;
      const cur = dates[i].getUTCMonth() + dates[i].getUTCFullYear() * 12;
      if (cur - prev !== 3) { quarterly = false; break; }
    }
    if (quarterly && dates.length >= 2) return 'quarterly';
  }
  // yearly: same month and day, year increments by 1
  const monthSet = new Set(dates.map((d) => d.getUTCMonth()));
  if (daySet.size === 1 && monthSet.size === 1) {
    let yearly = true;
    for (let i = 1; i < dates.length; i++) {
      if (dates[i].getUTCFullYear() - dates[i - 1].getUTCFullYear() !== 1) { yearly = false; break; }
    }
    if (yearly && dates.length >= 2) return 'yearly';
  }
  // weekly: same day of week, gap 7 days
  const dowSet = new Set(dates.map((d) => d.getUTCDay()));
  if (dowSet.size === 1) {
    let weekly = true;
    for (let i = 1; i < ts.length; i++) {
      if (ts[i] - ts[i - 1] !== 7 * 86400000) { weekly = false; break; }
    }
    if (weekly && ts.length >= 2) return 'weekly';
  }
  // daily: gap 1 day
  let daily = true;
  for (let i = 1; i < ts.length; i++) {
    if (ts[i] - ts[i - 1] !== 86400000) { daily = false; break; }
  }
  if (daily && ts.length >= 2) return 'daily';
  return null;
}

function computeMetrics(actual, predicted) {
  const n = actual.length;
  if (n === 0) return { mae: null, rmse: null, mape: null, smape: null, bias: null, r2: null };
  let abs = 0, sq = 0, bias = 0, mapeSum = 0, mapeCount = 0, smapeSum = 0, smapeCount = 0;
  const meanA = actual.reduce((a, b) => a + b, 0) / n;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < n; i++) {
    const err = actual[i] - predicted[i];
    abs += Math.abs(err);
    sq += err * err;
    bias += err;
    ssRes += err * err;
    ssTot += (actual[i] - meanA) ** 2;
    if (actual[i] !== 0) { mapeSum += Math.abs(err / actual[i]); mapeCount += 1; }
    const denom = Math.abs(actual[i]) + Math.abs(predicted[i]);
    if (denom !== 0) { smapeSum += (2 * Math.abs(err)) / denom; smapeCount += 1; }
  }
  const r2 = ssTot === 0 ? null : 1 - ssRes / ssTot;
  return {
    mae: abs / n,
    rmse: Math.sqrt(sq / n),
    mape: mapeCount === 0 ? null : (mapeSum / mapeCount) * 100,
    smape: smapeCount === 0 ? null : (smapeSum / smapeCount) * 100,
    bias: bias / n,
    r2,
  };
}

function predictNode(context) {
  const params = context.params || {};
  const rawInput = context.inputs.data ?? context.inputs.series ?? context.inputs.input;
  const set = ensureSeriesSet(rawInput, context);
  const seriesList = set.series || [];
  const targetColumn = params.targetColumn;
  if (!targetColumn) throw nodeFailCode(context, ERROR_TARGET_COLUMN_MISSING, 'targetColumn is required', { param: 'targetColumn' });

  const model = String(params.model || 'arima');
  const intervalLevel = (typeof params.intervalLevel === 'number') ? params.intervalLevel : 0.95;
  const seasonalPeriodParam = (params.seasonalPeriod == null) ? null : Number(params.seasonalPeriod);
  const modelParams = (params.modelParams && typeof params.modelParams === 'object') ? params.modelParams : {};
  const seed = params.seed ?? 42;
  const frequencyMode = (params.frequency == null) ? 'auto' : String(params.frequency);
  if (!['auto', 'fixed', 'calendar'].includes(frequencyMode)) {
    throw nodeFailCode(context, ERROR_PARAMS_INVALID, 'invalid frequency ' + frequencyMode, { param: 'frequency' });
  }

  // distinct source columns
  const distinctCols = [...new Set(seriesList.map((s) => s?.metadata?.source_column).filter(Boolean))];

  // resolve exogColumns
  let exogColumns = params.exogColumns;
  if (exogColumns === 'auto' || exogColumns === undefined || exogColumns === null) {
    exogColumns = distinctCols.filter((col) => col !== targetColumn && seriesList.some((s) => s?.metadata?.source_column === col && s?.metadata?.labels?.splitRole === 'exog'));
  }
  if (!Array.isArray(exogColumns)) exogColumns = [];
  // validate
  for (const col of exogColumns) {
    const has = seriesList.some((s) => s?.metadata?.source_column === col) || seriesList.some((s) => getColumnArray(s, col) !== undefined);
    if (!has) throw nodeFailCode(context, ERROR_TARGET_COLUMN_MISSING, `exogenous column "${col}" not found`, { column: col });
  }

  // resolve seriesColumns
  let seriesColumns = params.seriesColumns;
  if (seriesColumns === 'auto' || seriesColumns === undefined || seriesColumns === null) {
    const candidates = distinctCols.filter((col) => col !== targetColumn && !exogColumns.includes(col) && col !== params.timeColumn);
    if (candidates.length > 1) {
      throw nodeFailCode(context, ERROR_PARAMS_INVALID, 'seriesColumns must be specified explicitly when multiple candidate columns remain', { param: 'seriesColumns', candidates });
    }
    seriesColumns = candidates;
  }
  if (!Array.isArray(seriesColumns)) seriesColumns = [];

  // target series entries
  const targetEntries = seriesList.filter((s) => (s?.metadata?.source_column || 'value') === targetColumn);
  if (targetEntries.length === 0) {
    // fallback by key/column name
    const one = seriesByKeyOrColumn(seriesList, targetColumn);
    if (one) targetEntries.push(one);
  }
  if (targetEntries.length === 0) throw nodeFailCode(context, ERROR_TARGET_COLUMN_MISSING, `target column "${targetColumn}" not found`, { column: targetColumn });

  const vis = params.outputVisibility || {};
  const showForecast = vis.forecast !== false;
  const showResiduals = vis.residuals !== false;
  const showMetrics = vis.metrics !== false;
  const showAnalysis = vis.analysis === true;

  const evalCfg = params.evaluation || {};
  const evaluationEnabled = !!(evalCfg.enabled);
  const holdoutFraction = (typeof evalCfg.holdoutFraction === 'number') ? evalCfg.holdoutFraction : 0.2;
  const holdoutCutoff = evalCfg.holdoutCutoff ?? null;
  const minTrainRows = (typeof evalCfg.minTrainRows === 'number') ? evalCfg.minTrainRows : 10;
  const minTestRows = (typeof evalCfg.minTestRows === 'number') ? evalCfg.minTestRows : 3;
  const testHorizonParam = (params.testHorizon != null) ? Number(params.testHorizon) : (evalCfg.testHorizon != null ? Number(evalCfg.testHorizon) : null);

  const horizonParam = params.horizon;
  const horizonMode = params.horizonMode || 'auto';

  const warningsAll = [];
  const forecastOutSeries = [];
  const residualsOutSeries = [];
  const metricsOutSeries = [];
  const analysisOutSeries = [];
  const failedSeries = [];

  function runForecast(trainTs, trainVals, exogObs, futureExog, h, endogObs, nEndo, targetIndex) {
    const req = {
      model: model,
      timestamps_ms: trainTs.map(toNumberTimestamp),
      values: trainVals,
      horizon: h,
      alpha: 1 - intervalLevel,
      params: { ...modelParams },
      exog: exogObs,
      future_exog: futureExog,
      n_exog: exogColumns.length,
    };
    if (seasonalPeriodParam != null) {
      req.params.seasonalPeriod = seasonalPeriodParam;
      req.params.period = seasonalPeriodParam;
    }
    if (endogObs) {
      req.endog = endogObs;
      req.n_series = nEndo;
      req.targetIndex = targetIndex;
    }
    const res = core.forecastSeries(req);
    if (res.error) {
      const code = String(res.error);
      if (/MODEL_UNSUPPORTED/i.test(code)) throw nodeFailCode(context, ERROR_MODEL_UNSUPPORTED, code, {});
      throw nodeFailCode(context, ERROR_MODEL_FAILED, code, {});
    }
    return res;
  }

  for (const entry of targetEntries) {
    const targetKey = seriesKeyOf(entry);
    try {
      const allTsRaw = (entry.timestamps_ms || []).slice();
      const allTsNum = allTsRaw.map(timestampNumber);
      const allValsRaw = (entry.values || []).map(sampleNumber);
      let lastFinite = -1;
      for (let i = allValsRaw.length - 1; i >= 0; i--) {
        const v = allValsRaw[i];
        if (v !== null && Number.isFinite(v)) { lastFinite = i; break; }
      }
      if (lastFinite < 0) throw nodeFailCode(context, ERROR_INSUFFICIENT_HISTORY, 'no finite target observations', {});
      const nAll = allValsRaw.length;
      const observedCount = lastFinite + 1;
      const observedTsRaw = allTsRaw.slice(0, observedCount);
      const observedTs = allTsNum.slice(0, observedCount);
      const observedVals = [];
      for (let i = 0; i < observedCount; i++) {
        const v = allValsRaw[i];
        if (v === null || !Number.isFinite(v)) {
          throw nodeFailCode(context, ERROR_INSUFFICIENT_HISTORY, 'missing target in observed history at index ' + i, { index: i });
        }
        observedVals.push(Number(v));
      }
      if (observedVals.length < 2) throw nodeFailCode(context, ERROR_INSUFFICIENT_HISTORY, 'insufficient history', { n: observedVals.length });
      if (allTsRaw.length !== allValsRaw.length) {
        throw nodeFailCode(context, ERROR_FUTURE_ROWS_INVALID, 'timestamps and values length mismatch', {});
      }

      // exog arrays aligned to this series
      const exogColArrays = {};
      for (const col of exogColumns) {
        let arr = getColumnArray(entry, col);
        if (!Array.isArray(arr)) {
          // separate series with same key
          let match = seriesList.find((s) => seriesKeyOf(s) === targetKey && (s?.metadata?.source_column === col));
          if (!match) match = seriesList.find((s) => s?.metadata?.source_column === col);
          if (match) arr = match.values;
        }
        if (!Array.isArray(arr)) throw nodeFailCode(context, ERROR_TARGET_COLUMN_MISSING, `exogenous column "${col}" not found`, { column: col });
        exogColArrays[col] = arr;
      }

      // Validate horizonMode
      if (!['auto', 'config', 'futureRows'].includes(horizonMode)) {
        throw nodeFailCode(context, ERROR_PARAMS_INVALID, 'invalid horizonMode ' + horizonMode, { param: 'horizonMode' });
      }

      const futureRowsExist = nAll > observedCount;
      const availableFutureCount = futureRowsExist ? (nAll - observedCount) : 0;

      let futureCount = 0;
      if (horizonMode === 'futureRows') {
        if (!futureRowsExist) {
          throw nodeFailCode(context, ERROR_FUTURE_ROWS_INVALID, 'no future rows detected', {});
        }
        futureCount = availableFutureCount;
      } else if (horizonMode === 'config') {
        let h = horizonParam;
        if (h != null) h = Number(h);
        if (h == null || !Number.isFinite(h) || h < 1) {
          throw nodeFailCode(context, ERROR_PARAMS_INVALID, 'horizon must be >= 1', { param: 'horizon' });
        }
        futureCount = Math.round(h);
      } else {
        // auto
        if (futureRowsExist) {
          futureCount = availableFutureCount;
        } else {
          let h = horizonParam;
          if (h != null) h = Number(h);
          if (h == null || !Number.isFinite(h) || h < 1) {
            throw nodeFailCode(context, ERROR_PARAMS_INVALID, 'horizon is required when no future rows are detected', { param: 'horizon' });
          }
          futureCount = Math.round(h);
        }
      }
      if (futureCount < 1) {
        throw nodeFailCode(context, ERROR_PARAMS_INVALID, 'horizon must be >= 1', { param: 'horizon' });
      }
      const horizonFinal = futureCount;

      // future timestamps (preserve bigint when input timestamps are bigint)
      const originalIsBigInt = observedTsRaw.length > 0 && typeof observedTsRaw[0] === 'bigint';
      const calendarRule = (frequencyMode === 'calendar' || frequencyMode === 'auto')
        ? detectCalendarRule(observedTs)
        : null;
      const useCalendar = !!calendarRule && !(originalIsBigInt);
      const step = inferStepMs(observedTs, frequencyMode);
      const stepBigInt = BigInt(Math.trunc(step));
      const futureTs = [];
      let lastNum = observedTs.length ? Number(observedTs[observedTs.length - 1]) : 0;
      let lastBigInt = observedTsRaw.length ? observedTsRaw[observedTsRaw.length - 1] : 0n;
      if (typeof lastBigInt !== 'bigint') lastBigInt = BigInt(Math.trunc(lastNum));
      for (let i = 0; i < futureCount; i++) {
        const idx = observedCount + i;
        if (futureRowsExist && idx < nAll) {
          futureTs.push(allTsRaw[idx]);
          lastNum = timestampNumber(allTsRaw[idx]);
          if (typeof allTsRaw[idx] === 'bigint') lastBigInt = allTsRaw[idx];
          else lastBigInt = BigInt(Math.trunc(lastNum));
        } else {
          if (useCalendar) {
            const t = addCalendarStep(lastNum, calendarRule, 1);
            futureTs.push(t);
            lastNum = Number(t);
            lastBigInt = BigInt(Math.trunc(lastNum));
          } else if (originalIsBigInt) {
            lastBigInt = lastBigInt + stepBigInt;
            futureTs.push(lastBigInt);
            lastNum = Number(lastBigInt);
          } else {
            lastNum = lastNum + step;
            futureTs.push(lastNum);
            lastBigInt = BigInt(Math.trunc(lastNum));
          }
        }
      }

      // observed exog matrix (row-major) + finite check
      const exogObsMatrix = [];
      for (let i = 0; i < observedCount; i++) {
        for (const col of exogColumns) {
          const arr = exogColArrays[col];
          const v = sampleNumber((arr || [])[i]);
          if (v === null || !Number.isFinite(v)) {
            throw nodeFailCode(context, ERROR_MISSING_FUTURE_EXOG, `missing observed exog value for ${col}`, { column: col, index: i });
          }
          exogObsMatrix.push(Number(v));
        }
      }

      // future exog matrix
      const futureFlat = [];
      if (exogColumns.length > 0) {
        for (let i = 0; i < futureCount; i++) {
          const idx = observedCount + i;
          if (futureRowsExist && idx < nAll) {
            for (const col of exogColumns) {
              const arr = exogColArrays[col];
              const v = sampleNumber((arr || [])[idx]);
              if (v === null || !Number.isFinite(v)) {
                throw nodeFailCode(context, ERROR_MISSING_FUTURE_EXOG, 'missing future exog value for ' + col, { column: col, index: idx });
              }
              futureFlat.push(Number(v));
            }
          } else {
            throw nodeFailCode(context, ERROR_MISSING_FUTURE_EXOG, 'future rows with exogenous values are required for exogenous forecasting', { index: idx });
          }
        }
      }

      // seriesColumns endog matrix for VAR
      let endogObs = null;
      let nEndo = 1;
      let targetIndex = 0;
      if (model.toLowerCase() === 'var' && seriesColumns.length > 0) {
        // build endog columns: target + seriesColumns
        const endoCols = [targetColumn, ...seriesColumns];
        nEndo = endoCols.length;
        targetIndex = 0;
        // for each column, get aligned array for this series
        const colArrays = {};
        for (const col of endoCols) {
          if (col === targetColumn) { colArrays[col] = entry.values; continue; }
          let arr = getColumnArray(entry, col);
          if (!Array.isArray(arr)) {
            let match = seriesList.find((s) => seriesKeyOf(s) === targetKey && (s?.metadata?.source_column === col));
            if (!match) match = seriesList.find((s) => s?.metadata?.source_column === col);
            if (match) arr = match.values;
          }
          if (!Array.isArray(arr)) throw nodeFailCode(context, ERROR_TARGET_COLUMN_MISSING, `series column "${col}" not found`, { column: col });
          colArrays[col] = arr;
        }
        endogObs = [];
        for (let i = 0; i < observedCount; i++) {
          for (const col of endoCols) {
            const v = sampleNumber((colArrays[col] || [])[i]);
            endogObs.push((v === null || !Number.isFinite(v)) ? 0 : Number(v));
            if (v === null || !Number.isFinite(v)) {
              // observed missing in endog -> error
              throw nodeFailCode(context, ERROR_INSUFFICIENT_HISTORY, `missing observed value for ${col}`, { column: col, index: i });
            }
          }
        }
      }

      // holdout
      let hTest = 0;
      if (evaluationEnabled) {
        if (holdoutCutoff != null) {
          hTest = observedTs.filter((t) => Number(t) >= Number(holdoutCutoff)).length;
        } else if (testHorizonParam != null) {
          hTest = Math.round(testHorizonParam);
        } else {
          hTest = Math.max(minTestRows, Math.round(observedVals.length * holdoutFraction));
        }
        if (horizonFinal > hTest) hTest = Math.max(hTest, Math.min(horizonFinal, observedVals.length - minTrainRows));
        if (hTest < minTestRows) hTest = minTestRows;
        if (observedVals.length - hTest < minTrainRows) hTest = observedVals.length - minTrainRows;
        if (hTest < 1) hTest = 0;
      }

      const warnings = [];
      const modelLower = model.toLowerCase();

      let holdoutMetrics = null;
      let residualsHoldout = [];
      let holdoutTestTs = [];
      let insufficientHoldout = false;

      if (evaluationEnabled) {
        if (hTest < minTestRows || observedVals.length - hTest < minTrainRows || hTest >= observedVals.length) {
          insufficientHoldout = true;
          warnings.push({ code: ERROR_INSUFFICIENT_HOLDOUT, message: 'insufficient rows for holdout evaluation' });
        } else {
          const trainTs = observedTs.slice(0, observedVals.length - hTest);
          const trainVals = observedVals.slice(0, observedVals.length - hTest);
          const trainExog = [];
          for (let i = 0; i < trainVals.length; i++) {
            for (let j = 0; j < exogColumns.length; j++) {
              trainExog.push(exogObsMatrix[i * exogColumns.length + j]);
            }
          }
          const testExog = [];
          for (let i = observedVals.length - hTest; i < observedVals.length; i++) {
            for (let j = 0; j < exogColumns.length; j++) {
              testExog.push(exogObsMatrix[i * exogColumns.length + j]);
            }
          }
          // endog train
          let trainEndog = null;
          if (endogObs) {
            trainEndog = [];
            const nCols = nEndo;
            for (let i = 0; i < trainVals.length; i++) {
              for (let c = 0; c < nCols; c++) {
                trainEndog.push(endogObs[i * nCols + c]);
              }
            }
          }
          try {
            const res = runForecast(trainTs, trainVals, trainExog, testExog, hTest, trainEndog, nEndo, targetIndex);
            const pred = res.forecasts || [];
            const actual = observedVals.slice(observedVals.length - hTest);
            holdoutTestTs = observedTsRaw.slice(observedVals.length - hTest);
            holdoutMetrics = computeMetrics(actual, pred);
            holdoutMetrics.aic = (res.aic == null ? null : res.aic);
            holdoutMetrics.bic = (res.bic == null ? null : res.bic);
            residualsHoldout = actual.map((a, i) => a - (pred[i] ?? 0));
          } catch (e) {
            insufficientHoldout = true;
            warnings.push({ code: ERROR_INSUFFICIENT_HOLDOUT, message: String(e?.message || e) });
          }
        }
      }

      if (evaluationEnabled && !insufficientHoldout && holdoutMetrics) {
        if (holdoutMetrics.mape === null) {
          warnings.push({ code: 'MAPE_UNDEFINED', message: 'MAPE is undefined for this holdout (zero actual values)' });
        }
        if (holdoutMetrics.smape === null) {
          warnings.push({ code: 'SMAPE_UNDEFINED', message: 'sMAPE is undefined for this holdout' });
        }
      }

      // final forecast
      const finalRes = runForecast(observedTs, observedVals, exogObsMatrix, futureFlat, horizonFinal, endogObs, nEndo, targetIndex);
      const forecastValues = finalRes.forecasts || [];
      const lower = finalRes.lower || null;
      const upper = finalRes.upper || null;

      if (!Array.isArray(lower) || !Array.isArray(upper)) {
        warnings.push({ code: 'NULL_INTERVAL_BOUNDS', message: 'forecast interval bounds are null for this model' });
      }

      // constant forecast diagnostics
      if (forecastValues.length > 0 && forecastValues.every((v) => v === forecastValues[0])) {
        if (modelLower.includes('ses') || modelLower === 'simple_exponential_smoothing') {
          warnings.push({ code: 'SES_FLAT_BY_DESIGN', message: 'SES constant forecast by design' });
        } else if (modelLower.includes('arima') || modelLower === 'sarima') {
          warnings.push({ code: 'ARIMA_FLAT_FORECAST', message: 'ARIMA flat forecast' });
        } else {
          warnings.push({ code: ERROR_CONSTANT_FORECAST, message: 'forecast values all equal' });
        }
      }

      // analysis
      const mean = observedVals.reduce((a, b) => a + b, 0) / observedVals.length;
      const variance = observedVals.reduce((a, b) => a + (b - mean) ** 2, 0) / observedVals.length;
      const std = Math.sqrt(variance);
      const lastVal = observedVals[observedVals.length - 1];
      const fMean = forecastValues.length ? forecastValues.reduce((a, b) => a + b, 0) / forecastValues.length : null;
      let slope = null;
      if (forecastValues.length >= 2) {
        const n = forecastValues.length;
        const xMean = (n - 1) / 2;
        const yMean = fMean;
        let num = 0, den = 0;
        for (let i = 0; i < n; i++) {
          num += (i - xMean) * (forecastValues[i] - yMean);
          den += (i - xMean) ** 2;
        }
        slope = den === 0 ? 0 : num / den;
      }

      const trainingMetrics = {
        mae: finalRes.mae ?? null,
        rmse: finalRes.rmse ?? null,
        mape: finalRes.mape ?? null,
        smape: null,
        bias: null,
        r2: null,
        aic: finalRes.aic ?? null,
        bic: finalRes.bic ?? null,
      };

      const finalMetrics = (evaluationEnabled && insufficientHoldout) ? {
        mae: null, rmse: null, mape: null, smape: null, bias: null, r2: null,
        aic: null, bic: null,
      } : (holdoutMetrics ? {
        mae: holdoutMetrics.mae,
        rmse: holdoutMetrics.rmse,
        mape: holdoutMetrics.mape,
        smape: holdoutMetrics.smape,
        bias: holdoutMetrics.bias,
        r2: holdoutMetrics.r2,
        aic: holdoutMetrics.aic,
        bic: holdoutMetrics.bic,
      } : trainingMetrics);

      const metricsObj = {
        key: targetKey,
        mae: finalMetrics.mae,
        rmse: finalMetrics.rmse,
        mape: finalMetrics.mape,
        smape: finalMetrics.smape,
        bias: finalMetrics.bias,
        r2: finalMetrics.r2,
        aic: finalMetrics.aic,
        bic: finalMetrics.bic,
        nTrain: observedVals.length,
        nTest: evaluationEnabled && !insufficientHoldout ? hTest : 0,
        nHorizon: horizonFinal,
      };

      if (showForecast) {
        forecastOutSeries.push({
          key: targetKey,
          timestamps_ms: futureTs,
          values: forecastValues,
          lower: lower,
          upper: upper,
        });
      }
      if (showResiduals) {
        residualsOutSeries.push({
          key: targetKey,
          timestamps_ms: residualsHoldout.length ? holdoutTestTs : [],
          values: residualsHoldout,
        });
      }
      if (showMetrics) {
        metricsOutSeries.push(metricsObj);
      }
      if (showAnalysis) {
        analysisOutSeries.push({
          key: targetKey,
          historyMean: mean,
          historyStd: std,
          lastValue: lastVal,
          forecastMean: fMean,
          trendSlope: slope,
          model: model,
          params: modelParams,
        });
      }

      // attach per-series warnings to global
      for (const w of warnings) warningsAll.push({ ...w, series: targetKey });
    } catch (e) {
      failedSeries.push({ key: targetKey, error: e });
      if (showMetrics) {
        metricsOutSeries.push({
          key: targetKey,
          mae: null, rmse: null, mape: null, smape: null, bias: null, r2: null,
          aic: null, bic: null, nTrain: null, nTest: null, nHorizon: null,
          error: { code: e?.code || 'MODEL_FAILED', message: String(e?.message || e) },
        });
      }
      warningsAll.push({ code: e?.code || ERROR_MODEL_FAILED, message: String(e?.message || e), series: targetKey });
    }
  }

  if (failedSeries.length > 0 && failedSeries.length === targetEntries.length) {
    // all failed: throw first
    throw failedSeries[0].error;
  }
  if (failedSeries.length > 0 && (forecastOutSeries.length > 0 || metricsOutSeries.length > 0)) {
    warningsAll.push({ code: ERROR_PARTIAL_OUTPUT, message: 'some series failed but others succeeded' });
  }

  // top-level metrics fields from first successful
  const firstMetric = metricsOutSeries.find((m) => m && m.nTrain != null) || metricsOutSeries[0] || null;

  const metricsPayload = showMetrics ? {
    kind: 'Metrics',
    mae: firstMetric ? firstMetric.mae : null,
    rmse: firstMetric ? firstMetric.rmse : null,
    mape: firstMetric ? firstMetric.mape : null,
    smape: firstMetric ? firstMetric.smape : null,
    bias: firstMetric ? firstMetric.bias : null,
    r2: firstMetric ? firstMetric.r2 : null,
    aic: firstMetric ? firstMetric.aic : null,
    bic: firstMetric ? firstMetric.bic : null,
    nTrain: firstMetric ? firstMetric.nTrain : null,
    nTest: firstMetric ? firstMetric.nTest : null,
    nHorizon: firstMetric ? firstMetric.nHorizon : null,
    series: metricsOutSeries,
    warnings: warningsAll,
  } : null;

  const forecastPayload = showForecast ? {
    kind: 'Forecast',
    horizon: firstMetric ? firstMetric.nHorizon : (forecastOutSeries[0]?.values?.length ?? 0),
    series: forecastOutSeries,
    metrics: { kind: 'Metrics', series: metricsOutSeries.map((m) => ({ key: m.key, mae: m.mae, rmse: m.rmse, mape: m.mape, smape: m.smape, bias: m.bias, r2: m.r2, aic: m.aic, bic: m.bic })) },
  } : null;

  const residualsPayload = showResiduals ? {
    kind: 'Residuals',
    series: residualsOutSeries,
  } : null;

  const analysisPayload = showAnalysis ? {
    kind: 'Analysis',
    series: analysisOutSeries,
  } : null;

  return {
    forecast: forecastPayload,
    residuals: residualsPayload,
    metrics: metricsPayload,
    analysis: analysisPayload,
  };
}



// ---------------------------------------------------------------------------
// Analysis / output nodes (ticket 11f74345)
// ---------------------------------------------------------------------------

function analyzeStatsNode(context) {
  const input = ensureSeriesSet(context.inputs.data ?? context.inputs.series ?? context.inputs.input, context);
  const params = context.params || {};
  const columnsParam = params.columns ?? 'all-numeric';
  const statsList = Array.isArray(params.stats) ? params.stats : ['mean','median','std','min','max','sum','count','missing','quantiles'];
  const quantiles = Array.isArray(params.quantiles) && params.quantiles.length ? params.quantiles : [0.25, 0.5, 0.75];
  for (const q of quantiles) {
    const n = typeof q === 'number' ? q : (typeof q === 'string' && q.trim() !== '' ? Number(q) : NaN);
    if (!Number.isFinite(n) || n < 0 || n > 1) {
      throw nodeFailCode(context, ERROR_STATS_UNSUPPORTED, `Invalid quantile: ${String(q)}`, { quantile: q });
    }
  }
  const perSeriesFlag = params.perSeries !== false;
  const groupBySeries = params.groupBySeries !== false;

  const supportedStats = new Set(['mean','median','std','min','max','sum','count','missing','quantiles']);
  for (const st of statsList) {
    if (!supportedStats.has(String(st))) {
      throw nodeFailCode(context, ERROR_STATS_UNSUPPORTED, `Unsupported statistic: ${String(st)}`, { stat: st });
    }
  }

  const summaryRows = [];
  const perSeries = [];

  const resolveColumnsForSeries = (s) => {
    const colName = s?.metadata?.source_column || 'value';
    let colsToAnalyze = [];
    if (columnsParam === 'all-numeric' || columnsParam === 'all' || columnsParam === null || columnsParam === undefined) {
      colsToAnalyze = [colName];
      if (s.date_features && typeof s.date_features === 'object') {
        for (const [fname, arr] of Object.entries(s.date_features)) {
          if (Array.isArray(arr)) colsToAnalyze.push(fname);
        }
      }
    } else if (Array.isArray(columnsParam)) {
      colsToAnalyze = columnsParam.map(String);
      for (const c of colsToAnalyze) {
        const exists = c === colName || c === 'value' || (s.date_features && Array.isArray(s.date_features[c]));
        if (!exists) {
          throw nodeFailCode(context, ERROR_STATS_UNSUPPORTED, `Unsupported/non-numeric column selection: ${c}`, { column: c });
        }
      }
      if (colsToAnalyze.length === 0) colsToAnalyze = [colName];
    } else if (typeof columnsParam === 'string') {
      const exists = columnsParam === colName || columnsParam === 'value' || (s.date_features && Array.isArray(s.date_features[columnsParam]));
      if (!exists) {
        throw nodeFailCode(context, ERROR_STATS_UNSUPPORTED, `Unsupported/non-numeric column selection: ${columnsParam}`, { column: columnsParam });
      }
      colsToAnalyze = [columnsParam];
    } else {
      throw nodeFailCode(context, ERROR_STATS_UNSUPPORTED, 'columns must be "all-numeric" or an array of column names', { columns: columnsParam });
    }
    return { colName, colsToAnalyze };
  };

  const getColumnValues = (s, col, colName) => {
    if (col === colName || col === 'value') return (s.values || []).slice();
    if (s.date_features && Array.isArray(s.date_features[col])) return s.date_features[col].slice();
    return [];
  };

  const computeForValues = (arr) => {
    const nums = arr.map(sampleNumber).filter((v) => v !== null && Number.isFinite(v));
    const missing = arr.length - nums.length;
    const compute = (name) => {
      if (nums.length === 0 && name !== 'sum' && name !== 'count' && name !== 'missing') return null;
      if (name === 'mean') return nums.reduce((a,b)=>a+b,0)/nums.length;
      if (name === 'median') {
        const sorted = nums.slice().sort((a,b)=>a-b);
        const mid = Math.floor(sorted.length/2);
        return sorted.length % 2 ? sorted[mid] : (sorted[mid-1]+sorted[mid])/2;
      }
      if (name === 'std') {
        const m = nums.reduce((a,b)=>a+b,0)/nums.length;
        return Math.sqrt(nums.reduce((a,b)=>a+(b-m)**2,0)/nums.length);
      }
      if (name === 'min') return Math.min(...nums);
      if (name === 'max') return Math.max(...nums);
      if (name === 'sum') return nums.reduce((a,b)=>a+b,0);
      if (name === 'count') return nums.length;
      if (name === 'missing') return missing;
      return null;
    };
    return { nums, compute };
  };

  const pushStatsRows = (seriesKey, col, arr) => {
    const { nums, compute } = computeForValues(arr);
    for (const st of statsList) {
      if (st === 'quantiles') {
        for (const q of quantiles) {
          const sorted = nums.slice().sort((a,b)=>a-b);
          let val = null;
          if (sorted.length) {
            const idx = (sorted.length - 1) * Number(q);
            const lo = Math.floor(idx);
            const hi = Math.ceil(idx);
            val = sorted[lo] + (sorted[hi]-sorted[lo])*(idx-lo);
          }
          summaryRows.push([seriesKey, col, `q${q}`, val]);
        }
      } else {
        summaryRows.push([seriesKey, col, st, compute(st)]);
      }
    }
  };

  if (groupBySeries) {
    for (const s of (input.series || [])) {
      const key = seriesKeyOf(s);
      const { colName, colsToAnalyze } = resolveColumnsForSeries(s);
      for (const col of colsToAnalyze) {
        pushStatsRows(key, col, getColumnValues(s, col, colName));
      }
    }
  } else {
    // Aggregate across all series: one row set per column labeled "all" (no per-series duplication).
    const aggregated = new Map(); // col -> values[]
    for (const s of (input.series || [])) {
      const { colName, colsToAnalyze } = resolveColumnsForSeries(s);
      for (const col of colsToAnalyze) {
        if (!aggregated.has(col)) aggregated.set(col, []);
        aggregated.get(col).push(...getColumnValues(s, col, colName));
      }
    }
    for (const [col, arr] of aggregated.entries()) {
      pushStatsRows('all', col, arr);
    }
  }

  for (const s of (input.series || [])) {
    const key = seriesKeyOf(s);
    const colName = s?.metadata?.source_column || 'value';
    if (perSeriesFlag) {
      const vals = (s.values || []).map(sampleNumber).filter((v) => v !== null && Number.isFinite(v));
      const mean = vals.length ? vals.reduce((a,b)=>a+b,0)/vals.length : null;
      const std = vals.length ? Math.sqrt(vals.reduce((a,b)=>a+(b-mean)**2,0)/vals.length) : null;
      let lastValue = null;
      const arr = s.values || [];
      for (let i = arr.length - 1; i >= 0; i--) {
        const v = sampleNumber(arr[i]);
        if (v !== null && Number.isFinite(v)) { lastValue = v; break; }
      }
      // simple linear trend slope over original index basis (missing values skipped, positions preserved)
      let trendSlope = null;
      {
        const pts = [];
        for (let i = 0; i < arr.length; i++) {
          const v = sampleNumber(arr[i]);
          if (v !== null && Number.isFinite(v)) pts.push({ x: i, y: v });
        }
        if (pts.length >= 2) {
          const n = pts.length;
          const meanX = pts.reduce((a, p) => a + p.x, 0) / n;
          const meanY = pts.reduce((a, p) => a + p.y, 0) / n;
          let num = 0;
          let den = 0;
          for (const p of pts) { num += (p.x - meanX) * (p.y - meanY); den += (p.x - meanX) * (p.x - meanX); }
          trendSlope = den === 0 ? 0 : num / den;
        }
      }
      perSeries.push({
        seriesKey: key,
        column: colName,
        history: { mean, std, lastValue },
        forecast: { mean: null },
        trend: { slope: trendSlope },
        model: null,
        params: {},
      });
    }
  }

  const summaryTable = tableFromRowsObjects(['seriesKey','column','stat','value'], summaryRows);
  const analysisPayload = {
    kind: 'Analysis',
    perSeries: perSeriesFlag ? perSeries : [],
    groupBySeries,
  };
  return { summary: summaryTable, analysis: analysisPayload };
}

function evaluateBacktestNode(context) {
  const params = context.params || {};
  const actualInput = context.inputs.actual ?? context.inputs.data ?? context.inputs.series;
  const predictedInput = context.inputs.predicted ?? null;
  if (actualInput === undefined || actualInput === null) {
    throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, 'Backtest requires an actual input dataset/series', {});
  }
  const actualColumn = params.actualColumn || null;
  const predictedColumn = params.predictedColumn || null;
  if (actualColumn && predictedColumn && String(actualColumn) === String(predictedColumn)) {
    throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, 'Actual and predicted columns must be different', { actualColumn, predictedColumn });
  }
  const metricsSel = Array.isArray(params.metrics) ? params.metrics.map((m) => String(m).toLowerCase()) : ['mae','rmse','mape','smape','bias','r2'];
  const evaluationRaw = params.evaluation ?? 'in_sample';
  const evaluation = String(evaluationRaw);
  if (evaluation !== 'holdout' && evaluation !== 'in_sample') {
    throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, `Unsupported evaluation mode: ${evaluation}`, { evaluation: evaluationRaw });
  }

  const resolveSeriesValues = (set, column, fallbackNames) => {
    const list = (set?.series || []);
    if (column) {
      const m = list.find((s) => seriesKeyOf(s) === column || (s?.metadata?.source_column === column));
      if (m) {
        return {
          values: (m.values || []).map(sampleNumber).map((v) => (v === null ? NaN : v)),
          ref: { kind: 'series', series: m, column: (m?.metadata?.source_column || seriesKeyOf(m) || 'value') },
        };
      }
      // allow selecting by "value" when single series
      if (column === 'value' && list.length === 1) {
        return {
          values: (list[0].values || []).map(sampleNumber).map((v) => (v === null ? NaN : v)),
          ref: { kind: 'series', series: list[0], column: 'value' },
        };
      }
      // allow selecting a date_feature column on a single series
      if (list.length === 1) {
        const s = list[0];
        const df = s?.date_features && typeof s.date_features === 'object' ? s.date_features : null;
        if (df && Object.prototype.hasOwnProperty.call(df, column)) {
          return {
            values: (df[column] || []).map(sampleNumber).map((v) => (v === null ? NaN : v)),
            ref: { kind: 'date_feature', series: s, column },
          };
        }
      }
      throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, `Column "${column}" not found`, { column });
    }
    for (const name of fallbackNames) {
      const m = list.find((s) => seriesKeyOf(s) === name);
      if (m) {
        return {
          values: (m.values || []).map(sampleNumber).map((v) => (v === null ? NaN : v)),
          ref: { kind: 'series', series: m, column: (m?.metadata?.source_column || seriesKeyOf(m) || 'value') },
        };
      }
    }
    return null;
  };

  const sameRef = (a, b) => {
    if (!a || !b) return false;
    if (a.kind !== b.kind) return false;
    if (a.series !== b.series) return false;
    return String(a.column) === String(b.column);
  };

  let actualResolved = null;
  let predictedResolved = null;

  if (predictedInput !== null && predictedInput !== undefined) {
    const actualSet = ensureSeriesSet(actualInput, context);
    const predictedSet = ensureSeriesSet(predictedInput, context);
    actualResolved = resolveSeriesValues(actualSet, actualColumn, ['actual','y','target','truth']);
    predictedResolved = resolveSeriesValues(predictedSet, predictedColumn, ['predicted','forecast','yhat','pred']);
    if (!actualResolved) {
      const s = actualSet.series?.[0];
      actualResolved = s ? { values: (s.values || []).map(sampleNumber).map((v)=>v===null?NaN:v), ref: { kind:'series', series:s, column:(s?.metadata?.source_column||'value') } } : null;
    }
    if (!predictedResolved) {
      const s = predictedSet.series?.[0];
      predictedResolved = s ? { values: (s.values || []).map(sampleNumber).map((v)=>v===null?NaN:v), ref: { kind:'series', series:s, column:(s?.metadata?.source_column||'value') } } : null;
    }
  } else {
    const set = ensureSeriesSet(actualInput, context);
    const list = set.series || [];
    const a = resolveSeriesValues(set, actualColumn, ['actual','y','target','truth']);
    const p = resolveSeriesValues(set, predictedColumn, ['predicted','forecast','yhat','pred']);
    if (a && p) {
      actualResolved = a; predictedResolved = p;
    } else if (list.length === 2) {
      const s0 = list[0];
      const s1 = list[1];
      const s0Resolved = { values: (s0.values || []).map(sampleNumber).map((v)=>v===null?NaN:v), ref: { kind:'series', series:s0, column:(s0?.metadata?.source_column||seriesKeyOf(s0)||'value') } };
      const s1Resolved = { values: (s1.values || []).map(sampleNumber).map((v)=>v===null?NaN:v), ref: { kind:'series', series:s1, column:(s1?.metadata?.source_column||seriesKeyOf(s1)||'value') } };
      if (actualColumn && !predictedColumn) {
        actualResolved = resolveSeriesValues(set, actualColumn, []);
        const actualSeries = actualResolved?.ref?.series;
        const predSeries = list.find((s) => s !== actualSeries) || s1;
        predictedResolved = { values: (predSeries.values || []).map(sampleNumber).map((v)=>v===null?NaN:v), ref: { kind:'series', series:predSeries, column:(predSeries?.metadata?.source_column||seriesKeyOf(predSeries)||'value') } };
      } else if (!actualColumn && predictedColumn) {
        predictedResolved = resolveSeriesValues(set, predictedColumn, []);
        const predSeries = predictedResolved?.ref?.series;
        const actSeries = list.find((s) => s !== predSeries) || s0;
        actualResolved = { values: (actSeries.values || []).map(sampleNumber).map((v)=>v===null?NaN:v), ref: { kind:'series', series:actSeries, column:(actSeries?.metadata?.source_column||seriesKeyOf(actSeries)||'value') } };
      } else {
        actualResolved = actualColumn ? resolveSeriesValues(set, actualColumn, []) : s0Resolved;
        predictedResolved = predictedColumn ? resolveSeriesValues(set, predictedColumn, []) : s1Resolved;
      }
    } else if (list.length === 1 && actualColumn && predictedColumn) {
      actualResolved = resolveSeriesValues(set, actualColumn, []);
      predictedResolved = resolveSeriesValues(set, predictedColumn, []);
    } else {
      throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, 'Backtest requires predicted input or a dataset containing both actual and predicted columns/series', {});
    }
  }

  if (!actualResolved || !predictedResolved) {
    throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, 'Backtest requires actual and predicted series', {});
  }
  if (sameRef(actualResolved.ref, predictedResolved.ref)) {
    throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, 'Actual and predicted columns must resolve to different series/columns', { actualColumn, predictedColumn });
  }
  const actualValues = actualResolved.values;
  const predictedValues = predictedResolved.values;
  if (actualValues.length !== predictedValues.length) {
    throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, `Actual/predicted length mismatch (${actualValues.length} vs ${predictedValues.length})`, { actual: actualValues.length, predicted: predictedValues.length });
  }

  const actual = actualValues;
  const predicted = predictedValues;
  const n = actual.length;
  const pairs = [];
  for (let i = 0; i < n; i++) {
    const a = actual[i]; const p = predicted[i];
    if (Number.isFinite(a) && Number.isFinite(p)) pairs.push({ a, p, i });
  }
  const m = pairs.length;
  const err = pairs.map((x) => x.a - x.p);
  const abs = err.map((e) => Math.abs(e));
  const mae = m ? abs.reduce((s,v)=>s+v,0)/m : null;
  const rmse = m ? Math.sqrt(err.reduce((s,e)=>s+e*e,0)/m) : null;
  const bias = m ? err.reduce((s,e)=>s+e,0)/m : null;
  const warnings = [];
  let mape = null;
  let smape = null;
  if (m) {
    const mapePairs = pairs.filter((x) => x.a !== 0);
    if (mapePairs.length !== pairs.length) {
      mape = null;
      warnings.push('MAPE undefined for zero actual values; returned null');
    } else {
      mape = (mapePairs.reduce((s,x)=>s+Math.abs((x.a-x.p)/x.a),0)/mapePairs.length) * 100;
    }
    const smapeDenZero = pairs.some((x) => (Math.abs(x.a)+Math.abs(x.p)) === 0);
    if (smapeDenZero) {
      smape = null;
      warnings.push('sMAPE undefined when |actual|+|predicted| is zero; returned null');
    } else {
      smape = (pairs.reduce((s,x)=>s + (Math.abs(x.a-x.p)/((Math.abs(x.a)+Math.abs(x.p))/2)),0)/pairs.length) * 100;
    }
  }
  let r2 = null;
  if (m) {
    const meanA = pairs.reduce((s,x)=>s+x.a,0)/m;
    const sst = pairs.reduce((s,x)=>s+(x.a-meanA)**2,0);
    const sse = err.reduce((s,e)=>s+e*e,0);
    r2 = sst === 0 ? (sse === 0 ? 1 : 0) : 1 - sse/sst;
  }

  const all = { mae, rmse, mape, smape, bias, r2 };
  const values = {};
  for (const name of metricsSel) {
    if (!(name in all)) {
      throw nodeFailCode(context, ERROR_BACKTEST_MISMATCH, `Unsupported metric: ${name}`, { metric: name });
    }
    values[name] = all[name];
  }

  const residualValues = actual.map((a, i) => {
    const p = predicted[i];
    return (Number.isFinite(a) && Number.isFinite(p)) ? (a - p) : null;
  });

  const metricsPayload = {
    kind: 'Metrics',
    values,
    warnings,
    evaluation,
    actualColumn,
    predictedColumn,
  };
  const residualsPayload = {
    kind: 'Residuals',
    values: residualValues,
    actual: actual.map((v)=>Number.isFinite(v)?v:null),
    predicted: predicted.map((v)=>Number.isFinite(v)?v:null),
  };
  return { metrics: metricsPayload, residuals: residualsPayload };
}

function decomposeNode(context) {
  const input = ensureSeriesSet(context.inputs.data ?? context.inputs.series ?? context.inputs.input, context);
  const params = context.params || {};
  const explicitTarget = params.targetColumn == null || params.targetColumn === '' ? null : String(params.targetColumn);
  const method = params.method || 'additive';
  const period = Number(params.period);
  const model = params.model || 'classical';
  if (method !== 'additive' && method !== 'multiplicative') {
    throw nodeFailCode(context, ERROR_DECOMPOSE_INVALID_PERIOD, `unsupported decomposition method "${method}"`, { method });
  }
  if (model !== 'classical' && model !== 'stl') {
    throw nodeFailCode(context, ERROR_DECOMPOSE_INVALID_PERIOD, `unsupported decomposition model "${model}"`, { model });
  }
  if (!Number.isFinite(period) || !Number.isInteger(period) || period < 2) {
    throw nodeFailCode(context, ERROR_DECOMPOSE_INVALID_PERIOD, 'invalid period', { period: params.period });
  }
  const out = cloneSeriesSet(input);
  for (const s of (out.series || [])) {
    const colName = s?.metadata?.source_column || 'value';
    const targetColumn = explicitTarget || colName || 'value';
    const hasDateFeature = !!(s.date_features && Object.prototype.hasOwnProperty.call(s.date_features, targetColumn));
    const matchesSource = colName === targetColumn;
    const matchesValueAlias = targetColumn === 'value' && Array.isArray(s.values);
    if (!matchesSource && !hasDateFeature && !matchesValueAlias) {
      throw nodeFailCode(context, ERROR_COLUMN_MISSING, `target column "${targetColumn}" not found in series`, { targetColumn, series: seriesKeyOf(s), available: [colName, ...Object.keys((s.date_features && typeof s.date_features === 'object') ? s.date_features : {})] });
    }
    const arr = (matchesSource || matchesValueAlias) ? (s.values || []).slice() : (s.date_features?.[targetColumn] || []).slice();
    const vals = arr.map(sampleNumber);
    const n = vals.length;
    if (period > Math.floor(n / 2)) {
      throw nodeFailCode(context, ERROR_DECOMPOSE_INVALID_PERIOD, 'period too large for series length', { period, n });
    }
    const trend = new Array(n).fill(null);
    const seasonal = new Array(n).fill(null);
    const residual = new Array(n).fill(null);

    if (model === 'stl') {
      const stlFn = core && typeof core.stl_decompose_series === 'function' ? core.stl_decompose_series : null;
      if (!stlFn) {
        throw nodeFailCode(context, ERROR_CODES.WASM_EXPORT_NOT_FOUND, 'STL decomposition requires the WASM export stl_decompose_series to be available');
      }
      const rawTs = Array.isArray(s.timestamps_ms) ? s.timestamps_ms : (Array.isArray(s.timestamps) ? s.timestamps : []);
      const sanitizedTs = Array.from({ length: n }, (_, i) => {
        const t = rawTs[i];
        if (t === null || t === undefined) return BigInt(i + 1);
        if (typeof t === 'bigint') return t;
        const num = Number(t);
        if (!Number.isFinite(num)) return BigInt(i + 1);
        try { return BigInt(Math.trunc(num)); } catch { return BigInt(i + 1); }
      });
      let tsArr = sanitizedTs;
      for (let i = 1; i < tsArr.length; i++) {
        if (!(tsArr[i] > tsArr[i - 1])) { tsArr = Array.from({ length: n }, (_, j) => BigInt(j + 1)); break; }
      }
      const ts = BigInt64Array.from(tsArr);
      const vs = Float64Array.from(vals.map((v) => (v === null || !Number.isFinite(v) ? Number.NaN : v)));
      // returns flat [seasonal(n), trend(n), resid(n)] (additive)
      const flat = Array.from(stlFn(ts, vs, period, 0, 0, 0, false, 2, 0), (x) => Number(x));
      const sea = flat.slice(0, n);
      const tr = flat.slice(n, 2 * n);
      const res = flat.slice(2 * n, 3 * n);
      if (method === 'multiplicative') {
        for (let i = 0; i < n; i++) {
          trend[i] = Number.isFinite(tr[i]) ? tr[i] : null;
          const sAdd = Number.isFinite(sea[i]) ? sea[i] : null;
          const tv = trend[i];
          const vv = vals[i];
          if (tv === null || sAdd === null || !Number.isFinite(tv) || tv === 0) {
            seasonal[i] = null;
            residual[i] = null;
          } else {
            const sMul = 1 + sAdd / tv;
            seasonal[i] = sMul;
            residual[i] = (vv !== null && Number.isFinite(vv) && (tv * sMul !== 0)) ? vv / (tv * sMul) : null;
          }
        }
      } else {
        for (let i = 0; i < n; i++) {
          trend[i] = Number.isFinite(tr[i]) ? tr[i] : null;
          seasonal[i] = Number.isFinite(sea[i]) ? sea[i] : null;
          residual[i] = Number.isFinite(res[i]) ? res[i] : null;
        }
      }
    } else {
      // classical decomposition: centered moving average trend (2xP for even period, P for odd period)
      if (period % 2 === 1) {
        const half = Math.floor(period / 2);
        for (let i = 0; i < n; i++) {
          const s0 = i - half;
          const e0 = i + half;
          if (s0 < 0 || e0 >= n) continue;
          let sum = 0, ok = true;
          for (let j = s0; j <= e0; j++) {
            const v = vals[j];
            if (v === null || !Number.isFinite(v)) { ok = false; break; }
            sum += v;
          }
          if (ok) trend[i] = sum / period;
        }
      } else {
        const half = period / 2;
        for (let i = 0; i < n; i++) {
          const s1 = i - half;
          const e1 = s1 + period - 1;
          const s2 = s1 + 1;
          const e2 = s2 + period - 1;
          if (s1 < 0 || e2 >= n) continue;
          let sum1 = 0, ok1 = true;
          for (let j = s1; j <= e1; j++) {
            const v = vals[j];
            if (v === null || !Number.isFinite(v)) { ok1 = false; break; }
            sum1 += v;
          }
          let sum2 = 0, ok2 = true;
          for (let j = s2; j <= e2; j++) {
            const v = vals[j];
            if (v === null || !Number.isFinite(v)) { ok2 = false; break; }
            sum2 += v;
          }
          if (ok1 && ok2) trend[i] = (sum1 / period + sum2 / period) / 2;
        }
      }
      // seasonal component: average by position modulo period
      const seasonAvg = new Array(period).fill(0);
      const seasonCount = new Array(period).fill(0);
      for (let i = 0; i < n; i++) {
        if (trend[i] === null) continue;
        const idx = i % period;
        const v = vals[i];
        if (v === null || !Number.isFinite(v)) continue;
        const detrended = method === 'multiplicative' ? (trend[i] !== 0 ? v / trend[i] : null) : (v - trend[i]);
        if (detrended === null || !Number.isFinite(detrended)) continue;
        seasonAvg[idx] += detrended;
        seasonCount[idx]++;
      }
      for (let k = 0; k < period; k++) {
        if (seasonCount[k] > 0) seasonAvg[k] /= seasonCount[k];
      }
      // normalize seasonal (additive: mean 0; multiplicative: mean 1)
      if (method === 'additive') {
        const m = seasonAvg.reduce((a,b)=>a+b,0)/period;
        for (let k=0;k<period;k++) seasonAvg[k] -= m;
      } else {
        const m = seasonAvg.reduce((a,b)=>a+b,0)/period;
        if (m !== 0) for (let k=0;k<period;k++) seasonAvg[k] /= m;
      }
      for (let i = 0; i < n; i++) {
        seasonal[i] = seasonAvg[i % period];
        const t = trend[i];
        const se = seasonal[i];
        const v = vals[i];
        if (t === null || se === null || v === null || !Number.isFinite(v)) { residual[i] = null; continue; }
        if (method === 'multiplicative') {
          residual[i] = (t * se !== 0) ? v / (t * se) : null;
        } else {
          residual[i] = v - t - se;
        }
      }
    }

    if (!s.date_features) s.date_features = {};
    s.date_features[`${targetColumn}_trend`] = trend.map(sampleJson);
    s.date_features[`${targetColumn}_seasonal`] = seasonal.map(sampleJson);
    s.date_features[`${targetColumn}_residual`] = residual.map(sampleJson);
  }
  return { data: out };
}

function anomalyNode(context) {
  const input = ensureSeriesSet(context.inputs.data ?? context.inputs.series ?? context.inputs.input, context);
  const params = context.params || {};
  const explicitTarget = params.targetColumn == null || params.targetColumn === '' ? null : String(params.targetColumn);
  const method = params.method || 'zscore';
  const threshold = Number(params.threshold ?? 3);
  if (!Number.isFinite(threshold) || threshold <= 0) {
    throw nodeFailCode(context, ERROR_ANOMALY_THRESHOLD_INVALID, 'threshold must be > 0', { threshold: params.threshold });
  }
  const windowRaw = params.window;
  const window = windowRaw === null || windowRaw === undefined || windowRaw === '' ? null : Number(windowRaw);
  if (window !== null && (!Number.isFinite(window) || !Number.isInteger(window) || window <= 0)) {
    throw nodeFailCode(context, ERROR_ANOMALY_THRESHOLD_INVALID, 'window must be a positive integer when provided', { window: params.window });
  }
  const out = cloneSeriesSet(input);
  for (const s of (out.series || [])) {
    const colName = s?.metadata?.source_column || 'value';
    const targetColumn = explicitTarget || colName || 'value';
    const hasDateFeature = !!(s.date_features && Object.prototype.hasOwnProperty.call(s.date_features, targetColumn));
    const matchesSource = colName === targetColumn;
    const matchesValueAlias = targetColumn === 'value' && Array.isArray(s.values);
    if (!matchesSource && !hasDateFeature && !matchesValueAlias) {
      throw nodeFailCode(context, ERROR_COLUMN_MISSING, `target column "${targetColumn}" not found in series`, { targetColumn, series: seriesKeyOf(s), available: [colName, ...Object.keys((s.date_features && typeof s.date_features === 'object') ? s.date_features : {})] });
    }
    const arr = (matchesSource || matchesValueAlias) ? (s.values || []).slice() : (s.date_features?.[targetColumn] || []).slice();
    const vals = arr.map(sampleNumber);
    const n = vals.length;
    const score = new Array(n).fill(null);
    const flag = new Array(n).fill(false);
    if (method === 'zscore') {
      const nums = vals.filter((v) => v !== null && Number.isFinite(v));
      const mean = nums.length ? nums.reduce((a,b)=>a+b,0)/nums.length : 0;
      const std = nums.length ? Math.sqrt(nums.reduce((a,b)=>a+(b-mean)**2,0)/nums.length) : 0;
      for (let i = 0; i < n; i++) {
        const v = vals[i];
        if (v === null || !Number.isFinite(v)) { score[i]=null; flag[i]=false; continue; }
        const z = std === 0 ? 0 : (v-mean)/std;
        score[i] = z;
        flag[i] = Math.abs(z) > threshold;
      }
    } else if (method === 'iqr') {
      const nums = vals.filter((v) => v !== null && Number.isFinite(v)).slice().sort((a,b)=>a-b);
      const q = (p) => { if (!nums.length) return 0; const idx=(nums.length-1)*p; const lo=Math.floor(idx), hi=Math.ceil(idx); return nums[lo]+(nums[hi]-nums[lo])*(idx-lo); };
      const q1 = q(0.25), q3 = q(0.75), iqr = q3-q1;
      const lower = q1 - threshold*iqr;
      const upper = q3 + threshold*iqr;
      for (let i = 0; i < n; i++) {
        const v = vals[i];
        if (v === null || !Number.isFinite(v)) { score[i]=null; flag[i]=false; continue; }
        score[i] = v < lower ? (lower-v) : (v > upper ? v-upper : 0);
        flag[i] = v < lower || v > upper;
      }
    } else if (method === 'rolling') {
      const w = window ?? 5;
      for (let i = 0; i < n; i++) {
        const start = Math.max(0, i - w + 1);
        const windowVals = [];
        for (let j = start; j <= i; j++) {
          const v = vals[j];
          if (v !== null && Number.isFinite(v)) windowVals.push(v);
        }
        const mean = windowVals.length ? windowVals.reduce((a,b)=>a+b,0)/windowVals.length : 0;
        const std = windowVals.length ? Math.sqrt(windowVals.reduce((a,b)=>a+(b-mean)**2,0)/windowVals.length) : 0;
        const v = vals[i];
        if (v === null || !Number.isFinite(v)) { score[i]=null; flag[i]=false; continue; }
        const z = std === 0 ? 0 : (v-mean)/std;
        score[i] = z;
        flag[i] = Math.abs(z) > threshold;
      }
    } else {
      throw nodeFailCode(context, ERROR_PARAMS_INVALID, `unsupported anomaly method "${method}"`, { method });
    }
    if (!s.date_features) s.date_features = {};
    s.date_features[`${targetColumn}_anomaly`] = flag.map((b) => (b ? 1 : 0));
    s.date_features[`${targetColumn}_anomaly_score`] = score.map(sampleJson);
  }
  return { data: out };
}

function chartNode(context) {
  const input = context.inputs.data ?? context.inputs.series ?? context.inputs.forecast ?? context.inputs.metrics ?? context.inputs.residuals;
  const params = context.params || {};
  const chartType = params.chartType || 'line';
  const xColumn = params.xColumn || 'time';
  const yColumns = Array.isArray(params.yColumns) ? params.yColumns.map(String) : [];
  const lowerColumn = params.lowerColumn ?? null;
  const upperColumn = params.upperColumn ?? null;
  const yScale = params.yScale || 'linear';
  const legend = params.legend !== false;

  // Determine available columns and build rows for validation.
  let available = [];
  let rows = [];
  const rec = (input && typeof input === 'object' && !Array.isArray(input)) ? input : null;
  if (rec && Array.isArray(rec.series)) {
    for (let si = 0; si < rec.series.length; si++) {
      const s = rec.series[si];
      const name = s?.metadata?.source_column || s?.metadata?.name || 'value';
      const sk = seriesKeyOf(s) || `series-${si}`;
      available.push('time', 'timestamp', 'value', 'series', name, sk);
      for (const k of ['lower', 'upper', 'fitted', 'actual']) {
        if (Array.isArray(s?.[k])) available.push(k);
      }
      if (s?.date_features && typeof s.date_features === 'object' && !Array.isArray(s.date_features)) {
        for (const k of Object.keys(s.date_features)) available.push(k);
      }
      const ts = s.timestamps_ms || s.timestamps || [];
      const vals = s.values || s.mean || [];
      const n = Math.max(ts.length, vals.length);
      for (let i = 0; i < n; i++) {
        const row = { time: ts[i], timestamp: ts[i], value: vals[i], series: sk };
        row[name] = vals[i];
        row[sk] = vals[i];
        if (Array.isArray(s.lower)) row.lower = s.lower[i];
        if (Array.isArray(s.upper)) row.upper = s.upper[i];
        if (Array.isArray(s.fitted)) row.fitted = s.fitted[i];
        if (Array.isArray(s.actual)) row.actual = s.actual[i];
        if (s?.date_features && typeof s.date_features === 'object' && !Array.isArray(s.date_features)) {
          for (const [k, arr] of Object.entries(s.date_features)) {
            if (Array.isArray(arr)) row[k] = arr[i];
          }
        }
        rows.push(row);
      }
    }
  } else if (rec && Array.isArray(rec.rows)) {
    rows = rec.rows;
    available = rows.length ? Object.keys(rows[0]) : [];
  } else if (rec && Array.isArray(rec.columns)) {
    const cols = rec.columns;
    available = cols.map((c) => c.name);
    const len = cols.reduce((m,c)=>Math.max(m,(c.values||[]).length),0);
    rows = Array.from({length:len}, (_,i)=>{ const r={}; for(const c of cols){ r[c.name]=c.values?.[i]; } return r; });
  } else if (rec && (rec.kind === 'Metrics' || (rec.values && typeof rec.values === 'object' && !Array.isArray(rec.values)))) {
    // Metrics-like payload
    const valuesObj = (rec.values && typeof rec.values === 'object' && !Array.isArray(rec.values)) ? rec.values : null;
    if (valuesObj) {
      // Rows are normalized to {name,value}; expose that schema for validation.
      available = ['name', 'value'];
      rows = Object.entries(valuesObj).map(([k, v]) => ({ name: k, value: v }));
      if (yColumns.length === 0) {
        const spec = { kind: 'Chart', chartType, xColumn: 'name', yColumns: ['value'], lowerColumn, upperColumn, yScale, legend, rows, data: input, sourceKind: rec.kind ?? 'Metrics' };
        return { chart: spec };
      }
    } else if (Array.isArray(rec.series)) {
      // Predict-style Metrics (per-series rows, no values map)
      rows = rec.series.map((m) => {
        if (!m || typeof m !== 'object' || Array.isArray(m)) return { value: m };
        const r = {};
        for (const [k, v] of Object.entries(m)) r[k] = (v && typeof v === 'object' && !Array.isArray(v)) ? JSON.stringify(v) : v;
        return r;
      });
      available = rows.length ? Object.keys(rows[0]) : [];
      if (yColumns.length === 0) {
        const preferred = ['mae','rmse','mape','smape','bias','r2'].filter((k) => available.includes(k));
        const y = preferred.length ? [preferred[0]] : available.filter((k) => k !== 'key' && k !== 'name').slice(0, 1);
        const x = available.includes('key') ? 'key' : (available.includes('name') ? 'name' : (xColumn || 'name'));
        const spec = { kind: 'Chart', chartType: chartType || 'bar', xColumn: x, yColumns: y.length ? y : ['value'], lowerColumn, upperColumn, yScale, legend, rows, data: input, sourceKind: rec.kind ?? 'Metrics' };
        return { chart: spec };
      }
    } else {
      // Fallback: scalar fields only
      const scalarEntries = Object.entries(rec).filter(([k, v]) => k !== 'kind' && k !== 'series' && k !== 'warnings' && (v === null || v === undefined || typeof v !== 'object'));
      available = ['name', 'value'];
      rows = scalarEntries.map(([k, v]) => ({ name: k, value: v }));
      if (yColumns.length === 0) {
        const spec = { kind: 'Chart', chartType, xColumn: 'name', yColumns: ['value'], lowerColumn, upperColumn, yScale, legend, rows, data: input, sourceKind: rec.kind ?? 'Metrics' };
        return { chart: spec };
      }
    }
  } else if (rec && Array.isArray(rec.mean)) {
    // Forecast-like flat payload
    const mean = rec.mean;
    const ts = Array.isArray(rec.timestamps) ? rec.timestamps : mean.map((_,i)=>i);
    available = ['time', 'mean'];
    if (Array.isArray(rec.fitted)) available.push('fitted');
    if (Array.isArray(rec.actual)) available.push('actual');
    if (Array.isArray(rec.lower)) available.push('lower');
    if (Array.isArray(rec.upper)) available.push('upper');
    rows = mean.map((v, i) => {
      const row = { time: ts[i], mean: v };
      if (Array.isArray(rec.fitted)) row.fitted = rec.fitted[i];
      if (Array.isArray(rec.actual)) row.actual = rec.actual[i];
      if (Array.isArray(rec.lower)) row.lower = rec.lower[i];
      if (Array.isArray(rec.upper)) row.upper = rec.upper[i];
      return row;
    });
  } else if (rec && Array.isArray(rec.values) && Array.isArray(rec.actual) && Array.isArray(rec.predicted)) {
    // Residuals-like payload
    available = ['index','residual','actual','predicted'];
    const n = Math.max(rec.values.length, rec.actual.length, rec.predicted.length);
    rows = Array.from({length:n}, (_,i)=>({ index:i, residual: rec.values[i], actual: rec.actual[i], predicted: rec.predicted[i] }));
  } else if (Array.isArray(input)) {
    rows = input;
    available = rows.length && typeof rows[0] === 'object' ? Object.keys(rows[0]) : [];
  } else if (rec) {
    rows = [rec];
    available = Object.keys(rec);
  }

  available = Array.from(new Set(available));
  const requestedCols = [...yColumns, ...(lowerColumn ? [lowerColumn] : []), ...(upperColumn ? [upperColumn] : [])];
  for (const col of requestedCols) {
    if (col === 'value' && available.includes('value')) continue;
    if (available.length > 0 && !available.includes(col)) {
      throw nodeFailCode(context, ERROR_CHART_COLUMN_MISSING, `chart column not found: ${col}`, { column: col, available });
    }
  }
  let resolvedXColumn = xColumn;
  if (available.length > 0 && !available.includes(resolvedXColumn)) {
    const timeAlias = (resolvedXColumn === 'time' && available.includes('timestamp')) || (resolvedXColumn === 'timestamp' && available.includes('time'));
    if (timeAlias) {
      // keep alias as requested
    } else if ((resolvedXColumn === 'time' || resolvedXColumn === 'timestamp') && available.includes('name') && available.includes('value')) {
      // Metrics rows are normalized to {name,value}; default x is not present.
      resolvedXColumn = 'name';
    } else if ((resolvedXColumn === 'time' || resolvedXColumn === 'timestamp') && available.includes('key')) {
      // Predict-style metrics rows keyed by series key.
      resolvedXColumn = 'key';
    } else {
      throw nodeFailCode(context, ERROR_CHART_COLUMN_MISSING, `chart x column not found: ${xColumn}`, { column: xColumn, available });
    }
  }

  const finalY = yColumns.length ? yColumns : (available.includes('value') ? ['value'] : available.filter((c)=>c!=='time'&&c!=='timestamp'&&c!=='name'&&c!=='index'&&c!=='series').slice(0,1));
  const spec = {
    kind: 'Chart',
    chartType,
    xColumn: resolvedXColumn,
    yColumns: finalY,
    lowerColumn,
    upperColumn,
    yScale,
    legend,
    rows,
    data: input,
  };
  return { chart: spec };
}

function downloadNode(context) {
  const params = context.params || {};
  const format = String(params.format || 'json').toLowerCase();
  if (!['csv','tsv','json'].includes(format)) {
    throw nodeFailCode(context, ERROR_DOWNLOAD_FORMAT_INVALID, `unsupported download format "${format}"`, { format });
  }
  const explicitLegacyName = (typeof params.filename === 'string' && params.filename.trim() !== '') ? params.filename : null;
  const canonicalName = (typeof params.fileName === 'string' && params.fileName.trim() !== '') ? params.fileName : null;
  // Prefer canonical fileName when explicitly set to a non-default value; otherwise honor legacy filename.
  const fileName = String(
    (canonicalName && canonicalName !== 'download') ? canonicalName
      : (explicitLegacyName || canonicalName || 'download')
  );
  const includeMetadata = params.includeMetadata !== false;
  const data = context.inputs.data ?? context.inputs.series ?? context.inputs.table ?? context.inputs.json ?? context.inputs.input;

  let content;
  let mime;
  const jsonSafe = (value) => {
    const ancestors = [];
    return JSON.parse(JSON.stringify(value, function (_k, v) {
      if (typeof v === 'bigint') {
        const n = Number(v);
        return Number.isSafeInteger(n) ? n : v.toString();
      }
      if (v && typeof v === 'object') {
        if (v instanceof BigInt64Array) return Array.from(v, (x) => { const n = Number(x); return Number.isSafeInteger(n) ? n : x.toString(); });
        if (v instanceof Float64Array || v instanceof Uint32Array || v instanceof Int32Array || v instanceof Uint8Array) return Array.from(v);
        // Cycle-safe: detect true circular references without breaking shared refs.
        while (ancestors.length > 0 && ancestors[ancestors.length - 1] !== this) ancestors.pop();
        if (ancestors.includes(v)) return '[Circular]';
        ancestors.push(v);
      }
      if (typeof v === 'number' && !Number.isFinite(v)) return null;
      return v;
    }));
  };
  const stripMetadataDeep = (value, seen = new WeakSet()) => {
    if (Array.isArray(value)) return value.map((v) => stripMetadataDeep(v, seen));
    if (!value || typeof value !== 'object') return value;
    if (value instanceof BigInt64Array || value instanceof Float64Array || value instanceof Uint32Array || value instanceof Int32Array || value instanceof Uint8Array) return value;
    if (seen.has(value)) return '[Circular]';
    seen.add(value);
    const out = {};
    for (const [k, v] of Object.entries(value)) {
      if (k === 'metadata' || k === 'meta') continue;
      out[k] = stripMetadataDeep(v, seen);
    }
    seen.delete(value);
    return out;
  };

  if (format === 'json') {
    let payload;
    if (includeMetadata) {
      payload = data;
    } else if (data && typeof data === 'object' && Array.isArray(data.rows)) {
      payload = data.rows.map((r) => {
        if (!r || typeof r !== 'object' || Array.isArray(r)) return r;
        const out = {};
        for (const [k, v] of Object.entries(r)) { if (k !== 'metadata' && k !== 'meta') out[k] = v; }
        return out;
      });
    } else {
      payload = stripMetadataDeep(data);
    }
    content = JSON.stringify(jsonSafe(payload ?? null), null, 2);
    mime = 'application/json';
  } else {
    const delim = format === 'tsv' ? '\t' : ',';
    const stripRowMeta = (r) => {
      if (includeMetadata || !r || typeof r !== 'object' || Array.isArray(r)) return r;
      const out = {};
      for (const [k, v] of Object.entries(r)) { if (k !== 'metadata' && k !== 'meta') out[k] = v; }
      return out;
    };
    const isPlainObject = (v) => v && typeof v === 'object' && !Array.isArray(v);
    const flattenSeriesList = (seriesList) => {
      const outRows = [];
      const dateFeatureKeys = [];
      const seen = new Set();
      const pointKeys = ['value', 'mean', 'lower', 'upper', 'fitted', 'actual', 'residual', 'forecast'];
      for (const s of seriesList) {
        const df = s?.date_features && typeof s.date_features === 'object' && !Array.isArray(s.date_features) ? s.date_features : null;
        if (!df) continue;
        for (const k of Object.keys(df)) { if (!seen.has(k)) { seen.add(k); dateFeatureKeys.push(k); } }
      }
      for (let si = 0; si < seriesList.length; si++) {
        const s = seriesList[si] || {};
        const ts = Array.isArray(s.timestamps_ms) ? s.timestamps_ms : (Array.isArray(s.timestamps) ? s.timestamps : []);
        const df = s?.date_features && typeof s.date_features === 'object' && !Array.isArray(s.date_features) ? s.date_features : null;
        let n = ts.length;
        for (const k of pointKeys) if (Array.isArray(s[k])) n = Math.max(n, s[k].length);
        for (const k of dateFeatureKeys) if (Array.isArray(df?.[k])) n = Math.max(n, df[k].length);
        const sid = seriesKeyOf(s)
          || (typeof s?.name === 'string' && s.name)
          || (typeof s?.metadata?.series_key === 'string' && s.metadata.series_key)
          || (typeof s?.metadata?.source_column === 'string' && s.metadata.source_column)
          || (typeof s?.metadata?.id === 'string' && s.metadata.id)
          || `series-${si}`;
        for (let i = 0; i < n; i++) {
          const row = { timestamp: ts[i] };
          if (includeMetadata) row.series_id = sid;
          for (const k of pointKeys) {
            if (Array.isArray(s[k])) row[k] = s[k][i];
          }
          if (!('value' in row) && Array.isArray(s.values)) row.value = s.values[i];
          for (const k of dateFeatureKeys) {
            row[k] = Array.isArray(df?.[k]) ? df[k][i] : undefined;
          }
          outRows.push(row);
        }
      }
      return outRows;
    };
    let rows = [];
    if (isPlainObject(data) && Array.isArray(data.rows)) {
      rows = data.rows.map(stripRowMeta);
    } else if (isPlainObject(data) && Array.isArray(data.columns) && (data.kind === 'Table' || !data.series)) {
      const cols = data.columns;
      const len = cols.reduce((m,c)=>Math.max(m,(Array.isArray(c?.values)?c.values.length:0)),0);
      for (let i=0;i<len;i++){ const row={}; for(const c of cols){ row[c.name]=c.values?.[i]; } rows.push(row); }
    } else if (isPlainObject(data) && data.kind === 'Metrics' && Array.isArray(data.series)) {
      // Predict-style Metrics: one row per series (top-level scalars are per-series in series[]).
      rows = data.series.map((m) => {
        if (!m || typeof m !== 'object' || Array.isArray(m)) return { value: m };
        const r = {};
        for (const [k, v] of Object.entries(m)) {
          if (!includeMetadata && (k === 'metadata' || k === 'meta')) continue;
          r[k] = (v && typeof v === 'object' && !Array.isArray(v) && !(v instanceof Date)) ? JSON.stringify(jsonSafe(v)) : (Array.isArray(v) ? JSON.stringify(jsonSafe(v)) : v);
        }
        return r;
      });
    } else if (isPlainObject(data) && Array.isArray(data.series)) {
      rows = flattenSeriesList(data.series);
    } else if (isPlainObject(data) && Array.isArray(data.mean)) {
      const mean = data.mean;
      const ts = Array.isArray(data.timestamps) ? data.timestamps : mean.map((_,i)=>i);
      const n = Math.max(mean.length, ts.length,
        Array.isArray(data.lower) ? data.lower.length : 0,
        Array.isArray(data.upper) ? data.upper.length : 0,
        Array.isArray(data.fitted) ? data.fitted.length : 0,
        Array.isArray(data.actual) ? data.actual.length : 0);
      for (let i = 0; i < n; i++) {
        const row = { time: ts[i], mean: mean[i] };
        if (Array.isArray(data.lower)) row.lower = data.lower[i];
        if (Array.isArray(data.upper)) row.upper = data.upper[i];
        if (Array.isArray(data.fitted)) row.fitted = data.fitted[i];
        if (Array.isArray(data.actual)) row.actual = data.actual[i];
        rows.push(row);
      }
    } else if (isPlainObject(data) && Array.isArray(data.values) && Array.isArray(data.actual) && Array.isArray(data.predicted)) {
      const n = Math.max(data.values.length, data.actual.length, data.predicted.length);
      for (let i = 0; i < n; i++) rows.push({ index: i, actual: data.actual[i], predicted: data.predicted[i], residual: data.values[i] });
    } else if (isPlainObject(data) && (data.kind === 'Metrics' || (isPlainObject(data.values) && !Array.isArray(data.series) && !Array.isArray(data.rows) && !Array.isArray(data.mean) && !Array.isArray(data.columns)))) {
      const values = isPlainObject(data.values) ? data.values : Object.fromEntries(Object.entries(data).filter(([k]) => k !== 'kind'));
      for (const [name, value] of Object.entries(values)) rows.push({ name, value });
      if (rows.length === 0 && isPlainObject(data.values)) for (const [name, value] of Object.entries(data.values)) rows.push({ name, value });
    } else if (isPlainObject(data) && data.kind === 'Analysis') {
      const per = Array.isArray(data.perSeries) ? data.perSeries : [];
      for (const item of per) {
        if (!isPlainObject(item)) continue;
        const base = { seriesKey: item.seriesKey ?? null };
        const stats = isPlainObject(item.stats) ? item.stats : null;
        if (stats) {
          for (const [k, v] of Object.entries(stats)) rows.push({ ...base, field: k, value: (v && typeof v === 'object') ? JSON.stringify(jsonSafe(v)) : v });
        } else {
          rows.push({ ...base, ...stripRowMeta(item) });
        }
      }
      if (rows.length === 0) rows.push({ kind: 'Analysis', groupBySeries: data.groupBySeries ?? null, seriesCount: per.length });
    } else if (isPlainObject(data) && data.kind === 'Chart' && Array.isArray(data.rows)) {
      rows = data.rows.map(stripRowMeta);
    } else if (Array.isArray(data)) {
      rows = data.map(stripRowMeta);
    } else if (isPlainObject(data) && Array.isArray(data.columns)) {
      const cols = data.columns;
      const len = cols.reduce((m,c)=>Math.max(m,(Array.isArray(c?.values)?c.values.length:0)),0);
      for (let i=0;i<len;i++){ const row={}; for(const c of cols){ row[c.name]=c.values?.[i]; } rows.push(row); }
    } else if (isPlainObject(data)) {
      const entries = Object.entries(includeMetadata ? data : stripRowMeta(data));
      const scalarOnly = entries.every(([,v]) => v === null || v === undefined || (typeof v !== 'object'));
      if (scalarOnly) {
        rows = [Object.fromEntries(entries)];
      } else {
        rows = entries.map(([key, value]) => ({ key, value: (value && typeof value === 'object') ? JSON.stringify(jsonSafe(value)) : value }));
      }
    } else {
      rows = [{ value: data }];
    }
    const headers = rows.length ? Array.from(rows.reduce((set, r) => { if (r && typeof r === 'object' && !Array.isArray(r)) for (const k of Object.keys(r)) set.add(k); return set; }, new Set())) : [];
    const escape = (v) => {
      if (v && typeof v === 'object' && !(v instanceof Date)) {
        const str = JSON.stringify(jsonSafe(v));
        return (str.includes(delim) || str.includes('"') || str.includes('\n')) ? `"${str.replace(/"/g,'""')}"` : str;
      }
      const str = v === null || v === undefined ? '' : String(v);
      return (str.includes(delim) || str.includes('"') || str.includes('\n')) ? `"${str.replace(/"/g,'""')}"` : str;
    };
    content = [headers.join(delim), ...rows.map((r)=>headers.map((h)=>escape((r || {})[h])).join(delim))].join('\n');
    mime = format === 'tsv' ? 'text/tab-separated-values' : 'text/csv';
  }

  const download = { kind: 'Download', format, fileName, mime, content, includeMetadata };
  // CLI writes the sink payload automatically; browser triggers explicit download via UI.
  context.sink?.(download);
  return { download };
}

function assertNode(context) {
  const input = context.inputs.data ?? context.inputs.input ?? context.inputs.series ?? context.inputs.value;
  const params = context.params || {};
  let assertions = [];
  if (params.assertions === undefined || params.assertions === null) {
    assertions = [];
  } else if (!Array.isArray(params.assertions)) {
    throw nodeFailCode(context, ERROR_ASSERTION_FAILED, 'assertions must be an array', { assertions: params.assertions });
  } else {
    assertions = params.assertions;
  }
  for (const a of assertions) {
    if (!a || typeof a !== 'object' || Array.isArray(a)) {
      throw nodeFailCode(context, ERROR_ASSERTION_FAILED, 'each assertion must be an object', { assertion: a });
    }
  }
  const logLevel = String(params.logLevel || 'info');

  const getColumnValues = (col) => {
    const vals = [];
    if (input && Array.isArray(input.series)) {
      for (const s of input.series) {
        const sourceCol = s?.metadata?.source_column;
        const sk = seriesKeyOf(s);
        const valueMatched =
          sourceCol === col ||
          col === 'value' ||
          col === 'values' ||
          sk === col;
        if (valueMatched) {
          vals.push(...(s.values || []));
        } else if (s?.date_features && Array.isArray(s.date_features[col])) {
          vals.push(...s.date_features[col]);
        }
      }
    } else if (input && Array.isArray(input.columns)) {
      const c = input.columns.find((x) => x?.name === col);
      if (c && Array.isArray(c.values)) vals.push(...c.values);
    } else if (input && Array.isArray(input.rows)) {
      for (const row of input.rows) {
        if (row && Object.prototype.hasOwnProperty.call(row, col)) vals.push(row[col]);
      }
    } else if (input && typeof input === 'object' && input !== null && Object.prototype.hasOwnProperty.call(input, col)) {
      const v = input[col];
      if (Array.isArray(v)) vals.push(...v); else vals.push(v);
    }
    return vals;
  };

  const failures = [];
  for (const a of assertions) {
    if (!a || typeof a !== 'object') {
      throw nodeFailCode(context, ERROR_ASSERTION_FAILED, 'each assertion must be an object', { assertion: a });
    }
    const col = String(a.column ?? '');
    const op = String(a.operator ?? '');
    const value = a.value;
    const vals = getColumnValues(col);
    if (vals.length === 0) {
      failures.push(`Assertion failed: column "${col}" not found or empty for operator ${op}`);
      continue;
    }
    const checkOne = (v) => {
      switch (op) {
        case 'notNull': return v !== null && v !== undefined && !(typeof v === 'number' && Number.isNaN(v));
        case 'min': return typeof v === 'number' && Number.isFinite(v) && Number.isFinite(Number(value)) && v >= Number(value);
        case 'max': return typeof v === 'number' && Number.isFinite(v) && Number.isFinite(Number(value)) && v <= Number(value);
        case 'equals': return v === value || String(v) === String(value);
        default:
          throw nodeFailCode(context, ERROR_ASSERTION_FAILED, `Unsupported assertion operator: ${op}`, { operator: op });
      }
    };
    for (let i = 0; i < vals.length; i++) {
      if (!checkOne(vals[i])) {
        failures.push(`Assertion failed: ${col}[${i}] ${op} ${value !== undefined ? String(value) : ''} (got ${String(vals[i])})`);
        break;
      }
    }
  }

  const passed = failures.length === 0;
  const status = { kind: 'AssertStatus', passed, ok: passed, failures, assertionCount: assertions.length, logLevel };
  if (!passed) {
    throw nodeFailCode(context, ERROR_ASSERTION_FAILED, failures[0] || 'Assertion failed', { failures });
  }
  return { status, data: input };
}

const EXECUTORS = {
  'input.timeseries': inputTimeseries,
  'input.dataset': inputDataset,
  'input.raw': inputRaw,
  'transform.difference': difference,
  'transform.rolling_mean': rollingMean,
  'transform.sort': sortSeries,
  'model.ar': modelAr,
  'model.predict': predictNode,
  'predict': predictNode,
  'forecast.ar': forecastAr,
  'evaluate.mae': evaluateMae,
  'metrics.summary': metricsSummary,
  'convert.dataset_to_table': datasetToTableNode,
  'convert.timeseries_to_table': timeseriesToTable,
  'convert.table_to_json': tableToJson,
  'output.table': (context) => sink(context, 'table'),
  'output.dataset': (context) => sink(context, 'dataset'),
  'output.download': downloadNode,
  'meta.constant': constant,
  'meta.series_key': seriesKey,

  // Core data/date/cleaning/feature nodes
  'input.table': inputTable,
  'transform.add_dates': addDates,
  'clean.remove_nans': removeNans,
  'feature.select': featureSelect,
  'transform.select_rename_role': selectRenameRole,
  'transform.sort_dedupe': sortDedupe,
  'transform.filter_rows': filterRows,
  'transform.resample': resampleNode,
  'transform.normalize': normalizeNode,
  'transform.rolling_lag': rollingLagNode,

  // Structural nodes
  'transform.split_columns': splitColumnsNode,
  'transform.group_by_key': groupByKeyNode,
  'transform.temporal_split': temporalSplitNode,
  'transform.merge': mergeNode,

  // Analysis / output nodes (ticket 11f74345)
  'analyze.stats': analyzeStatsNode,
  'analyze': analyzeStatsNode,
  'stats.analyze': analyzeStatsNode,
  'analysis.stats': analyzeStatsNode,
  'evaluate.backtest': evaluateBacktestNode,
  'backtest': evaluateBacktestNode,
  'evaluate': evaluateBacktestNode,
  'transform.decompose': decomposeNode,
  'decompose': decomposeNode,
  'transform.anomaly': anomalyNode,
  'anomaly': anomalyNode,
  'anomaly.detect': anomalyNode,
  'output.chart': chartNode,
  'chart': chartNode,
  'download': downloadNode,
  'meta.assert': assertNode,
  'assert': assertNode,
  'validate': assertNode,
  'log': assertNode,
  'assert.validate': assertNode,
  'assert.validate.log': assertNode,
};

for (const [name, executor] of Object.entries(EXECUTORS)) {
  registerExecutor(name, 1, executor);
}
sealCuratedExecutors();

/** The built-in executor map (informational; the registry is authoritative). */
export const BUILTIN_EXECUTORS = EXECUTORS;
