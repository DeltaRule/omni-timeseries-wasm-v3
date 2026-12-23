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
  tableToJsonRows,
} from '../dataset.js';
import { ERROR_CODES, WorkflowError } from '../errors.js';
import { decodeUtf8, parseJsonText } from '../json.js';
import { registerExecutor, sealCuratedExecutors } from '../registry.js';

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

function checkSeries(series, context, { requireOrder = true } = {}) {
  for (const item of series) {
    if (!Array.isArray(item.timestamps_ms) || !Array.isArray(item.values)) {
      throw nodeFailed(context, 'series payload needs timestamps_ms and values arrays');
    }
    if (item.timestamps_ms.length !== item.values.length) {
      throw nodeFailed(context, 'timestamps and values must have equal length');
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
function normalizedInput(context) {
  const source = resolveInput(context);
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
  const dataset = normalizedInput(context);
  if (dataset.series.length === 0) throw nodeFailed(context, 'input contains no series');
  return { series: { kind: 'TimeSeriesSet', series: dataset.series } };
}

function inputDataset(context) {
  const dataset = normalizedInput(context);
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

const EXECUTORS = {
  'input.timeseries': inputTimeseries,
  'input.dataset': inputDataset,
  'input.raw': inputRaw,
  'transform.difference': difference,
  'transform.rolling_mean': rollingMean,
  'transform.sort': sortSeries,
  'model.ar': modelAr,
  'forecast.ar': forecastAr,
  'evaluate.mae': evaluateMae,
  'metrics.summary': metricsSummary,
  'convert.dataset_to_table': datasetToTableNode,
  'convert.timeseries_to_table': timeseriesToTable,
  'convert.table_to_json': tableToJson,
  'output.table': (context) => sink(context, 'table'),
  'output.dataset': (context) => sink(context, 'dataset'),
  'output.download': (context) => sink(context, 'json'),
  'meta.constant': constant,
  'meta.series_key': seriesKey,
};

for (const [name, executor] of Object.entries(EXECUTORS)) {
  registerExecutor(name, 1, executor);
}
sealCuratedExecutors();

/** The built-in executor map (informational; the registry is authoritative). */
export const BUILTIN_EXECUTORS = EXECUTORS;
