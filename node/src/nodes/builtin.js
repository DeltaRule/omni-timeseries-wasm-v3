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
  if (raw === null || raw === undefined || raw === '') {
    throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `missing timestamp at line ${line}`, { line, column: columnName });
  }
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    // heuristic: seconds vs ms
    if (timeFormat === 'epoch_s') return Math.round(raw * 1000);
    if (timeFormat === 'epoch_ms') return Math.round(raw);
    // auto: treat big values as ms
    return Math.abs(raw) >= 1e12 ? Math.round(raw) : (Math.abs(raw) >= 1e9 ? Math.round(raw * 1000) : Math.round(raw));
  }
  if (typeof raw === 'bigint') {
    const n = Number(raw);
    if (timeFormat === 'epoch_s') return Math.round(n * 1000);
    return Math.round(n);
  }
  const s = String(raw).trim();
  if (s === '') throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `missing timestamp at line ${line}`, { line, column: columnName });
  if (timeFormat === 'epoch_s' || timeFormat === 'epoch_ms') {
    const n = Number(s);
    if (!Number.isFinite(n)) throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `invalid numeric timestamp "${s}" at line ${line}`, { line, column: columnName, value: s });
    return timeFormat === 'epoch_s' ? Math.round(n * 1000) : Math.round(n);
  }
  // ISO / auto
  // Accept plain date YYYY-MM-DD as UTC midnight
  let iso = s;
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) iso = s + 'T00:00:00Z';
  else if (/^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?$/.test(s) && !/[zZ]|[+-]\d{2}:?\d{2}$/.test(s)) {
    iso = s.replace(' ', 'T') + 'Z';
  } else if (/^\d{4}-\d{2}-\d{2}[ T]/.test(s) && !/[zZ]|[+-]\d{2}:?\d{2}$/.test(s)) {
    iso = s.replace(' ', 'T') + 'Z';
  }
  const t = Date.parse(iso);
  if (Number.isFinite(t)) return t;
  // fallback: try numeric
  const n = Number(s);
  if (Number.isFinite(n)) {
    if (timeFormat === 'epoch_s') return Math.round(n * 1000);
    if (timeFormat === 'epoch_ms') return Math.round(n);
    return Math.abs(n) >= 1e12 ? Math.round(n) : (Math.abs(n) >= 1e9 ? Math.round(n * 1000) : Math.round(n));
  }
  throw nodeFailCode(context, ERROR_INVALID_TIMESTAMP, `invalid timestamp "${s}" at line ${line}`, { line, column: columnName, value: s });
}

function parseDelimitedText(text, delimiter) {
  // simple CSV/TSV parser with quotes
  const rows = [];
  let i = 0;
  let field = '';
  let row = [];
  let inQuotes = false;
  while (i < text.length) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i += 2; continue; }
        inQuotes = false; i++; continue;
      }
      field += ch; i++; continue;
    }
    if (ch === '"') { inQuotes = true; i++; continue; }
    if (ch === delimiter) { row.push(field); field = ''; i++; continue; }
    if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      // skip entirely empty trailing line
      if (!(row.length === 1 && row[0] === '' && i >= text.length - 1)) rows.push(row);
      row = []; i++; continue;
    }
    field += ch; i++;
  }
  // last field
  if (field !== '' || row.length > 0) { row.push(field); rows.push(row); }
  // remove a single trailing empty row
  if (rows.length > 0) {
    const last = rows[rows.length - 1];
    if (last.length === 1 && last[0] === '') rows.pop();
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

function normalizeMissing(raw, missingMarkers) {
  const s = raw === null || raw === undefined ? '' : String(raw).trim();
  if (missingMarkers.includes(s)) {
    if (s.toLowerCase() === 'nan') return 'NaN'; // explicit NaN marker becomes valid NaN
    return null;
  }
  // common NaN literal
  if (s === 'NaN') {
    return missingMarkers.includes('NaN') ? 'NaN' : 'NaN';
  }
  return s;
}

function coerceCellValue(raw, missingMarkers) {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') {
    if (Number.isNaN(raw)) return missingMarkers.includes('NaN') ? 'NaN' : 'NaN';
    if (!Number.isFinite(raw)) return null;
    return raw;
  }
  if (typeof raw === 'string') {
    const v = normalizeMissing(raw, missingMarkers);
    if (v === null || v === 'NaN') return v;
    if (v === '') return missingMarkers.includes('') ? null : '';
    const n = Number(v);
    if (Number.isFinite(n) && v.trim() !== '') return n;
    return v;
  }
  if (typeof raw === 'boolean') return raw ? 1 : 0;
  return raw;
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
    // build a wide-ish table: time + value columns per series? Better: long form
    const cols = { time: [], series_id: [], value: [] };
    const extra = new Map();
    for (const s of value.series) {
      const key = seriesKeyOf(s) || 'series=0';
      const meta = s.metadata || {};
      for (let i = 0; i < (s.timestamps_ms || []).length; i++) {
        cols.time.push(s.timestamps_ms[i]);
        cols.series_id.push(key);
        cols.value.push(s.values[i]);
        // include metadata labels as columns? no, keep simple
      }
    }
    return tableFromRowsObjects(['time', 'series_id', 'value'], cols.time.map((t, i) => [t, cols.series_id[i], cols.value[i]]));
  }
  return null;
}

function tableToSeriesSet(table, context) {
  // Convert a table with time/value/series columns into TimeSeriesSet payload
  const cols = table.columns || [];
  const byName = new Map(cols.map(c => [c.name, c]));
  // find time column
  const timeCol = byName.get('time') || byName.get('timestamp') || byName.get('timestamps_ms') || cols.find(c => c.type === 'Int64' && /time|date/i.test(c.name));
  const seriesCol = byName.get('series_id') || byName.get('series') || byName.get('key');
  const valueCol = byName.get('value') || cols.find(c => c.type === 'Float64' && c.name !== (timeCol||{}).name);
  if (!timeCol) {
    // try to use first column as time
    // but better error
    // If no time, synthesize index-based timestamps? No.
    // Return a single series using row index as time if possible
  }
  const n = table.row_count ?? (cols[0]?.values?.length ?? 0);
  const groups = new Map();
  for (let i = 0; i < n; i++) {
    const key = seriesCol ? String(seriesCol.values[i] ?? 'series=0') : 'series=0';
    if (!groups.has(key)) groups.set(key, { timestamps_ms: [], values: [] });
    const g = groups.get(key);
    const t = timeCol ? timeCol.values[i] : i;
    g.timestamps_ms.push(typeof t === 'bigint' ? Number(t) : (typeof t === 'number' ? t : Number(t)));
    const v = valueCol ? valueCol.values[i] : (cols.find(c => c !== timeCol && c !== seriesCol)?.values[i] ?? null);
    g.values.push(v === undefined ? null : v);
  }
  const series = [];
  for (const [key, g] of groups) {
    series.push({
      metadata: { key: key.includes('=') ? key.split('|').map(p => { const idx=p.indexOf('='); return idx>=0?[p.slice(0,idx), p.slice(idx+1)]:['series',p]; }) : [['series', key]], unit: null, timezone: null, frequency: null, source_column: valueCol?.name ?? null, labels: {} },
      timestamps_ms: g.timestamps_ms,
      values: g.values,
    });
  }
  return { kind: 'TimeSeriesSet', series };
}

function ensureSeriesSet(value, context) {
  if (!value) throw nodeFailed(context, 'missing input data');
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
  return JSON.parse(JSON.stringify(payload, (k, v) => typeof v === 'bigint' ? Number(v) : v));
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
        const headers = Object.keys(rows[0]);
        const missingMarkers = context.params.missingMarkers ?? ['', 'NA', 'NaN', 'null'];
        const outRows = rows.map(r => headers.map(h => coerceCellValue(r[h], missingMarkers)));
        return { data: tableFromRowsObjects(headers, outRows) };
      } catch (e) {
        throw nodeFailCode(context, ERROR_INPUT_PARSE, e.message);
      }
    }
    if (source.kind === 'Table' || source.kind === 'Dataset' || source.kind === 'TimeSeriesSet') {
      return { data: source };
    }
    if (source.columns && Array.isArray(source.columns)) return { data: { kind: 'Table', row_count: source.row_count ?? source.columns[0]?.values?.length ?? 0, columns: source.columns, metadata: source.metadata ?? {} } };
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
    let rows;
    let useFormat = format;
    if (useFormat === 'auto') {
      if (isProbablyJson(text) || /json/i.test(mediaType)) useFormat = 'json';
      else if (/\t/.test((text.split(/\r?\n/)[0] || '')) || /tsv/i.test(mediaType)) useFormat = 'tsv';
      else useFormat = 'csv';
    }

    if (useFormat === 'json') {
      const parsed = parseJsonText(text);
      if (Array.isArray(parsed)) {
        if (parsed.length === 0) return { data: { kind: 'Table', row_count: 0, columns: [], metadata: {} } };
        const headers = Object.keys(parsed[0]);
        const outRows = parsed.map((r, idx) => headers.map(h => coerceCellValue(r[h], missingMarkers)));
        const table = tableFromRowsObjects(headers, outRows);
        return { data: maybeSeriesFromTable(table, params, context) };
      }
      if (parsed && typeof parsed === 'object') {
        if (parsed.kind === 'Dataset' || parsed.kind === 'TimeSeriesSet' || Array.isArray(parsed.series)) {
          const ds = normalizeDatasetPayload(parsed, `inputs.${context.node.id}`);
          return { data: { kind: 'TimeSeriesSet', series: ds.series } };
        }
        if (Array.isArray(parsed.columns)) return { data: { kind: 'Table', row_count: parsed.row_count ?? parsed.columns[0]?.values?.length ?? 0, columns: parsed.columns, metadata: parsed.metadata ?? {} } };
      }
      throw nodeFailCode(context, ERROR_INPUT_PARSE, 'JSON input must be an array of objects or a dataset payload');
    }

    let delim = delimiterParam;
    if (delim === 'auto') delim = useFormat === 'tsv' ? '\t' : detectDelimiter(text);
    if (delim === '\\t') delim = '\t';
    rows = parseDelimitedText(text, delim);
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
    // validate column count
    for (let r = 0; r < dataRows.length; r++) {
      if (dataRows[r].length !== headers.length) {
        // be lenient: pad or trim
        while (dataRows[r].length < headers.length) dataRows[r].push('');
        if (dataRows[r].length > headers.length) dataRows[r] = dataRows[r].slice(0, headers.length);
      }
    }
    const outRows = dataRows.map((row, rowIdx) => row.map((cell, colIdx) => {
      return coerceCellValue(cell, missingMarkers);
    }));
    const table = tableFromRowsObjects(headers, outRows);
    return { data: maybeSeriesFromTable(table, params, context) };
  } catch (e) {
    if (e instanceof WorkflowError) throw e;
    const msg = e && e.message ? e.message : String(e);
    // try to extract line/column
    throw nodeFailCode(context, ERROR_INPUT_PARSE, msg, { cause: msg });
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

  const isLong = wideOrLong === 'long' || (wideOrLong === 'auto' && seriesKeyColumns.length > 0 && (cols.some(c => c.name === 'value') || valueColumns.length === 1));
  if (isLong) {
    // long format: seriesKeyColumns + timeColumn + value column(s)
    const keyCols = seriesKeyColumns.map(name => cols.find(c => c.name === name)).filter(Boolean);
    if (seriesKeyColumns.length > 0 && keyCols.length !== seriesKeyColumns.length) {
      const missing = seriesKeyColumns.find(name => !cols.find(c => c.name === name));
      throw nodeFailCode(context, ERROR_SERIES_KEY_MISSING, `series key column "${missing}" not found`, { column: missing });
    }
    const valCols = (valueColumns.length > 0 ? valueColumns : cols.filter(c => c.name !== timeColumn && !seriesKeyColumns.includes(c.name)).map(c => c.name));
    const valueColObjs = valCols.map(name => cols.find(c => c.name === name)).filter(Boolean);
    const groups = new Map();
    for (let i = 0; i < n; i++) {
      let t;
      try { t = parseTimestampValue(timeCol.values[i], timeFormat, context, i + 2, timeColumn); }
      catch (e) { throw e; }
      const keyParts = keyCols.length > 0 ? keyCols.map(c => [c.name, String(c.values[i] ?? '')]) : [['series', 'series_0']];
      const keyText = keyParts.map(([k,v]) => `${k}=${v}`).join('|');
      for (const vc of valueColObjs) {
        const gkey = keyText + '||' + vc.name;
        if (!groups.has(gkey)) groups.set(gkey, { keyParts, valueName: vc.name, timestamps_ms: [], values: [] });
        const g = groups.get(gkey);
        g.timestamps_ms.push(t);
        const v = vc.values[i];
        g.values.push(v === '' ? null : (v === undefined ? null : v));
      }
    }
    const series = [];
    for (const g of groups.values()) {
      series.push({
        metadata: { key: g.keyParts, unit: null, timezone: params.timezone || 'UTC', frequency: null, source_column: g.valueName, labels: {} },
        timestamps_ms: g.timestamps_ms,
        values: g.values,
      });
    }
    return { kind: 'TimeSeriesSet', series };
  }

  // wide format: time column + one or more value columns
  const valCols = (valueColumns.length > 0 ? valueColumns : cols.filter(c => c.name !== timeColumn && !seriesKeyColumns.includes(c.name)).map(c => c.name));
  const series = [];
  for (const name of valCols) {
    const vc = cols.find(c => c.name === name);
    if (!vc) continue;
    const timestamps_ms = [];
    const values = [];
    for (let i = 0; i < n; i++) {
      let t;
      try { t = parseTimestampValue(timeCol.values[i], timeFormat, context, i + 2, timeColumn); }
      catch (e) { throw e; }
      timestamps_ms.push(t);
      const v = vc.values[i];
      values.push(v === '' ? null : (v === undefined ? null : v));
    }
    series.push({
      metadata: { key: [['series', name]], unit: null, timezone: params.timezone || 'UTC', frequency: null, source_column: name, labels: {} },
      timestamps_ms,
      values,
    });
  }
  if (series.length === 0) {
    // no value columns; return table
    return table;
  }
  return { kind: 'TimeSeriesSet', series };
}

function addDates(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const timeColumn = params.timeColumn || 'time';
  const parseMode = params.parseMode || 'parse';
  const timezone = params.timezone || 'UTC';
  const features = Array.isArray(params.features) ? params.features : ['year','month','week','day','hour','minute','second','dayOfWeek','dayOfYear','isWeekend','isBusinessDay'];
  const fourierPeriods = Array.isArray(params.fourierPeriods) ? params.fourierPeriods : [];
  const fourierOrder = numberParam(params, 'fourierOrder', 2);
  const holidayRegion = params.holidayRegion || null;
  const fixedStepMs = params.fixedStepMs;
  const calendarRule = params.calendarRule || null;
  const frequency = params.frequency || 'auto';

  const outSeries = [];
  for (const item of (input.series || [])) {
    const ts = (item.timestamps_ms || []).slice();
    if (ts.length === 0) {
      outSeries.push({ ...item, timestamps_ms: [], values: [] });
      continue;
    }
    // parse or synthesize timestamps
    let times = ts.map((v, i) => {
      if (parseMode === 'synthesize') return v; // keep as-is, synthesis only affects grid meaning
      if (typeof v === 'number') return v;
      if (typeof v === 'bigint') return Number(v);
      try { return parseTimestampValue(v, 'auto', context, i + 1, timeColumn); }
      catch (e) { throw e; }
    });

    // synthesize: if parseMode is synthesize, generate grid for present rows only
    if (parseMode === 'synthesize') {
      let step = typeof fixedStepMs === 'number' ? fixedStepMs : null;
      if (!step && frequency === 'fixed' && typeof fixedStepMs === 'number') step = fixedStepMs;
      if (!step && calendarRule) {
        const ruleMs = { hourly: 3600000, daily: 86400000, weekly: 604800000 };
        if (ruleMs[calendarRule]) step = ruleMs[calendarRule];
      }
      if (!step) {
        // infer from existing if numeric
        if (times.length > 1) {
          const diffs = [];
          for (let i = 1; i < times.length; i++) { const d = Number(times[i]) - Number(times[i-1]); if (d > 0) diffs.push(d); }
          step = diffs.length ? diffs.sort((a,b)=>a-b)[Math.floor(diffs.length/2)] : 86400000;
        } else {
          step = 86400000;
        }
      }
      const start = Number(times[0]);
      times = times.map((_, i) => start + i * step);
    }

    const values = (item.values || []).slice();
    // build date feature columns as extra per-row properties in a table-like companion?
    // The node output is TimeSeriesSet. We'll store features in item.date_features (aligned arrays) and also keep series.
    const dateFeatures = {};
    const want = new Set(features);
    const n = times.length;
    const get = (name) => { if (!dateFeatures[name]) dateFeatures[name] = new Array(n).fill(null); return dateFeatures[name]; };

    for (let i = 0; i < n; i++) {
      const ms = Number(times[i]);
      const d = new Date(ms); // UTC
      if (!Number.isFinite(ms)) continue;
      const year = d.getUTCFullYear();
      const month = d.getUTCMonth() + 1;
      const day = d.getUTCDate();
      const hour = d.getUTCHours();
      const minute = d.getUTCMinutes();
      const second = d.getUTCSeconds();
      const dayOfWeek = d.getUTCDay(); // 0 Sun
      const startOfYear = Date.UTC(year, 0, 1);
      const dayOfYear = Math.floor((Date.UTC(year, month - 1, day) - startOfYear) / 86400000) + 1;
      const isWeekend = (dayOfWeek === 0 || dayOfWeek === 6) ? 1 : 0;
      // ISO week
      const tmp = new Date(Date.UTC(year, month - 1, day));
      const dayNum = tmp.getUTCDay() || 7;
      tmp.setUTCDate(tmp.getUTCDate() + 4 - dayNum);
      const yearStart = new Date(Date.UTC(tmp.getUTCFullYear(), 0, 1));
      const week = Math.ceil((((tmp - yearStart) / 86400000) + 1) / 7);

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
      if (want.has('isBusinessDay')) get('date_is_business_day')[i] = isWeekend ? 0 : 1;

      if (want.has('fourier')) {
        for (const period of fourierPeriods) {
          const p = Number(period);
          if (!Number.isFinite(p) || p <= 0) continue;
          for (let k = 1; k <= fourierOrder; k++) {
            const angle = 2 * Math.PI * k * (i / p);
            get(`date_fourier_${p}_${k}_sin`)[i] = Math.sin(angle);
            get(`date_fourier_${p}_${k}_cos`)[i] = Math.cos(angle);
          }
        }
      }

      if (want.has('holiday')) {
        const region = holidayRegion || 'US';
        // Simple built-in holiday sets (minimal, deterministic). Covers common US/UK dates.
        const key = `${month}-${day}`;
        const us = new Set(['1-1','7-4','12-25','12-31','11-11','6-19','2-14']);
        const uk = new Set(['1-1','12-25','12-26']);
        const set = region.toUpperCase() === 'UK' ? uk : us;
        get(`date_holiday_${region}`)[i] = set.has(key) ? 1 : 0;
      }
    }

    const out = {
      ...item,
      metadata: { ...(item.metadata || {}), timezone: timezone },
      timestamps_ms: times,
      values: values,
      date_features: dateFeatures,
    };
    outSeries.push(out);
  }

  return { data: { kind: 'TimeSeriesSet', series: outSeries } };
}

function removeNans(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const policy = params.policy || 'linear';
  const reportCounts = params.reportCounts !== false;
  const maxGap = params.maxGap === null || params.maxGap === undefined ? null : Number(params.maxGap);
  const colsSel = params.columns ?? 'all-value';
  const out = cloneSeriesSet(input);
  let affectedCount = 0, droppedRowCount = 0, droppedSeriesCount = 0, filledCount = 0;
  const warnings = [];

  const keptSeries = [];
  for (const item of (out.series || [])) {
    const n = (item.values || []).length;
    const vals = (item.values || []).slice();
    const times = (item.timestamps_ms || []).slice();

    const isBad = (v) => v === null || v === undefined || (typeof v === 'number' && Number.isNaN(v)) || v === 'NaN';
    const badIdx = [];
    for (let i = 0; i < n; i++) if (isBad(vals[i])) badIdx.push(i);
    if (badIdx.length === 0) { keptSeries.push(item); continue; }
    affectedCount += badIdx.length;

    if (policy === 'error') {
      throw nodeFailCode(context, ERROR_NAN_POLICY, `found ${badIdx.length} missing/NaN values`, { count: badIdx.length });
    }
    if (policy === 'dropSeries') {
      droppedSeriesCount += 1;
      droppedRowCount += n;
      continue;
    }
    if (policy === 'dropRows') {
      const nv = []; const nt = [];
      for (let i = 0; i < n; i++) {
        if (isBad(vals[i])) { droppedRowCount++; continue; }
        nv.push(vals[i]); nt.push(times[i]);
      }
      item.values = nv; item.timestamps_ms = nt;
      keptSeries.push(item);
      continue;
    }

    // fill policies
    const filled = vals.slice();
    const fillValue = (i) => {
      const v = vals[i];
      if (!isBad(v)) return v;
      if (policy === 'zero') return 0;
      if (policy === 'mean') {
        let sum = 0, c = 0;
        for (let j = 0; j < n; j++) { if (!isBad(vals[j]) && typeof vals[j] === 'number') { sum += vals[j]; c++; } }
        return c ? sum / c : 0;
      }
      if (policy === 'ffill') {
        for (let j = i - 1; j >= 0; j--) if (!isBad(vals[j])) return vals[j];
        return null;
      }
      if (policy === 'bfill') {
        for (let j = i + 1; j < n; j++) if (!isBad(vals[j])) return vals[j];
        return null;
      }
      if (policy === 'nearest') {
        let left = -1, right = -1;
        for (let j = i - 1; j >= 0; j--) if (!isBad(vals[j])) { left = j; break; }
        for (let j = i + 1; j < n; j++) if (!isBad(vals[j])) { right = j; break; }
        if (left < 0 && right < 0) return null;
        if (left < 0) return vals[right];
        if (right < 0) return vals[left];
        return (i - left) <= (right - i) ? vals[left] : vals[right];
      }
      if (policy === 'linear') {
        let left = -1, right = -1;
        for (let j = i - 1; j >= 0; j--) if (!isBad(vals[j])) { left = j; break; }
        for (let j = i + 1; j < n; j++) if (!isBad(vals[j])) { right = j; break; }
        if (left >= 0 && right >= 0) {
          const t0 = Number(times[left]); const t1 = Number(times[right]); const t = Number(times[i]);
          const v0 = Number(vals[left]); const v1 = Number(vals[right]);
          if (t1 === t0) return v0;
          return v0 + (v1 - v0) * ((t - t0) / (t1 - t0));
        }
        if (left >= 0) return vals[left]; // edge: hold
        if (right >= 0) return vals[right];
        return null;
      }
      return v;
    };

    // handle maxGap for linear/ffill/bfill/nearest
    for (let i = 0; i < n; i++) {
      if (!isBad(vals[i])) { filled[i] = vals[i]; continue; }
      // compute gap size
      let gapStart = i; while (gapStart > 0 && isBad(vals[gapStart-1])) gapStart--;
      let gapEnd = i; while (gapEnd < n-1 && isBad(vals[gapEnd+1])) gapEnd++;
      const gapSize = gapEnd - gapStart + 1;
      if (maxGap !== null && gapSize > maxGap) {
        // leave as null (or original)
        filled[i] = null;
        continue;
      }
      const fv = fillValue(i);
      if (fv === null || fv === undefined) {
        filled[i] = null;
      } else {
        filled[i] = fv;
        filledCount++;
      }
    }

    item.values = filled;
    keptSeries.push(item);
  }

  out.series = keptSeries;
  // attach report in metadata-ish place; engine/warnings surface is separate but we can include in result
  out.cleaning_report = { affectedCount, droppedRowCount, droppedSeriesCount, filledCount, policy };
  // also surface as warnings through context? context.sink not for warnings; return warnings in-band
  // The engine collects warnings from worker results; in JS executor we can throw? no.
  // We stash on the payload for now.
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
  const minx=Math.min(...pairs.map(p=>p[0])), maxx=Math.max(...pairs.map(p=>p[0]));
  const miny=Math.min(...pairs.map(p=>p[1])), maxy=Math.max(...pairs.map(p=>p[1]));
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

  if (mode === 'supervised' && !target) {
    throw nodeFailCode(context, ERROR_FEATURE_TARGET_MISSING, 'target is required in supervised mode');
  }
  const supported = new Set(['pearson','spearman','mutualInformation','fRegression','randomForest','rfe']);
  if (!supported.has(method)) {
    throw nodeFailCode(context, ERROR_FEATURE_METHOD_UNSUPPORTED, `unsupported method "${method}"`, { method });
  }

  // Build a columnar view over the (first) series. For multi-series, use series 0 as reference.
  const series = (input.series || []);
  if (series.length === 0) {
    return { data: input, ranking: { kind: 'Table', row_count: 0, columns: [{name:'feature',type:'Utf8',values:[]},{name:'score',type:'Float64',values:[]},{name:'rank',type:'Int64',values:[]},{name:'selected',type:'Boolean',values:[]}], metadata:{} } };
  }
  // collect numeric columns: value columns from series + date_features
  const base = series[0];
  const columns = {};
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

  const targetName = target || valName;
  if (!(targetName in columns)) {
    const found = Object.keys(columns).find(k => k === targetName);
    if (!found) throw nodeFailCode(context, ERROR_FEATURE_TARGET_MISSING, `target column "${targetName}" not found`, { target: targetName });
  }
  const y = columns[targetName] || [];

  let candidates = (Array.isArray(params.features) && params.features.length > 0) ? params.features.slice() : Object.keys(columns).filter(k => k !== targetName);
  // leakage lint
  if (leakageLint) {
    const kept = [];
    for (const name of candidates) {
      const lower = name.toLowerCase();
      let leaky = false;
      let reason = null;
      if (name === targetName) { leaky = true; reason = 'target column'; }
      // lead features
      if (/lead|future|t\+/.test(lower)) { leaky = true; reason = 'lead/future feature'; }
      // explicit post-target transform naming
      if (lower.includes('target') && lower !== lower.replace(/target/,'') && name !== targetName) { leaky = true; reason = 'target-derived feature'; }
      if (leaky) {
        warnings.push({ code: WARN_LEAKAGE, message: `Feature "${name}" flagged as potential leakage (${reason})`, feature: name, reason });
        // keep but mark; do not silently drop unless clearly leaky
      }
      // drop obvious self/lead
      if (name === targetName) continue;
      kept.push(name);
    }
    candidates = kept;
  }

  const scoreFn = (xs, ys) => {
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
    const score = scoreFn(columns[name], y);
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

  // build output data: keep selected features (for single-series simple case preserve metadata)
  const selectedNames = new Set(rows.filter(r=>r.selected).map(r=>r.feature));
  const out = cloneSeriesSet(input);
  // preserve metadata; filter date_features and optionally annotate
  for (const s of (out.series || [])) {
    if (s.date_features && typeof s.date_features === 'object') {
      const next = {};
      for (const [k,v] of Object.entries(s.date_features)) {
        if (selectedNames.has(k) || k === targetName) next[k] = v;
      }
      s.date_features = next;
    }
    s.metadata = { ...(s.metadata || {}), labels: { ...((s.metadata||{}).labels||{}), feature_selection_target: String(targetName), feature_selection_method: method } };
  }
  out.feature_ranking = rows;
  out.warnings = warnings;

  return { data: out, ranking };
}

function selectRenameRole(context) {
  const input = ensureTable(context.inputs.data, context);
  const params = context.params || {};
  const select = Array.isArray(params.select) ? params.select : [];
  const renames = (params.renames && typeof params.renames === 'object' && !Array.isArray(params.renames)) ? params.renames : {};
  const roles = (params.roles && typeof params.roles === 'object' && !Array.isArray(params.roles)) ? params.roles : {};
  let cols = (input.columns || []).map(c => ({ ...c, values: c.values.slice() }));
  if (select.length > 0) {
    const set = new Set(select);
    cols = cols.filter(c => set.has(c.name));
  }
  cols = cols.map(c => {
    const name = renames[c.name] ?? c.name;
    return { ...c, name };
  });
  // apply roles as metadata
  const meta = { ...(input.metadata || {}) };
  meta.roles = { ...((meta.roles) || {}), ...roles };
  // if roles referenced old names, also map renamed
  for (const [oldName, role] of Object.entries(roles)) {
    const newName = renames[oldName] ?? oldName;
    meta.roles[newName] = role;
  }
  const row_count = cols[0]?.values?.length ?? input.row_count ?? 0;
  return { data: tableToSeriesSet({ kind: 'Table', row_count, columns: cols, metadata: meta }, context) };
}

function sortDedupe(context) {
  const input = ensureTable(context.inputs.data, context);
  const params = context.params || {};
  const sortBy = Array.isArray(params.sortBy) && params.sortBy.length ? params.sortBy : ['time'];
  const duplicatePolicy = params.duplicatePolicy || 'error';
  const cols = (input.columns || []).map(c => ({ ...c, values: c.values.slice() }));
  const n = input.row_count ?? cols[0]?.values?.length ?? 0;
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
      return String(va) < String(vb) ? -1 : 1;
    }
    return a - b;
  });

  // dedupe by full sortBy key
  const groups = [];
  let current = null;
  let currentKey = null;
  const keyOf = (i) => JSON.stringify(sortBy.map(k => getVal(k, i)));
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

  const outIdx = [];
  for (const g of groups) {
    if (g.length === 1) { outIdx.push(g[0]); continue; }
    if (duplicatePolicy === 'error') {
      throw nodeFailCode(context, ERROR_INPUT_PARSE, `duplicate key for sortBy=${JSON.stringify(sortBy)}`, { sortBy, count: g.length });
    }
    if (duplicatePolicy === 'dropFirst') { outIdx.push(g[g.length - 1]); continue; }
    if (duplicatePolicy === 'dropLast') { outIdx.push(g[0]); continue; }
    // mean/sum: aggregate numeric columns, keep first for non-numeric
    const aggIndex = g[0]; // we'll create a synthetic row
    for (const c of cols) {
      const vals = g.map(i => c.values[i]).filter(v => typeof v === 'number' && Number.isFinite(v));
      if (vals.length > 0 && (c.type === 'Float64' || c.type === 'Int64' || typeof c.values[g[0]] === 'number')) {
        const agg = duplicatePolicy === 'sum' ? vals.reduce((a,b)=>a+b,0) : vals.reduce((a,b)=>a+b,0)/vals.length;
        // store in a side map? easier to mutate a copy
      }
    }
    outIdx.push({ __agg: g });
  }

  // materialize
  const finalIdx = [];
  const aggRows = new Map();
  for (const item of outIdx) {
    if (typeof item === 'number') { finalIdx.push(item); continue; }
    const g = item.__agg;
    // build aggregated row at new index
    const rowIndex = finalIdx.length;
    for (const c of cols) {
      if (!aggRows.has(c.name)) aggRows.set(c.name, []);
    }
    // mark special
    finalIdx.push(-1 - g[0]); // sentinel
    // store aggregate
    const sentinel = -1 - g[0];
    if (!aggRows.has('__sentinel__' + sentinel)) {
      const row = {};
      for (const c of cols) {
        const vals = g.map(i => c.values[i]);
        const nums = vals.filter(v => typeof v === 'number' && Number.isFinite(v));
        if (nums.length > 0 && (c.type === 'Float64' || c.type === 'Int64' || typeof vals.find(v=>v!==null) === 'number')) {
          row[c.name] = duplicatePolicy === 'sum' ? nums.reduce((a,b)=>a+b,0) : nums.reduce((a,b)=>a+b,0)/nums.length;
        } else {
          row[c.name] = vals[0];
        }
      }
      aggRows.set('__sentinel__' + sentinel, row);
    }
  }

  const outCols = cols.map(c => ({ name: c.name, type: c.type, values: [] }));
  for (const item of finalIdx) {
    if (item >= 0) {
      for (let ci=0; ci<cols.length; ci++) outCols[ci].values.push(cols[ci].values[item]);
    } else {
      const row = aggRows.get('__sentinel__' + item);
      for (let ci=0; ci<cols.length; ci++) outCols[ci].values.push(row[cols[ci].name]);
    }
  }
  return { data: tableToSeriesSet({ kind: 'Table', row_count: outCols[0]?.values?.length ?? 0, columns: outCols, metadata: { ...(input.metadata||{}) } }, context) };
}

function filterRows(context) {
  const input = ensureTable(context.inputs.data, context);
  const params = context.params || {};
  const predicates = Array.isArray(params.predicates) ? params.predicates : [];
  const cols = (input.columns || []);
  const n = input.row_count ?? cols[0]?.values?.length ?? 0;
  const byName = new Map(cols.map(c=>[c.name,c]));
  const keep = [];
  for (let i=0;i<n;i++) {
    let ok = true;
    for (const p of predicates) {
      if (!p || typeof p !== 'object') continue;
      const col = byName.get(p.column);
      const val = col ? col.values[i] : undefined;
      const op = p.operator;
      const target = p.value;
      let pass = true;
      switch (op) {
        case 'eq': pass = val === target; break;
        case 'ne': pass = val !== target; break;
        case 'gt': pass = typeof val === 'number' && val > target; break;
        case 'gte': pass = typeof val === 'number' && val >= target; break;
        case 'lt': pass = typeof val === 'number' && val < target; break;
        case 'lte': pass = typeof val === 'number' && val <= target; break;
        case 'in': pass = Array.isArray(target) && target.includes(val); break;
        case 'notIn': pass = Array.isArray(target) && !target.includes(val); break;
        case 'contains': pass = typeof val === 'string' && typeof target === 'string' && val.includes(target); break;
        case 'isNull': pass = val === null || val === undefined; break;
        case 'notNull': pass = !(val === null || val === undefined); break;
        default:
          throw nodeFailCode(context, ERROR_INPUT_PARSE, `unsupported filter operator "${op}"`, { operator: op });
      }
      if (!pass) { ok = false; break; }
    }
    if (ok) keep.push(i);
  }
  const outCols = cols.map(c => ({ name: c.name, type: c.type, values: keep.map(i => c.values[i]) }));
  return { data: tableToSeriesSet({ kind: 'Table', row_count: keep.length, columns: outCols, metadata: { ...(input.metadata||{}) } }, context) };
}

function parseFrequencyMs(freq) {
  if (freq === null || freq === undefined) return null;
  if (typeof freq === 'number' && Number.isFinite(freq) && freq > 0) return freq;
  const s = String(freq).trim().toLowerCase();
  if (/^\d+$/.test(s)) { const n = Number(s); return n > 0 ? n : null; }
  const m = s.match(/^(\d+)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)$/);
  if (!m) return null;
  const n = Number(m[1]); const u = m[2];
  const mult = { ms:1, s:1000, sec:1000, secs:1000, second:1000, seconds:1000, m:60000, min:60000, mins:60000, minute:60000, minutes:60000, h:3600000, hr:3600000, hrs:3600000, hour:3600000, hours:3600000, d:86400000, day:86400000, days:86400000 }[u];
  return n > 0 ? n * mult : null;
}

function resampleNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const freqMs = parseFrequencyMs(params.frequency);
  if (!freqMs) throw nodeFailCode(context, ERROR_RESAMPLE_FREQUENCY_INVALID, `invalid frequency "${params.frequency}"`, { frequency: params.frequency });
  const aggregation = params.aggregation || 'mean';
  const gapPolicy = params.gapPolicy || 'null';
  const out = cloneSeriesSet(input);
  for (const s of (out.series || [])) {
    const times = (s.timestamps_ms || []).map(Number);
    const vals = (s.values || []).slice();
    if (times.length === 0) continue;
    const minT = Math.min(...times);
    const maxT = Math.max(...times);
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
    for (let t = minT; t <= maxT; t += freqMs) {
      newTimes.push(t);
      const arr = buckets.get(t) || [];
      const nums = arr.filter(v => typeof v === 'number' && Number.isFinite(v));
      if (arr.length === 0) {
        // gap
        if (gapPolicy === 'zero') newVals.push(0);
        else if (gapPolicy === 'ffill') newVals.push(newVals.length ? newVals[newVals.length-1] : null);
        else if (gapPolicy === 'bfill') newVals.push(null); // will be fixed in second pass
        else if (gapPolicy === 'error') throw nodeFailCode(context, ERROR_NAN_POLICY, `empty bucket at ${t}`);
        else if (gapPolicy === 'linear') newVals.push(null);
        else newVals.push(null);
      } else {
        switch (aggregation) {
          case 'sum': newVals.push(nums.reduce((a,b)=>a+b,0)); break;
          case 'min': newVals.push(nums.length?Math.min(...nums):null); break;
          case 'max': newVals.push(nums.length?Math.max(...nums):null); break;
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
      // linear interpolate nulls
      for (let i=0;i<newVals.length;i++){
        if (newVals[i] !== null && newVals[i] !== undefined) continue;
        let l=i-1; while(l>=0 && (newVals[l]===null||newVals[l]===undefined)) l--;
        let r=i+1; while(r<newVals.length && (newVals[r]===null||newVals[r]===undefined)) r++;
        if (l>=0 && r<newVals.length) {
          const t0=newTimes[l], t1=newTimes[r], t=newTimes[i];
          const v0=newVals[l], v1=newVals[r];
          newVals[i] = t1===t0 ? v0 : v0 + (v1-v0)*((t-t0)/(t1-t0));
        } else if (l>=0) newVals[i]=newVals[l];
        else if (r<newVals.length) newVals[i]=newVals[r];
      }
    }
    s.timestamps_ms = newTimes;
    s.values = newVals;
  }
  return { data: out };
}

function normalizeNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const method = params.method || 'zscore';
  const fitOn = params.fitOn || 'full';
  const lintLeakage = params.lintLeakage !== false;
  const out = cloneSeriesSet(input);
  if (lintLeakage && fitOn === 'full') {
    out.warnings = [...(out.warnings||[]), { code: WARN_LEAKAGE, message: 'normalize fitOn=full may leak future information; prefer fitOn=train' }];
  }
  for (const s of (out.series || [])) {
    const vals = (s.values || []);
    const nums = vals.filter(v => typeof v === 'number' && Number.isFinite(v));
    if (nums.length === 0) continue;
    let a=0,b=1;
    if (method === 'zscore') {
      const mean = nums.reduce((x,y)=>x+y,0)/nums.length;
      const variance = nums.reduce((x,y)=>x+(y-mean)*(y-mean),0)/nums.length;
      const std = Math.sqrt(variance) || 1;
      a = mean; b = std;
      s.values = vals.map(v => (typeof v === 'number' && Number.isFinite(v)) ? (v-a)/b : v);
    } else if (method === 'minmax') {
      const min = Math.min(...nums), max = Math.max(...nums);
      const denom = (max-min) || 1;
      s.values = vals.map(v => (typeof v === 'number' && Number.isFinite(v)) ? (v-min)/denom : v);
    } else if (method === 'robust') {
      const sorted = nums.slice().sort((x,y)=>x-y);
      const q = (p) => { const idx=(sorted.length-1)*p; const lo=Math.floor(idx), hi=Math.ceil(idx); return sorted[lo]+(sorted[hi]-sorted[lo])*(idx-lo); };
      const med = q(0.5); const iqr = (q(0.75)-q(0.25)) || 1;
      s.values = vals.map(v => (typeof v === 'number' && Number.isFinite(v)) ? (v-med)/iqr : v);
    }
  }
  return { data: out };
}

function rollingLagNode(context) {
  const input = ensureSeriesSet(context.inputs.data, context);
  const params = context.params || {};
  const window = params.window === null || params.window === undefined ? null : Number(params.window);
  const minPeriods = params.minPeriods === null || params.minPeriods === undefined ? 1 : Number(params.minPeriods);
  const aggregations = Array.isArray(params.aggregations) ? params.aggregations : ['mean'];
  const lags = Array.isArray(params.lags) ? params.lags.map(Number) : [];
  const leads = Array.isArray(params.leads) ? params.leads.map(Number) : [];
  const warnings = [];
  if (leads.length > 0) warnings.push({ code: WARN_LEAKAGE, message: 'Lead features use future values and may cause leakage; use only for analysis, not model inputs.' });
  const out = cloneSeriesSet(input);

  for (const s of (out.series || [])) {
    const vals = (s.values || []).map(v => toNum(v));
    const nameBase = s?.metadata?.source_column || 'value';
    if (!s.date_features) s.date_features = {};
    // lags
    for (const lag of lags) {
      const L = Math.trunc(lag);
      if (L <= 0) continue;
      const arr = new Array(vals.length).fill(null);
      for (let i=0;i<vals.length;i++){ const j=i-L; if (j>=0) arr[i]=vals[j]; }
      s.date_features[`${nameBase}_lag_${L}`] = arr;
    }
    // leads
    for (const lead of leads) {
      const L = Math.trunc(lead);
      if (L <= 0) continue;
      const arr = new Array(vals.length).fill(null);
      for (let i=0;i<vals.length;i++){ const j=i+L; if (j<vals.length) arr[i]=vals[j]; }
      s.date_features[`${nameBase}_lead_${L}`] = arr;
    }
    // rolling
    if (window && window > 0) {
      for (const agg of aggregations) {
        const arr = new Array(vals.length).fill(null);
        for (let i=0;i<vals.length;i++){
          const start = Math.max(0, i - window + 1);
          const w = vals.slice(start, i+1).filter(v=>typeof v==='number' && Number.isFinite(v));
          if (w.length < minPeriods) { arr[i]=null; continue; }
          if (agg === 'mean') arr[i]=w.reduce((a,b)=>a+b,0)/w.length;
          else if (agg === 'sum') arr[i]=w.reduce((a,b)=>a+b,0);
          else if (agg === 'min') arr[i]=Math.min(...w);
          else if (agg === 'max') arr[i]=Math.max(...w);
          else if (agg === 'std') {
            const m=w.reduce((a,b)=>a+b,0)/w.length; arr[i]=Math.sqrt(w.reduce((a,b)=>a+(b-m)*(b-m),0)/w.length);
          } else arr[i]=null;
        }
        s.date_features[`${nameBase}_roll_${agg}_${window}`] = arr;
      }
    }
  }
  if (warnings.length) out.warnings = [...(out.warnings||[]), ...warnings];
  return { data: out };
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
};

for (const [name, executor] of Object.entries(EXECUTORS)) {
  registerExecutor(name, 1, executor);
}
sealCuratedExecutors();

/** The built-in executor map (informational; the registry is authoritative). */
export const BUILTIN_EXECUTORS = EXECUTORS;
