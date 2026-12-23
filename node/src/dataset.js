// Foundation dataset payloads, wide/long table bridges, and the text
// parsers shared by the browser and Node engines.
//
// The authoritative contract is the shared Rust foundation in
// src/workflow (dataset.rs, adapters.rs, json.rs). This module is a thin
// JavaScript facade over that same code compiled to WASM (wasm-core/):
// every parse, normalisation, ordering and CSV/TSV rendering decision is
// made by the shared core, not reimplemented here.
//
// Canonical dataset shape (tickets 1/2):
//   {
//     "dataset": { timezone, frequency, source, labels },
//     "series": [{
//       "metadata": { key: [[label, value], ...], unit, timezone,
//                     frequency, source_column, labels },
//       "timestamps_ms": [...],
//       "values": [number | null | "NaN", ...]
//     }]
//   }
// Series are ordered by their structural key; rows inside a series keep
// their input order (null is an absent sample, "NaN" a present NaN).

import { canonicalJson, compareScalars, decodeUtf8, isPlainObject, parseJsonText } from './json.js';
import { ERROR_CODES, WorkflowError } from './errors.js';
import * as core from './wasm/core.js';

function invalid(path, message) {
  return new WorkflowError(ERROR_CODES.INVALID_TABLE, `${path}: ${message}`, { path });
}

/** Empty dataset-level metadata (every foundation field present). */
export function emptyDatasetMetadata() {
  return { timezone: null, frequency: null, source: null, labels: {} };
}

/** Empty per-series metadata. */
export function emptySeriesMetadata(keyPairs = []) {
  return {
    key: keyPairs,
    unit: null,
    timezone: null,
    frequency: null,
    source_column: null,
    labels: {},
  };
}

function percentEncode(text) {
  let output = '';
  for (const byte of new TextEncoder().encode(String(text))) {
    const char = String.fromCharCode(byte);
    if (/[A-Za-z0-9_.~-]/.test(char)) output += char;
    else output += `%${byte.toString(16).toUpperCase().padStart(2, '0')}`;
  }
  return output;
}

function foundationText(value) {
  return canonicalJson(value);
}

function parseFoundation(text) {
  return parseJsonText(text);
}

/** Normalise a foundation dataset payload through the shared core. */
export function canonicalDataset(dataset) {
  return parseFoundation(core.datasetFromJsonText(foundationText(dataset)));
}

/** Canonical text form of a foundation dataset. */
export function datasetText(dataset) {
  return core.datasetToJsonText(foundationText(dataset));
}

/** The canonical `label=value|...` text of a series' key. */
export function seriesKeyOf(series) {
  const pairs = series?.metadata?.key;
  if (!Array.isArray(pairs)) return '';
  return pairs
    .map(([name, value]) => `${percentEncode(name)}=${percentEncode(value)}`)
    .join('|');
}

/** Canonical `label=value|...` series key (sorted by label name). */
export function canonicalSeriesKey(labels) {
  if (typeof labels === 'string') {
    return core.seriesKeyCanonicalText(labels);
  }
  if (!isPlainObject(labels)) {
    throw new WorkflowError(
      ERROR_CODES.INVALID_SERIES_KEY ?? 'INVALID_SERIES_KEY',
      'series labels must be an object or a key string',
    );
  }
  return core.seriesKeyFromLabelsText(canonicalJson(labels));
}

function labelsFromKey(key) {
  return parseFoundation(core.seriesKeyLabelsText(String(key)));
}

/** Export the label parser for nodes that build keys. */
export function labelsOfSeriesKey(key) {
  return labelsFromKey(key);
}

function keyPairsFromText(keyText) {
  const labels = labelsFromKey(keyText);
  return Object.entries(labels).sort(([left], [right]) => compareScalars(left, right));
}

function sampleValue(value, path) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return 'NaN';
    if (!Number.isFinite(value)) throw invalid(path, `expected a finite number, found ${value}`);
    return value;
  }
  if (typeof value === 'bigint') return Number(value);
  if (typeof value === 'string') {
    if (value === 'NaN') return 'NaN';
    const trimmed = value.trim();
    if (trimmed === '') return null;
    if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(trimmed)) {
      throw invalid(path, `expected a number, "NaN" or null, found ${JSON.stringify(value)}`);
    }
    const number = Number(trimmed);
    if (!Number.isFinite(number)) throw invalid(path, `expected a finite number, found ${value}`);
    return number;
  }
  throw invalid(path, `expected a number, "NaN" or null, found ${typeof value}`);
}

function timestampValue(value, path) {
  const exact =
    typeof value === 'bigint'
      ? value
      : typeof value === 'string' && /^-?\d+$/.test(value.trim())
        ? BigInt(value.trim())
        : null;
  if (exact !== null) {
    if (exact > 9223372036854775807n || exact < -9223372036854775808n) {
      throw invalid(path, `timestamp ${value} is outside i64`);
    }
    // Keep i64 values exact: only the IEEE-754 safe range can be a
    // plain number without rounding.
    if (exact >= BigInt(Number.MIN_SAFE_INTEGER) && exact <= BigInt(Number.MAX_SAFE_INTEGER)) {
      return Number(exact);
    }
    return exact;
  }
  if (typeof value === 'number' && Number.isFinite(value) && Number.isInteger(value)) {
    return value;
  }
  throw invalid(path, `expected an integer epoch-ms timestamp, found ${String(value)}`);
}

function legacySeries(entry, index, path) {
  if (Array.isArray(entry)) {
    const timestamps = [];
    const values = [];
    entry.forEach((point, pointIndex) => {
      if (Array.isArray(point) && point.length >= 2) {
        timestamps.push(timestampValue(point[0], `${path}[${pointIndex}][0]`));
        values.push(sampleValue(point[1], `${path}[${pointIndex}][1]`));
      } else if (isPlainObject(point)) {
        const time = point.timestamp ?? point.timestamp_ms ?? point.time ?? point.x;
        const value = point.value ?? point.y;
        timestamps.push(timestampValue(time, `${path}[${pointIndex}]`));
        values.push(sampleValue(value, `${path}[${pointIndex}]`));
      } else {
        throw invalid(`${path}[${pointIndex}]`, 'expected [timestamp, value] or {timestamp, value}');
      }
    });
    return {
      metadata: emptySeriesMetadata(keyPairsFromText(index === 0 ? 'series' : `series_${index}`)),
      timestamps_ms: timestamps,
      values,
    };
  }
  if (!isPlainObject(entry)) throw invalid(path, 'series entries must be objects or arrays');
  // Already a foundation series: let the shared core validate it.
  if (isPlainObject(entry.metadata) && Array.isArray(entry.metadata.key)) return entry;
  const keyText =
    typeof entry.key === 'string'
      ? entry.key
      : entry.labels !== undefined
        ? canonicalSeriesKey(entry.labels)
        : index === 0
          ? 'series'
          : `series_${index}`;
  const rawTimestamps = entry.timestamps_ms ?? entry.timestamps ?? entry.time ?? entry.timestamp ?? entry.x;
  const rawValues = entry.values ?? entry.value ?? entry.y;
  if (!Array.isArray(rawTimestamps) || !Array.isArray(rawValues)) {
    if (Array.isArray(entry.points)) return legacySeries(entry.points, index, path);
    throw invalid(path, 'series needs timestamps and values arrays');
  }
  if (rawTimestamps.length !== rawValues.length) {
    throw invalid(path, 'timestamps and values must have equal length');
  }
  const metadata = emptySeriesMetadata(keyPairsFromText(keyText));
  if (typeof entry.unit === 'string' || entry.unit === null) metadata.unit = entry.unit;
  if (typeof entry.timezone === 'string' || entry.timezone === null) metadata.timezone = entry.timezone;
  if (typeof entry.frequency === 'string' || entry.frequency === null) metadata.frequency = entry.frequency;
  if (typeof entry.source_column === 'string' || entry.source_column === null) {
    metadata.source_column = entry.source_column;
  }
  if (isPlainObject(entry.labels)) metadata.labels = entry.labels;
  return {
    metadata,
    timestamps_ms: rawTimestamps.map((value, at) =>
      timestampValue(value, `${path}.timestamps_ms[${at}]`),
    ),
    values: rawValues.map((value, at) => sampleValue(value, `${path}.values[${at}]`)),
  };
}

function legacyDataset(value, path) {
  const metadata = isPlainObject(value.metadata) ? value.metadata : emptyDatasetMetadata();
  return {
    dataset: metadata,
    series: value.series.map((entry, index) => legacySeries(entry, index, `${path}.series[${index}]`)),
  };
}

/**
 * Validate a series list against the foundation contract and return it
 * in canonical (structural-key) order.
 */
export function validateSeriesList(series, path = '$.series') {
  if (!Array.isArray(series)) throw invalid(path, 'series must be an array');
  const payload = {
    dataset: emptyDatasetMetadata(),
    series: series.map((entry, index) => legacySeries(entry, index, `${path}[${index}]`)),
  };
  return canonicalDataset(payload).series;
}

/** Normalise any accepted dataset payload into the foundation shape. */
export function normalizeDatasetPayload(value, path = '$', options = {}) {
  if (value === undefined || value === null) {
    return { dataset: emptyDatasetMetadata(), series: [] };
  }
  if (typeof value === 'string' || value instanceof Uint8Array) {
    let text;
    if (typeof value === 'string') {
      text = value;
    } else {
      try {
        text = decodeUtf8(value, path);
      } catch {
        // Invalid bytes are an input problem, never a replacement-character
        // dataset that happens to parse.
        throw invalid(path, 'input is not valid UTF-8');
      }
    }
    return parseDatasetText(text, options);
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return { dataset: emptyDatasetMetadata(), series: [] };
    const pointList = value.every(
      (item) =>
        Array.isArray(item) ||
        (isPlainObject(item) &&
          (item.timestamp !== undefined || item.timestamp_ms !== undefined) &&
          item.series_id === undefined),
    );
    if (pointList) {
      return canonicalDataset({
        dataset: emptyDatasetMetadata(),
        series: [legacySeries(value, 0, path)],
      });
    }
    return tableToDataset(tableFromRows(value));
  }
  if (!isPlainObject(value)) throw invalid(path, 'expected an object, array or text dataset');
  if (Array.isArray(value.series)) {
    if (
      value.dataset !== undefined ||
      value.series.every((entry) => isPlainObject(entry?.metadata) && Array.isArray(entry.metadata.key))
    ) {
      return parseFoundation(
        core.datasetFromJsonText(
          foundationText({
            dataset: value.dataset ?? emptyDatasetMetadata(),
            series: value.series,
          }),
        ),
      );
    }
    return parseFoundation(core.datasetFromJsonText(foundationText(legacyDataset(value, path))));
  }
  if (Array.isArray(value.columns)) return tableToDataset(value);
  if (value.timestamps_ms !== undefined || value.timestamps !== undefined || value.values !== undefined) {
    return canonicalDataset({
      dataset: emptyDatasetMetadata(),
      series: [legacySeries(value, 0, path)],
    });
  }
  if (Array.isArray(value.rows)) return tableToDataset(tableFromRows(value.rows));
  throw invalid(path, 'unrecognised dataset payload shape');
}

/** Normalise a time-series-set payload (one or more foundation series). */
export function normalizeSeriesSet(value, path = '$') {
  const dataset = normalizeDatasetPayload(value, path);
  return { series: dataset.series };
}

/** Parse delimited records into `{value, quoted}` cells (strict RFC 4180). */
export function parseDelimitedRecords(text, delimiter = ',') {
  let source = String(text);
  if (source.charCodeAt(0) === 0xfeff) source = source.slice(1);
  const records = [];
  let record = [];
  let field = '';
  let quoted = false;
  let wasQuoted = false;
  let afterQuote = false;
  for (let index = 0; index < source.length; index += 1) {
    const char = source[index];
    if (quoted) {
      if (char === '"') {
        if (source[index + 1] === '"') {
          field += '"';
          index += 1;
        } else {
          quoted = false;
          afterQuote = true;
        }
      } else {
        field += char;
      }
      continue;
    }
    if (afterQuote && char !== delimiter && char !== '\n' && char !== '\r') {
      throw invalid('$', `unexpected ${JSON.stringify(char)} after closing quote`);
    }
    if (char === '"' && field === '' && !afterQuote) {
      quoted = true;
      wasQuoted = true;
    } else if (char === delimiter) {
      record.push({ value: field, quoted: wasQuoted });
      field = '';
      wasQuoted = false;
      afterQuote = false;
    } else if (char === '\n' || char === '\r') {
      if (char === '\r' && source[index + 1] === '\n') index += 1;
      record.push({ value: field, quoted: wasQuoted });
      records.push(record);
      record = [];
      field = '';
      wasQuoted = false;
      afterQuote = false;
    } else {
      field += char;
    }
  }
  if (quoted) throw invalid('$', 'unterminated quoted field');
  if (field !== '' || record.length > 0 || wasQuoted) {
    record.push({ value: field, quoted: wasQuoted });
    records.push(record);
  }
  return records;
}

/** Parse CSV/TSV text into a foundation dataset (wide or long layout). */
export function parseDelimitedDataset(text, delimiter = ',') {
  if (delimiter !== ',' && delimiter !== '\t') {
    throw invalid('$', `unsupported delimiter ${JSON.stringify(delimiter)}; expected "," or "\\t"`);
  }
  const source = String(text);
  const parsed =
    delimiter === '\t' ? core.datasetFromTsvText(source) : core.datasetFromCsvText(source);
  return parseFoundation(parsed);
}

function sniffDelimiter(text) {
  for (const line of String(text).split(/\r?\n/)) {
    if (line.trim() === '' || line.startsWith('#')) continue;
    return line.includes('\t') && !line.includes(',') ? '\t' : ',';
  }
  return ',';
}

/** Parse delimited or JSON dataset text. */
export function parseDatasetText(text, options = {}) {
  const mediaType = options.mediaType;
  const trimmed = String(text).trimStart();
  if (mediaType?.includes('json') || trimmed.startsWith('{') || trimmed.startsWith('[')) {
    return parseFoundation(core.datasetFromJsonText(String(text)));
  }
  const delimiter =
    options.delimiter ??
    (mediaType?.includes('tab') || mediaType?.includes('tsv') ? '\t' : sniffDelimiter(text));
  return parseDelimitedDataset(text, delimiter);
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

const I64_MIN = -(2n ** 63n);
const I64_MAX = 2n ** 63n - 1n;

// An Int64 column holds signed 64-bit integers. bigint cells outside that
// range (u64 seeds, for example) are not representable there and fall
// through to Utf8, where the adapter writes their exact decimal text.
function isInt64Value(value) {
  if (typeof value === 'bigint') return value >= I64_MIN && value <= I64_MAX;
  // i64 bounds as numbers: -2^63 is exact, 2^63 is the exclusive limit.
  return (
    typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= -9223372036854775808 &&
    value < 9223372036854775808
  );
}

/** Infer the columnar type of a list of JS values. */
export function inferColumnType(values) {
  const present = values.filter((value) => value !== null && value !== undefined);
  if (present.length === 0) return 'Utf8';
  if (present.every(isInt64Value)) return 'Int64';
  if (present.every((value) => typeof value === 'number' || value === 'NaN')) return 'Float64';
  if (present.every((value) => typeof value === 'boolean')) return 'Boolean';
  return 'Utf8';
}

/** Build a table from named columns, validating equal lengths. */
export function tableFromColumns(columns, metadata = {}) {
  const normalised = columns.map((column, index) => {
    if (!isPlainObject(column) || typeof column.name !== 'string' || column.name === '') {
      throw invalid(`$.columns[${index}]`, 'column needs a non-empty name');
    }
    if (!Array.isArray(column.values)) throw invalid(`$.columns[${index}]`, 'column needs values');
    return {
      name: column.name,
      type: column.type ?? inferColumnType(column.values),
      values: column.values,
    };
  });
  const names = new Set();
  for (const column of normalised) {
    if (names.has(column.name)) throw invalid('$.columns', `duplicate column ${column.name}`);
    names.add(column.name);
  }
  const rowCount = normalised.length === 0 ? 0 : normalised[0].values.length;
  for (const column of normalised) {
    if (column.values.length !== rowCount) {
      throw invalid('$.columns', `column ${column.name} has a different length`);
    }
  }
  return { metadata, columns: normalised, row_count: rowCount };
}

/** Build a table from an array of row objects. */
export function tableFromRows(rows) {
  if (!Array.isArray(rows)) throw invalid('$', 'rows must be an array');
  const names = [];
  const seen = new Set();
  for (const row of rows) {
    if (!isPlainObject(row)) throw invalid('$', 'each row must be an object');
    for (const name of Object.keys(row)) {
      if (!seen.has(name)) {
        seen.add(name);
        names.push(name);
      }
    }
  }
  const columns = names.map((name) => ({
    name,
    values: rows.map((row) =>
      Object.prototype.hasOwnProperty.call(row, name) ? row[name] : null,
    ),
  }));
  return tableFromColumns(columns);
}

/** Rows of a table as plain objects (row_count is optional in payloads). */
export function tableRows(table) {
  const rowCount =
    Number.isInteger(table.row_count) && table.row_count >= 0
      ? table.row_count
      : table.columns.reduce((max, column) => Math.max(max, column.values.length), 0);
  const rows = [];
  for (let index = 0; index < rowCount; index += 1) {
    // Column names are user-controlled: a null prototype keeps a column
    // named `__proto__` an ordinary key of every row.
    const row = Object.create(null);
    for (const column of table.columns) row[column.name] = column.values[index];
    rows.push(row);
  }
  return rows;
}

/** Convert a foundation dataset to the long table layout. */
export function datasetToTable(dataset) {
  return parseFoundation(core.datasetToTableText(foundationText(dataset)));
}

/** Convert a table (wide or long) back to a foundation dataset. */
export function tableToDataset(table) {
  if (!isPlainObject(table) || !Array.isArray(table.columns)) {
    throw invalid('$', 'expected a table with columns');
  }
  // The foundation's long/wide layouts are typed: timestamp is Int64,
  // series_id Utf8, every value column Float64. A JS table built from
  // integers would otherwise be rejected as Int64 where Float64 is
  // required.
  const columns = table.columns.map((column) => {
    if (column.name === 'timestamp') return { ...column, type: 'Int64' };
    if (column.name === 'series_id') return { ...column, type: 'Utf8' };
    return { ...column, type: 'Float64' };
  });
  return parseFoundation(
    core.tableToDatasetText(foundationText({ ...table, columns })),
  );
}

/** Convert a table to an array of JSON row objects. */
export function tableToJsonRows(table) {
  return tableRows(table);
}

/** Canonical JSON for a foundation dataset payload. */
export function datasetToJson(dataset) {
  return core.datasetToJsonText(foundationText(dataset));
}

/** Canonical JSON for any payload. */
export function payloadToCanonicalJson(payload) {
  return canonicalJson(payload);
}
