// Typed multi-series dataset payloads, wide/long table bridges, and the
// text parsers shared by the browser and Node engines.
//
// A dataset is `{ metadata, series: [{ key, timestamps_ms, values }] }`.
// Series are kept in ascending key order; rows inside a series keep
// their input order and must already be strictly increasing in time.
// Null samples are represented as gaps (a shorter timestamps/values
// pair), never as NaN sentinels.

import { canonicalJson, canonicalJsonPretty, isPlainObject, compareScalars } from './json.js';
import { ERROR_CODES, WorkflowError } from './errors.js';

function invalid(path, message) {
  return new WorkflowError(ERROR_CODES.INVALID_TABLE, `${path}: ${message}`, { path });
}

// The shared Rust contract (docs/workflow-foundation.md §6.2): label
// names and values keep only [A-Za-z0-9_.~-] and percent-encode every
// other UTF-8 byte as uppercase %XX, so `|` and `=` inside a label cannot
// break parsing. A bare id with no `=` means `series=<id>`.

function percentEncode(text) {
  let output = '';
  for (const byte of new TextEncoder().encode(String(text))) {
    const char = String.fromCharCode(byte);
    if (/[A-Za-z0-9_.~-]/.test(char)) output += char;
    else output += `%${byte.toString(16).toUpperCase().padStart(2, '0')}`;
  }
  return output;
}

function percentDecode(text) {
  const source = String(text);
  const bytes = [];
  for (let index = 0; index < source.length; ) {
    const pair = source.slice(index + 1, index + 3);
    if (source[index] === '%' && /^[0-9A-Fa-f]{2}$/.test(pair)) {
      bytes.push(Number.parseInt(pair, 16));
      index += 3;
      continue;
    }
    // Decode whole code points so surrogate pairs stay one character.
    const char = String.fromCodePoint(source.codePointAt(index));
    bytes.push(...new TextEncoder().encode(char));
    index += char.length;
  }
  return new TextDecoder().decode(new Uint8Array(bytes));
}

function formatSeriesKey(pairs) {
  return pairs
    .slice()
    .sort((left, right) => compareScalars(left[0], right[0]))
    .map(([name, value]) => `${percentEncode(name)}=${percentEncode(value)}`)
    .join('|');
}

/** Canonical `label=value|...` series key (sorted by label name). */
export function canonicalSeriesKey(labels) {
  if (typeof labels === 'string') {
    if (labels === '') return '';
    const pairs = labels.split('|').map((chunk) => {
      const index = chunk.indexOf('=');
      return index > 0
        ? [percentDecode(chunk.slice(0, index)), percentDecode(chunk.slice(index + 1))]
        : ['series', percentDecode(chunk)];
    });
    return formatSeriesKey(pairs);
  }
  if (!isPlainObject(labels)) return '';
  return formatSeriesKey(Object.entries(labels).map(([name, value]) => [name, String(value)]));
}

function labelsFromKey(key) {
  const labels = {};
  if (!key) return labels;
  for (const chunk of String(key).split('|')) {
    const index = chunk.indexOf('=');
    if (index > 0) {
      labels[percentDecode(chunk.slice(0, index))] = percentDecode(chunk.slice(index + 1));
    } else if (chunk.length > 0) {
      labels.series = percentDecode(chunk);
    }
  }
  return labels;
}

// Quoted delimited cells stay text (so strings round-trip); numeric
// text is coerced here, where the payload demands a number.
function numericOf(value) {
  if (typeof value === 'bigint') return Number(value);
  if (typeof value === 'string') {
    // Only decimal text, matching the CSV inference (Number() alone
    // would also accept hex, binary and Infinity spellings).
    const trimmed = value.trim();
    if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(trimmed)) return Number.NaN;
    return Number(trimmed);
  }
  return value;
}

function timestampOf(value, path) {
  const number = numericOf(value);
  if (typeof number !== 'number' || !Number.isFinite(number) || !Number.isInteger(number)) {
    throw invalid(path, `expected an integer epoch-ms timestamp, found ${String(value)}`);
  }
  return number;
}

function valueOf(value, path) {
  const number = numericOf(value);
  if (typeof number !== 'number' || !Number.isFinite(number)) {
    throw invalid(path, `expected a finite number, found ${String(value)}`);
  }
  return number;
}

function pick(object, names) {
  for (const name of names) {
    if (object[name] !== undefined) return object[name];
  }
  return undefined;
}

/**
 * Validate a normalised series list: non-empty unique keys, equal-length
 * arrays, strictly increasing integer timestamps and finite values.
 */
export function validateSeriesList(series, path = '$.series') {
  if (!Array.isArray(series)) throw invalid(path, 'series must be an array');
  const seen = new Set();
  series.forEach((item, index) => {
    const at = `${path}[${index}]`;
    if (!isPlainObject(item)) throw invalid(at, 'series entries must be objects');
    if (typeof item.key !== 'string' || item.key === '') {
      throw invalid(at, 'series key must be a non-empty string');
    }
    if (seen.has(item.key)) throw invalid(at, `duplicate series key ${item.key}`);
    seen.add(item.key);
    if (!Array.isArray(item.timestamps_ms) || !Array.isArray(item.values)) {
      throw invalid(at, 'series needs timestamps_ms and values arrays');
    }
    if (item.timestamps_ms.length !== item.values.length) {
      throw invalid(at, 'timestamps and values must have equal length');
    }
    for (let point = 0; point < item.timestamps_ms.length; point += 1) {
      const time = item.timestamps_ms[point];
      if (!Number.isInteger(time)) {
        throw invalid(`${at}.timestamps_ms[${point}]`, 'expected an integer epoch-ms timestamp');
      }
      if (point > 0 && time <= item.timestamps_ms[point - 1]) {
        throw invalid(at, 'timestamps must be strictly increasing');
      }
      const value = item.values[point];
      if (typeof value !== 'number' || !Number.isFinite(value)) {
        throw invalid(`${at}.values[${point}]`, 'expected a finite number');
      }
    }
  });
  return series;
}

function normalizeOneSeries(entry, index, path) {
  if (Array.isArray(entry)) {
    const timestamps = [];
    const values = [];
    entry.forEach((point, pointIndex) => {
      if (Array.isArray(point) && point.length >= 2) {
        timestamps.push(timestampOf(point[0], `${path}[${pointIndex}][0]`));
        values.push(valueOf(point[1], `${path}[${pointIndex}][1]`));
      } else if (isPlainObject(point)) {
        timestamps.push(
          timestampOf(pick(point, ['timestamp', 'timestamp_ms', 'time', 'x']), `${path}[${pointIndex}]`),
        );
        values.push(valueOf(pick(point, ['value', 'y']), `${path}[${pointIndex}]`));
      } else {
        throw invalid(`${path}[${pointIndex}]`, 'expected [timestamp, value] or {timestamp, value}');
      }
    });
    return { key: index === 0 ? 'series' : `series_${index}`, timestamps_ms: timestamps, values };
  }
  if (!isPlainObject(entry)) throw invalid(path, 'series entries must be objects or arrays');
  const key =
    typeof entry.key === 'string'
      ? entry.key
      : entry.labels !== undefined
        ? canonicalSeriesKey(entry.labels)
        : index === 0
          ? 'series'
          : `series_${index}`;
  if (key === '') throw invalid(path, 'series key must be a non-empty string');
  const rawTimestamps = pick(entry, ['timestamps_ms', 'timestamps', 'time', 'timestamp', 'x']);
  const rawValues = pick(entry, ['values', 'value', 'y']);
  if (!Array.isArray(rawTimestamps) || !Array.isArray(rawValues)) {
    if (Array.isArray(entry.points)) {
      return normalizeOneSeries(entry.points, index, path);
    }
    throw invalid(path, 'series needs timestamps and values arrays');
  }
  if (rawTimestamps.length !== rawValues.length) {
    throw invalid(path, 'timestamps and values must have equal length');
  }
  const timestamps = rawTimestamps.map((value, at) => timestampOf(value, `${path}.timestamps_ms[${at}]`));
  const values = rawValues.map((value, at) => valueOf(value, `${path}.values[${at}]`));
  for (let at = 1; at < timestamps.length; at += 1) {
    if (timestamps[at] <= timestamps[at - 1]) {
      throw invalid(path, 'timestamps must be strictly increasing');
    }
  }
  return { key, timestamps_ms: timestamps, values };
}

/** Normalise any accepted dataset payload into `{metadata, series}`. */
export function normalizeDatasetPayload(value, path = '$', options = {}) {
  if (value === undefined || value === null) {
    return { metadata: {}, series: [] };
  }
  if (typeof value === 'string' || value instanceof Uint8Array) {
    const text = typeof value === 'string' ? value : new TextDecoder().decode(value);
    return parseDatasetText(text, options);
  }
  if (Array.isArray(value)) {
    if (value.length === 0) return { metadata: {}, series: [] };
    const pointList = value.every(
      (item) =>
        Array.isArray(item) ||
        (isPlainObject(item) &&
          (item.timestamp !== undefined || item.timestamp_ms !== undefined) &&
          item.series_id === undefined),
    );
    if (pointList) {
      const series = validateSeriesList([normalizeOneSeries(value, 0, path)], path);
      return { metadata: {}, series };
    }
    return tableToDataset(tableFromRows(value));
  }
  if (!isPlainObject(value)) throw invalid(path, 'expected an object, array or text dataset');
  if (Array.isArray(value.series)) {
    if (value.metadata !== undefined && value.metadata !== null && !isPlainObject(value.metadata)) {
      throw invalid(`${path}.metadata`, 'expected an object');
    }
    const metadata = isPlainObject(value.metadata) ? value.metadata : {};
    const series = value.series
      .map((entry, index) => normalizeOneSeries(entry, index, `${path}.series[${index}]`))
      .sort((left, right) => compareScalars(left.key, right.key));
    return { metadata, series: validateSeriesList(series, `${path}.series`) };
  }
  if (Array.isArray(value.columns)) {
    return tableToDataset(value);
  }
  if (value.timestamps_ms !== undefined || value.timestamps !== undefined || value.values !== undefined) {
    const series = validateSeriesList([normalizeOneSeries(value, 0, path)], path);
    return { metadata: {}, series };
  }
  if (Array.isArray(value.rows)) {
    return tableToDataset(tableFromRows(value.rows));
  }
  throw invalid(path, 'unrecognised dataset payload shape');
}

/** Normalise a time-series-set payload (one or more series). */
export function normalizeSeriesSet(value, path = '$') {
  const dataset = normalizeDatasetPayload(value, path);
  return { series: dataset.series };
}

function inferCell(text, quoted) {
  // A quoted field is text, whatever it looks like: that is what makes
  // the writer's force-quoted strings round-trip ("123" stays "123",
  // "" stays "", "true" stays "true"). Unquoted fields keep the
  // documented numeric/boolean inference; an unquoted empty field is null.
  if (quoted) return text;
  if (text === '') return null;
  const trimmed = text.trim();
  if (trimmed === 'NaN') return Number.NaN;
  if (trimmed === 'true') return true;
  if (trimmed === 'false') return false;
  if (trimmed !== '' && /^[+-]?\d+$/.test(trimmed)) return Number(trimmed);
  if (trimmed !== '' && /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(trimmed)) {
    return Number(trimmed);
  }
  return text;
}

/** Parse delimited text into records of `{value, quoted}` cells. */
export function parseDelimitedRecords(text, delimiter = ',') {
  const records = [];
  let record = [];
  let field = '';
  let quoted = false;
  let wasQuoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (quoted) {
      if (char === '"') {
        if (text[index + 1] === '"') {
          field += '"';
          index += 1;
        } else {
          quoted = false;
        }
      } else {
        field += char;
      }
      continue;
    }
    if (char === '"' && field === '') {
      quoted = true;
      wasQuoted = true;
    } else if (char === delimiter) {
      record.push({ value: field, quoted: wasQuoted });
      field = '';
      wasQuoted = false;
    } else if (char === '\n' || char === '\r') {
      if (char === '\r' && text[index + 1] === '\n') index += 1;
      record.push({ value: field, quoted: wasQuoted });
      records.push(record);
      record = [];
      field = '';
      wasQuoted = false;
    } else {
      field += char;
    }
  }
  if (field !== '' || record.length > 0 || wasQuoted) {
    record.push({ value: field, quoted: wasQuoted });
    records.push(record);
  }
  return records;
}

function isBlankRecord(record) {
  return record.length === 1 && record[0].value === '' && !record[0].quoted;
}

/** Parse CSV/TSV text into a dataset (wide or long layout). */
export function parseDelimitedDataset(text, delimiter = ',') {
  let source = text;
  if (source.charCodeAt(0) === 0xfeff) source = source.slice(1);
  const records = parseDelimitedRecords(source, delimiter).filter((record) => !isBlankRecord(record));
  let metadata = {};
  let index = 0;
  while (index < records.length) {
    const first = records[index][0];
    if (!first.quoted && first.value.startsWith('#')) {
      const match = first.value.match(/^#\s*omni-metadata:\s*(.*)$/);
      if (match) {
        try {
          metadata = JSON.parse(match[1]);
        } catch (error) {
          throw invalid('$', `invalid omni-metadata JSON: ${error.message}`);
        }
      }
      index += 1;
      continue;
    }
    break;
  }
  if (index >= records.length) return { metadata, series: [] };
  const header = records[index].map((cell) => cell.value);
  index += 1;
  const dataRecords = records.slice(index);
  const rows = dataRecords.map((record) => record.map((cell) => inferCell(cell.value, cell.quoted)));
  const lower = header.map((name) => name.toLowerCase());
  const timestampIndex = lower.indexOf('timestamp');
  if (timestampIndex < 0) throw invalid('$', 'delimited input needs a timestamp column');
  const seriesIndex = lower.indexOf('series_id');
  const valueIndex = lower.indexOf('value');
  const series = [];
  if (seriesIndex >= 0 && valueIndex >= 0) {
    const groups = new Map();
    rows.forEach((row, rowIndex) => {
      const timestamp = row[timestampIndex];
      // series_id is a Utf8 column from the header: use the raw field
      // text so a numeric-looking key such as `123` or `001` keeps its
      // exact digits instead of being re-inferred as a number.
      const key = dataRecords[rowIndex][seriesIndex].value;
      if (key === '') throw invalid(`$.rows[${rowIndex}]`, 'series_id must be a non-empty string');
      const raw = row[valueIndex];
      if (raw === null) return;
      const time = timestampOf(timestamp, `$.rows[${rowIndex}].timestamp`);
      const value = valueOf(raw, `$.rows[${rowIndex}].value`);
      if (!groups.has(key)) groups.set(key, { timestamps: [], values: [] });
      groups.get(key).timestamps.push(time);
      groups.get(key).values.push(value);
    });
    for (const key of [...groups.keys()].sort(compareScalars)) {
      const group = groups.get(key);
      series.push({ key, timestamps_ms: group.timestamps, values: group.values });
    }
    return { metadata, series: validateSeriesList(series, '$.series') };
  }
  const valueColumns = header
    .map((name, column) => ({ name, column }))
    .filter(({ column }) => column !== timestampIndex);
  for (const { name, column } of valueColumns) {
    const timestamps = [];
    const values = [];
    rows.forEach((row, rowIndex) => {
      const raw = row[column];
      if (raw === null || raw === '') return;
      timestamps.push(timestampOf(row[timestampIndex], `$.rows[${rowIndex}].timestamp`));
      values.push(valueOf(raw, `$.rows[${rowIndex}].${name}`));
    });
    const key = valueColumns.length === 1 && name === 'value' ? 'series' : name;
    series.push({ key, timestamps_ms: timestamps, values });
  }
  series.sort((left, right) => compareScalars(left.key, right.key));
  return { metadata, series: validateSeriesList(series, '$.series') };
}

// A TSV file has no media type when it arrives through a plain --input
// path, so sniff the header: a tab-separated first data line with no
// comma is TSV. JSON text is detected before this runs.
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
  const trimmed = text.trimStart();
  if (mediaType?.includes('json') || trimmed.startsWith('{') || trimmed.startsWith('[')) {
    let parsed;
    try {
      parsed = JSON.parse(text);
    } catch (error) {
      throw invalid('$', `invalid JSON dataset: ${error.message}`);
    }
    return normalizeDatasetPayload(parsed);
  }
  const delimiter =
    options.delimiter ??
    (mediaType?.includes('tab') || mediaType?.includes('tsv') ? '\t' : sniffDelimiter(text));
  return parseDelimitedDataset(text, delimiter);
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

/** Infer the columnar type of a list of JS values. */
export function inferColumnType(values) {
  const present = values.filter((value) => value !== null && value !== undefined);
  // An empty `every` is vacuously true, so an all-null column would
  // otherwise be typed Boolean; with no evidence Utf8 is the honest type.
  if (present.length === 0) return 'Utf8';
  if (present.every((value) => typeof value === 'boolean')) return 'Boolean';
  if (present.every((value) => typeof value === 'number' && Number.isInteger(value))) return 'Int64';
  if (present.every((value) => typeof value === 'number')) return 'Float64';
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
    values: rows.map((row) => (row[name] === undefined ? null : row[name])),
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
    const row = {};
    for (const column of table.columns) row[column.name] = column.values[index];
    rows.push(row);
  }
  return rows;
}

/** Convert a dataset to the long table layout. */
export function datasetToTable(dataset) {
  const timestamps = [];
  const seriesIds = [];
  const values = [];
  for (const series of dataset.series) {
    for (let index = 0; index < series.timestamps_ms.length; index += 1) {
      timestamps.push(series.timestamps_ms[index]);
      seriesIds.push(series.key);
      values.push(series.values[index]);
    }
  }
  return {
    metadata: dataset.metadata ?? {},
    columns: [
      { name: 'timestamp', type: 'Int64', values: timestamps },
      { name: 'series_id', type: 'Utf8', values: seriesIds },
      { name: 'value', type: 'Float64', values },
    ],
    row_count: timestamps.length,
  };
}

/** Convert a table (wide or long) back to a dataset. */
export function tableToDataset(table) {
  if (!isPlainObject(table) || !Array.isArray(table.columns)) {
    throw invalid('$', 'expected a table with columns');
  }
  const names = table.columns.map((column) => column.name.toLowerCase());
  const timestampIndex = names.indexOf('timestamp');
  if (timestampIndex < 0) throw invalid('$', 'table needs a timestamp column');
  const timestampColumn = table.columns[timestampIndex];
  const seriesIndex = names.indexOf('series_id');
  const valueIndex = names.indexOf('value');
  const metadata = isPlainObject(table.metadata) ? table.metadata : {};
  const series = [];
  if (seriesIndex >= 0 && valueIndex >= 0) {
    const groups = new Map();
    const seriesColumn = table.columns[seriesIndex];
    const valueColumn = table.columns[valueIndex];
    for (let row = 0; row < timestampColumn.values.length; row += 1) {
      const raw = valueColumn.values[row];
      if (raw === null) continue;
      // series_id is Utf8: coerce scalars, but never invent a key.
      const rawKey = seriesColumn.values[row];
      if (rawKey === null || rawKey === undefined || rawKey === '') {
        throw invalid(`$.rows[${row}]`, 'series_id must be a non-empty string');
      }
      const key = String(rawKey);
      if (!groups.has(key)) groups.set(key, { timestamps: [], values: [] });
      groups.get(key).timestamps.push(timestampOf(timestampColumn.values[row], `$.rows[${row}]`));
      groups.get(key).values.push(valueOf(raw, `$.rows[${row}].value`));
    }
    for (const key of [...groups.keys()].sort(compareScalars)) {
      const group = groups.get(key);
      series.push({ key, timestamps_ms: group.timestamps, values: group.values });
    }
    return { metadata, series: validateSeriesList(series, '$.series') };
  }
  const valueColumns = table.columns.filter((column, index) => index !== timestampIndex);
  for (const column of valueColumns) {
    const timestamps = [];
    const values = [];
    for (let row = 0; row < timestampColumn.values.length; row += 1) {
      const raw = column.values[row];
      if (raw === null || raw === '') continue;
      timestamps.push(timestampOf(timestampColumn.values[row], `$.rows[${row}]`));
      values.push(valueOf(raw, `$.rows[${row}].${column.name}`));
    }
    series.push({
      key: valueColumns.length === 1 && column.name === 'value' ? 'series' : column.name,
      timestamps_ms: timestamps,
      values,
    });
  }
  series.sort((left, right) => compareScalars(left.key, right.key));
  return { metadata, series: validateSeriesList(series, '$.series') };
}

/** Convert a table to an array of JSON row objects. */
export function tableToJsonRows(table) {
  return tableRows(table);
}

/** Pretty canonical JSON for a dataset payload. */
export function datasetToJson(dataset) {
  return canonicalJsonPretty(dataset);
}

/** Compact canonical JSON for any payload. */
export function payloadToCanonicalJson(payload) {
  return canonicalJson(payload);
}

/** Export the label parser for nodes that build keys. */
export function labelsOfSeriesKey(key) {
  return labelsFromKey(key);
}
