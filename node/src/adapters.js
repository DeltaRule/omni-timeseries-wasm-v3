// CSV/TSV/JSON output adapters.
//
// Delimited bytes are rendered by the shared Rust foundation (via
// wasm-core/), so quoting, null handling and type rendering match
// src/workflow/adapters.rs exactly. Datasets use the long layout
// (`timestamp,series_id,value`) because it preserves every series key;
// tables keep their own columns. Metadata travels as the foundation's
// leading `# omni-metadata: <canonical JSON>` record.

import {
  datasetToTable,
  emptyDatasetMetadata,
  inferColumnType,
  normalizeDatasetPayload,
  tableFromColumns,
  tableRows,
} from './dataset.js';
import { canonicalJson, canonicalJsonPretty, isPlainObject } from './json.js';
import * as core from './wasm/core.js';

// A table cell must be one of the foundation's scalar JSON values. Payloads
// built from arbitrary executor output can still hold nested objects or
// arrays (Metrics details, for example): render those as canonical JSON text
// in Utf8 columns instead of failing the whole write. Numeric/bool cells in
// a Utf8 column are stringified the same way the JSON writer would.
function cellForType(value, type) {
  if (value === undefined || value === null) return null;
  if (type !== 'Utf8') return value;
  if (typeof value === 'string') return value;
  if (typeof value === 'number' && Number.isNaN(value)) return 'NaN';
  return canonicalJson(value);
}

function tableJson(table) {
  const rowCount =
    Number.isInteger(table.row_count) && table.row_count >= 0
      ? table.row_count
      : table.columns.reduce((max, column) => Math.max(max, column.values.length), 0);
  return {
    metadata: table.metadata === undefined ? null : table.metadata,
    columns: table.columns.map((column) => {
      const type = column.type ?? inferColumnType(column.values);
      return {
        name: column.name,
        type,
        values: column.values.map((value) => cellForType(value, type)),
      };
    }),
    row_count: rowCount,
  };
}

/** Serialise a table to CSV/TSV text through the shared adapter. */
export function tableToDelimited(table, delimiter = ',', options = {}) {
  if (delimiter !== ',' && delimiter !== '\t') {
    throw new Error(`unsupported delimiter ${JSON.stringify(delimiter)}; expected "," or "\\t"`);
  }
  const payload = tableJson(options.includeMetadata === false ? { ...table, metadata: null } : table);
  const text = canonicalJson(payload);
  return delimiter === '\t' ? core.tableToTsvText(text) : core.tableToCsvText(text);
}

function datasetPayloadOf(payload) {
  if (payload === null || payload === undefined) return null;
  if (
    (payload.kind === 'Dataset' || payload.kind === 'TimeSeriesSet') &&
    Array.isArray(payload.series)
  ) {
    return normalizeDatasetPayload({
      dataset: payload.dataset ?? emptyDatasetMetadata(),
      series: payload.series,
    });
  }
  if (
    Array.isArray(payload.series) &&
    payload.kind === undefined &&
    payload.series.every(
      (item) =>
        item &&
        Array.isArray(item.timestamps_ms ?? item.timestamps) &&
        Array.isArray(item.values ?? item.value),
    )
  ) {
    return normalizeDatasetPayload(payload);
  }
  return null;
}

/** Serialise a dataset payload to long CSV/TSV text. */
export function datasetToDelimited(dataset, delimiter = ',') {
  if (delimiter !== ',' && delimiter !== '\t') {
    throw new Error(`unsupported delimiter ${JSON.stringify(delimiter)}; expected "," or "\\t"`);
  }
  const normalised = datasetPayloadOf(dataset) ?? normalizeDatasetPayload(dataset);
  const text = core.datasetToJsonText(canonicalJson(normalised));
  return delimiter === '\t' ? core.datasetToTsvText(text) : core.datasetToCsvText(text);
}

/** Convert a Forecast payload to a table. */
export function forecastToTable(forecast) {
  const rows = [];
  for (const series of forecast.series ?? []) {
    for (let index = 0; index < series.timestamps_ms.length; index += 1) {
      rows.push({
        timestamp: series.timestamps_ms[index],
        series_id: series.key,
        value: series.values[index],
        lower: series.lower?.[index] ?? null,
        upper: series.upper?.[index] ?? null,
      });
    }
  }
  return rows.length === 0
    ? tableFromColumns([
        { name: 'timestamp', values: [] },
        { name: 'series_id', values: [] },
        { name: 'value', values: [] },
        { name: 'lower', values: [] },
        { name: 'upper', values: [] },
      ])
    : tableFromColumns(
        Object.keys(rows[0]).map((name) => ({ name, values: rows.map((row) => row[name]) })),
      );
}

/** Convert a Metrics payload to a table. */
export function metricsToTable(metrics) {
  if (Array.isArray(metrics.series) && metrics.series.length > 0) {
    // `key` is the series identity: it becomes the series_id column rather
    // than an all-null duplicate column.
    const names = [
      'series_id',
      ...Object.keys(metrics.series[0]).filter((name) => name !== 'kind' && name !== 'key'),
    ];
    const rows = metrics.series.map((item, index) => ({
      series_id: item.key ?? `series_${index}`,
      ...Object.fromEntries(Object.entries(item).filter(([name]) => name !== 'kind' && name !== 'key')),
    }));
    return tableFromColumns(
      names.map((name) => ({
        name,
        values: rows.map((row) =>
          Object.prototype.hasOwnProperty.call(row, name) ? row[name] : null,
        ),
      })),
    );
  }
  const entries = Object.entries(metrics).filter(([name]) => name !== 'kind' && name !== 'series');
  return tableFromColumns([
    { name: 'metric', values: entries.map(([name]) => name) },
    {
      name: 'value',
      values: entries.map(([, value]) =>
        isPlainObject(value) || Array.isArray(value) ? canonicalJson(value) : value,
      ),
    },
  ]);
}

/** Best-effort table view of any payload. */
export function payloadToTable(payload) {
  if (payload === null || payload === undefined) return null;
  if (payload.kind === 'Table' || Array.isArray(payload.columns)) return payload;
  // Check the typed payloads before the generic series shape: a
  // Forecast's series also have timestamps_ms/values, but its table must
  // carry the lower/upper intervals, not just the point values.
  if (payload.kind === 'Forecast') return forecastToTable(payload);
  if (payload.kind === 'Metrics') return metricsToTable(payload);
  const dataset = datasetPayloadOf(payload);
  if (dataset) return datasetToTable(dataset);
  if (Array.isArray(payload) && payload.every((row) => isPlainObject(row))) {
    const names = [...new Set(payload.flatMap((row) => Object.keys(row)))];
    return tableFromColumns(
      names.map((name) => ({
        name,
        values: payload.map((row) =>
          Object.prototype.hasOwnProperty.call(row, name) ? (row[name] ?? null) : null,
        ),
      })),
    );
  }
  if (isPlainObject(payload)) {
    return tableFromColumns([
      { name: 'key', values: Object.keys(payload) },
      {
        name: 'value',
        values: Object.values(payload).map((value) =>
          isPlainObject(value) || Array.isArray(value) ? canonicalJson(value) : value,
        ),
      },
    ]);
  }
  return tableFromColumns([{ name: 'value', values: [payload] }]);
}

/** Serialise any payload to the requested format. */
export function serializePayload(payload, format = 'json') {
  if (format === 'json') {
    const dataset = datasetPayloadOf(payload);
    if (dataset) return core.datasetToJsonText(canonicalJson(dataset));
    return canonicalJsonPretty(payload);
  }
  const delimiter = format === 'tsv' ? '\t' : ',';
  const table = payloadToTable(payload);
  if (table) return tableToDelimited(table, delimiter);
  return tableToDelimited(
    tableFromColumns([{ name: 'value', values: [canonicalJson(payload)] }]),
    delimiter,
  );
}

/** File extension for a format name. */
export function formatExtension(format) {
  if (format === 'tsv') return 'tsv';
  if (format === 'csv') return 'csv';
  return 'json';
}

/** Whether a payload can be written as a delimited table. */
export function isTabularPayload(payload) {
  return payloadToTable(payload) !== null;
}

export { tableRows };
