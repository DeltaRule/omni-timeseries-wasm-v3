// CSV/TSV/JSON output adapters.
//
// Delimited output uses the long layout for datasets and series
// (`timestamp,series_id,value`) because it preserves every series key,
// and the table's own columns for table payloads. Metadata travels as a
// leading `# omni-metadata: <canonical JSON>` record, exactly the form
// the shared parser understands.

import {
  datasetToTable,
  tableFromColumns,
  tableRows,
} from './dataset.js';
import { canonicalJson, canonicalJsonPretty, isPlainObject } from './json.js';

function quote(text, delimiter, force = false) {
  const value = String(text);
  if (
    force ||
    value.includes(delimiter) ||
    value.includes('"') ||
    value.includes('\n') ||
    value.includes('\r') ||
    value.startsWith('#')
  ) {
    return `"${value.replaceAll('"', '""')}"`;
  }
  return value;
}

// Mirrors the parser's unquoted inference: an empty field is null and
// numeric/boolean/NaN-looking text becomes a non-string. Such strings are
// force-quoted so CSV/TSV output reads back as the same string.
function needsStringQuote(text) {
  if (text === '') return true;
  const trimmed = text.trim();
  if (trimmed === '') return false;
  if (trimmed === 'NaN' || trimmed === 'true' || trimmed === 'false') return true;
  return (
    /^[+-]?\d+$/.test(trimmed) ||
    /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(trimmed)
  );
}

function formatCell(value) {
  if (value === null || value === undefined) return '';
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return 'NaN';
    if (!Number.isFinite(value)) throw new Error('cannot write an infinite number to delimited output');
    return String(value);
  }
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  return String(value);
}

// `row_count` is optional in the published TablePayload type (the Rust
// foundation always records it). Deriving it from the columns keeps a
// hand-built table from silently serializing as a header-only file.
function rowCountOf(table) {
  if (Number.isInteger(table.row_count) && table.row_count >= 0) return table.row_count;
  return table.columns.reduce((max, column) => Math.max(max, column.values.length), 0);
}

/** Serialise a table to CSV/TSV text. */
export function tableToDelimited(table, delimiter = ',', options = {}) {
  const lines = [];
  if (options.includeMetadata !== false && table.metadata !== null && table.metadata !== undefined) {
    lines.push(`# omni-metadata: ${canonicalJson(table.metadata)}`);
  }
  lines.push(table.columns.map((column) => quote(column.name, delimiter)).join(delimiter));
  const rowCount = rowCountOf(table);
  for (let row = 0; row < rowCount; row += 1) {
    lines.push(
      table.columns
        .map((column) => {
          const value = column.values[row];
          if (value === null || value === undefined) return '';
          const text = formatCell(value);
          return quote(text, delimiter, typeof value === 'string' && needsStringQuote(text));
        })
        .join(delimiter),
    );
  }
  return `${lines.join('\n')}\n`;
}

/** Serialise a dataset payload to long CSV/TSV text. */
export function datasetToDelimited(dataset, delimiter = ',') {
  const table = datasetToTable(dataset);
  return tableToDelimited(table, delimiter);
}

function seriesToTable(seriesSet) {
  // A TimeSeriesSet carries no dataset metadata, so do not invent an
  // `# omni-metadata: {}` header for it.
  return { ...datasetToTable({ metadata: {}, series: seriesSet.series ?? [] }), metadata: null };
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
    const names = ['series_id', ...Object.keys(metrics.series[0]).filter((name) => name !== 'kind')];
    const rows = metrics.series.map((item, index) => ({
      series_id: item.key ?? `series_${index}`,
      ...Object.fromEntries(Object.entries(item).filter(([name]) => name !== 'kind' && name !== 'key')),
    }));
    return tableFromColumns(
      names.map((name) => ({ name, values: rows.map((row) => (row[name] === undefined ? null : row[name])) })),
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
  if (payload.kind === 'Dataset' || (Array.isArray(payload.series) && payload.metadata !== undefined)) {
    return datasetToTable(payload);
  }
  // Check the typed payloads before the generic series shape: a
  // Forecast's series also have timestamps_ms/values, but its table must
  // carry the lower/upper intervals, not just the point values.
  if (payload.kind === 'Forecast') return forecastToTable(payload);
  if (payload.kind === 'Metrics') return metricsToTable(payload);
  // An empty series array is still a valid (empty) long table: the
  // header-only CSV is the honest rendering, not a `key,value` dump of
  // the payload's own fields.
  if (
    Array.isArray(payload.series) &&
    payload.series.every(
      (item) => item && Array.isArray(item.timestamps_ms) && Array.isArray(item.values),
    )
  ) {
    return seriesToTable(payload);
  }
  if (Array.isArray(payload) && payload.every((row) => isPlainObject(row))) {
    const names = [...new Set(payload.flatMap((row) => Object.keys(row)))];
    return tableFromColumns(names.map((name) => ({ name, values: payload.map((row) => row[name] ?? null) })));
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
  if (format === 'json') return canonicalJsonPretty(payload);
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
