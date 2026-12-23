import test from 'node:test';
import assert from 'node:assert/strict';
import {
  normalizeDatasetPayload,
  parseDatasetText,
  parseDelimitedDataset,
  datasetToTable,
  tableToDataset,
  tableFromColumns,
  tableRows,
  canonicalSeriesKey,
  labelsOfSeriesKey,
  parseDelimitedRecords,
  seriesKeyOf,
  datasetText,
  emptyDatasetMetadata,
} from '../src/dataset.js';
import { datasetToDelimited, tableToDelimited, serializePayload } from '../src/adapters.js';

function keys(dataset) {
  return dataset.series.map((item) => seriesKeyOf(item));
}

function seriesByKey(dataset, key) {
  return dataset.series.find((item) => seriesKeyOf(item) === key);
}

test('wide CSV becomes one series per value column in structural key order', () => {
  const dataset = parseDelimitedDataset('timestamp,a,b\n0,1,10\n1000,2,20\n');
  assert.deepEqual(keys(dataset), ['series=a', 'series=b']);
  assert.deepEqual(seriesByKey(dataset, 'series=a').values, [1, 2]);
  assert.deepEqual(seriesByKey(dataset, 'series=b').timestamps_ms, [0, 1000]);
  // Series are stored in ascending key order, not header order.
  assert.deepEqual(keys(parseDelimitedDataset('timestamp,b,a\n0,10,1\n')), ['series=a', 'series=b']);
  // Dataset metadata is the foundation's closed object with every field.
  assert.deepEqual(dataset.dataset, {
    timezone: null,
    frequency: null,
    source: null,
    labels: {},
  });
});

test('long CSV groups by series_id and honours the metadata preamble', () => {
  const text = [
    '# omni-metadata: {"dataset":{"source":"unit-test"}}',
    'timestamp,series_id,value',
    '0,alpha,1',
    '1000,alpha,2',
    '0,beta,10',
    '1000,beta,20',
  ].join('\n');
  const dataset = parseDelimitedDataset(text);
  assert.equal(dataset.dataset.source, 'unit-test');
  assert.deepEqual(keys(dataset), ['series=alpha', 'series=beta']);
  assert.deepEqual(seriesByKey(dataset, 'series=beta').values, [10, 20]);
  // The preamble is a closed table-metadata schema: an unknown field is
  // rejected instead of silently dropped.
  assert.throws(
    () => parseDelimitedDataset('# omni-metadata: {"source":"unit-test"}\ntimestamp,value\n0,1\n'),
    (error) => error.code === 'INVALID_TABLE',
  );
});

test('CSV quoting, empty fields and CRLF are handled', () => {
  const text = 'timestamp,series_id,value\r\n0,"a,b",1\r\n1000,"say ""hi""",2\r\n';
  const dataset = parseDelimitedDataset(text);
  assert.deepEqual(keys(dataset), ['series=a%2Cb', 'series=say%20%22hi%22']);
  assert.deepEqual(labelsOfSeriesKey(keys(dataset)[0]), { series: 'a,b' });
});

test('JSON datasets preserve unsorted rows and null/NaN samples', () => {
  const dataset = normalizeDatasetPayload({
    dataset: { timezone: 'UTC' },
    series: [
      {
        metadata: { key: [['host', 'a']] },
        timestamps_ms: [1000, 0],
        values: [1, null],
      },
    ],
  });
  assert.equal(dataset.dataset.timezone, 'UTC');
  const series = seriesByKey(dataset, 'host=a');
  // The foundation preserves input order; order-dependent operations
  // gate on it later (that is what transform.sort is for).
  assert.deepEqual(series.timestamps_ms, [1000, 0]);
  assert.deepEqual(series.values, [1, null]);
});

test('metadata is a closed schema and series keys must be unique', () => {
  assert.throws(
    () => normalizeDatasetPayload({ dataset: { bogus: 1 }, series: [] }),
    (error) => error.code === 'INVALID_SCHEMA' && /unknown metadata field/.test(error.message),
  );
  const duplicate = {
    dataset: emptyDatasetMetadata(),
    series: [
      { metadata: { key: [['a', '1']] }, timestamps_ms: [0], values: [1] },
      { metadata: { key: [['a', '1']] }, timestamps_ms: [0], values: [2] },
    ],
  };
  assert.throws(
    () => normalizeDatasetPayload(duplicate),
    (error) => error.code === 'DUPLICATE_SERIES_KEY',
  );
});

test('all-null columns are Utf8 and an empty TimeSeriesSet is a header-only long table', () => {
  const table = tableFromColumns([{ name: 'empty', values: [null, null] }]);
  assert.equal(table.columns[0].type, 'Utf8');
  assert.equal(
    serializePayload({ kind: 'TimeSeriesSet', series: [] }, 'csv'),
    '# omni-metadata: {"dataset":{"frequency":null,"labels":{},"source":null,"timezone":null},"series":{}}\ntimestamp,series_id,value\n',
  );
});

test('datasets round-trip through the long delimited adapter', () => {
  const dataset = normalizeDatasetPayload([
    { timestamp: 0, series_id: 'a', value: 1 },
    { timestamp: 1000, series_id: 'a', value: 2 },
    { timestamp: 0, series_id: 'b', value: 3 },
  ]);
  const text = datasetToDelimited(dataset, ',');
  assert.deepEqual(parseDelimitedDataset(text), dataset);
  const tsv = datasetToDelimited(dataset, '\t');
  assert.ok(tsv.includes('\t'));
  assert.deepEqual(parseDelimitedDataset(tsv, '\t'), dataset);
});

test('table bridges preserve rows and long layout', () => {
  const dataset = normalizeDatasetPayload({
    dataset: emptyDatasetMetadata(),
    series: [
      { metadata: { key: [['series', 'a']] }, timestamps_ms: [0, 1000], values: [1.5, 2.5] },
      { metadata: { key: [['series', 'b']] }, timestamps_ms: [0], values: [3] },
    ],
  });
  const table = datasetToTable(dataset);
  assert.equal(table.row_count, 3);
  assert.deepEqual(
    table.columns.map((column) => column.name),
    ['timestamp', 'series_id', 'value'],
  );
  const back = tableToDataset(table);
  assert.deepEqual(back, dataset);
  const csv = tableToDelimited(table, ',');
  assert.match(csv, /^# omni-metadata: \{"dataset":/);
  assert.match(csv, /^timestamp,series_id,value$/m);
});

test('canonical series keys sort labels, escape separators and accept bare ids', () => {
  assert.equal(canonicalSeriesKey({ b: '2', a: '1' }), 'a=1|b=2');
  assert.equal(canonicalSeriesKey('alpha'), 'series=alpha');
  assert.equal(canonicalSeriesKey('a=1|b=2'), 'a=1|b=2');
  // '%', '|', '=' and bytes outside [A-Za-z0-9_.~-] are %XX-encoded.
  assert.equal(canonicalSeriesKey({ a: 'x|y=100%', b: 'é' }), 'a=x%7Cy%3D100%25|b=%C3%A9');
  assert.equal(canonicalSeriesKey({ emoji: '😀' }), 'emoji=%F0%9F%98%80');
  assert.deepEqual(labelsOfSeriesKey(canonicalSeriesKey({ a: 'x|y=100%', b: 'é' })), {
    a: 'x|y=100%',
    b: 'é',
  });
  assert.deepEqual(labelsOfSeriesKey(canonicalSeriesKey('alpha')), { series: 'alpha' });
  // The foundation rejects empty keys and malformed percent escapes.
  assert.throws(() => canonicalSeriesKey(''), (error) => error.code === 'INVALID_SERIES_KEY');
  assert.throws(() => labelsOfSeriesKey('a=%ZZ'), (error) => error.code === 'INVALID_SERIES_KEY');
});

test('long CSV keeps numeric-looking series_id text and rejects empty keys', () => {
  const dataset = parseDelimitedDataset('timestamp,series_id,value\n0,123,1\n1000,001,2\n');
  assert.deepEqual(keys(dataset), ['series=001', 'series=123']);
  assert.deepEqual(seriesByKey(dataset, 'series=001').values, [2]);
  assert.throws(
    () => parseDelimitedDataset('timestamp,series_id,value\n0,,1\n'),
    (error) => error.code === 'INVALID_TABLE' && /series_id/.test(error.message),
  );
});

test('quoted cells stay strings but typed dataset columns still coerce', () => {
  const dataset = parseDelimitedDataset('timestamp,series_id,value\n"0","a","1.5"\n');
  assert.equal(seriesByKey(dataset, 'series=a').timestamps_ms[0], 0);
  assert.deepEqual(seriesByKey(dataset, 'series=a').values, [1.5]);
});

test('the delimited writer renders typed Utf8 cells like the foundation', () => {
  // escape_field only force-quotes an empty string: numeric-looking Utf8
  // values stay unquoted (the column type, not the text, decides).
  const table = tableFromColumns([
    { name: 'timestamp', values: [0, 1, 2, 3, 4] },
    { name: 'text', values: ['123', 'true', 'NaN', '', 'plain'] },
  ]);
  const text = tableToDelimited(table, ',');
  assert.match(text, /^0,123$/m);
  assert.match(text, /^1,true$/m);
  assert.match(text, /^2,NaN$/m);
  assert.match(text, /^3,""$/m);
  assert.match(text, /^4,plain$/m);
  const records = parseDelimitedRecords(text);
  assert.deepEqual(records.slice(2).map((record) => record[1]), [
    { value: '123', quoted: false },
    { value: 'true', quoted: false },
    { value: 'NaN', quoted: false },
    { value: '', quoted: true },
    { value: 'plain', quoted: false },
  ]);
});

test('malformed delimited input is rejected', () => {
  for (const [text, pattern] of [
    ['a,b\n1\n', /header has 2/],
    ['a\n"unterminated\n', /unterminated/],
    ['a\n"b"x\n', /after closing quote/],
  ]) {
    assert.throws(
      () => parseDelimitedDataset(text),
      (error) => error.code === 'CSV_ERROR' && pattern.test(error.message),
      text,
    );
  }
  // The low-level record parser is strict too.
  assert.throws(() => parseDelimitedRecords('a\n"b"x\n'), (error) => error.code === 'INVALID_TABLE');
});

test('datasets with numeric-looking series keys round-trip through the long adapter', () => {
  const original = normalizeDatasetPayload([
    { timestamp: 0, series_id: '123', value: 1 },
    { timestamp: 1000, series_id: '001', value: 2 },
  ]);
  const parsed = parseDelimitedDataset(datasetToDelimited(original));
  assert.deepEqual(parsed, original);
});

test('JSON text is detected independently of the media type', () => {
  const dataset = parseDatasetText(
    '{"dataset":{"timezone":null,"frequency":null,"source":null,"labels":{}},"series":[{"metadata":{"key":[["series","x"]]},"timestamps_ms":[0],"values":[1.0]}]}',
  );
  assert.deepEqual(seriesByKey(dataset, 'series=x').values, [1]);
});

test('TSV input is read with a media type or by sniffing the header', () => {
  const tsv = 'timestamp\tseries_id\tvalue\n0\ta\t1\n1000\ta\t2\n0\tb\t3\n';
  const expected = ['series=a', 'series=b'];
  assert.deepEqual(keys(parseDelimitedDataset(tsv, '\t')), expected);
  // No media type (a plain --input path): the tab header is enough.
  assert.deepEqual(keys(parseDatasetText(tsv)), expected);
  assert.deepEqual(keys(parseDatasetText(tsv, { mediaType: 'text/tab-separated-values' })), expected);
  // A TSV written by the long adapter round-trips, metadata included.
  const written = serializePayload(parseDatasetText(tsv), 'tsv');
  assert.deepEqual(parseDatasetText(written), parseDatasetText(tsv));
});

test('Table payloads without row_count keep every row', () => {
  const table = tableFromColumns([
    { name: 'timestamp', values: [0, 1000] },
    { name: 'value', values: [1, 2] },
  ]);
  delete table.row_count;
  assert.equal(tableRows(table).length, 2);
  assert.match(tableToDelimited(table), /^0,1$/m);
  assert.match(tableToDelimited(table), /^1000,2$/m);
  assert.match(serializePayload(table, 'csv'), /^1000,2$/m);
});

test('Forecast CSV output keeps the interval columns', () => {
  const forecast = {
    kind: 'Forecast',
    horizon: 2,
    series: [
      { key: 'a', timestamps_ms: [1000, 2000], values: [3, 4], lower: [2, 3], upper: [4, 5] },
    ],
  };
  const csv = serializePayload(forecast, 'csv');
  assert.match(csv, /^timestamp,series_id,value,lower,upper$/m);
  assert.match(csv, /^1000,a,3,2,4$/m);
  assert.match(csv, /^2000,a,4,3,5$/m);
});

test('i64 timestamps outside the safe range stay exact as bigint', () => {
  const dataset = normalizeDatasetPayload({
    dataset: emptyDatasetMetadata(),
    series: [
      {
        metadata: { key: [['series', 'a']] },
        timestamps_ms: [9007199254740993n, 9007199254740995n],
        values: [1, 2],
      },
    ],
  });
  const series = seriesByKey(dataset, 'series=a');
  assert.equal(series.timestamps_ms[0], 9007199254740993n);
  assert.equal(series.timestamps_ms[1], 9007199254740995n);
  assert.match(datasetText(dataset), /9007199254740993/);
});

function delimitedCells(text) {
  const records = parseDelimitedRecords(
    text
      .split('\n')
      .filter((line) => !line.startsWith('#'))
      .join('\n'),
  );
  return records.map((record) => record.map((cell) => cell.value));
}

test('Metrics tables keep the series key and render nested cells as JSON text', () => {
  const metrics = {
    kind: 'Metrics',
    series: [
      {
        kind: 'Metrics',
        key: 'region=eu',
        mae: 1.5,
        nested: { x: 1 },
        tags: ['t'],
      },
    ],
  };
  const cells = delimitedCells(serializePayload(metrics, 'csv'));
  assert.deepEqual(cells[0], ['series_id', 'mae', 'nested', 'tags']);
  // `key` is the series identity, not an all-null duplicate column, and
  // nested values are canonical JSON in the Utf8 cells.
  assert.deepEqual(cells[1], ['region=eu', '1.5', '{"x":1}', '["t"]']);
});

test('nested table cells become canonical JSON text instead of failing the write', () => {
  const table = tableFromColumns([
    { name: 'value', values: [{ a: 1 }, 2, null, ['x']] },
  ]);
  const cells = delimitedCells(tableToDelimited(table));
  assert.deepEqual(cells, [['value'], ['{"a":1}'], ['2'], [''], ['["x"]']]);
});

test('bigint table cells stay exact: i64 as Int64, u64 as Utf8 text', () => {
  const inRange = tableFromColumns([{ name: 'value', values: [9007199254740993n] }]);
  assert.equal(inRange.columns[0].type, 'Int64');
  assert.deepEqual(delimitedCells(tableToDelimited(inRange)), [['value'], ['9007199254740993']]);

  const u64 = tableFromColumns([{ name: 'seed', values: [2n ** 64n - 1n] }]);
  assert.equal(u64.columns[0].type, 'Utf8');
  assert.deepEqual(delimitedCells(tableToDelimited(u64)), [['seed'], ['18446744073709551615']]);
});

test('table rows keep a __proto__ column as an ordinary key', () => {
  const table = tableFromColumns([
    { name: '__proto__', values: [1] },
    { name: 'x', values: [2] },
  ]);
  const rows = tableRows(table);
  assert.equal(Object.getPrototypeOf(rows[0]), null);
  assert.equal(rows[0]['__proto__'], 1);
  assert.equal(rows[0].x, 2);
});

test('invalid UTF-8 bytes are rejected, not replaced with U+FFFD', () => {
  const corrupt = Uint8Array.from([0x74, 0x69, 0x6d, 0x65, 0x2c, 0xff, 0x0a]);
  assert.throws(
    () => normalizeDatasetPayload(corrupt),
    (error) => error.code === 'INVALID_TABLE' && /UTF-8/.test(error.message),
  );
  // Valid multi-byte UTF-8 still decodes normally.
  const valid = new TextEncoder().encode('timestamp,series_id,value\n0,é,1\n');
  const dataset = normalizeDatasetPayload(valid);
  assert.equal(seriesKeyOf(dataset.series[0]), 'series=%C3%A9');
  assert.deepEqual(dataset.series[0].values, [1]);
});
