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
} from '../src/dataset.js';
import { datasetToDelimited, tableToDelimited, serializePayload } from '../src/adapters.js';

test('wide CSV becomes one series per value column', () => {
  const dataset = parseDelimitedDataset('timestamp,a,b\n0,1,10\n1000,2,20\n');
  assert.deepEqual(dataset.series.map((item) => item.key), ['a', 'b']);
  assert.deepEqual(dataset.series[0].values, [1, 2]);
  assert.deepEqual(dataset.series[1].timestamps_ms, [0, 1000]);
  // Series are stored in ascending key order, not header order.
  assert.deepEqual(
    parseDelimitedDataset('timestamp,b,a\n0,10,1\n').series.map((item) => item.key),
    ['a', 'b'],
  );
});

test('long CSV groups by series_id and honours metadata', () => {
  const text = [
    '# omni-metadata: {"source":"unit-test"}',
    'timestamp,series_id,value',
    '0,alpha,1',
    '1000,alpha,2',
    '0,beta,10',
    '1000,beta,20',
  ].join('\n');
  const dataset = parseDelimitedDataset(text);
  assert.deepEqual(dataset.metadata, { source: 'unit-test' });
  assert.deepEqual(dataset.series.map((item) => item.key), ['alpha', 'beta']);
  assert.deepEqual(dataset.series[1].values, [10, 20]);
});

test('CSV quoting, empty fields and CRLF are handled', () => {
  const text = 'timestamp,series_id,value\r\n0,"a,b",1\r\n1000,"say ""hi""",2\r\n';
  const dataset = parseDelimitedDataset(text);
  assert.deepEqual(dataset.series.map((item) => item.key), ['a,b', 'say "hi"']);
});

test('JSON dataset payloads normalise and validate the time axis', () => {
  const dataset = normalizeDatasetPayload({
    metadata: { timezone: 'UTC' },
    series: [{ labels: { host: 'a' }, timestamps_ms: [0, 1000], values: [1, 2] }],
  });
  assert.equal(dataset.series[0].key, 'host=a');
  assert.throws(
    () => normalizeDatasetPayload({ series: [{ timestamps_ms: [1000, 0], values: [1, 2] }] }),
    (error) => error.code === 'INVALID_TABLE' && /strictly increasing/.test(error.message),
  );
  assert.throws(
    () => normalizeDatasetPayload({ series: [{ timestamps_ms: [0], values: [Number.NaN] }] }),
    (error) => error.code === 'INVALID_TABLE',
  );
});

test('normalisation rejects unsorted or duplicate timestamps and empty or duplicate keys', () => {
  const rejects = (value, pattern) =>
    assert.throws(
      () => normalizeDatasetPayload(value),
      (error) => error.code === 'INVALID_TABLE' && pattern.test(error.message),
    );
  // Point arrays go through the same time-axis check as object series.
  rejects([[1000, 1], [0, 2]], /strictly increasing/);
  rejects({ series: [{ timestamps_ms: [0, 0], values: [1, 2] }] }, /strictly increasing/);
  rejects({ series: [{ key: '', timestamps_ms: [0], values: [1] }] }, /non-empty/);
  rejects(
    {
      series: [
        { key: 'same', timestamps_ms: [0], values: [1] },
        { key: 'same', timestamps_ms: [0], values: [2] },
      ],
    },
    /duplicate series key/,
  );
  // Long CSV rows for one series must arrive in time order too.
  rejects('timestamp,series_id,value\n1000,a,1\n0,a,2\n', /strictly increasing/);
});

test('all-null columns are Utf8 and an empty TimeSeriesSet is a header-only table', () => {
  const table = tableFromColumns([{ name: 'empty', values: [null, null] }]);
  assert.equal(table.columns[0].type, 'Utf8');
  assert.equal(
    serializePayload({ kind: 'TimeSeriesSet', series: [] }, 'csv'),
    'timestamp,series_id,value\n',
  );
});

test('datasets round-trip through the long delimited adapter', () => {
  const dataset = normalizeDatasetPayload([
    { timestamp: 0, series_id: 'a', value: 1 },
    { timestamp: 1000, series_id: 'a', value: 2 },
    { timestamp: 0, series_id: 'b', value: 3 },
  ]);
  const text = datasetToDelimited(dataset, ',');
  const parsed = parseDelimitedDataset(text);
  assert.deepEqual(parsed.series, dataset.series);
  const tsv = datasetToDelimited(dataset, '\t');
  assert.ok(tsv.includes('\t'));
});

test('table bridges preserve rows and long layout', () => {
  const dataset = normalizeDatasetPayload({
    series: [
      { key: 'a', timestamps_ms: [0, 1000], values: [1.5, 2.5] },
      { key: 'b', timestamps_ms: [0], values: [3] },
    ],
  });
  const table = datasetToTable(dataset);
  assert.equal(table.row_count, 3);
  const back = tableToDataset(table);
  assert.deepEqual(back.series, dataset.series);
  const csv = tableToDelimited(table, ',');
  assert.match(csv, /^# omni-metadata: \{\}\ntimestamp,series_id,value\n/);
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
  assert.deepEqual(labelsOfSeriesKey(canonicalSeriesKey({ emoji: '😀' })), { emoji: '😀' });
  assert.deepEqual(labelsOfSeriesKey(canonicalSeriesKey('alpha')), { series: 'alpha' });
});

test('long CSV keeps numeric-looking series_id text and rejects empty keys', () => {
  const dataset = parseDelimitedDataset('timestamp,series_id,value\n0,123,1\n1000,001,2\n');
  assert.deepEqual(dataset.series.map((item) => item.key), ['001', '123']);
  assert.deepEqual(dataset.series[0].values, [2]);
  assert.throws(
    () => parseDelimitedDataset('timestamp,series_id,value\n0,,1\n'),
    (error) => error.code === 'INVALID_TABLE' && /series_id/.test(error.message),
  );
});

test('quoted cells stay strings but dataset columns still coerce numbers', () => {
  const dataset = parseDelimitedDataset('timestamp,series_id,value\n"0","a","1.5"\n');
  assert.deepEqual(dataset.series, [{ key: 'a', timestamps_ms: [0], values: [1.5] }]);
});

test('delimited writer force-quotes strings that would re-infer differently', () => {
  const table = tableFromColumns([
    { name: 'timestamp', values: [0, 1, 2, 3, 4] },
    { name: 'text', values: ['123', 'true', 'NaN', '', 'plain'] },
  ]);
  const text = tableToDelimited(table, ',');
  assert.match(text, /"123"/);
  assert.match(text, /"true"/);
  assert.match(text, /"NaN"/);
  assert.match(text, /""/);
  assert.match(text, /plain/);
  const records = parseDelimitedRecords(text);
  assert.deepEqual(
    records.slice(2).map((record) => record[1]),
    [
      { value: '123', quoted: true },
      { value: 'true', quoted: true },
      { value: 'NaN', quoted: true },
      { value: '', quoted: true },
      { value: 'plain', quoted: false },
    ],
  );
});

test('datasets with numeric-looking series keys round-trip through the long adapter', () => {
  const original = normalizeDatasetPayload([
    { timestamp: 0, series_id: '123', value: 1 },
    { timestamp: 1000, series_id: '001', value: 2 },
  ]);
  const parsed = parseDelimitedDataset(datasetToDelimited(original));
  assert.deepEqual(parsed.series, original.series);
});

test('JSON text is detected independently of the media type', () => {
  const dataset = parseDatasetText('{"series":[{"timestamps_ms":[0],"values":[1]}]}');
  assert.equal(dataset.series[0].values[0], 1);
});

test('TSV input is read with a media type or by sniffing the header', () => {
  const tsv = 'timestamp\tseries_id\tvalue\n0\ta\t1\n1000\ta\t2\n0\tb\t3\n';
  const expected = [
    { key: 'a', timestamps_ms: [0, 1000], values: [1, 2] },
    { key: 'b', timestamps_ms: [0], values: [3] },
  ];
  assert.deepEqual(parseDelimitedDataset(tsv, '\t').series, expected);
  // No media type (a plain --input path): the tab header is enough.
  assert.deepEqual(parseDatasetText(tsv).series, expected);
  assert.deepEqual(parseDatasetText(tsv, { mediaType: 'text/tab-separated-values' }).series, expected);
  // A TSV written by the long adapter round-trips, metadata included.
  const written = serializePayload(
    { kind: 'Dataset', metadata: { source: 'tsv' }, ...parseDatasetText(tsv) },
    'tsv',
  );
  assert.deepEqual(parseDatasetText(written).series, expected);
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
