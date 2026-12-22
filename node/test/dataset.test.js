import test from 'node:test';
import assert from 'node:assert/strict';
import {
  normalizeDatasetPayload,
  parseDatasetText,
  parseDelimitedDataset,
  datasetToTable,
  tableToDataset,
  canonicalSeriesKey,
} from '../src/dataset.js';
import { datasetToDelimited, tableToDelimited } from '../src/adapters.js';

test('wide CSV becomes one series per value column', () => {
  const dataset = parseDelimitedDataset('timestamp,a,b\n0,1,10\n1000,2,20\n');
  assert.deepEqual(dataset.series.map((item) => item.key), ['a', 'b']);
  assert.deepEqual(dataset.series[0].values, [1, 2]);
  assert.deepEqual(dataset.series[1].timestamps_ms, [0, 1000]);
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

test('canonical series keys sort labels and accept bare ids', () => {
  assert.equal(canonicalSeriesKey({ b: '2', a: '1' }), 'a=1|b=2');
  assert.equal(canonicalSeriesKey('alpha'), 'id=alpha');
  assert.equal(canonicalSeriesKey('a=1|b=2'), 'a=1|b=2');
});

test('JSON text is detected independently of the media type', () => {
  const dataset = parseDatasetText('{"series":[{"timestamps_ms":[0],"values":[1]}]}');
  assert.equal(dataset.series[0].values[0], 1);
});
