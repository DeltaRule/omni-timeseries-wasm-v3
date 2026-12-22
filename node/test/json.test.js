import test from 'node:test';
import assert from 'node:assert/strict';
import {
  canonicalJson,
  canonicalJsonPretty,
  canonicalClone,
  compareScalars,
  parseJsonText,
} from '../src/json.js';
import { WorkflowError } from '../src/errors.js';

test('canonical JSON sorts keys by Unicode scalar value', () => {
  assert.equal(canonicalJson({ b: 1, a: [true, null, 'x'] }), '{"a":[true,null,"x"],"b":1}');
  // U+1F600 (surrogate pair) sorts after U+FFFF by code point, even
  // though its first UTF-16 code unit is smaller.
  assert.equal(compareScalars('\u{1F600}', '\uFFFF'), 1);
  assert.equal(canonicalJson({ '\u{1F600}': 2, '\uFFFF': 1 }), '{"\uFFFF":1,"\u{1F600}":2}');
});

test('pretty canonical JSON uses two spaces and a trailing newline', () => {
  assert.equal(canonicalJsonPretty({ b: 1, a: 2 }), '{\n  "a": 2,\n  "b": 1\n}\n');
  assert.equal(canonicalJsonPretty([]), '[]\n');
  assert.equal(canonicalJsonPretty({}), '{}\n');
});

test('canonicalClone normalises key order', () => {
  const clone = canonicalClone({ b: 1, a: 2 });
  assert.deepEqual(Object.keys(clone), ['a', 'b']);
  assert.deepEqual(clone, { a: 2, b: 1 });
});

test('non-JSON values are rejected with JSON_TYPE', () => {
  for (const value of [Number.NaN, Number.POSITIVE_INFINITY, undefined, () => {}, 1n]) {
    assert.throws(
      () => canonicalJson(value),
      (error) => error instanceof WorkflowError && error.code === 'JSON_TYPE',
    );
  }
  const cyclic = {};
  cyclic.self = cyclic;
  assert.throws(() => canonicalJson(cyclic), /cycle/);
});

test('invalid JSON text reports JSON_SYNTAX', () => {
  assert.throws(
    () => parseJsonText('{'),
    (error) => error instanceof WorkflowError && error.code === 'JSON_SYNTAX',
  );
});
