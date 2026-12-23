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
  for (const value of [Number.NaN, Number.POSITIVE_INFINITY, undefined, () => {}]) {
    assert.throws(
      () => canonicalJson(value),
      (error) => error instanceof WorkflowError && error.code === 'JSON_TYPE',
    );
  }
  // bigint is the exact-integer extension used for u64 seeds.
  assert.equal(canonicalJson(1n), '1');
  assert.equal(canonicalJson({ seed: 2n ** 64n - 1n }), '{"seed":18446744073709551615}');
  assert.equal(canonicalJson({ low: -(2n ** 63n) }), '{"low":-9223372036854775808}');
  // Outside i64/u64 the shared core has no representation: reject here
  // instead of failing later with JSON_SYNTAX.
  for (const value of [2n ** 64n, -(2n ** 63n) - 1n, 2n ** 100n]) {
    assert.throws(
      () => canonicalJson(value),
      (error) => error.code === 'JSON_TYPE' && /outside i64\/u64/.test(error.message),
    );
  }
  const cyclic = {};
  cyclic.self = cyclic;
  assert.throws(() => canonicalJson(cyclic), /cycle/);
});

test('lone surrogates in strings and keys are rejected with JSON_TYPE', () => {
  for (const value of ['\ud800', 'a\udc00b', { '\ud800': 1 }, { key: ['\udfff'] }]) {
    assert.throws(
      () => canonicalJson(value),
      (error) => error.code === 'JSON_TYPE' && /surrogate/.test(error.message),
      JSON.stringify(value),
    );
  }
  // A full surrogate pair is one scalar value and stays valid.
  assert.equal(canonicalJson('\u{1F600}'), '"😀"');
});

test('invalid JSON text reports JSON_SYNTAX', () => {
  assert.throws(
    () => parseJsonText('{'),
    (error) => error instanceof WorkflowError && error.code === 'JSON_SYNTAX',
  );
  // A literal lone surrogate has no UTF-8 encoding: it must be rejected
  // before TextEncoder can replace it with U+FFFD and make it look valid.
  assert.throws(
    () => parseJsonText(`"${'\ud800'}"`),
    (error) => error instanceof WorkflowError && error.code === 'JSON_SYNTAX',
  );
});

test('strict parser matches the foundation accept/reject vectors', () => {
  // Accepted spellings from the Rust foundation tests.
  assert.equal(parseJsonText('18446744073709551615'), 2n ** 64n - 1n);
  assert.equal(parseJsonText('1.5e2'), 150);
  assert.equal(parseJsonText(String.raw`"a\n\u00e9\ud83d\ude00"`), 'a\né😀');
  // Rejected spellings from the same test.
  for (const text of [
    '',
    '[',
    '{"a":}',
    '01',
    '1.',
    '1e',
    '"unterminated',
    String.raw`"\x"`,
    String.raw`"\ud800"`,
    String.raw`"\udc00"`,
    String.raw`"\ud800\u0041"`,
    'tru',
    'null null',
    '{"a":1,}',
    '[1,]',
    '"\u0001"',
    '1e400',
    // One past u64::MAX / i64::MIN: the foundation rejects instead of
    // rounding to a nearby double.
    '18446744073709551616',
    '-9223372036854775809',
  ]) {
    assert.throws(
      () => parseJsonText(text),
      (error) => error instanceof WorkflowError && error.code === 'JSON_SYNTAX',
      `accepted invalid JSON ${JSON.stringify(text)}`,
    );
  }
  assert.throws(
    () => parseJsonText('{"a":1,"a":2}'),
    (error) => error.code === 'JSON_SYNTAX' && /duplicate object key/.test(error.message),
  );
});

test('JSON nesting is capped at 128 levels', () => {
  const depth = (count) => `${'['.repeat(count)}0${']'.repeat(count)}`;
  assert.deepEqual(parseJsonText(depth(128)), JSON.parse(depth(128)));
  assert.throws(
    () => parseJsonText(depth(129)),
    (error) => error instanceof WorkflowError && error.code === 'JSON_DEPTH_EXCEEDED',
  );
});

test('canonical number spelling normalises JS-only exponent and negative zero', () => {
  assert.equal(canonicalJson({ value: 1e21 }), '{"value":1e21}');
  assert.equal(canonicalJson({ value: 1.2e30 }), '{"value":1.2e30}');
  assert.equal(canonicalJson({ value: -0 }), '{"value":-0.0}');
  assert.equal(canonicalJson({ value: -0.5 }), '{"value":-0.5}');
});

test('foundation golden pretty output matches the Rust writer', () => {
  // src/workflow/json.rs::pretty_output_is_golden
  const value = parseJsonText('{"b":[1,2],"a":null}');
  assert.equal(canonicalJsonPretty(value), '{\n  "a": null,\n  "b": [\n    1,\n    2\n  ]\n}\n');
});
