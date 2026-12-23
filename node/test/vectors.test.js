// Pinned cryptographic vectors: the SHA-256 used for cache keys and the
// cache-key formula itself must not drift silently. The digests below are
// independent known-answer values (checked against sha256sum), and the
// cache keys are frozen from the documented formula.

import test from 'node:test';
import assert from 'node:assert/strict';
import { sha256Hex } from '../src/engine/sha256.js';
import { cacheKey, inputPortRef } from '../src/engine/cache.js';

test('SHA-256 matches pinned known-answer vectors', () => {
  const vectors = [
    ['', 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'],
    ['abc', 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'],
    ['é', '4a99557e4033c3539de2eb65472017cad5f9557f7a0625a09f1c3f6e2ba69c4c'],
    [
      'The quick brown fox jumps over the lazy dog',
      'd7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592',
    ],
    ['a'.repeat(56), 'b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a'],
    ['a'.repeat(64), 'ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb'],
  ];
  for (const [input, digest] of vectors) {
    assert.equal(sha256Hex(input), digest, `sha256(${JSON.stringify(input.slice(0, 20))})`);
    assert.equal(sha256Hex(new TextEncoder().encode(input)), digest, 'byte input agrees with text');
  }
});

test('cache keys match pinned vectors and sort input-port fragments', () => {
  assert.equal(
    cacheKey('0.1.0', 'meta.constant', 1, { value: 42 }, []),
    'de3f0bcc9fe43ae1657d94184cd89a94ef0aab7b5d58cfc3ad28cd0b6fafb5ae',
  );
  assert.equal(
    cacheKey('0.1.0', 'transform.rolling_mean', 1, { window_ms: 2000, min_periods: 1 }, [
      inputPortRef('n0', 'series', 'v1'),
    ]),
    '722c520a7c620764ebc8e4d915d5e3e8d747a2d578ad1350ecc3286a8d26d00f',
  );
  // Edge declaration order is not part of the key.
  const one = cacheKey('0.1.0', 'forecast.ar', 1, { horizon: 2 }, [
    inputPortRef('b', 'model', 'v2'),
    inputPortRef('a', 'series', 'v1'),
  ]);
  const two = cacheKey('0.1.0', 'forecast.ar', 1, { horizon: 2 }, [
    inputPortRef('a', 'series', 'v1'),
    inputPortRef('b', 'model', 'v2'),
  ]);
  assert.equal(one, '2f591e1ce5cbaedb8061d5fef17e763fca0932045593fac0283ddb725e99fae6');
  assert.equal(two, one);
  // Params are canonicalised, so object key order cannot change the key.
  assert.equal(
    cacheKey('0.1.0', 'meta.constant', 1, { b: 1, a: 2 }, []),
    cacheKey('0.1.0', 'meta.constant', 1, { a: 2, b: 1 }, []),
  );
});
