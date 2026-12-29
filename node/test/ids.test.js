import test from 'node:test';
import assert from 'node:assert/strict';
import { stableId, validateId, validatePortName, deriveSeed, MAX_ID_BYTES } from '../src/ids.js';

test('stable ids are deterministic and length-prefixed', () => {
  assert.equal(stableId('node', ['a', 'b']), stableId('node', ['a', 'b']));
  assert.notEqual(stableId('node', ['ab', 'c']), stableId('node', ['a', 'bc']));
  const id = stableId('node', ['a']);
  assert.match(id, /^node_[0-9a-f]{16}$/);
});

test('id and port syntax matches the shared contract', () => {
  assert.equal(validateId('node_1:port-x.y'), null);
  assert.match(validateId('bad id'), /outside/);
  assert.match(validateId(''), /empty/);
  assert.match(validateId('a'.repeat(MAX_ID_BYTES + 1)), /128/);
  assert.equal(validatePortName('series.value-1'), null);
  // Dynamic port IDs use ':' and encodeURIComponent may emit '%XX'.
  assert.equal(validatePortName('out:col:temp'), null);
  assert.equal(validatePortName('out:series:region%3DUS'), null);
  assert.match(validatePortName('bad port'), /outside/);
  assert.match(validatePortName('p'.repeat(257)), /256/);
});

test('seed derivation is deterministic and path-sensitive', () => {
  assert.equal(deriveSeed(42, ['a', 'b']), deriveSeed(42, ['a', 'b']));
  assert.notEqual(deriveSeed(42, ['a', 'b']), deriveSeed(43, ['a', 'b']));
  assert.notEqual(deriveSeed(42, ['a', 'b']), deriveSeed(42, ['a', 'c']));
  assert.equal(typeof deriveSeed(42, ['a']), 'bigint');
});
