// Deterministic identifiers and seeds.
//
// Ids are content-derived: `stableId(prefix, parts)` hashes
// length-prefixed UTF-8 parts with FNV-1a 64 and renders
// `${prefix}_${hash:016x}` in lowercase hex. The length prefix means
// ["ab","c"] and ["a","bc"] hash differently.
//
// Only `TextEncoder` is used, so the same module runs in the browser and
// in Node.

const FNV_OFFSET_BASIS = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const MASK64 = 0xffffffffffffffffn;
const encoder = new TextEncoder();

export const MAX_ID_BYTES = 128;
export const MAX_PORT_NAME_BYTES = 256;
export const DEFAULT_SEED = 0;

function utf8(text) {
  return encoder.encode(String(text));
}

function fnv1a64(parts) {
  let hash = FNV_OFFSET_BASIS;
  for (const part of parts) {
    const bytes = utf8(part);
    const length = BigInt(bytes.length);
    for (let index = 0; index < 8; index += 1) {
      hash ^= (length >> BigInt(8 * index)) & 0xffn;
      hash = (hash * FNV_PRIME) & MASK64;
    }
    for (const byte of bytes) {
      hash ^= BigInt(byte);
      hash = (hash * FNV_PRIME) & MASK64;
    }
  }
  return hash;
}

/** Deterministic content-derived id, e.g. `node_0f3a...`. */
export function stableId(prefix, parts) {
  return `${prefix}_${fnv1a64(parts).toString(16).padStart(16, '0')}`;
}

function validateChars(id, allowedExtra) {
  if (id.length === 0) return 'must not be empty';
  for (const char of id) {
    const code = char.codePointAt(0);
    const ascii = code < 128;
    const ok =
      (ascii && /[A-Za-z0-9_-]/.test(char)) || char === '.' || allowedExtra.includes(char);
    if (!ok) return 'contains a byte outside the allowed ASCII set';
  }
  return null;
}

/** Validate a node or edge id; returns null or a reason string. */
export function validateId(id) {
  if (typeof id !== 'string') return 'must be a string';
  if (utf8(id).length > MAX_ID_BYTES) return 'longer than 128 bytes';
  return validateChars(id, ':');
}

/** Validate a port name; returns null or a reason string. */
export function validatePortName(name) {
  if (typeof name !== 'string') return 'must be a string';
  if (utf8(name).length > MAX_PORT_NAME_BYTES) return `longer than ${MAX_PORT_NAME_BYTES} bytes`;
  // Allow ':' for dynamic port IDs and '%' for encodeURIComponent-encoded segments.
  return validateChars(name, ':%');
}

/** Derive a child seed from a parent seed and a label path (u64). */
export function deriveSeed(seed, parts) {
  const parent = BigInt(seed) & MASK64;
  return ((fnv1a64(parts) ^ parent) * FNV_PRIME) & MASK64;
}
