// Strict JSON helpers and the deterministic canonical writer.
//
// Canonical JSON is what makes browser and Node outputs comparable
// byte-for-byte: object keys sorted by Unicode scalar value, no
// insignificant whitespace, and a trailing newline for pretty output.
// Non-finite numbers, undefined, bigint, functions and cycles are
// rejected rather than silently coerced.

import { ERROR_CODES, WorkflowError } from './errors.js';

/** Compare two strings by Unicode scalar value (not UTF-16 code unit). */
export function compareScalars(left, right) {
  const a = Array.from(left, (ch) => ch.codePointAt(0));
  const b = Array.from(right, (ch) => ch.codePointAt(0));
  const length = Math.min(a.length, b.length);
  for (let index = 0; index < length; index += 1) {
    if (a[index] !== b[index]) return a[index] < b[index] ? -1 : 1;
  }
  if (a.length === b.length) return 0;
  return a.length < b.length ? -1 : 1;
}

/** True for a non-array object with an Object prototype. */
export function isPlainObject(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function rejectNonJson(value, path, seen) {
  if (value === null) return;
  const type = typeof value;
  if (type === 'string' || type === 'boolean') return;
  if (type === 'number') {
    if (!Number.isFinite(value)) {
      throw new WorkflowError(ERROR_CODES.JSON_TYPE, `non-finite number at ${path}`, { path });
    }
    return;
  }
  if (type === 'bigint' || type === 'function' || type === 'symbol' || type === 'undefined') {
    throw new WorkflowError(ERROR_CODES.JSON_TYPE, `${type} is not JSON at ${path}`, { path });
  }
  if (seen.has(value)) {
    throw new WorkflowError(ERROR_CODES.JSON_TYPE, `cycle at ${path}`, { path });
  }
  seen.add(value);
  if (Array.isArray(value)) {
    for (let index = 0; index < value.length; index += 1) {
      rejectNonJson(value[index], `${path}[${index}]`, seen);
    }
  } else if (isPlainObject(value)) {
    for (const key of Object.keys(value)) {
      rejectNonJson(value[key], `${path}.${key}`, seen);
    }
  } else {
    throw new WorkflowError(
      ERROR_CODES.JSON_TYPE,
      `non-plain object (${value.constructor?.name ?? 'unknown'}) at ${path}`,
      { path },
    );
  }
  seen.delete(value);
}

/** Reject values that have no lossless JSON representation. */
export function assertJsonValue(value, path = '$') {
  rejectNonJson(value, path, new Set());
  return value;
}

function writeCompact(value, out) {
  if (value === null) {
    out.push('null');
    return;
  }
  if (typeof value === 'string') {
    out.push(JSON.stringify(value));
    return;
  }
  if (typeof value === 'boolean') {
    out.push(value ? 'true' : 'false');
    return;
  }
  if (typeof value === 'number') {
    out.push(JSON.stringify(value));
    return;
  }
  if (Array.isArray(value)) {
    out.push('[');
    for (let index = 0; index < value.length; index += 1) {
      if (index > 0) out.push(',');
      writeCompact(value[index], out);
    }
    out.push(']');
    return;
  }
  const keys = Object.keys(value).sort(compareScalars);
  out.push('{');
  keys.forEach((key, index) => {
    if (index > 0) out.push(',');
    out.push(JSON.stringify(key), ':');
    writeCompact(value[key], out);
  });
  out.push('}');
}

function writePretty(value, out, indent) {
  const pad = '  '.repeat(indent);
  const childPad = '  '.repeat(indent + 1);
  if (value === null || typeof value !== 'object') {
    writeCompact(value, out);
    return;
  }
  if (Array.isArray(value)) {
    if (value.length === 0) {
      out.push('[]');
      return;
    }
    out.push('[\n');
    value.forEach((item, index) => {
      out.push(childPad);
      writePretty(item, out, indent + 1);
      out.push(index + 1 < value.length ? ',\n' : '\n');
    });
    out.push(pad, ']');
    return;
  }
  const keys = Object.keys(value).sort(compareScalars);
  if (keys.length === 0) {
    out.push('{}');
    return;
  }
  out.push('{\n');
  keys.forEach((key, index) => {
    out.push(childPad, JSON.stringify(key), ': ');
    writePretty(value[key], out, indent + 1);
    out.push(index + 1 < keys.length ? ',\n' : '\n');
  });
  out.push(pad, '}');
}

/** Canonical compact JSON text (no trailing newline). */
export function canonicalJson(value) {
  assertJsonValue(value);
  const out = [];
  writeCompact(value, out);
  return out.join('');
}

/** Canonical pretty JSON text (two-space indent, trailing newline). */
export function canonicalJsonPretty(value) {
  assertJsonValue(value);
  const out = [];
  writePretty(value, out, 0);
  return `${out.join('')}\n`;
}

/** Deep clone through canonical JSON, normalising key order. */
export function canonicalClone(value) {
  return JSON.parse(canonicalJson(value));
}

/** Parse JSON text, reporting the documented JSON_SYNTAX code. */
export function parseJsonText(text, path = '$') {
  try {
    return JSON.parse(text);
  } catch (error) {
    throw new WorkflowError(ERROR_CODES.JSON_SYNTAX, `invalid JSON at ${path}: ${error.message}`, {
      path,
    });
  }
}

/** Parse JSON text or Buffer, accepting a JSON string input as-is. */
export function parseJsonInput(input, path = '$') {
  if (typeof Buffer !== 'undefined' && Buffer.isBuffer(input)) {
    return parseJsonText(input.toString('utf8'), path);
  }
  if (input instanceof Uint8Array) return parseJsonText(new TextDecoder().decode(input), path);
  if (typeof input === 'string') return parseJsonText(input, path);
  return input;
}
