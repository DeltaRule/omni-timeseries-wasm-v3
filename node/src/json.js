// Strict JSON helpers and the deterministic canonical writer.
//
// Canonical JSON is what makes browser and Node outputs comparable
// byte-for-byte: object keys sorted by Unicode scalar value, no
// insignificant whitespace, and a trailing newline for pretty output.
// Non-finite numbers, undefined, functions and cycles are rejected
// rather than silently coerced.
//
// `bigint` is the one deliberate extension: JSON numbers are IEEE-754
// doubles, which cannot hold a u64 seed exactly, so an integer outside
// the safe range is carried as a bigint and written as its exact decimal
// digits (the same bytes the Rust foundation writes for u64/i64).

import { ERROR_CODES, WorkflowError } from './errors.js';

export const MAX_JSON_DEPTH = 128;

const U64_MAX = 0xffffffffffffffffn;
const I64_MIN = -(2n ** 63n);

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
  if (type === 'string' || type === 'boolean' || type === 'bigint') return;
  if (type === 'number') {
    if (!Number.isFinite(value)) {
      throw new WorkflowError(ERROR_CODES.JSON_TYPE, `non-finite number at ${path}`, { path });
    }
    return;
  }
  if (type === 'function' || type === 'symbol' || type === 'undefined') {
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

// Shortest round-trip spelling, with the two JS-only spellings the
// foundation writer never emits normalised: `e+21` becomes `e21`, and
// -0 stays visibly negative instead of collapsing to `0`.
function numberText(value) {
  if (Object.is(value, -0)) return '-0.0';
  return JSON.stringify(value).replace(/e([+-])(\d+)$/i, (_, sign, digits) => {
    const exponent = digits.replace(/^0+(?=\d)/, '');
    return `e${sign === '-' ? '-' : ''}${exponent}`;
  });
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
  if (typeof value === 'bigint') {
    out.push(value.toString());
    return;
  }
  if (typeof value === 'number') {
    out.push(numberText(value));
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
  // Round-trip through the strict parser so exact bigint integers
  // survive instead of being rounded by JSON.parse.
  return parseJsonText(canonicalJson(value));
}

/**
 * Parse JSON text with the foundation's strictness: no duplicate keys,
 * no non-finite numbers, no lone surrogates, no trailing characters and
 * a 128-level nesting cap. Integer literals outside the IEEE-754 safe
 * range are returned as bigint so u64 seeds stay exact.
 */
export function parseJsonText(text, path = '$') {
  const source = String(text);
  let index = 0;
  const fail = (message) => {
    throw new WorkflowError(
      ERROR_CODES.JSON_SYNTAX,
      `invalid JSON at ${path}: ${message} (offset ${index})`,
      { path },
    );
  };
  const depthFail = () => {
    throw new WorkflowError(
      ERROR_CODES.JSON_DEPTH_EXCEEDED,
      `JSON nesting exceeds ${MAX_JSON_DEPTH} at ${path}`,
      { path },
    );
  };
  const skipWhitespace = () => {
    while (index < source.length) {
      const char = source[index];
      if (char !== ' ' && char !== '\t' && char !== '\n' && char !== '\r') break;
      index += 1;
    }
  };
  const parseHex4 = () => {
    const hex = source.slice(index, index + 4);
    if (!/^[0-9a-fA-F]{4}$/.test(hex)) fail('invalid \\u escape');
    index += 4;
    return Number.parseInt(hex, 16);
  };
  const parseString = () => {
    index += 1; // opening quote
    let output = '';
    while (index < source.length) {
      const char = source[index];
      if (char === '"') {
        index += 1;
        return output;
      }
      if (char === '\\') {
        index += 1;
        const escape = source[index];
        index += 1;
        switch (escape) {
          case '"':
            output += '"';
            break;
          case '\\':
            output += '\\';
            break;
          case '/':
            output += '/';
            break;
          case 'b':
            output += '\b';
            break;
          case 'f':
            output += '\f';
            break;
          case 'n':
            output += '\n';
            break;
          case 'r':
            output += '\r';
            break;
          case 't':
            output += '\t';
            break;
          case 'u': {
            const unit = parseHex4();
            if (unit >= 0xd800 && unit <= 0xdbff) {
              if (source[index] !== '\\' || source[index + 1] !== 'u') {
                fail('unpaired high surrogate');
              }
              index += 2;
              const low = parseHex4();
              if (low < 0xdc00 || low > 0xdfff) fail('unpaired high surrogate');
              output += String.fromCharCode(unit, low);
            } else if (unit >= 0xdc00 && unit <= 0xdfff) {
              fail('unpaired low surrogate');
            } else {
              output += String.fromCharCode(unit);
            }
            break;
          }
          default:
            fail(`invalid escape \\${escape ?? ''}`);
        }
        continue;
      }
      const code = char.charCodeAt(0);
      if (code < 0x20) fail('control character in string');
      if (code >= 0xd800 && code <= 0xdfff) {
        const nextCode = source[index + 1]?.charCodeAt(0);
        if (code <= 0xdbff && nextCode >= 0xdc00 && nextCode <= 0xdfff) {
          output += char + source[index + 1];
          index += 2;
          continue;
        }
        fail('unpaired surrogate in string');
      }
      output += char;
      index += 1;
    }
    fail('unterminated string');
  };
  const parseNumber = () => {
    const start = index;
    if (source[index] === '-') index += 1;
    if (source[index] === '0') {
      index += 1;
    } else if (source[index] >= '1' && source[index] <= '9') {
      while (source[index] >= '0' && source[index] <= '9') index += 1;
    } else {
      fail('invalid number');
    }
    let integer = true;
    if (source[index] === '.') {
      integer = false;
      index += 1;
      if (!(source[index] >= '0' && source[index] <= '9')) fail('expected a digit after the decimal point');
      while (source[index] >= '0' && source[index] <= '9') index += 1;
    }
    if (source[index] === 'e' || source[index] === 'E') {
      integer = false;
      index += 1;
      if (source[index] === '+' || source[index] === '-') index += 1;
      if (!(source[index] >= '0' && source[index] <= '9')) fail('expected exponent digits');
      while (source[index] >= '0' && source[index] <= '9') index += 1;
    }
    const token = source.slice(start, index);
    if (integer) {
      const exact = BigInt(token);
      // The foundation keeps integers exactly when they fit i64/u64 and
      // rejects anything outside those ranges rather than rounding.
      if (exact >= 0n ? exact > U64_MAX : exact < I64_MIN) {
        fail(`integer literal ${token} is outside the i64/u64 range`);
      }
      if (
        exact >= BigInt(Number.MIN_SAFE_INTEGER) &&
        exact <= BigInt(Number.MAX_SAFE_INTEGER)
      ) {
        return Number(exact);
      }
      return exact;
    }
    const value = Number(token);
    if (!Number.isFinite(value)) fail(`non-finite number ${token}`);
    return value;
  };
  const parseValue = (depth) => {
    skipWhitespace();
    if (index >= source.length) fail('unexpected end of input');
    const char = source[index];
    if (char === '{') {
      if (depth >= MAX_JSON_DEPTH) depthFail();
      index += 1;
      const object = {};
      const keys = new Set();
      skipWhitespace();
      if (source[index] === '}') {
        index += 1;
        return object;
      }
      for (;;) {
        skipWhitespace();
        if (source[index] !== '"') fail('expected a string object key');
        const key = parseString();
        if (keys.has(key)) fail(`duplicate object key ${JSON.stringify(key)}`);
        keys.add(key);
        skipWhitespace();
        if (source[index] !== ':') fail("expected ':'");
        index += 1;
        const value = parseValue(depth + 1);
        // defineProperty keeps a user key such as `__proto__` an own
        // data property instead of mutating the object's prototype.
        Object.defineProperty(object, key, {
          value,
          enumerable: true,
          writable: true,
          configurable: true,
        });
        skipWhitespace();
        if (source[index] === ',') {
          index += 1;
          continue;
        }
        if (source[index] === '}') {
          index += 1;
          return object;
        }
        fail("expected ',' or '}'");
      }
    }
    if (char === '[') {
      if (depth >= MAX_JSON_DEPTH) depthFail();
      index += 1;
      const array = [];
      skipWhitespace();
      if (source[index] === ']') {
        index += 1;
        return array;
      }
      for (;;) {
        array.push(parseValue(depth + 1));
        skipWhitespace();
        if (source[index] === ',') {
          index += 1;
          continue;
        }
        if (source[index] === ']') {
          index += 1;
          return array;
        }
        fail("expected ',' or ']'");
      }
    }
    if (char === '"') return parseString();
    if (char === '-' || (char >= '0' && char <= '9')) return parseNumber();
    for (const [literal, value] of [
      ['true', true],
      ['false', false],
      ['null', null],
    ]) {
      if (source.startsWith(literal, index)) {
        index += literal.length;
        return value;
      }
    }
    fail(`unexpected character ${JSON.stringify(char)}`);
  };
  const value = parseValue(0);
  skipWhitespace();
  if (index !== source.length) fail('trailing characters');
  return value;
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
