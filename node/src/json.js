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
import {
  canonicalJsonPrettyText as coreCanonicalJsonPrettyText,
  canonicalJsonText as coreCanonicalJsonText,
} from './wasm/core.js';

export const MAX_JSON_DEPTH = 128;

const U64_MAX = 0xffffffffffffffffn;
const I64_MIN = -(2n ** 63n);

// UTF-8 decoding is strict everywhere: the shared foundation rejects bytes
// that are not valid UTF-8, so replacing them with U+FFFD would let a corrupt
// workflow or input file run with silently different content.
const strictUtf8Decoder = new TextDecoder('utf-8', { fatal: true });

/** Decode UTF-8 bytes, rejecting malformed sequences instead of replacing them. */
export function decodeUtf8(bytes, path = '$') {
  try {
    return strictUtf8Decoder.decode(bytes);
  } catch {
    throw new WorkflowError(ERROR_CODES.JSON_SYNTAX, `input at ${path} is not valid UTF-8`, { path });
  }
}

// JSON strings are sequences of Unicode scalar values: a lone surrogate has
// no UTF-8 encoding, so the foundation's parser rejects it.
function isWellFormedString(text) {
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = text.charCodeAt(index + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) return false;
      index += 1;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return false;
    }
  }
  return true;
}

// The foundation's JSON model keeps integers and floats apart (Rust's
// JsonNumber::{Integer, Unsigned, Float}). JavaScript has one number
// type, so a parser cannot express `1.0` versus `1` in the value itself.
// `parseJsonText` therefore records the spelling of float children on
// their containing object/array under this symbol. The canonical writer
// consults it; every other consumer (spread, JSON.stringify, structured
// clone, deepEqual) ignores symbol keys.
export const NUMBER_SPELLING = Symbol('omni.json.numberSpelling');

// Boxed Number for a float that has no containing object/array to carry
// its spelling. The parser uses it internally and unwraps top-level
// scalars; canonicalJson still understands it when a caller constructs
// one explicitly.
export class JsonFloat extends Number {}

function markNumberSpelling(container, key, kind) {
  let kinds = container[NUMBER_SPELLING];
  if (kinds === undefined) {
    kinds = new Map();
    Object.defineProperty(container, NUMBER_SPELLING, {
      value: kinds,
      enumerable: false,
      configurable: true,
    });
  }
  kinds.set(key, kind);
}

/** Copy recorded number spellings from one object/array to another. */
export function copyNumberSpelling(source, target) {
  const kinds = source?.[NUMBER_SPELLING];
  if (kinds === undefined) return target;
  for (const [key, kind] of kinds) {
    if (source[key] === target[key]) markNumberSpelling(target, key, kind);
  }
  return target;
}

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
  if (value instanceof JsonFloat) {
    if (!Number.isFinite(Number(value))) {
      throw new WorkflowError(ERROR_CODES.JSON_TYPE, `non-finite number at ${path}`, { path });
    }
    return;
  }
  const type = typeof value;
  if (type === 'string') {
    if (!isWellFormedString(value)) {
      throw new WorkflowError(ERROR_CODES.JSON_TYPE, `lone surrogate in string at ${path}`, { path });
    }
    return;
  }
  if (type === 'boolean') return;
  if (type === 'bigint') {
    // JSON integers are i64 or u64 in the foundation; anything wider has no
    // canonical representation (and would be rejected by the shared core).
    if (value < I64_MIN || value > U64_MAX) {
      throw new WorkflowError(ERROR_CODES.JSON_TYPE, `integer ${value} at ${path} is outside i64/u64`, {
        path,
      });
    }
    return;
  }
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
      if (!isWellFormedString(key)) {
        throw new WorkflowError(ERROR_CODES.JSON_TYPE, `lone surrogate in object key at ${path}`, { path });
      }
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

// Exact decimal form of a finite positive f64: value = numerator / 10^scale.
// Every binary float is an integer times a power of two, and 1/2^k is
// 5^k / 10^k, so this is exact with BigInt arithmetic.
const POW5 = new Map();
const POW10 = new Map();

function pow5(exponent) {
  let value = POW5.get(exponent);
  if (value === undefined) {
    value = 5n ** BigInt(exponent);
    POW5.set(exponent, value);
  }
  return value;
}

function pow10(exponent) {
  let value = POW10.get(exponent);
  if (value === undefined) {
    value = 10n ** BigInt(exponent);
    POW10.set(exponent, value);
  }
  return value;
}

function exactDecimalParts(value) {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value, false);
  const bits = view.getBigUint64(0, false);
  const exponentBits = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & 0xfffffffffffffn;
  const mantissa = exponentBits === 0 ? fraction : (1n << 52n) | fraction;
  const exponent = (exponentBits === 0 ? -1074 : exponentBits - 1023 - 52);
  if (exponent >= 0) return { numerator: mantissa << BigInt(exponent), scale: 0 };
  const scale = -exponent;
  return { numerator: mantissa * pow5(scale), scale };
}

function decimalText(digits, exponent) {
  if (exponent >= 0) {
    if (digits.length <= exponent + 1) return digits + '0'.repeat(exponent + 1 - digits.length);
    return `${digits.slice(0, exponent + 1)}.${digits.slice(exponent + 1)}`;
  }
  return `0.${'0'.repeat(-exponent - 1)}${digits}`;
}

// Rust's `{:?}` for f64: the shortest significant-digit string that
// round-trips, with half-way cases rounded away from zero (Rust's
// flt2dec convention), rendered in exponent form when the decimal
// exponent is >= 16 or <= -5 and with a trailing `.0` on integral
// values. This is the foundation's canonical float spelling.
export function formatRustFloat(value) {
  if (!Number.isFinite(value)) {
    throw new WorkflowError(ERROR_CODES.JSON_TYPE, 'non-finite number in canonical JSON');
  }
  if (value === 0) return Object.is(value, -0) ? '-0.0' : '0.0';
  const sign = value < 0 ? '-' : '';
  const magnitude = Math.abs(value);
  const { numerator, scale } = exactDecimalParts(magnitude);
  const numeratorDigits = numerator.toString().length;
  const baseExponent = numeratorDigits - 1 - scale;
  // V8's toString is also shortest-round-trip, so it gives the length to
  // try first; only the half-way tie digit can differ from Rust. Trying
  // from that length keeps the common case at one BigInt division.
  const shortestText = magnitude.toString();
  const exponentAt = shortestText.search(/[eE]/);
  const shortestMantissa = exponentAt < 0 ? shortestText : shortestText.slice(0, exponentAt);
  const shortestDigits = shortestMantissa
    .replace('.', '')
    .replace(/^0+/, '')
    .replace(/0+$/, '');
  let digits;
  let decimalExponent = baseExponent;
  for (let length = Math.max(1, shortestDigits.length); length <= 17; length += 1) {
    // value = numerator / 10^scale; keep `length` significant digits.
    const shift = numeratorDigits - length;
    let rounded;
    if (shift <= 0) {
      rounded = numerator * pow10(-shift);
    } else {
      const divisor = pow10(shift);
      rounded = numerator / divisor;
      // Half away from zero (the value is positive here).
      if ((numerator % divisor) * 2n >= divisor) rounded += 1n;
    }
    let candidateDigits = rounded.toString();
    let candidateExponent = baseExponent;
    if (candidateDigits.length > length) {
      candidateDigits = `1${'0'.repeat(length - 1)}`;
      candidateExponent += 1;
    }
    if (Number(decimalText(candidateDigits, candidateExponent)) === magnitude) {
      digits = candidateDigits;
      decimalExponent = candidateExponent;
      break;
    }
  }
  if (digits === undefined) {
    // Every finite f64 round-trips within 17 significant digits.
    digits = numerator.toString().slice(0, 17);
  }
  if (decimalExponent >= 16 || decimalExponent <= -5) {
    const rest = digits.length > 1 ? `.${digits.slice(1)}` : '';
    return `${sign}${digits[0]}${rest}e${decimalExponent}`;
  }
  if (decimalExponent >= 0) {
    if (digits.length <= decimalExponent + 1) {
      return `${sign}${digits}${'0'.repeat(decimalExponent + 1 - digits.length)}.0`;
    }
    return `${sign}${digits.slice(0, decimalExponent + 1)}.${digits.slice(decimalExponent + 1)}`;
  }
  return `${sign}0.${'0'.repeat(-decimalExponent - 1)}${digits}`;
}

const I64_MIN_NUMBER = -9223372036854775808;
const U64_MAX_EXCLUSIVE_NUMBER = 18446744073709551616;

function integerText(value) {
  if (typeof value === 'bigint') return value.toString();
  // A bare -0 can only come from a float context: Rust's integer parser
  // turns "-0" into Integer(0), so negative zero is always a float.
  if (Object.is(value, -0)) return '-0.0';
  if (!Number.isInteger(value)) return formatRustFloat(value);
  // Outside i64/u64 no JSON integer can represent the value, so the
  // foundation would only ever have parsed it as a float; use the float
  // spelling (shortest round-trip, exponent thresholds) instead of JS's
  // `1e+21`.
  if (value < I64_MIN_NUMBER || value >= U64_MAX_EXCLUSIVE_NUMBER) {
    return formatRustFloat(value);
  }
  // String() is shortest-round-trip, which is lossy for integers above
  // 2^53 (it prints 9223372036854776000 for 2^63). BigInt() recovers the
  // exact integer value of the f64.
  return Number.isSafeInteger(value) ? String(value) : BigInt(value).toString();
}

function numberText(value, kind) {
  if (value instanceof JsonFloat) return formatRustFloat(Number(value));
  if (kind === 'float') return formatRustFloat(value);
  return integerText(value);
}

// Typed payload fields carry their own number kind, independent of any
// parser annotation: every value in a `Float64` table column (and in a
// dataset series' `values`) is a float, while timestamps are integers.
// This keeps canonical bytes stable across structured-clone boundaries
// (worker_threads drops symbol annotations).
function childNumberKind(container, key) {
  const annotated = container[NUMBER_SPELLING]?.get(key);
  if (annotated !== undefined) return annotated;
  if (key === 'values' && !Array.isArray(container)) {
    if (container.type === 'Float64') return 'float-all';
    if (Array.isArray(container.timestamps_ms)) return 'float-all';
  }
  return undefined;
}

function writeCompact(value, out, kind) {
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
  if (typeof value === 'number' || value instanceof JsonFloat) {
    out.push(numberText(value, kind === 'float-all' ? 'float' : kind));
    return;
  }
  if (Array.isArray(value)) {
    out.push('[');
    for (let index = 0; index < value.length; index += 1) {
      if (index > 0) out.push(',');
      writeCompact(
        value[index],
        out,
        kind === 'float-all' ? 'float' : value[NUMBER_SPELLING]?.get(index),
      );
    }
    out.push(']');
    return;
  }
  const keys = Object.keys(value).sort(compareScalars);
  out.push('{');
  keys.forEach((key, index) => {
    if (index > 0) out.push(',');
    out.push(JSON.stringify(key), ':');
    writeCompact(value[key], out, childNumberKind(value, key));
  });
  out.push('}');
}

function writePretty(value, out, indent, kind) {
  const pad = '  '.repeat(indent);
  const childPad = '  '.repeat(indent + 1);
  if (value === null || (typeof value !== 'object' && !(value instanceof JsonFloat))) {
    writeCompact(value, out, kind);
    return;
  }
  if (value instanceof JsonFloat) {
    writeCompact(value, out, kind);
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
      writePretty(
        item,
        out,
        indent + 1,
        kind === 'float-all' ? 'float' : value[NUMBER_SPELLING]?.get(index),
      );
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
    writePretty(value[key], out, indent + 1, childNumberKind(value, key));
    out.push(index + 1 < keys.length ? ',\n' : '\n');
  });
  out.push(pad, '}');
}

// The shared Rust foundation is the authority for canonical JSON bytes:
// the local writer produces the spelling-preserving text (bigint digits,
// recorded float spellings), and the foundation re-canonicalises it. The
// local writer stays as the fallback for runtimes without WebAssembly.
function coreCanonical(text, pretty) {
  if (typeof WebAssembly !== 'object') return text;
  return pretty ? coreCanonicalJsonPrettyText(text) : coreCanonicalJsonText(text);
}

/** Canonical compact JSON text (no trailing newline). */
export function canonicalJson(value) {
  assertJsonValue(value);
  const out = [];
  writeCompact(value, out);
  return coreCanonical(out.join(''), false);
}

/** Canonical pretty JSON text (two-space indent, trailing newline). */
export function canonicalJsonPretty(value) {
  assertJsonValue(value);
  const out = [];
  writePretty(value, out, 0);
  return coreCanonical(`${out.join('')}\n`, true);
}

/** Deep clone through canonical JSON, normalising key order. */
export function canonicalClone(value) {
  // Round-trip through the strict parser so exact bigint integers
  // survive instead of being rounded by JSON.parse. A top-level float
  // has no container to carry its spelling, so it comes back as the
  // plain number the public API expects.
  const parsed = parseJsonText(canonicalJson(value));
  return parsed instanceof JsonFloat ? Number(parsed) : parsed;
}

/**
 * Parse JSON text with the foundation's strictness: no duplicate keys,
 * no non-finite numbers, no lone surrogates, no trailing characters and
 * a 128-level nesting cap. Integer literals outside the IEEE-754 safe
 * range are returned as bigint so u64 seeds stay exact.
 *
 * The shared Rust foundation parses and canonicalises the document
 * first, so syntax, depth, range and duplicate-key rejection are the
 * core's decisions; the local parser then rebuilds the value (with its
 * float-spelling annotations) from the canonical text.
 */
export function parseJsonText(text, path = '$') {
  const source = String(text);
  // TextEncoder replaces a lone surrogate with U+FFFD, so the shared core
  // would silently accept a document the foundation rejects. Validate the
  // source text itself before handing it to the core.
  if (!isWellFormedString(source)) {
    throw new WorkflowError(ERROR_CODES.JSON_SYNTAX, `invalid JSON at ${path}: lone surrogate`, {
      path,
    });
  }
  if (typeof WebAssembly !== 'object') return parseJsonTextLocal(source, path);
  return parseJsonTextLocal(coreCanonicalJsonText(source), path);
}

function parseJsonTextLocal(text, path = '$') {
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
    return new JsonFloat(value);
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
        let value = parseValue(depth + 1);
        if (value instanceof JsonFloat) {
          markNumberSpelling(object, key, 'float');
          value = Number(value);
        }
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
        let value = parseValue(depth + 1);
        if (value instanceof JsonFloat) {
          markNumberSpelling(array, array.length, 'float');
          value = Number(value);
        }
        array.push(value);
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
  // A top-level float scalar has no container to carry its spelling;
  // return the plain number the public API expects. Nested floats keep
  // their spelling via NUMBER_SPELLING on the containing object/array.
  return value instanceof JsonFloat ? Number(value) : value;
}

/** Parse JSON text or Buffer, accepting a JSON string input as-is. */
export function parseJsonInput(input, path = '$') {
  if (typeof Buffer !== 'undefined' && Buffer.isBuffer(input)) {
    return parseJsonText(decodeUtf8(input, path), path);
  }
  if (input instanceof Uint8Array) return parseJsonText(decodeUtf8(input, path), path);
  if (typeof input === 'string') return parseJsonText(input, path);
  return input;
}
