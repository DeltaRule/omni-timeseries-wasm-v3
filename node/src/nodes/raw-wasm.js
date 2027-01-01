// Raw WASM export node generation for Node/CLI runtime.
// Parses src/ffi.rs (same contract as build.rs / frontend ffi-catalog.ts)
// and produces manifests + execution helpers for every #[wasm_bindgen] export.
//
// IMPORTANT: no top-level node:* imports. This module is part of the shared
// browser/Node module graph (loaded by the browser-globals parity test), so it
// must be linkable in realms without Node builtins.

function nodeBuiltin(name) {
  try {
    const p = globalThis.process;
    if (p && typeof p.getBuiltinModule === 'function') return p.getBuiltinModule(name);
  } catch {
    // ignore
  }
  return undefined;
}

function computeDefaultFfiPath() {
  try {
    const metaUrl = import.meta.url;
    if (typeof metaUrl !== 'string' || !metaUrl.startsWith('file:')) return null;
    const urlMod = nodeBuiltin('node:url');
    const pathMod = nodeBuiltin('node:path');
    if (!urlMod || !pathMod || typeof urlMod.fileURLToPath !== 'function') return null;
    const here = pathMod.dirname(urlMod.fileURLToPath(metaUrl));
    return pathMod.resolve(here, '../../../src/ffi.rs');
  } catch {
    return null;
  }
}

const DEFAULT_FFI_PATH = computeDefaultFfiPath();

export class RawWasmNodeError extends Error {
  constructor(code, message) { super(`[${code}] ${message}`); this.name = 'RawWasmNodeError'; this.code = code; }
}


function compactType(t) { return String(t).replace(/\s+/g, ''); }

export function mapPortType(rustType) {
  switch (compactType(rustType)) {
    case '&[i64]': case 'Vec<i64>': case '&[f64]': case 'Vec<f64>': return 'TimeSeriesSet';
    case '&[u32]': case 'Vec<u32>': case '&[bool]': case 'Vec<bool>': return 'Table';
    case '&str': case 'String': return 'String';
    case 'bool': return 'Boolean';
    case 'i32': case 'i64': case 'u32': case 'u64': case 'usize': case 'f64': return 'Number';
    case 'JsValue': return 'JSON';
    default: return null;
  }
}

export function stripOption(rustType) {
  const trimmed = String(rustType).trim();
  if (trimmed.startsWith('Option<') && trimmed.endsWith('>')) {
    return { inner: trimmed.slice('Option<'.length, -1).trim(), optional: true };
  }
  return { inner: trimmed, optional: false };
}

function takeBalanced(text, openIndex, open, close) {
  let depth = 0;
  let contentStart = openIndex + 1;
  for (let index = openIndex; index < text.length; index += 1) {
    const char = text[index];
    if (char === open) { depth += 1; if (depth === 1) contentStart = index + 1; }
    else if (char === close) { depth -= 1; if (depth === 0) return { content: text.slice(contentStart, index), rest: text.slice(index + 1) }; }
  }
  throw new Error(`unbalanced ${open}${close} in WASM export signature`);
}

export function splitTopLevel(text) {
  const parts = [];
  let depth = 0;
  let start = 0;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '<' || char === '(' || char === '[') depth += 1;
    else if (char === '>' || char === ')' || char === ']') depth = Math.max(0, depth - 1);
    else if (char === ',' && depth === 0) { parts.push(text.slice(start, index).trim()); start = index + 1; }
  }
  const tail = text.slice(start).trim();
  if (tail !== '') parts.push(tail);
  return parts;
}

function parseReturn(afterParams) {
  const trimmed = afterParams.trimStart();
  if (!trimmed.startsWith('->')) return null;
  const rest = trimmed.slice(2).trimStart();
  let depth = 0;
  for (let index = 0; index < rest.length; index += 1) {
    const char = rest[index];
    if (char === '<' || char === '(' || char === '[') depth += 1;
    else if (char === '>' || char === ')' || char === ']') depth = Math.max(0, depth - 1);
    else if (char === '{' && depth === 0) return rest.slice(0, index).trim();
  }
  throw new Error('WASM export return type has no function body');
}

function bracketBalance(line) {
  let balance = 0;
  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    if (char === '[') balance += 1;
    else if (char === ']') balance -= 1;
    else if (char === '"') {
      index += 1;
      while (index < line.length) {
        if (line[index] === '\\') { index += 2; } else if (line[index] === '"') { break; } else { index += 1; }
      }
    } else if (char === "'") {
      if (line[index + 1] === '\\') { index += 2; while (index < line.length && line[index] !== "'") index += 1; }
      else if (line[index + 2] === "'") { index += 2; }
    }
  }
  return balance;
}

export function docSummary(source, attrStart) {
  const docs = [];
  const lines = source.slice(0, attrStart).split('\n').reverse();
  let skipAttributes = 0;
  for (let index = 0; index < lines.length; index += 1) {
    const trimmed = lines[index].trim();
    if (trimmed === '') continue;
    if (trimmed.startsWith('///')) { docs.push(trimmed.slice(3).trim()); continue; }
    if (skipAttributes > 0) { skipAttributes += bracketBalance(trimmed); continue; }
    if (trimmed.startsWith('#[') || trimmed.startsWith('#![')) { skipAttributes = bracketBalance(trimmed); continue; }
    const balance = bracketBalance(trimmed);
    if (balance < 0) {
      let remaining = balance;
      const block = [trimmed];
      while (remaining < 0 && index + 1 < lines.length) { index += 1; block.push(lines[index].trim()); remaining += bracketBalance(lines[index].trim()); }
      if (block[block.length - 1].startsWith('#[')) continue;
    }
    break;
  }
  docs.reverse();
  const summary = [];
  for (const doc of docs) { if (doc === '') break; summary.push(doc); }
  return summary.join(' ');
}

function parseParam(param) {
  const separator = param.indexOf(':');
  if (separator < 0) throw new Error(`WASM parameter ${param} has no type`);
  const name = param.slice(0, separator).trim().replace(/^mut\s+/, '').trim();
  const { inner, optional } = stripOption(param.slice(separator + 1).trim());
  return { name, rustType: inner, optional };
}

function parseJsName(attrInner) {
  const trimmed = attrInner.trim();
  if (trimmed === 'wasm_bindgen') return null;
  if (!trimmed.startsWith('wasm_bindgen(') && !trimmed.startsWith('wasm_bindgen ')) return null;
  const open = trimmed.indexOf('(');
  const close = trimmed.lastIndexOf(')');
  if (open < 0 || close < open) return null;
  const body = trimmed.slice(open + 1, close);
  for (const part of splitTopLevel(body)) {
    const eq = part.indexOf('=');
    if (eq < 0) continue;
    const key = part.slice(0, eq).trim();
    if (key !== 'js_name') continue;
    let value = part.slice(eq + 1).trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) value = value.slice(1, -1);
    return value || null;
  }
  return null;
}

function takeBalancedAttr(source, openIndex) {
  let depth = 0;
  let contentStart = openIndex + 1;
  for (let index = openIndex; index < source.length; index += 1) {
    const char = source[index];
    if (char === '[') { depth += 1; if (depth === 1) contentStart = index + 1; }
    else if (char === ']') { depth -= 1; if (depth === 0) return { content: source.slice(contentStart, index), end: index + 1 }; }
  }
  return null;
}

export function parseFfiNodes(source) {
  const nodes = [];
  let searchFrom = 0;
  while (searchFrom < source.length) {
    const relative = source.indexOf('#[wasm_bindgen', searchFrom);
    if (relative < 0) break;
    const attrStart = relative;
    const lineStart = source.lastIndexOf('\n', attrStart) + 1;
    const prefix = source.slice(lineStart, attrStart).trim();
    if (prefix !== '') { searchFrom = attrStart + '#[wasm_bindgen'.length; continue; }
    const bracket = source.indexOf('[', attrStart);
    if (bracket < 0) break;
    const attr = takeBalancedAttr(source, bracket);
    if (!attr) { searchFrom = attrStart + '#[wasm_bindgen'.length; continue; }
    const attrInner = attr.content.trim();
    const isWasmBindgen = attrInner === 'wasm_bindgen' || attrInner.startsWith('wasm_bindgen(') || attrInner.startsWith('wasm_bindgen ') || attrInner.startsWith('wasm_bindgen\t');
    if (!isWasmBindgen) { searchFrom = attr.end; continue; }
    const jsName = parseJsName(attrInner);
    const fnOffset = source.indexOf('pub fn ', attr.end);
    if (fnOffset < 0) break;
    const afterFn = source.slice(fnOffset + 'pub fn '.length);
    const paren = afterFn.indexOf('(');
    if (paren < 0) { searchFrom = fnOffset + 6; continue; }
    const rustName = afterFn.slice(0, paren).trim();
    const name = jsName ?? rustName;
    const { content, rest } = takeBalanced(afterFn, paren, '(', ')');
    const returnType = parseReturn(rest);
    let description = docSummary(source, lineStart);
    if (jsName && jsName !== rustName) {
      description = description ? `${description} (Rust: ${rustName})` : `Raw WASM export \`${name}\` (Rust: ${rustName}).`;
    }
    const inputs = splitTopLevel(content).map(parseParam);
    nodes.push({ name, description, inputs, returnType });
    searchFrom = fnOffset + 'pub fn '.length + paren + content.length + 2;
  }
  return nodes;
}

function portTypeOrJson(rustType) { return mapPortType(rustType) ?? 'JSON'; }
function isArrayRustType(rustType) {
  const c = compactType(rustType);
  return ['&[i64]','Vec<i64>','&[f64]','Vec<f64>','&[u32]','Vec<u32>','&[bool]','Vec<bool>'].includes(c);
}
function scalarParamType(rustType) {
  switch (compactType(rustType)) {
    case 'i32': case 'i64': case 'u32': case 'u64': case 'usize': return 'Integer';
    case 'f64': return 'Number';
    case 'bool': return 'Boolean';
    case '&str': case 'String': return 'String';
    case 'JsValue': return 'JSON';
    default: return 'JSON';
  }
}

export function returnPortType(returnType) {
  if (returnType === null || returnType === undefined || String(returnType).trim() === '' || String(returnType).trim() === '()') return null;
  let inner = String(returnType).trim();
  if (inner.startsWith('Result<') && inner.endsWith('>')) {
    const parts = splitTopLevel(inner.slice('Result<'.length, -1));
    inner = parts[0] ?? '()';
  }
  if (inner.trim() === '()') return null;
  return mapPortType(inner.trim()) ?? 'JSON';
}

export function rawManifestFromFfi(node) {
  const outputType = returnPortType(node.returnType);
  const rawParams = node.inputs.map((input) => ({ name: input.name, rustType: input.rustType, optional: input.optional }));
  const inputs = [];
  const params = [];
  for (const input of node.inputs) {
    if (isArrayRustType(input.rustType)) {
      params.push({
        name: `${input.name}Column`,
        type: 'String',
        required: !input.optional,
        default: input.name === 'timestamps_ms' ? 'time' : 'value',
        description: `Column selector for Rust array parameter \`${input.name}: ${input.rustType}\``,
      });
      inputs.push({
        name: input.name,
        type: portTypeOrJson(input.rustType),
        optional: input.optional,
        description: `Rust parameter \`${input.name}: ${input.rustType}\` (array/column source)`,
      });
    } else {
      params.push({
        name: input.name,
        type: scalarParamType(input.rustType),
        required: !input.optional,
        default: undefined,
        description: `Rust parameter \`${input.name}: ${input.rustType}\``,
      });
    }
  }

  const description = (node.description || `Raw WASM export \`${node.name}\` (signature generated from src/ffi.rs).`) +
    `\n\nSignature: ${node.name}(${node.inputs.map((i) => `${i.name}: ${i.rustType}`).join(', ')})${node.returnType ? ` -> ${node.returnType}` : ''}`;

  return {
    name: node.name,
    version: 1,
    category: 'Advanced',
    description,
    inputs,
    outputs: outputType === null ? [] : [{ name: 'output', type: outputType, optional: false, description: `Rust return \`${node.returnType ?? outputType}\`` }],
    params,
    work_budget: { kind: 'CrateLimits', notes: "bounded by the crate's documented MAX_* work budgets" },
    cancellation: { kind: 'Unsupported', reason: 'raw WASM calls run as a single synchronous FFI invocation; use the worker/runtime work-budget guard instead of mid-flight cancellation' },
    docs_link: 'src/ffi.rs',
    source: { kind: 'RawWasm', export: node.name },
    raw: { params: rawParams, returnType: node.returnType },
  };
}

export function rawWasmManifests(source) {
  let src = source;
  try {
    if (src === undefined) {
      const fs = nodeBuiltin('node:fs');
      if (!fs || !DEFAULT_FFI_PATH) {
        const err = new Error('rawWasmManifests() requires an FFI source string in this environment');
        err.code = 'RAW_WASM_FFI_UNAVAILABLE';
        throw err;
      }
      try {
        src = fs.readFileSync(DEFAULT_FFI_PATH, 'utf8');
      } catch (readError) {
        // Packaged installs may not ship src/ffi.rs; a missing default source is
        // not a generation failure. Explicit source strings still surface errors.
        if (readError && readError.code === 'ENOENT') {
          const err = new Error(`raw WASM FFI source not found: ${DEFAULT_FFI_PATH}`);
          err.code = 'RAW_WASM_FFI_UNAVAILABLE';
          err.cause = readError;
          throw err;
        }
        throw readError;
      }
    }
    return parseFfiNodes(src).map(rawManifestFromFfi);
  } catch (error) {
    if (error && error.code === 'RAW_WASM_FFI_UNAVAILABLE') throw error;
    const message = error && error.message ? error.message : String(error);
    throw new RawWasmNodeError('RAW_NODE_GENERATION_FAILED', `failed to generate raw WASM node manifests: ${message}`);
  }
}

function asScalarNumber(value) {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'number') return value;
  if (typeof value === 'string' && value.trim() !== '' && !Number.isNaN(Number(value))) return Number(value);
  return value;
}

function seriesToArrays(seriesPayload, name) {
  // Accept TimeSeriesSet shape {series:[{timestamps_ms, values}]} or plain arrays
  if (seriesPayload && typeof seriesPayload === 'object') {
    if (Array.isArray(seriesPayload.series) && seriesPayload.series[0]) {
      const s = seriesPayload.series[0];
      return { timestamps: s.timestamps_ms ?? s.timestamps ?? [], values: s.values ?? [] };
    }
    if (Array.isArray(seriesPayload.timestamps_ms) && Array.isArray(seriesPayload.values)) {
      return { timestamps: seriesPayload.timestamps_ms, values: seriesPayload.values };
    }
    if (Array.isArray(seriesPayload.values) && Array.isArray(seriesPayload.timestamps)) {
      return { timestamps: seriesPayload.timestamps, values: seriesPayload.values };
    }
  }
  throw new Error(`raw WASM argument "${name}" expected a TimeSeriesSet-like payload`);
}

function toI64Array(values, name) {
  return BigInt64Array.from((Array.from(values ?? [])).map((v, i) => {
    if (v === null || v === undefined) {
      throw new Error(`raw WASM argument "${name}"[${i}] is missing; integer arrays do not support null/undefined`);
    }
    if (typeof v === 'bigint') return v;
    if (typeof v === 'number' && Number.isFinite(v)) return BigInt(Math.trunc(v));
    if (typeof v === 'string' && /^-?\d+$/.test(v.trim())) return BigInt(v.trim());
    if (typeof v === 'boolean') return BigInt(v ? 1 : 0);
    const n = Number(v);
    if (Number.isFinite(n)) return BigInt(Math.trunc(n));
    throw new Error(`raw WASM argument "${name}"[${i}] must be an integer`);
  }));
}
function toF64Array(values, name) {
  return Float64Array.from((Array.from(values ?? [])).map((v, i) => {
    if (v === null || v === undefined) return Number.NaN;
    if (typeof v === 'bigint') return Number(v);
    if (typeof v === 'number') return v;
    if (typeof v === 'boolean') return v ? 1 : 0;
    const n = Number(v);
    return Number.isFinite(n) ? n : Number.NaN;
  }));
}
function toU32Array(values, name) {
  return Uint32Array.from((Array.from(values ?? [])).map((v, i) => {
    if (v === null || v === undefined) {
      throw new Error(`raw WASM argument "${name}"[${i}] is missing; unsigned integer arrays do not support null/undefined`);
    }
    const n = (typeof v === 'boolean') ? (v ? 1 : 0) : Number(v);
    const t = Math.trunc(n);
    if (!Number.isFinite(t) || t < 0 || t > 0xffffffff) {
      throw new Error(`raw WASM argument "${name}"[${i}] must be an unsigned 32-bit integer`);
    }
    return t;
  }));
}
function toBoolArray(values) { return Array.from(values ?? []).map((v) => Boolean(v)); }

function isTypedArray(v) {
  return v instanceof Float64Array || v instanceof BigInt64Array || v instanceof Uint32Array || v instanceof Int32Array || v instanceof Uint8Array;
}

function isTimeName(name) {
  const lower = String(name ?? '').trim().toLowerCase();
  return lower === 'time' || lower === 'timestamp' || lower === 'timestamps_ms' || lower === 'timestamp_ms' || lower === 'ts' || lower === 'date';
}
function seriesKeyOfSafe(series) {
  try {
    const meta = series?.metadata;
    if (!meta || typeof meta !== 'object') return undefined;
    const key = meta.series_key ?? meta.source_column ?? meta.name;
    return typeof key === 'string' ? key : undefined;
  } catch {
    return undefined;
  }
}

function selectArrayColumn(payload, columnName, compact, explicit = false) {
  if (payload === undefined || payload === null) return payload;
  if (Array.isArray(payload) || isTypedArray(payload)) return payload;
  if (typeof payload !== 'object') return payload;

  const col = String(columnName ?? '').trim();
  const lower = col.toLowerCase();
  const isTime = isTimeName(col);
  const wantI64 = compact === '&[i64]' || compact === 'Vec<i64>';
  const wantF64 = compact === '&[f64]' || compact === 'Vec<f64>';
  const wantU32 = compact === '&[u32]' || compact === 'Vec<u32>';
  const wantBool = compact === '&[bool]' || compact === 'Vec<bool>';

  // Table payload: {columns:[{name,values}] } or {rows:[{...}]}
  if (Array.isArray(payload.columns)) {
    const columns = payload.columns;
    const exact = col ? columns.find((c) => c && String(c.name ?? '') === col) : undefined;
    const caseMatch = !exact && col ? columns.find((c) => c && String(c.name ?? '').toLowerCase() === lower) : undefined;
    const timeCol = columns.find((c) => c && isTimeName(c.name));
    const valueCol = columns.find((c) => c && String(c.name ?? '').toLowerCase() === 'value');
    const firstNonTime = columns.find((c) => c && !isTimeName(c.name));
    let pick;
    if (exact || caseMatch) {
      pick = exact || caseMatch;
    } else if (col && explicit) {
      if (isTime) {
        pick = timeCol ?? columns[0];
      } else if (lower === 'value' || lower === 'values') {
        pick = valueCol ?? firstNonTime ?? columns[0];
      } else {
        const available = columns.map((c) => String(c?.name ?? '')).filter(Boolean);
        throw new RawWasmNodeError('NODE_FAILED', `Column "${col}" not found in table payload (available: ${available.join(', ') || '<none>'})`);
      }
    } else if (isTime || wantI64) {
      pick = timeCol ?? columns[0];
    } else {
      pick = valueCol ?? firstNonTime ?? columns[0];
    }
    if (pick && Array.isArray(pick.values)) return pick.values;
  }
  if (Array.isArray(payload.rows)) {
    const rows = payload.rows;
    if (col) {
      const vals = rows.map((r) => (r && typeof r === 'object' ? r[col] : undefined));
      if (vals.some((v) => v !== undefined)) return vals;
      const key = rows.length && rows[0] && typeof rows[0] === 'object'
        ? Object.keys(rows[0]).find((k) => k.toLowerCase() === lower)
        : undefined;
      if (key) {
        const vals2 = rows.map((r) => (r && typeof r === 'object' ? r[key] : undefined));
        if (vals2.some((v) => v !== undefined)) return vals2;
      }
      if (explicit) {
        if (isTime || lower === 'value' || lower === 'values') {
          // semantic selector - fall through to default resolution below
        } else {
          const available = rows.length && rows[0] && typeof rows[0] === 'object' ? Object.keys(rows[0]) : [];
          throw new RawWasmNodeError('NODE_FAILED', `Column "${col}" not found in table rows (available: ${available.join(', ') || '<none>'})`);
        }
      }
    }
    if (rows.length && typeof rows[0] === 'object') {
      const keys = Object.keys(rows[0]);
      const timeKey = keys.find((k) => isTimeName(k));
      const valueKey = keys.find((k) => k.toLowerCase() === 'value') ?? keys.find((k) => !isTimeName(k));
      const pickKey = (isTime || wantI64) ? (timeKey ?? keys[0]) : (valueKey ?? keys[0]);
      if (pickKey) return rows.map((r) => (r && typeof r === 'object' ? r[pickKey] : undefined));
    }
  }

  // TimeSeriesSet / Dataset: {series:[{timestamps_ms, values, name, columns?, date_features?}]}
  if (Array.isArray(payload.series) && payload.series.length > 0) {
    const series = payload.series;
    if (isTime) {
      const s = series[0];
      return s?.timestamps_ms ?? s?.timestamps ?? [];
    }
    const byName = series.find((s) => s && (s.name === col || s?.metadata?.source_column === col || s?.metadata?.column === col || seriesKeyOfSafe(s) === col));
    if (col && explicit && !byName) {
      const anyMatch = series.some((s) => {
        if (!s || typeof s !== 'object') return false;
        if (Array.isArray(s.columns) && s.columns.some((c) => c && (c.name === col || String(c.name ?? '').toLowerCase() === lower))) return true;
        const df = s.date_features;
        if (df && typeof df === 'object') {
          if (Object.prototype.hasOwnProperty.call(df, col)) return true;
          if (Object.keys(df).some((k) => k.toLowerCase() === lower)) return true;
        }
        if (Array.isArray(s[col])) return true;
        return false;
      });
      if (!anyMatch) {
        const isSemanticValue = (lower === 'value' || lower === 'values');
        if (!isSemanticValue) {
          const available = series.map((s) => s?.name ?? seriesKeyOfSafe(s) ?? s?.metadata?.source_column).filter((v) => typeof v === 'string');
          throw new RawWasmNodeError('NODE_FAILED', `Column/series "${col}" not found in TimeSeriesSet payload (available series: ${available.join(', ') || '<none>'})`);
        }
        // semantic "value"/"values" selector: fall back to series values below
      }
    }
    const target = byName ?? series[0];
    if (target && typeof target === 'object') {
      if (Array.isArray(target.columns)) {
        const found = target.columns.find((c) => c && (c.name === col || String(c.name ?? '').toLowerCase() === lower));
        if (found && Array.isArray(found.values)) return found.values;
      }
      const df = target.date_features;
      if (df && typeof df === 'object') {
        if (col && Object.prototype.hasOwnProperty.call(df, col)) return df[col];
        const dfKey = col ? Object.keys(df).find((k) => k.toLowerCase() === lower) : undefined;
        if (dfKey) return df[dfKey];
      }
      if (col && Array.isArray(target[col])) return target[col];
      if (col && explicit && byName) {
        // Explicit selector matched a series name but that series has no matching named sub-column;
        // fall back to the series values (the series itself was the selection).
      } else if (col && explicit && !byName) {
        // anyMatch was true but target (default) doesn't contain it; find the series that does.
        const owner = series.find((s) => {
          if (!s || typeof s !== 'object') return false;
          if (Array.isArray(s.columns) && s.columns.some((c) => c && (c.name === col || String(c.name ?? '').toLowerCase() === lower))) return true;
          const df2 = s.date_features;
          if (df2 && typeof df2 === 'object') {
            if (Object.prototype.hasOwnProperty.call(df2, col)) return true;
            if (Object.keys(df2).some((k) => k.toLowerCase() === lower)) return true;
          }
          if (Array.isArray(s[col])) return true;
          return false;
        });
        if (owner) {
          if (Array.isArray(owner.columns)) {
            const found = owner.columns.find((c) => c && (c.name === col || String(c.name ?? '').toLowerCase() === lower));
            if (found && Array.isArray(found.values)) return found.values;
          }
          const df2 = owner.date_features;
          if (df2 && typeof df2 === 'object') {
            if (col && Object.prototype.hasOwnProperty.call(df2, col)) return df2[col];
            const dfKey2 = col ? Object.keys(df2).find((k) => k.toLowerCase() === lower) : undefined;
            if (dfKey2) return df2[dfKey2];
          }
          if (Array.isArray(owner[col])) return owner[col];
        }
      }
      // No explicit column match: only fall back to timestamps for explicit time selectors.
      // For non-time i64/f64 selectors, fall back to values to avoid misrouting.
      if (wantI64 && isTime) return target.timestamps_ms ?? target.timestamps ?? [];
      return target.values ?? [];
    }
  }

  // Direct object with named property
  if (col && Array.isArray(payload[col])) return payload[col];
  if (col) {
    const key = Object.keys(payload).find((k) => k.toLowerCase() === lower);
    if (key && Array.isArray(payload[key])) return payload[key];
  }
  if (col && explicit) {
    const isSemantic = isTime || lower === 'value' || lower === 'values';
    if (!isSemantic) {
      const available = Object.keys(payload).filter((k) => Array.isArray(payload[k]));
      throw new RawWasmNodeError('NODE_FAILED', `Column "${col}" not found in payload (available array fields: ${available.join(', ') || '<none>'})`);
    }
  }
  if (isTime && Array.isArray(payload.timestamps_ms)) return payload.timestamps_ms;
  if (isTime && Array.isArray(payload.timestamps)) return payload.timestamps;
  if (Array.isArray(payload.values) && (wantF64 || wantU32 || wantBool || !wantI64)) return payload.values;
  // Only use timestamps as fallback for explicit time selectors.
  if (wantI64 && isTime && Array.isArray(payload.timestamps_ms)) return payload.timestamps_ms;
  const arrayKeys = Object.keys(payload).filter((k) => Array.isArray(payload[k]));
  if (arrayKeys.length === 1) return payload[arrayKeys[0]];
  if (isTime) {
    const tk = arrayKeys.find((k) => isTimeName(k));
    if (tk) return payload[tk];
  } else {
    const vk = arrayKeys.find((k) => k.toLowerCase() === 'value') ?? arrayKeys.find((k) => !isTimeName(k));
    if (vk) return payload[vk];
  }
  return payload;
}

function formatRawValue(value) {
  if (value === null || value === undefined) return value;
  if (typeof value === 'object' && !(value instanceof Uint8Array)) {
    try { return JSON.stringify(value); } catch { return value; }
  }
  return value;
}

export function rawArgument(rustType, value, name, optional, columnSelector, explicitSelector = false) {
  if (value === undefined || value === null) {
    if (optional) return undefined;
    throw new RawWasmNodeError('NODE_FAILED', `raw WASM argument "${name}" is required`);
  }
  const c = compactType(rustType);
  const selector = columnSelector ?? (name === 'timestamps_ms' ? 'time' : (name === 'values' ? 'value' : name));
  const explicit = explicitSelector === true;
  switch (c) {
    case '&[i64]': case 'Vec<i64>': {
      const arr = selectArrayColumn(value, selector, c, explicit);
      return toI64Array(arr, name);
    }
    case '&[f64]': case 'Vec<f64>': {
      const arr = selectArrayColumn(value, selector, c, explicit);
      return toF64Array(arr, name);
    }
    case '&[u32]': case 'Vec<u32>': {
      const arr = selectArrayColumn(value, selector, c, explicit);
      return toU32Array(arr, name);
    }
    case '&[bool]': case 'Vec<bool>': return toBoolArray(selectArrayColumn(value, selector, c, explicit));
    case 'bool': return Boolean(value);
    case 'i32': case 'u32': case 'usize': { const n = Number(asScalarNumber(value)); if (!Number.isFinite(n)) throw new RawWasmNodeError('NODE_FAILED', `${name} must be a number`); const t = Math.trunc(n); if ((c === 'u32' || c === 'usize') && (t < 0 || t > 0xffffffff)) throw new RawWasmNodeError('NODE_FAILED', `${name} must be an unsigned 32-bit integer`); return t; }
    case 'i64': case 'u64': { if (typeof value === 'bigint') return value; const n = Number(asScalarNumber(value)); if (!Number.isFinite(n)) throw new RawWasmNodeError('NODE_FAILED', `${name} must be a number`); return BigInt(Math.trunc(n)); }
    case 'f64': { const n = Number(asScalarNumber(value)); if (!Number.isFinite(n)) throw new RawWasmNodeError('NODE_FAILED', `${name} must be a number`); return n; }
    case '&str': case 'String': return String(formatRawValue(value));
    case 'JsValue': return value;
    default: return value;
  }
}

function jsonSafe(value, seen = new WeakSet()) {
  if (value === undefined) return null;
  if (typeof value === 'bigint') {
    const n = Number(value);
    return Number.isSafeInteger(n) ? n : value.toString();
  }
  if (value === null) return null;
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'string' || typeof value === 'boolean') return value;
  if (value instanceof BigInt64Array) return Array.from(value, (v) => jsonSafe(v, seen));
  if (value instanceof Float64Array) return Array.from(value, (v) => jsonSafe(v, seen));
  if (value instanceof Uint32Array || value instanceof Uint8Array || value instanceof Int32Array) return Array.from(value);
  if (Array.isArray(value)) {
    if (seen.has(value)) return '[Circular]';
    seen.add(value);
    const out = value.map((v) => jsonSafe(v, seen));
    seen.delete(value);
    return out;
  }
  if (value && typeof value === 'object') {
    if (seen.has(value)) return '[Circular]';
    seen.add(value);
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = jsonSafe(v, seen);
    seen.delete(value);
    return out;
  }
  return null;
}

export function rawOutput(portType, returnType, result) {
  if (returnType === null || returnType === undefined || String(returnType).trim() === '' || String(returnType).trim() === '()') return {};
  if (result instanceof Float64Array || result instanceof BigInt64Array) {
    const numbers = Array.from(result, (v) => jsonSafe(v));
    if (portType === 'TimeSeriesSet') {
      // A BigInt64Array return is a timestamp vector (e.g. business_day_grid_series);
      // a Float64Array return is a value vector with no intrinsic timestamps.
      // Never duplicate the same i64 payload as both timestamps and values.
      const timestamps = result instanceof BigInt64Array
        ? numbers.slice()
        : Array.from(result, (_v, i) => i);
      const values = result instanceof BigInt64Array
        ? Array.from(result, (_v, i) => i)
        : numbers;
      return { output: { kind: 'TimeSeriesSet', series: [{ timestamps_ms: timestamps, values }] } };
    }
    if (portType === 'Table') {
      return {
        output: {
          kind: 'Table',
          row_count: numbers.length,
          columns: [{ name: 'value', type: result instanceof BigInt64Array ? 'Int64' : 'Float64', values: numbers }],
          metadata: {},
        },
      };
    }
    return { output: numbers };
  }
  if (Array.isArray(result)) {
    const values = result.map((v) => jsonSafe(v));
    if (portType === 'TimeSeriesSet') {
      return { output: { kind: 'TimeSeriesSet', series: [{ timestamps_ms: values.map((_v, i) => i), values }] } };
    }
    if (portType === 'Table') {
      return {
        output: {
          kind: 'Table',
          row_count: values.length,
          columns: [{ name: 'value', type: 'Any', values }],
          metadata: {},
        },
      };
    }
    return { output: values };
  }
  if (result && typeof result === 'object' && portType === 'TimeSeriesSet' && Array.isArray(result.series)) {
    return { output: jsonSafe(result) };
  }
  if (result && typeof result === 'object' && (portType === 'Table' || portType === 'Metrics' || portType === 'Analysis' || portType === 'Chart' || portType === 'Residuals' || portType === 'JSON' || portType === 'Forecast')) {
    return { output: jsonSafe(result) };
  }
  return { output: jsonSafe(result) };
}


let _rawWasmModule = undefined;
export function setRawWasmModule(module) { _rawWasmModule = module; }
export function getRawWasmModule() { return _rawWasmModule; }


export function executeRawWasmNode(manifest, node, inputs, wasmModule) {
  const raw = manifest.raw;
  if (!raw) throw new RawWasmNodeError('RAW_NODE_GENERATION_FAILED', `raw node ${manifest.name} has no signature metadata`);
  if (!wasmModule) throw new RawWasmNodeError('WASM_EXPORT_NOT_FOUND', `WASM module not available for ${manifest.name}`);
  const fn = wasmModule[manifest.name];
  if (typeof fn !== 'function') throw new RawWasmNodeError('WASM_EXPORT_NOT_FOUND', `WASM export ${manifest.name} is not available in this build`);
  const args = raw.params.map((spec) => {
    const isArray = isArrayRustType(spec.rustType);
    const selectorParam = `${spec.name}Column`;
    const manifestDefault = manifest.params?.find?.((p) => p.name === selectorParam)?.default;
    const explicitSelector = isArray
      && node?.params != null
      && Object.prototype.hasOwnProperty.call(node.params, selectorParam)
      && node.params[selectorParam] !== undefined
      && node.params[selectorParam] !== null
      && String(node.params[selectorParam]).trim() !== '';
    const columnSelector = isArray
      ? (node?.params?.[selectorParam] ?? manifestDefault ?? (spec.name === 'timestamps_ms' ? 'time' : 'value'))
      : undefined;
    const rawValue = isArray
      ? (inputs?.[spec.name] !== undefined ? inputs[spec.name] : (node?.params?.[spec.name] !== undefined ? node.params[spec.name] : undefined))
      : (node?.params?.[spec.name] !== undefined ? node.params[spec.name] : inputs?.[spec.name]);
    try {
      return rawArgument(spec.rustType, rawValue, spec.name, spec.optional, columnSelector, explicitSelector);
    } catch (e) {
      if (e instanceof RawWasmNodeError) throw e;
      const msg = e && e.message ? e.message : String(e);
      const code = (e && typeof e.code === 'string' && e.code) ? e.code : 'NODE_FAILED';
      throw new RawWasmNodeError(code, `raw WASM ${manifest.name} argument ${spec.name}: ${msg}`);
    }
  });
  let result;
  try {
    result = fn.apply(wasmModule, args);
  } catch (e) {
    // Preserve structured/original error codes when available.
    if (e instanceof RawWasmNodeError) throw e;
    const msg = e && e.message ? e.message : String(e);
    const code = (e && typeof e.code === 'string' && e.code) ? e.code : 'NODE_FAILED';
    throw new RawWasmNodeError(code, `raw WASM ${manifest.name} failed: ${msg}`);
  }
  const outputType = manifest.outputs?.[0]?.type ?? 'JSON';
  try {
    return rawOutput(outputType, raw.returnType, result);
  } catch (e) {
    if (e instanceof RawWasmNodeError) throw e;
    const msg = e && e.message ? e.message : String(e);
    throw new RawWasmNodeError('NODE_FAILED', `raw WASM ${manifest.name} output serialization failed: ${msg}`);
  }
}

export function buildRawWasmRegistry(source) {
  const manifests = rawWasmManifests(source);
  const byName = new Map();
  for (const m of manifests) byName.set(m.name, m);
  return { manifests, get(name) { return byName.get(name); }, list() { return manifests.slice(); } };
}

export const RAW_FFI_PATH = DEFAULT_FFI_PATH;
