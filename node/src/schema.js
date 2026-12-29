// Workflow JSON schema v1: strict parsing, migration and graph
// validation. The field names and defaults mirror the Rust foundation
// (src/workflow/schema.rs) so a workflow document is portable between
// the browser engine, the Node engine and the Rust package.

// ---------------------------------------------------------------------------
// Pure JSON-value helpers
// ---------------------------------------------------------------------------

import {
  canonicalJson,
  canonicalJsonPretty,
  compareScalars,
  decodeUtf8,
  isPlainObject,
  NUMBER_SPELLING,
  parseJsonText,
} from './json.js';
import { DEFAULT_SEED, validateId, validatePortName } from './ids.js';
import { portTypeAccepts } from './ports.js';
import { getRegistry, getNodeManifest, effectiveParams, resolvePortSpec } from './registry.js';
import { ERROR_CODES, WorkflowError } from './errors.js';
import * as core from './wasm/core.js';
import { canonicalSeriesKey as canonicalSeriesKeyText } from './dataset.js';

export const SCHEMA_VERSION = 1;
export const MAX_WORKFLOW_NODES = 10_000;
export const MAX_WORKFLOW_EDGES = 100_000;

function invalid(path, message) {
  return new WorkflowError(ERROR_CODES.INVALID_SCHEMA, `${path}: ${message}`, { path });
}

function requireObject(value, path) {
  if (!isPlainObject(value)) throw invalid(path, 'expected object');
  return value;
}

function rejectUnknown(map, allowed, path) {
  for (const key of Object.keys(map)) {
    if (!allowed.includes(key)) throw invalid(`${path}.${key}`, 'unknown field');
  }
}

function requiredString(map, key, path) {
  if (!(key in map)) throw invalid(`${path}.${key}`, 'missing required field');
  if (typeof map[key] !== 'string') throw invalid(`${path}.${key}`, 'expected string');
  return map[key];
}

function optionalString(map, key, path) {
  if (map[key] === undefined || map[key] === null) return null;
  if (typeof map[key] !== 'string') throw invalid(`${path}.${key}`, 'expected string or null');
  return map[key];
}

function requiredArray(map, key, path) {
  if (!(key in map)) throw invalid(`${path}.${key}`, 'missing required field');
  if (!Array.isArray(map[key])) throw invalid(`${path}.${key}`, 'expected array');
  return map[key];
}

const I64_MIN = -(2n ** 63n);
const I64_MAX = 2n ** 63n - 1n;
const U64_MAX = 0xffffffffffffffffn;
const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER);

// A JSON number is an IEEE-754 double, so exact integers outside the
// safe range are carried as bigint (the strict parser produces one from
// an exact JSON literal). Safe values stay plain numbers for ergonomics.
function exactInteger(value) {
  if (typeof value === 'bigint') return value;
  if (typeof value === 'number' && Number.isInteger(value)) return BigInt(value);
  return null;
}

function optionalInteger(map, key, fallback, path) {
  if (map[key] === undefined) return fallback;
  const exact = exactInteger(map[key]);
  if (exact === null || exact < I64_MIN || exact > I64_MAX) {
    throw invalid(`${path}.${key}`, 'expected a signed 64-bit integer');
  }
  return exact >= -MAX_SAFE && exact <= MAX_SAFE ? Number(exact) : exact;
}

function optionalSeed(map, key, path) {
  if (map[key] === undefined) return DEFAULT_SEED;
  const exact = exactInteger(map[key]);
  if (exact === null || exact < 0n) {
    throw invalid(`${path}.${key}`, 'expected an unsigned integer');
  }
  if (exact > U64_MAX) {
    throw invalid(`${path}.${key}`, 'expected an unsigned 64-bit integer');
  }
  return exact <= MAX_SAFE ? Number(exact) : exact;
}

function checkId(id, path) {
  const reason = validateId(id);
  if (reason) throw new WorkflowError(ERROR_CODES.INVALID_ID, `${path}: ${reason}`, { path, id });
  return id;
}

function checkPortName(name, path) {
  const reason = validatePortName(name);
  if (reason) {
    throw new WorkflowError(ERROR_CODES.INVALID_PORT_NAME, `${path}: ${reason}`, { path, name });
  }
  return name;
}

// ---------------------------------------------------------------------------
// Workflow v1 parsing
// ---------------------------------------------------------------------------

function parsePosition(value, path) {
  if (value === null || value === undefined) return null;
  const map = requireObject(value, path);
  rejectUnknown(map, ['x', 'y'], path);
  const coordinate = (raw, at) => {
    // The foundation stores coordinates as f64; a JSON integer outside the
    // safe range arrives as bigint and converts exactly like Rust's as_f64.
    if (typeof raw === 'bigint') return Number(raw);
    if (typeof raw !== 'number' || !Number.isFinite(raw)) throw invalid(at, 'expected a number');
    return raw;
  };
  const x = coordinate(map.x, `${path}.x`);
  const y = coordinate(map.y, `${path}.y`);
  if (!Number.isFinite(x)) throw invalid(`${path}.x`, 'expected a finite number');
  if (!Number.isFinite(y)) throw invalid(`${path}.y`, 'expected a finite number');
  // The foundation stores coordinates as f64, so its canonical writer
  // always emits a float (`1.0`, not `1`). Record that spelling on the
  // parsed position so canonical JSON matches the shared core exactly.
  const position = { x, y };
  Object.defineProperty(position, NUMBER_SPELLING, {
    value: new Map([
      ['x', 'float'],
      ['y', 'float'],
    ]),
    enumerable: false,
    configurable: true,
  });
  return position;
}

function parseNode(value, path) {
  const map = requireObject(value, path);
  rejectUnknown(map, ['id', 'kind', 'params', 'position'], path);
  const id = checkId(requiredString(map, 'id', path), `${path}.id`);
  const kind = requiredString(map, 'kind', path);
  if (kind.trim() === '') throw invalid(`${path}.kind`, 'must not be empty');
  let params = {};
  if (map.params !== undefined && map.params !== null) {
    if (!isPlainObject(map.params)) throw invalid(`${path}.params`, 'expected object');
    params = map.params;
  }
  return { id, kind, params, position: parsePosition(map.position, `${path}.position`) };
}

function parsePortRef(value, path) {
  const map = requireObject(value, path);
  rejectUnknown(map, ['node', 'port'], path);
  const node = checkId(requiredString(map, 'node', path), `${path}.node`);
  const port = checkPortName(requiredString(map, 'port', path), `${path}.port`);
  return { node, port };
}

function parseEdge(value, path) {
  const map = requireObject(value, path);
  rejectUnknown(map, ['id', 'from', 'to'], path);
  const id = checkId(requiredString(map, 'id', path), `${path}.id`);
  if (map.from === undefined) throw invalid(`${path}.from`, 'missing required field');
  if (map.to === undefined) throw invalid(`${path}.to`, 'missing required field');
  return { id, from: parsePortRef(map.from, `${path}.from`), to: parsePortRef(map.to, `${path}.to`) };
}

function parseOutput(value, path) {
  const map = requireObject(value, path);
  rejectUnknown(map, ['name', 'node', 'port'], path);
  const name = requiredString(map, 'name', path);
  const node = checkId(requiredString(map, 'node', path), `${path}.node`);
  const port = checkPortName(requiredString(map, 'port', path), `${path}.port`);
  return { name, node, port };
}

function parseRawInput(value, path) {
  if (value === null || value === undefined) return null;
  const map = requireObject(value, path);
  rejectUnknown(map, ['id', 'name', 'media_type', 'path', 'sha256'], path);
  const id = checkId(requiredString(map, 'id', path), `${path}.id`);
  const name = requiredString(map, 'name', path);
  const mediaType = requiredString(map, 'media_type', path);
  const filePath = optionalString(map, 'path', path);
  const sha256 = optionalString(map, 'sha256', path);
  if (name.trim() === '') throw invalid(`${path}.name`, 'must not be empty');
  if (mediaType.trim() === '' || !mediaType.includes('/')) {
    throw invalid(`${path}.media_type`, 'must be a media type such as text/csv');
  }
  if (filePath !== null && filePath.trim() === '') throw invalid(`${path}.path`, 'must not be empty when set');
  if (sha256 !== null && !/^[0-9a-f]{64}$/.test(sha256)) {
    throw invalid(`${path}.sha256`, 'must be 64 lowercase hexadecimal characters');
  }
  return { id, name, media_type: mediaType, path: filePath, sha256 };
}

function parseMetadata(value, path) {
  if (value === null || value === undefined) return Object.create(null);
  const map = requireObject(value, path);
  // Metadata keys are user-controlled: a null prototype keeps `__proto__`
  // and friends ordinary own properties.
  const metadata = Object.create(null);
  for (const key of Object.keys(map).sort(compareScalars)) {
    if (key === '') throw invalid(path, 'metadata keys must not be empty');
    if (typeof map[key] !== 'string') throw invalid(`${path}.${key}`, 'expected string');
    metadata[key] = map[key];
  }
  return metadata;
}

/** Parse a v1 workflow object without graph validation. */
export function parseWorkflowV1(value) {
  const map = requireObject(value, '$');
  rejectUnknown(
    map,
    ['schema_version', 'id', 'name', 'seed', 'created_at_ms', 'nodes', 'edges', 'outputs', 'raw_input', 'metadata'],
    '$',
  );
  const version = map.schema_version;
  if (!Number.isInteger(version)) throw invalid('$.schema_version', 'expected an integer');
  if (version !== SCHEMA_VERSION) {
    throw new WorkflowError(
      ERROR_CODES.UNSUPPORTED_SCHEMA_VERSION,
      `unsupported schema_version ${version}; this build supports ${SCHEMA_VERSION}`,
      { found: version, supported: SCHEMA_VERSION },
    );
  }
  const id = checkId(requiredString(map, 'id', '$'), '$.id');
  const name = requiredString(map, 'name', '$');
  if (name.trim() === '') throw invalid('$.name', 'must not be empty');
  const nodes = requiredArray(map, 'nodes', '$');
  if (nodes.length > MAX_WORKFLOW_NODES) throw invalid('$.nodes', `exceeds the ${MAX_WORKFLOW_NODES}-node cap`);
  const edges = requiredArray(map, 'edges', '$');
  if (edges.length > MAX_WORKFLOW_EDGES) throw invalid('$.edges', `exceeds the ${MAX_WORKFLOW_EDGES}-edge cap`);
  let outputs = [];
  if (map.outputs !== undefined && map.outputs !== null) {
    if (!Array.isArray(map.outputs)) throw invalid('$.outputs', 'expected array');
    outputs = map.outputs.map((item, index) => parseOutput(item, `$.outputs[${index}]`));
  }
  return {
    schema_version: SCHEMA_VERSION,
    id,
    name,
    seed: optionalSeed(map, 'seed', '$'),
    created_at_ms: optionalInteger(map, 'created_at_ms', 0, '$'),
    nodes: nodes.map((node, index) => parseNode(node, `$.nodes[${index}]`)),
    edges: edges.map((edge, index) => parseEdge(edge, `$.edges[${index}]`)),
    outputs,
    raw_input: parseRawInput(map.raw_input, '$.raw_input'),
    metadata: parseMetadata(map.metadata, '$.metadata'),
  };
}

/** Canonical JSON value of a parsed workflow (every field present). */
export function workflowToJson(workflow) {
  return {
    schema_version: SCHEMA_VERSION,
    id: workflow.id,
    name: workflow.name,
    seed: workflow.seed,
    created_at_ms: workflow.created_at_ms,
    nodes: workflow.nodes.map((node) => ({
      id: node.id,
      kind: node.kind,
      params: node.params,
      position: node.position,
    })),
    edges: workflow.edges.map((edge) => ({ id: edge.id, from: edge.from, to: edge.to })),
    outputs: workflow.outputs.map((output) => ({ name: output.name, node: output.node, port: output.port })),
    raw_input: workflow.raw_input,
    metadata: workflow.metadata,
  };
}

/** Canonical compact workflow JSON. */
export function workflowToJsonText(workflow) {
  return canonicalJson(workflowToJson(workflow));
}

/** Canonical pretty workflow JSON (trailing newline). */
export function workflowToJsonPretty(workflow) {
  return canonicalJsonPretty(workflowToJson(workflow));
}

// ---------------------------------------------------------------------------
// Migration
// ---------------------------------------------------------------------------

function migrateV0ToV1(input) {
  const value = structuredClone(input);
  if (!isPlainObject(value)) throw invalid('$', 'expected object');
  value.schema_version = SCHEMA_VERSION;
  if (value.seed === undefined) value.seed = 0;
  if (value.created_at_ms === undefined) value.created_at_ms = 0;
  if (value.outputs === undefined) value.outputs = [];
  if (value.metadata === undefined) value.metadata = {};
  if (value.input !== undefined) {
    if (value.raw_input !== undefined) {
      throw invalid('$', 'legacy v0 has both input and raw_input; refusing to guess which wins');
    }
    value.raw_input = value.input;
    delete value.input;
  }
  if (value.raw_input === undefined) value.raw_input = null;
  if (value.nodes !== undefined) {
    if (!Array.isArray(value.nodes)) throw invalid('$.nodes', 'expected array');
    value.nodes.forEach((node, index) => {
      if (!isPlainObject(node)) throw invalid(`$.nodes[${index}]`, 'expected object');
      if (node.type !== undefined) {
        if (node.kind !== undefined) throw invalid(`$.nodes[${index}]`, 'legacy v0 node has both type and kind');
        node.kind = node.type;
        delete node.type;
      }
      if (node.params === undefined) node.params = {};
      if (node.position === undefined) node.position = null;
    });
  }
  if (value.edges !== undefined) {
    if (!Array.isArray(value.edges)) throw invalid('$.edges', 'expected array');
    value.edges.forEach((edge, index) => {
      if (!isPlainObject(edge)) throw invalid(`$.edges[${index}]`, 'expected object');
      const flat = ['from_node', 'from_port', 'to_node', 'to_port'].some((key) => edge[key] !== undefined);
      if (!flat) return;
      if (edge.from !== undefined || edge.to !== undefined) {
        throw invalid(`$.edges[${index}]`, 'legacy v0 edge mixes flat and nested endpoint fields');
      }
      const endpoint = (node, port, direction) => {
        if (node === undefined) throw invalid(`$.edges[${index}]`, `legacy endpoint missing ${direction} node`);
        if (port === undefined) throw invalid(`$.edges[${index}]`, `legacy endpoint missing ${direction} port`);
        return { node, port };
      };
      edge.from = endpoint(edge.from_node, edge.from_port, 'from');
      edge.to = endpoint(edge.to_node, edge.to_port, 'to');
      delete edge.from_node;
      delete edge.from_port;
      delete edge.to_node;
      delete edge.to_port;
    });
  }
  return value;
}

/** Parse a workflow from text/Buffer/object and migrate it to v1. */
export function migrateWorkflow(input) {
  // The shared foundation owns the workflow document contract: parse,
  // validate field shapes and migrate v0 through the same Rust code the
  // browser/Rust packages use. Custom node kinds are only checked later
  // by the JS registry-aware graph validation.
  if (typeof WebAssembly === 'object') {
    if (input === undefined || input === null) {
      throw new WorkflowError(
        ERROR_CODES.INVALID_SCHEMA,
        '$: expected object',
        { path: '$' },
      );
    }
    let text;
    if (typeof input === 'string') text = input;
    else if (typeof Buffer !== 'undefined' && Buffer.isBuffer(input)) text = decodeUtf8(input);
    else if (input instanceof Uint8Array) text = decodeUtf8(input);
    else text = canonicalJson(stripUndefined(input));
    return parseWorkflowV1(parseJsonText(core.migrateWorkflowText(text)));
  }
  let value = input;
  if (typeof value === 'string') {
    value = parseJsonText(value);
  } else if (typeof Buffer !== 'undefined' && Buffer.isBuffer(value)) {
    value = parseJsonText(decodeUtf8(value));
  } else if (value instanceof Uint8Array) {
    value = parseJsonText(decodeUtf8(value));
  }
  const map = requireObject(value, '$');
  const version = map.schema_version;
  if (version === undefined) {
    throw new WorkflowError(
      ERROR_CODES.UNSUPPORTED_SCHEMA_VERSION,
      `missing schema_version; this build supports ${SCHEMA_VERSION}`,
      { found: null, supported: SCHEMA_VERSION },
    );
  }
  if (!Number.isInteger(version)) throw invalid('$.schema_version', 'expected an integer');
  if (version === SCHEMA_VERSION) return parseWorkflowV1(value);
  if (version < 0 || version > SCHEMA_VERSION) {
    throw new WorkflowError(
      ERROR_CODES.UNSUPPORTED_SCHEMA_VERSION,
      `unsupported schema_version ${version}; this build supports ${SCHEMA_VERSION}`,
      { found: version, supported: SCHEMA_VERSION },
    );
  }
  if (version === 0) return parseWorkflowV1(migrateV0ToV1(value));
  throw new WorkflowError(ERROR_CODES.UNSUPPORTED_MIGRATION, `no migration from ${version} to ${SCHEMA_VERSION}`);
}

// A JS value may carry `key: undefined` (a legacy migration shape or a
// caller spreading optional fields); JSON has no undefined, so drop it
// before handing the document to the foundation.
function stripUndefined(value) {
  if (Array.isArray(value)) return value.map(stripUndefined);
  if (isPlainObject(value)) {
    // Keys come from the caller's document: null prototype so a key such
    // as `__proto__` is copied instead of mutating the result's prototype.
    const output = Object.create(null);
    for (const [key, item] of Object.entries(value)) {
      if (item !== undefined) output[key] = stripUndefined(item);
    }
    return output;
  }
  return value;
}

// ---------------------------------------------------------------------------
// Graph validation
// ---------------------------------------------------------------------------

function nodeMap(workflow) {
  const map = new Map();
  workflow.nodes.forEach((node, index) => {
    if (map.has(node.id)) {
      throw new WorkflowError(ERROR_CODES.DUPLICATE_NODE_ID, `duplicate node id ${node.id}`, {
        path: `$.nodes[${index}].id`,
        id: node.id,
      });
    }
    map.set(node.id, node);
  });
  return map;
}

function hasLoneSurrogate(value) {
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      const next = value.charCodeAt(i + 1);
      if (!(next >= 0xdc00 && next <= 0xdfff)) return true;
      i++;
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      return true;
    }
  }
  return false;
}

function encodeDynamicPortSuffix(value) {
  // Must match runtime/site encoding: encodeURIComponent then percent-encode !'()*~
  const s = String(value);
  if (hasLoneSurrogate(s)) return '__invalid_lone_surrogate__';
  return encodeURIComponent(s).replace(/[!'()*~]/g, (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`);
}

function isValidEncodedPortSegment(segment) {
  if (typeof segment !== 'string' || segment.length === 0) return false;
  for (let i = 0; i < segment.length; i++) {
    const ch = segment[i];
    if (ch === '%') {
      if (i + 2 >= segment.length) return false;
      const a = segment[i + 1];
      const b = segment[i + 2];
      if (!/[0-9A-Fa-f]/.test(a) || !/[0-9A-Fa-f]/.test(b)) return false;
      i += 2;
      continue;
    }
    if (!/[A-Za-z0-9_.-]/.test(ch)) return false;
  }
  try {
    const decoded = decodeURIComponent(segment);
    if (hasLoneSurrogate(decoded)) return false;
  } catch {
    return false;
  }
  return true;
}

function percentEncodeLabelPart(text) {
  let out = '';
  const bytes = new TextEncoder().encode(String(text));
  for (const byte of bytes) {
    const ch = String.fromCharCode(byte);
    if (/[A-Za-z0-9_.~-]/.test(ch)) out += ch;
    else out += `%${byte.toString(16).toUpperCase().padStart(2, '0')}`;
  }
  return out;
}

function canonicalSeriesKeyFromLabels(labels) {
  return Object.entries(labels)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([k, v]) => `${percentEncodeLabelPart(k)}=${percentEncodeLabelPart(v)}`)
    .join('|');
}

function parseCanonicalSeriesKeyString(key) {
  if (!key.includes('=')) return null;
  const out = Object.create(null);
  for (const part of key.split('|')) {
    const idx = part.indexOf('=');
    if (idx <= 0) return null;
    const rawK = part.slice(0, idx);
    const rawV = part.slice(idx + 1);
    try {
      out[decodeURIComponent(rawK)] = decodeURIComponent(rawV);
    } catch {
      out[rawK] = rawV;
    }
  }
  return out;
}

function canonicalizeSelectedGroupKey(entry, keyColumns) {
  const parsed = parseCanonicalSeriesKeyString(entry);
  if (parsed) {
    try { return canonicalSeriesKeyText(parsed); } catch { return canonicalSeriesKeyFromLabels(parsed); }
  }
  if (keyColumns.length === 1) {
    try { return canonicalSeriesKeyText({ [keyColumns[0]]: entry }); } catch { return canonicalSeriesKeyFromLabels({ [keyColumns[0]]: entry }); }
  }
  return null;
}

function isDynamicPortActiveForParams(manifest, direction, portName, params) {
  if (new TextEncoder().encode(String(portName)).length > 256) return undefined;
  const specs = direction === 'input' ? manifest.dynamicInputs : manifest.dynamicOutputs;
  if (!Array.isArray(specs) || specs.length === 0) return undefined;
  for (const spec of specs) {
    if (!spec || typeof spec.prefix !== 'string') continue;
    if (!portName.startsWith(spec.prefix) || portName.length <= spec.prefix.length) continue;
    const suffix = portName.slice(spec.prefix.length);

    if (manifest.name === 'transform.split_columns' && spec.prefix === 'out:col:') {
      if (!isValidEncodedPortSegment(suffix)) return undefined;
      const cols = Array.isArray(params?.valueColumns) ? params.valueColumns : [];
      // Empty/unspecified selection means runtime emits all columns; cannot prove invalid from params alone.
      if (cols.length === 0) {
        return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
      }
      const ok = cols.some((c) => typeof c === 'string' && encodeDynamicPortSuffix(c) === suffix);
      if (!ok) return undefined;
      return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
    }

    if (manifest.name === 'transform.group_by_key' && spec.prefix === 'out:series:') {
      if (!isValidEncodedPortSegment(suffix)) return undefined;
      const selected = params?.selectedKeys;
      if (selected === 'all' || selected === undefined) {
        return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
      }
      if (Array.isArray(selected)) {
        const keyColumns = Array.isArray(params?.keyColumns) && params.keyColumns.length > 0
          ? params.keyColumns.filter((v) => typeof v === 'string')
          : ['series_id'];
        let hasUnresolvableRaw = false;
        const ok = selected.some((k) => {
          if (typeof k !== 'string') return false;
          const canonical = canonicalizeSelectedGroupKey(k, keyColumns);
          if (canonical !== null && encodeDynamicPortSuffix(canonical) === suffix) return true;
          if (canonical === null && !k.includes('=') && keyColumns.length > 1) {
            // Raw value for multi-key grouping can only be resolved at runtime against actual data.
            hasUnresolvableRaw = true;
            return false;
          }
          return encodeDynamicPortSuffix(k) === suffix;
        });
        if (!ok && hasUnresolvableRaw) {
          // Cannot prove invalid from params alone.
          return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
        }
        if (!ok) return undefined;
        return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
      }
      return undefined;
    }

    if (manifest.name === 'transform.temporal_split' && spec.prefix === 'fold_') {
      const mode = typeof params?.mode === 'string' ? params.mode : 'fraction';
      if (mode !== 'kfold' && mode !== 'rolling') return undefined;
      const m = /^(0|[1-9]\d*)_(train|test)$/.exec(suffix);
      if (!m) return undefined;
      const idx = Number(m[1]);
      const foldsRaw = params?.folds;
      const folds = typeof foldsRaw === 'number' && Number.isInteger(foldsRaw) ? foldsRaw : (typeof foldsRaw === 'bigint' ? Number(foldsRaw) : 5);
      if (!Number.isFinite(folds) || folds <= 0 || folds > 200 || idx < 0 || idx >= folds) return undefined;
      return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
    }

    if (manifest.name === 'transform.merge' && spec.prefix === 'in_') {
      if (!/^(0|[1-9]\d*)$/.test(suffix)) return undefined;
      return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
    }

    // Generic fallback: syntactic prefix match.
    return { name: portName, type: spec.type, optional: Boolean(spec.optional), description: spec.description };
  }
  return undefined;
}

function findPort(manifest, direction, port, params) {
  const ports = direction === 'input' ? (manifest?.inputs ?? []) : (manifest?.outputs ?? []);
  const found = ports.find((item) => item.name === port);
  if (found) return found;
  // For dynamic ports, prefer param-aware validation when params are provided.
  if (params && typeof params === 'object') {
    const active = isDynamicPortActiveForParams(manifest, direction, port, params);
    if (active) return active;
    // If it looks like a dynamic port syntactically but is not active for params, reject.
    // But only reject when the name matches a known dynamic prefix for this manifest; otherwise fall through.
    const dynamic = direction === 'input' ? manifest?.dynamicInputs : manifest?.dynamicOutputs;
    if (Array.isArray(dynamic) && dynamic.some((spec) => spec && typeof spec.prefix === 'string' && port.startsWith(spec.prefix) && port.length > spec.prefix.length)) {
      // Could be syntactically invalid OR stale. resolvePortSpec gives the syntax check.
      return undefined;
    }
  }
  return resolvePortSpec(manifest, direction, port);
}

/** Validate one connection, without requiring the edge to exist yet. */
export function validateConnection(workflow, from, to) {
  return validateConnectionIn(nodeMap(workflow), from, to);
}

// Shared by the public single-connection check and graph validation:
// the graph path builds the node map once instead of once per edge.
function validateConnectionIn(nodes, from, to) {
  const fromNode = nodes.get(from.node);
  if (!fromNode) throw new WorkflowError(ERROR_CODES.DANGLING_EDGE, `unknown source node ${from.node}`, { nodeId: from.node });
  const toNode = nodes.get(to.node);
  if (!toNode) throw new WorkflowError(ERROR_CODES.DANGLING_EDGE, `unknown target node ${to.node}`, { nodeId: to.node });
  const fromManifest = getNodeManifest(fromNode.kind);
  if (!fromManifest) throw new WorkflowError(ERROR_CODES.UNKNOWN_NODE_TYPE, `unknown node type ${fromNode.kind}`);
  const toManifest = getNodeManifest(toNode.kind);
  if (!toManifest) throw new WorkflowError(ERROR_CODES.UNKNOWN_NODE_TYPE, `unknown node type ${toNode.kind}`);
  const output = findPort(fromManifest, 'output', from.port, fromNode.params ?? {});
  if (!output) {
    throw new WorkflowError(ERROR_CODES.UNKNOWN_PORT, `node ${from.node} has no output port ${from.port}`, {
      nodeId: from.node,
      port: from.port,
      direction: 'output',
    });
  }
  const input = findPort(toManifest, 'input', to.port, toNode.params ?? {});
  if (!input) {
    throw new WorkflowError(ERROR_CODES.UNKNOWN_PORT, `node ${to.node} has no input port ${to.port}`, {
      nodeId: to.node,
      port: to.port,
      direction: 'input',
    });
  }
  if (!portTypeAccepts(input.type, output.type)) {
    throw new WorkflowError(
      ERROR_CODES.PORT_TYPE_MISMATCH,
      `cannot connect ${output.type} output ${from.node}:${from.port} to ${input.type} input ${to.node}:${to.port}`,
      { from: `${from.node}:${from.port}`, to: `${to.node}:${to.port}` },
    );
  }
  return { input, output };
}

/** Validate the workflow against the current node registry. */
export function validateWorkflowGraph(workflow) {
  if (workflow.schema_version !== SCHEMA_VERSION) {
    throw new WorkflowError(ERROR_CODES.UNSUPPORTED_SCHEMA_VERSION, `unsupported schema_version ${workflow.schema_version}`);
  }
  checkId(workflow.id, '$.id');
  if (String(workflow.name).trim() === '') throw invalid('$.name', 'must not be empty');
  if (workflow.nodes.length > MAX_WORKFLOW_NODES) throw invalid('$.nodes', 'exceeds the node cap');
  if (workflow.edges.length > MAX_WORKFLOW_EDGES) throw invalid('$.edges', 'exceeds the edge cap');
  for (const [key, value] of Object.entries(workflow.metadata ?? {})) {
    if (key === '') throw invalid('$.metadata', 'keys must not be empty');
    if (String(value).includes('\u0000')) throw invalid(`$.metadata.${key}`, 'metadata values must not contain NUL');
  }
  if (workflow.raw_input) parseRawInput(workflow.raw_input, '$.raw_input');
  const nodes = nodeMap(workflow);
  for (const node of workflow.nodes) {
    const manifest = getNodeManifest(node.kind);
    if (!manifest) {
      throw new WorkflowError(ERROR_CODES.UNKNOWN_NODE_TYPE, `unknown node type ${node.kind}`, {
        nodeId: node.id,
        kind: node.kind,
      });
    }
    effectiveParams(manifest, node.params, node.id);
  }
  const edgeIds = new Set();
  const connections = new Set();
  const occupiedInputs = new Map();
  for (const edge of workflow.edges) {
    if (edgeIds.has(edge.id)) {
      throw new WorkflowError(ERROR_CODES.DUPLICATE_EDGE_ID, `duplicate edge id ${edge.id}`, { id: edge.id });
    }
    edgeIds.add(edge.id);
    validateConnectionIn(nodes, edge.from, edge.to);
    const connection = `${edge.from.node}:${edge.from.port}->${edge.to.node}:${edge.to.port}`;
    if (connections.has(connection)) {
      throw new WorkflowError(ERROR_CODES.DUPLICATE_EDGE, `duplicate edge ${connection}`, { edge: connection });
    }
    connections.add(connection);
    const inputKey = `${edge.to.node}:${edge.to.port}`;
    if (occupiedInputs.has(inputKey)) {
      throw new WorkflowError(ERROR_CODES.DUPLICATE_EDGE, `input ${inputKey} has more than one incoming edge`, {
        edge: connection,
      });
    }
    occupiedInputs.set(inputKey, edge.id);
  }
  const outputNames = new Set();
  for (const output of workflow.outputs) {
    if (String(output.name).trim() === '') throw invalid('$.outputs[].name', 'must not be empty');
    if (outputNames.has(output.name)) throw invalid('$.outputs[].name', `duplicate output name ${output.name}`);
    outputNames.add(output.name);
    const node = nodes.get(output.node);
    if (!node) {
      throw new WorkflowError(ERROR_CODES.DANGLING_EDGE, `output ${output.name} references unknown node ${output.node}`);
    }
    const manifest = getNodeManifest(node.kind);
    if (!manifest) throw new WorkflowError(ERROR_CODES.UNKNOWN_NODE_TYPE, `unknown node type ${node.kind}`);
    if (!findPort(manifest, 'output', output.port, node.params ?? {})) {
      throw new WorkflowError(ERROR_CODES.UNKNOWN_PORT, `node ${node.id} has no output port ${output.port}`, {
        nodeId: node.id,
        port: output.port,
        direction: 'output',
      });
    }
  }
  topologicalOrder(workflow);
  // For workflows made only of curated nodes the shared foundation can
  // validate the document too. JS validation stays authoritative for
  // registry-aware checks and custom node types, but a disagreement here
  // means the two schema implementations drifted.
  if (
    typeof WebAssembly === 'object' &&
    workflow.nodes.every((node) => getNodeManifest(node.kind)?.source?.kind === 'Curated')
  ) {
    core.validateWorkflowText(canonicalJson(workflow));
  }
  return workflow;
}

/**
 * Deterministic topological order, matching the shared foundation's
 * Kahn implementation: among ready nodes the smallest node id runs
 * next (not document order). Node ids compare by Unicode scalar value,
 * the same order as Rust's UTF-8 `String` ordering.
 */
export function topologicalOrder(workflow) {
  const known = new Set(workflow.nodes.map((node) => node.id));
  const indegree = new Map(workflow.nodes.map((node) => [node.id, 0]));
  const outgoing = new Map(workflow.nodes.map((node) => [node.id, []]));
  for (const edge of workflow.edges) {
    if (!known.has(edge.from.node)) {
      throw new WorkflowError(ERROR_CODES.DANGLING_EDGE, `dangling edge source ${edge.from.node}`);
    }
    if (!known.has(edge.to.node)) {
      throw new WorkflowError(ERROR_CODES.DANGLING_EDGE, `dangling edge target ${edge.to.node}`);
    }
    indegree.set(edge.to.node, indegree.get(edge.to.node) + 1);
    outgoing.get(edge.from.node).push(edge.to.node);
  }
  // `ready` stays sorted by node id: a binary-search insert keeps the
  // whole order O((nodes + edges) log nodes) instead of re-sorting on
  // every newly-unblocked node.
  const ready = workflow.nodes
    .filter((node) => indegree.get(node.id) === 0)
    .map((node) => node.id)
    .sort(compareScalars);
  const insertReady = (id) => {
    let low = 0;
    let high = ready.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (compareScalars(ready[middle], id) < 0) low = middle + 1;
      else high = middle;
    }
    ready.splice(low, 0, id);
  };
  const order = [];
  const done = new Set();
  while (ready.length > 0) {
    const id = ready.shift();
    order.push(id);
    done.add(id);
    for (const next of outgoing.get(id)) {
      indegree.set(next, indegree.get(next) - 1);
      if (indegree.get(next) === 0) insertReady(next);
    }
  }
  if (order.length !== workflow.nodes.length) {
    const cycle = findCycle(workflow);
    const pathText = cycle.length > 0 ? cycle.join(' -> ') : 'unknown';
    throw new WorkflowError(ERROR_CODES.CYCLE_DETECTED, `workflow contains a cycle: ${pathText}`, {
      // ValidationError.path is a document path, not the cycle itself;
      // the node path is carried in details.cycle (and the message).
      path: '$',
      cycle,
    });
  }
  return order;
}

/**
 * First cycle as a node-id path (`a -> b -> a`), mirroring the shared
 * foundation's `find_cycle` (DFS over successors sorted by node id).
 * Kahn's leftover set also contains nodes that merely depend on a cycle,
 * so the actual cycle is recomputed here instead of reported wholesale.
 */
function findCycle(workflow) {
  const adjacency = new Map(workflow.nodes.map((node) => [node.id, []]));
  for (const edge of workflow.edges) {
    const successors = adjacency.get(edge.from.node);
    if (!successors || !adjacency.has(edge.to.node)) continue;
    if (!successors.includes(edge.to.node)) successors.push(edge.to.node);
  }
  for (const successors of adjacency.values()) successors.sort(compareScalars);
  const state = new Map([...adjacency.keys()].map((id) => [id, 0]));
  for (const start of [...adjacency.keys()].sort(compareScalars)) {
    if (state.get(start) !== 0) continue;
    const stack = [[start, 0]];
    state.set(start, 1);
    while (stack.length > 0) {
      const depth = stack.length - 1;
      const [node, index] = stack[depth];
      const successors = adjacency.get(node) ?? [];
      if (index < successors.length) {
        const next = successors[index];
        stack[depth][1] += 1;
        const nextState = state.get(next) ?? 0;
        if (nextState === 0) {
          state.set(next, 1);
          stack.push([next, 0]);
        } else if (nextState === 1) {
          const cycleStart = stack.findIndex(([candidate]) => candidate === next);
          const cycle = stack.slice(cycleStart).map(([candidate]) => candidate);
          cycle.push(next);
          return cycle;
        }
      } else {
        state.set(node, 2);
        stack.pop();
      }
    }
  }
  return [];
}

function validationEntry(error) {
  return {
    code: error.code ?? ERROR_CODES.WORKFLOW_INVALID,
    path: error.path ?? error.details?.path ?? '$',
    message: error.message ?? String(error),
  };
}

const FIT_DEPENDENT_KINDS = new Set([
  'transform.normalize',
  'feature.select',
  'clean.impute',
  'transform.impute',
]);

function isTrainPort(port) {
  return port === 'train' || /^fold_\d+_train$/.test(port);
}
function isTestPort(port) {
  return port === 'test' || /^fold_\d+_test$/.test(port);
}

/**
 * Leakage lint: warn/error when fit-dependent nodes consume full/pre-split data
 * or test-split data. Predict internal holdout is exempt.
 * Returns array of {code, nodeId, message, details}.
 */
export function lintWorkflow(workflow) {
  const warnings = [];
  if (!workflow || !Array.isArray(workflow.nodes) || !Array.isArray(workflow.edges)) return warnings;
  const nodes = new Map(workflow.nodes.map((n) => [n.id, n]));
  const edgesByTo = new Map();
  for (const e of workflow.edges) {
    const key = e?.to?.node;
    if (!key) continue;
    if (!edgesByTo.has(key)) edgesByTo.set(key, []);
    edgesByTo.get(key).push(e);
  }
  const hasTemporalSplit = workflow.nodes.some((n) => n && n.kind === 'transform.temporal_split');

  // Nodes that can reach a temporal_split are on the "pre-split" path and are relevant
  // for leakage linting. This avoids false positives for unrelated branches in graphs
  // that merely contain a temporal split somewhere else.
  const edgesByFrom = new Map();
  for (const e of workflow.edges) {
    const key = e?.from?.node;
    if (!key) continue;
    if (!edgesByFrom.has(key)) edgesByFrom.set(key, []);
    edgesByFrom.get(key).push(e);
  }
  const reachesTemporalSplit = new Map();
  function nodeReachesTemporalSplit(nodeId, stack = new Set()) {
    if (reachesTemporalSplit.has(nodeId)) return reachesTemporalSplit.get(nodeId);
    if (stack.has(nodeId)) return false;
    stack.add(nodeId);
    const node = nodes.get(nodeId);
    if (!node) { reachesTemporalSplit.set(nodeId, false); return false; }
    if (node.kind === 'transform.temporal_split') { reachesTemporalSplit.set(nodeId, true); return true; }
    for (const e of (edgesByFrom.get(nodeId) || [])) {
      if (nodeReachesTemporalSplit(e.to?.node, stack)) { reachesTemporalSplit.set(nodeId, true); return true; }
    }
    reachesTemporalSplit.set(nodeId, false);
    return false;
  }
  if (hasTemporalSplit) {
    for (const n of workflow.nodes) nodeReachesTemporalSplit(n?.id);
  }

  // Determine provenance of a (node, port) value: 'train' | 'test' | 'full' | 'unknown'
  const provenanceCache = new Map();
  function provenance(nodeId, port, stack = new Set()) {
    const cacheKey = `${nodeId}\u0000${port}`;
    if (provenanceCache.has(cacheKey)) return provenanceCache.get(cacheKey);
    if (stack.has(cacheKey)) return 'unknown';
    stack.add(cacheKey);
    const node = nodes.get(nodeId);
    if (!node) return 'unknown';
    if (node.kind === 'transform.temporal_split') {
      const p = isTrainPort(port) ? 'train' : (isTestPort(port) ? 'test' : 'unknown');
      provenanceCache.set(cacheKey, p);
      return p;
    }
    // Trace upstream through edges into this node's inputs. If any upstream is test -> test.
    // If all upstream are train -> train. If any full/pre-split source and no split boundary -> full.
    const inEdges = edgesByTo.get(nodeId) || [];
    if (inEdges.length === 0) {
      // Source/input node: only treat as pre-split/full when this source feeds into a temporal split.
      const p = (hasTemporalSplit && nodeReachesTemporalSplit(nodeId)) ? 'full' : 'unknown';
      provenanceCache.set(cacheKey, p);
      return p;
    }
    let sawTrain = false;
    let sawTest = false;
    let sawFull = false;
    let sawUnknown = false;
    for (const e of inEdges) {
      const up = provenance(e.from.node, e.from.port, stack);
      if (up === 'train') sawTrain = true;
      else if (up === 'test') sawTest = true;
      else if (up === 'full') sawFull = true;
      else sawUnknown = true;
    }
    let p = 'unknown';
    if (sawTest) p = 'test';
    else if (sawFull) p = 'full';
    else if (sawTrain && !sawUnknown) p = 'train';
    else if (sawTrain) p = 'train'; // conservative
    else p = (hasTemporalSplit && nodeReachesTemporalSplit(nodeId)) ? 'full' : 'unknown';
    provenanceCache.set(cacheKey, p);
    return p;
  }

  for (const node of workflow.nodes) {
    if (!node || typeof node !== 'object') continue;
    const kind = node.kind;
    const isFitDependent = FIT_DEPENDENT_KINDS.has(kind) || /imput/i.test(String(kind));
    if (!isFitDependent) continue;
    // Predict internal holdout is exempt
    if (kind === 'model.predict' || kind === 'predict' || kind === 'forecast.ar') continue;
    // For normalize, fitOn=train is explicitly safe (no fit leakage)
    if (kind === 'transform.normalize' && (node.params?.fitOn ?? 'full') === 'train') continue;

    const inEdges = edgesByTo.get(node.id) || [];
    // Find the data-bearing input edge(s)
    const dataEdges = inEdges.filter((e) => e?.to?.port === 'data' || e?.to?.port === 'series' || e?.to?.port === 'input');
    const edgesToCheck = dataEdges.length > 0 ? dataEdges : inEdges;
    for (const e of edgesToCheck) {
      const src = nodes.get(e.from.node);
      const srcKind = src?.kind;
      const prov = provenance(e.from.node, e.from.port);
      if (prov === 'test') {
        warnings.push({
          code: 'LEAKAGE_RISK',
          nodeId: node.id,
          message: `${kind} node "${node.id}" consumes test-split data from ${e.from.node}:${e.from.port}; fit/selection must not use test data.`,
          details: { nodeId: node.id, nodeType: kind, sourceNode: e.from.node, sourcePort: e.from.port, provenance: prov },
        });
      } else if (prov === 'full' && hasTemporalSplit) {
        // Full/pre-split data feeds a fit-dependent node while a temporal split exists.
        // This is leakage when the split is meant to separate train/test.
        const isBeforeSplit = !isTrainPort(e.from.port) && srcKind !== 'transform.temporal_split';
        if (isBeforeSplit) {
          warnings.push({
            code: 'LEAKAGE_RISK',
            nodeId: node.id,
            message: `${kind} node "${node.id}" consumes full/pre-split data while a temporal split exists; fit on train split only (or place before split only when intentional).`,
            details: { nodeId: node.id, nodeType: kind, sourceNode: e.from.node, sourcePort: e.from.port, provenance: prov },
          });
        }
      }
    }

    // Special case: normalize with fitOn=full in a split-relevant branch.
    // Warn only when normalize consumes full/pre-split (or ambiguous) data; consuming train-only is safe.
    if (kind === 'transform.normalize' && (node.params?.fitOn ?? 'full') === 'full' && hasTemporalSplit) {
      const provs = edgesToCheck.map((e) => provenance(e.from.node, e.from.port));
      const consumesTrainOnly = provs.length > 0 && provs.every((p) => p === 'train');
      const consumesFullOrUnknown = provs.some((p) => p === 'full' || p === 'unknown');
      const splitRelevant = nodeReachesTemporalSplit(node.id) || provs.some((p) => p === 'train' || p === 'test' || p === 'full');
      const already = warnings.some((w) => w.nodeId === node.id);
      if (splitRelevant && !already && !consumesTrainOnly && consumesFullOrUnknown) {
        warnings.push({
          code: 'LEAKAGE_RISK',
          nodeId: node.id,
          message: `transform.normalize node "${node.id}" uses fitOn=full in a workflow with temporal_split; prefer fitOn=train to avoid leakage.`,
          details: { nodeId: node.id, nodeType: kind, fitOn: 'full' },
        });
      }
    }
  }
  return warnings;
}

/**
 * Validate any workflow-shaped value without throwing.
 *
 * @returns {{valid:boolean, errors:Array<{code:string,path:string,message:string}>, warnings?:Array<object>, workflow?:object}}
 */
export function validateWorkflow(workflow) {
  try {
    const parsed = migrateWorkflow(workflow);
    validateWorkflowGraph(parsed);
    const warnings = lintWorkflow(parsed);
    return { valid: true, errors: [], warnings, workflow: parsed };
  } catch (error) {
    return { valid: false, errors: [validationEntry(error)], workflow: undefined };
  }
}

/** Parse, migrate and validate, throwing on the first error. */
export function loadWorkflow(input) {
  const workflow = migrateWorkflow(input);
  validateWorkflowGraph(workflow);
  return workflow;
}

export { getRegistry };
