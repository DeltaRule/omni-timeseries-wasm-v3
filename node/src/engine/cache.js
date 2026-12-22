// Versioned outputs, the cache-key formula, and the session cache.
//
// Cache keys are
// sha256(`${engineVersion}:${nodeType}@${typeVersion}:${canonicalJson(params)}:${inputPorts.map(p => p.upstreamNodeId + ':' + p.upstreamPortId + ':' + p.upstreamOutputVersionId).sort().join(',')}`)
//
// The cache is session-only and in memory: a reload constructs a new
// SessionCache and a new VersionStore, so no output survives a reload.

import { canonicalJson } from '../json.js';
import { sha256Hex } from './sha256.js';

/** Monotonic output version, rendered `v<n>`. */
export class OutputVersion {
  constructor(value) {
    this.value = BigInt(value);
  }

  get() {
    return this.value;
  }

  toString() {
    return `v${this.value}`;
  }
}

/** Session-scoped monotonic version counters, one per node/port. */
export class VersionStore {
  constructor() {
    this.counters = new Map();
  }

  next(nodeId, portId) {
    const key = `${nodeId}\u0000${portId}`;
    const value = (this.counters.get(key) ?? 0n) + 1n;
    this.counters.set(key, value);
    return new OutputVersion(value);
  }

  peek(nodeId, portId) {
    const value = this.counters.get(`${nodeId}\u0000${portId}`);
    return value === undefined ? undefined : new OutputVersion(value);
  }

  observe(nodeId, portId, version) {
    const key = `${nodeId}\u0000${portId}`;
    const current = this.counters.get(key) ?? 0n;
    const next = version.get() > current ? version.get() : current;
    this.counters.set(key, next);
    return new OutputVersion(next);
  }

  get size() {
    return this.counters.size;
  }
}

/** One upstream output consumed by a node, in cache-key form. */
export function inputPortRef(upstreamNodeId, upstreamPortId, upstreamOutputVersionId) {
  return { upstreamNodeId, upstreamPortId, upstreamOutputVersionId };
}

function portCanonical(port) {
  return `${port.upstreamNodeId}:${port.upstreamPortId}:${port.upstreamOutputVersionId}`;
}

/** Compute the versioned cache key for one node invocation. */
export function cacheKey(engineVersion, nodeType, typeVersion, params, inputPorts = []) {
  const ports = inputPorts.map(portCanonical).sort();
  const material = `${engineVersion}:${nodeType}@${typeVersion}:${canonicalJson(params)}:${ports.join(',')}`;
  return sha256Hex(material);
}

/** In-memory, session-only output cache. */
export class SessionCache {
  constructor() {
    this.entries = new Map();
    this.hits = 0;
    this.misses = 0;
  }

  lookup(key) {
    const entry = this.entries.get(key);
    if (entry === undefined) {
      this.misses += 1;
      return undefined;
    }
    if (entry.cacheKey !== key) {
      this.entries.delete(key);
      throw new Error(`cache entry stored under ${key} declares key ${entry.cacheKey}`);
    }
    this.hits += 1;
    return entry;
  }

  store(entry) {
    if (!entry.cacheKey) throw new Error('cache key must not be empty');
    this.entries.set(entry.cacheKey, entry);
  }

  invalidate(key) {
    const entry = this.entries.get(key);
    this.entries.delete(key);
    return entry;
  }

  clear() {
    this.entries.clear();
  }

  get size() {
    return this.entries.size;
  }

  stats() {
    return { hits: this.hits, misses: this.misses, entries: this.entries.size };
  }
}
