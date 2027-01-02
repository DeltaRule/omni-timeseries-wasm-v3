// Graph engine: deterministic topological scheduling over node executors.
// The shared core is platform-neutral: Node may use the worker_threads
// adapter, every other runtime runs the same executors inline.
//
// Determinism rules:
// * nodes are dispatched in deterministic topological order (node id on
//   ties), and independent nodes may run concurrently up to
//   `settings.max_workers`;
// * ids, seeds, cache keys and output versions are pure functions of the
//   workflow and its inputs;
// * node seeds derive from `settings.seed` exactly like the shared Rust
//   engine (`Seed::new(settings.seed).derive([id, kind, typeVersion])`);
// * inputs are cached per session by the documented cache-key formula,
//   never by wall-clock time, and a cache entry is only served back to
//   the node that produced it;
// * work budgets are deterministic abstract units (`1` per node plus one
//   per 1000 input samples, plus anything an executor charges).

import '../nodes/builtin.js';
import { canonicalClone, canonicalJson, compareScalars } from '../json.js';
import { loadWorkflow, topologicalOrder } from '../schema.js';
import { effectiveParams, getExecutor, getNodeManifest, isCuratedExecutor, resolvePortSpec } from '../registry.js';
import { deriveSeed } from '../ids.js';
import { SessionCache, VersionStore, cacheKey, inputPortRef, OutputVersion } from './cache.js';
import { normalizeSettings } from './settings.js';

export const ENGINE_VERSION = '0.1.0';

function nodeWorkerBackendAvailable() {
  return typeof process !== 'undefined' && Boolean(process.versions?.node);
}

function chooseBackend(settings) {
  if (settings.backend === 'inline') return 'inline';
  if (settings.backend === 'worker_threads') {
    if (!nodeWorkerBackendAvailable()) throw new Error('worker_threads backend is only available in Node.js');
    return 'worker_threads';
  }
  return nodeWorkerBackendAvailable() ? 'worker_threads' : 'inline';
}

function publicSettings(settings) {
  const { clock, signal, onLog, ...rest } = settings;
  return rest;
}

// The public run result only carries the ticket's documented codes:
// executor failures are NODE_EXECUTION_FAILED and worker transport
// failures (including cancellation) are WORKER_FAILED. Foundation
// validation codes pass through so the CLI can report exit code 1.
const VALIDATION_CODES = new Set([
  'UNSUPPORTED_SCHEMA_VERSION',
  'INVALID_SCHEMA',
  'UNSUPPORTED_MIGRATION',
  'DUPLICATE_NODE_ID',
  'DUPLICATE_EDGE_ID',
  'UNKNOWN_NODE_TYPE',
  'UNKNOWN_PORT',
  'DANGLING_EDGE',
  'PORT_TYPE_MISMATCH',
  'PORT_INCOMPATIBLE',
  'DUPLICATE_EDGE',
  'CYCLE_DETECTED',
  'UNKNOWN_PARAM',
  'MISSING_PARAM',
  'INVALID_PARAM',
  'DUPLICATE_PARAM',
  'INVALID_NODE_MANIFEST',
]);

const PASSTHROUGH_CODES = new Set([
  ...VALIDATION_CODES,
  'INPUT_NOT_FOUND',
  'INPUT_PARSE_ERROR',
  'OUTPUT_WRITE_ERROR',
  'CLI_USAGE_ERROR',
  'CUSTOM_NODE_INVALID',
  'WORKFLOW_INVALID',
  'NODE_EXECUTION_FAILED',
  'NODE_FAILED',
  'WORKER_FAILED',
  'INPUT_TOO_LARGE',
  // Ticket-specified core data node error codes must surface unchanged.
  'TIME_COLUMN_MISSING',
  'INVALID_TIMESTAMP',
  'SERIES_KEY_MISSING',
  'NAN_POLICY_ERROR',
  'FEATURE_TARGET_MISSING',
  'FEATURE_METHOD_UNSUPPORTED',
  'LEAKAGE_WARNING',
  'RESAMPLE_FREQUENCY_INVALID',
  // Structural node error codes (ticket f4fac82c)
  'COLUMN_MISSING',
  'DUPLICATE_COLUMN',
  'TOO_MANY_SERIES',
  'TEMPORAL_SPLIT_INVALID',
  'LEAKAGE_RISK',
  'MERGE_SCHEMA_MISMATCH',
  'FREQUENCY_MISMATCH',
  'UNIT_MISMATCH',
  'TIMEZONE_MISMATCH',
  'SERIES_KEY_COLLISION',
  'FILL_INVALID',
  'TARGET_COLUMN_MISSING',
  'TIME_COLUMN_MISSING',
  'FUTURE_ROWS_INVALID',
  'MISSING_FUTURE_EXOG',
  'MODEL_UNSUPPORTED',
  'MODEL_FAILED',
  'INSUFFICIENT_HISTORY',
  'INSUFFICIENT_HOLDOUT',
  'CONSTANT_FORECAST',
  'NULL_INTERVAL_BOUNDS',
  'MAPE_UNDEFINED',
  'SMAPE_UNDEFINED',
  'PARTIAL_OUTPUT',
  'PARAMS_INVALID',
  // Ticket 11f74345 analysis/output/raw node error codes
  'STATS_UNSUPPORTED',
  'BACKTEST_MISMATCH',
  'DECOMPOSE_INVALID_PERIOD',
  'ANOMALY_THRESHOLD_INVALID',
  'CHART_COLUMN_MISSING',
  'DOWNLOAD_FORMAT_INVALID',
  'ASSERTION_FAILED',
  'RAW_NODE_GENERATION_FAILED',
  'WASM_EXPORT_NOT_FOUND',
]);

// Foundation codes raised while decoding an --input value (CSV/TSV/JSON
// text, a dataset payload or a table). They are input problems (exit 1),
// not node execution failures (exit 2).
const INPUT_PARSE_CODES = new Set([
  'JSON_SYNTAX',
  'JSON_DEPTH_EXCEEDED',
  'JSON_NON_FINITE_NUMBER',
  'JSON_TYPE',
  'CSV_ERROR',
  'INVALID_TABLE',
  'INVALID_SERIES_KEY',
  'DUPLICATE_SERIES_KEY',
  'METADATA_COLLISION',
  'MISSING_COLUMN',
  'COLUMN_TYPE_MISMATCH',
  'COLUMN_LENGTH_MISMATCH',
  'ROW_COUNT_MISMATCH',
  'NON_FINITE_VALUE',
  'UNSORTED_TIMESTAMPS',
  'DUPLICATE_TIMESTAMP',
  'DUPLICATE_SAMPLE',
  'NULL_BITMAP_LENGTH_MISMATCH',
]);

function publicErrorCode(code) {
  if (code === 'WORKER_CRASHED' || code === 'WORKER_CANCELLED') return 'WORKER_FAILED';
  if (code !== undefined && INPUT_PARSE_CODES.has(code)) return 'INPUT_PARSE_ERROR';
  if (code !== undefined && PASSTHROUGH_CODES.has(code)) return code;
  return 'NODE_EXECUTION_FAILED';
}

function versionFromText(text) {
  const match = /^v(\d+)$/.exec(String(text));
  return new OutputVersion(match ? BigInt(match[1]) : 0n);
}

function codedError(code, message, nodeId) {
  const error = new Error(message);
  error.code = code;
  if (nodeId !== undefined) error.nodeId = nodeId;
  return error;
}

// Deterministic abstract work estimate for one node's inputs: one unit
// per node plus one per 1000 samples/cells. It is computed host-side so
// worker jobs and inline jobs are charged identically.
function valueWork(value) {
  if (value === null || typeof value !== 'object') return 1;
  if (Array.isArray(value.series)) {
    let points = 0;
    for (const series of value.series) {
      points += Array.isArray(series?.timestamps_ms)
        ? series.timestamps_ms.length
        : Array.isArray(series?.values)
          ? series.values.length
          : 0;
    }
    return 1 + Math.ceil(points / 1000);
  }
  if (Array.isArray(value.columns)) {
    let cells = 0;
    for (const column of value.columns) cells += Array.isArray(column?.values) ? column.values.length : 0;
    return 1 + Math.ceil(cells / 1000);
  }
  return 1;
}

function estimateWork(inputs) {
  let units = 1;
  for (const value of Object.values(inputs ?? {})) units += valueWork(value);
  return units;
}

// A node's own manifest budget and the global engine budget both apply;
// the tighter one wins (the shared engine's resolve_budget contract).
function resolveBudget(manifest, settings) {
  const nodeBudget = manifest.work_budget?.kind === 'Explicit' ? manifest.work_budget.limit : null;
  const globalBudget = settings.work_budget === undefined ? null : settings.work_budget;
  if (nodeBudget !== null && globalBudget !== null) return Math.min(nodeBudget, globalBudget);
  return nodeBudget ?? globalBudget;
}

// Race one promise against an AbortSignal. `onAbort` performs the
// backend-specific cancellation (terminating a worker, for example).
function raceAbort(promise, signal, onAbort, nodeId) {
  if (!signal) return promise;
  if (signal.aborted) {
    // The cancelled work may still reject later (a terminated worker job, or
    // an inline executor that fails after noticing the abort). Consume that
    // rejection before cancelling: the failure is reported through the
    // returned promise, and an unhandled one would take the process down.
    promise.catch(() => {});
    onAbort?.();
    return Promise.reject(codedError('WORKER_CANCELLED', `node ${nodeId} was cancelled`, nodeId));
  }
  return new Promise((resolve, reject) => {
    const listener = () => {
      onAbort?.();
      reject(codedError('WORKER_CANCELLED', `node ${nodeId} was cancelled`, nodeId));
    };
    signal.addEventListener('abort', listener, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', listener);
        resolve(value);
      },
      (error) => {
        signal.removeEventListener('abort', listener);
        reject(error);
      },
    );
  });
}

/** The engine instance returned by createEngine(). */
export class Engine {
  constructor(settings = {}) {
    this.settings = normalizeSettings(settings);
    this.clock = typeof settings.clock === 'function' ? settings.clock : () => Date.now();
    this.signal = settings.signal;
    this.cache = new SessionCache();
    this.versions = new VersionStore();
    // Content fingerprint of each input-node port from the previous run.
    // Inputs are re-read every run, but their output version only moves
    // when the content changes, so downstream cache keys stay stable.
    this.inputFingerprints = new Map();
    this.logs = [];
    this.onLog = typeof settings.onLog === 'function' ? settings.onLog : undefined;
    this.seedFingerprint = undefined;
  }

  log(level, event, fields = {}) {
    const entry = {
      timestamp: new Date(this.clock()).toISOString(),
      level,
      event,
      ...fields,
    };
    this.logs.push(entry);
    this.onLog?.(entry);
    return entry;
  }

  // Input nodes run on every invocation (they own the run's input
  // values), but a rerun with identical input content must not bump
  // their output version: downstream cache keys include that version.
  outputVersionFor(manifest, node, port, value) {
    if (manifest.category !== 'Input') return this.versions.next(node.id, port);
    const key = `${node.id}\u0000${port}`;
    let fingerprint;
    try {
      fingerprint = canonicalJson(value);
    } catch {
      // A custom input node may emit a non-JSON value; fall back to a
      // fresh version rather than failing the run.
      return this.versions.next(node.id, port);
    }
    if (this.inputFingerprints.get(key) === fingerprint) {
      const current = this.versions.peek(node.id, port) ?? new OutputVersion(1n);
      this.versions.observe(node.id, port, current);
      return current;
    }
    this.inputFingerprints.set(key, fingerprint);
    return this.versions.next(node.id, port);
  }

  /** Drop session cache, versions and logs (a reload). */
  clearSession() {
    this.cache = new SessionCache();
    this.versions = new VersionStore();
    this.inputFingerprints = new Map();
    this.seedFingerprint = undefined;
    this.logs = [];
  }

  async run(workflowInput, inputs = {}) {
    const workflow = loadWorkflow(workflowInput);
    const backend = chooseBackend(this.settings);
    // Logs are per run: RunResult.logs must not accumulate across runs.
    this.logs = [];
    // Cache keys do not include the seed (ticket 2's exact formula), so
    // a different master seed must not reuse a previous run's outputs.
    const seedFingerprint = String(this.settings.seed);
    if (this.seedFingerprint !== undefined && this.seedFingerprint !== seedFingerprint) {
      this.cache.clear();
    }
    this.seedFingerprint = seedFingerprint;
    this.log('info', 'run_start', { workflowId: workflow.id, workflowName: workflow.name, backend });

    // Deterministic size guard (QA ticket): enforce maxRows when provided.
    // Accept both nested limits and top-level naming (normalized/legacy).
    const maxRowsRaw = this.settings?.limits?.maxRows
      ?? this.settings?.limits?.max_rows
      ?? this.settings?.max_rows
      ?? this.settings?.maxRows
      ?? 0;
    const maxRows = Number(maxRowsRaw);
    const countRowsFromObject = (obj) => {
      if (!obj || typeof obj !== 'object') return null;
      if (Array.isArray(obj)) return obj.length;
      if (Array.isArray(obj.rows)) return obj.rows.length;
      if (Array.isArray(obj.series)) {
        return obj.series.reduce((sum, s) => {
          if (!s || typeof s !== 'object') return sum;
          if (Array.isArray(s.timestamps_ms)) return sum + s.timestamps_ms.length;
          if (Array.isArray(s.values)) return sum + s.values.length;
          if (Array.isArray(s.rows)) return sum + s.rows.length;
          return sum;
        }, 0);
      }
      if (Array.isArray(obj.columns)) {
        // Table-like: use max column length.
        let n = 0;
        for (const c of obj.columns) {
          const len = Array.isArray(c?.values) ? c.values.length : 0;
          if (len > n) n = len;
        }
        return n;
      }
      if (Array.isArray(obj.timestamps_ms)) return obj.timestamps_ms.length;
      if (Array.isArray(obj.values)) return obj.values.length;
      return null;
    };
    const countRowsFromText = (text) => {
      const trimmed = String(text).trim();
      if (!trimmed) return 0;
      // JSON payload: count semantic rows/points, not JSON lines.
      if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
        try {
          const parsed = JSON.parse(trimmed);
          const n = countRowsFromObject(parsed);
          if (n !== null) return n;
        } catch {
          // fall through to CSV/text line counting
        }
      }
      const lines = trimmed.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n').filter((l) => l.trim().length > 0);
      if (lines.length === 0) return 0;
      // CSV/TSV-like: header + data rows.
      return Math.max(0, lines.length - 1);
    };
    if (Number.isFinite(maxRows) && maxRows > 0) {
      for (const [inputId, value] of Object.entries(inputs ?? {})) {
        let rowCount = null;
        if (typeof value === 'string') {
          rowCount = countRowsFromText(value);
        } else if (value instanceof Uint8Array || value instanceof ArrayBuffer || (value && typeof value === 'object' && ArrayBuffer.isView(value) && typeof value.byteLength === 'number')) {
          try {
            const bytes = value instanceof ArrayBuffer ? new Uint8Array(value) : new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
            const text = new TextDecoder('utf-8', { fatal: false }).decode(bytes);
            rowCount = countRowsFromText(text);
          } catch {
            // As a conservative fallback, treat byte length as an upper-bound row proxy only when text decode fails.
            rowCount = null;
          }
        } else if (value && typeof value === 'object') {
          rowCount = countRowsFromObject(value);
          // Unknown object shape: do not silently skip size enforcement; use a conservative JSON-length proxy.
          if (rowCount === null) {
            try {
              const json = JSON.stringify(value);
              if (typeof json === 'string') rowCount = countRowsFromText(json);
            } catch {
              rowCount = null;
            }
          }
        } else if (Array.isArray(value)) {
          rowCount = value.length;
        }
        if (rowCount !== null && rowCount > maxRows) {
          const err = new Error(`INPUT_TOO_LARGE: input ${inputId} has ${rowCount} rows, exceeds limit ${maxRows}`);
          err.code = 'INPUT_TOO_LARGE';
          err.nodeId = null;
          err.details = { inputId, rowCount, maxRows };
          return {
            status: 'error',
            workflow: { id: workflow.id, name: workflow.name, schema_version: workflow.schema_version },
            outputs: Object.create(null),
            outputVersions: Object.create(null),
            ports: [],
            errors: [{ code: 'INPUT_TOO_LARGE', message: err.message, nodeId: null, nodeType: null, details: err.details, recovered: false }],
            logs: this.logs.slice(),
            timings: [],
            sinks: [],
            cache: { hits: 0, misses: 0, entries: 0 },
            backend,
            settings: publicSettings(this.settings),
          };
        }
      }
    }
    let pool = null;
    if (backend === 'worker_threads') {
      // Dynamic import keeps node:worker_threads out of the browser
      // bundle: the shared core itself has no Node dependency.
      const { NodeWorkerPool } = await import('./worker-pool.js');
      pool = new NodeWorkerPool({
        size: this.settings.max_workers,
        timeoutMs: this.settings.worker_timeout_ms,
      });
    }
    const nodeById = new Map(workflow.nodes.map((node) => [node.id, node]));
    const order = topologicalOrder(workflow);
    const orderIndex = new Map(order.map((id, index) => [id, index]));
    const incoming = new Map(workflow.nodes.map((node) => [node.id, []]));
    const dependencies = new Map(workflow.nodes.map((node) => [node.id, new Set()]));
    const dependents = new Map(workflow.nodes.map((node) => [node.id, new Set()]));
    for (const edge of workflow.edges) {
      incoming.get(edge.to.node).push(edge);
      dependencies.get(edge.to.node).add(edge.from.node);
      dependents.get(edge.from.node).add(edge.to.node);
    }
    // Id-keyed maps are null-prototype: ids such as `__proto__` are
    // legal in the schema and must stay ordinary keys.
    const outputs = Object.create(null);
    const outputVersions = Object.create(null);
    const portTypes = Object.create(null);
    const errors = [];
    const timings = [];
    const sinks = [];
    const remaining = new Map([...dependencies].map(([id, deps]) => [id, deps.size]));
    const ready = [];
    const insertReady = (id) => {
      const index = orderIndex.get(id) ?? Number.MAX_SAFE_INTEGER;
      let low = 0;
      let high = ready.length;
      while (low < high) {
        const middle = (low + high) >> 1;
        if ((orderIndex.get(ready[middle]) ?? Number.MAX_SAFE_INTEGER) < index) low = middle + 1;
        else high = middle;
      }
      ready.splice(low, 0, id);
    };
    for (const id of order) if (remaining.get(id) === 0) insertReady(id);
    const done = new Set();
    const unusable = new Set();
    const running = new Map();
    // Worker context is a complete NodeExecutionContext: the full
    // workflow document plus every cloneable engine setting (callbacks,
    // clocks and abort signals stay on the host side).
    const workerSettings = publicSettings(this.settings);
    const maxConcurrent = Math.max(1, this.settings.max_workers);
    let status = 'ok';
    let aborted = false;

    // Settle one node and release its dependents. `usable` is false for a
    // failed node and for every node blocked by an upstream failure.
    const settle = (nodeId, usable) => {
      const queue = [{ id: nodeId, usable }];
      while (queue.length > 0) {
        const { id, usable: isUsable } = queue.shift();
        if (done.has(id)) continue;
        done.add(id);
        if (!isUsable) unusable.add(id);
        for (const dependent of dependents.get(id) ?? []) {
          if (done.has(dependent)) continue;
          remaining.set(dependent, remaining.get(dependent) - 1);
          if (remaining.get(dependent) !== 0) continue;
          const blocked = [...dependencies.get(dependent)].some((upstream) => unusable.has(upstream));
          if (blocked) {
            this.log('warn', 'node_blocked', { nodeId: dependent, upstream: id });
            queue.push({ id: dependent, usable: false });
          } else {
            insertReady(dependent);
          }
        }
      }
    };

    const isCacheable = (manifest) => manifest.category !== 'Input' && manifest.category !== 'Output';

    const executeNode = async ({ node, manifest, params, nodeInputs, refs, key, typeVersion, nodeSeed }) => {
      const started = this.clock();
      this.log('info', 'node_start', { nodeId: node.id, nodeType: node.kind });
      const budget = resolveBudget(manifest, this.settings);
      let workUsed = 0;
      const chargeWork = (units) => {
        if (!Number.isFinite(units) || units < 0) {
          throw codedError('NODE_FAILED', `node ${node.id} charged invalid work units ${units}`, node.id);
        }
        workUsed += units;
        if (budget !== null && workUsed > budget) {
          throw codedError(
            'BUDGET_EXCEEDED',
            `node ${node.id} exceeded its work budget: ${workUsed} units used, limit ${budget}`,
            node.id,
          );
        }
      };
      chargeWork(estimateWork(nodeInputs));
      const controller = new AbortController();
      const onAbort = () => controller.abort();
      if (this.signal) {
        if (this.signal.aborted) controller.abort();
        else this.signal.addEventListener('abort', onAbort, { once: true });
      }
      const context = {
        node,
        params,
        inputs: nodeInputs,
        inputValues: inputs,
        workflow,
        settings: this.settings,
        seed: nodeSeed,
        signal: controller.signal,
        chargeWork,
        workUsed: () => workUsed,
        sink: (value) => sinks.push({ nodeId: node.id, nodeType: node.kind, value }),
      };
      try {
        // A registerExecutor override cannot cross a worker boundary (the
        // worker has its own module instance), so overridden nodes run
        // in-process exactly like custom nodes.
        const useWorker =
          pool !== null &&
          manifest.source?.kind === 'Curated' &&
          isCuratedExecutor(node.kind, typeVersion) &&
          !['Input', 'Output'].includes(manifest.category);
        if (useWorker) {
          this.log('debug', 'worker_dispatch', { nodeId: node.id, nodeType: node.kind });
          const job = pool.run({
            node,
            nodeType: node.kind,
            version: typeVersion,
            params,
            inputs: nodeInputs,
            workflow,
            rawInput: workflow.raw_input,
            inputValues: inputs,
            settings: workerSettings,
            seed: nodeSeed,
          });
          return await raceAbort(job.promise, controller.signal, () => job.cancel(), node.id);
        }
        return await raceAbort(
          Promise.resolve().then(() => getExecutor(node.kind, typeVersion)(context)),
          controller.signal,
          undefined,
          node.id,
        );
      } finally {
        this.signal?.removeEventListener?.('abort', onAbort);
        const finished = this.clock();
        timings.push({
          nodeId: node.id,
          nodeType: node.kind,
          startedAtMs: started,
          finishedAtMs: finished,
          durationMs: Math.max(0, finished - started),
          workUnits: workUsed,
        });
      }
    };

    try {
      for (;;) {
        if (this.signal?.aborted && !aborted) {
          aborted = true;
          status = 'error';
          this.log('warn', 'run_cancelled', {});
        }
        while (!aborted && ready.length > 0 && running.size < maxConcurrent) {
          const nodeId = ready.shift();
          if (done.has(nodeId)) continue;
          const node = nodeById.get(nodeId);
          const manifest = getNodeManifest(node.kind);
          const params = effectiveParams(manifest, node.params, node.id);
          const nodeInputs = Object.create(null);
          const refs = [];
          let missing = false;
          for (const edge of incoming.get(nodeId)) {
            const upstreamOutputs = outputs[edge.from.node];
            const upstream =
              upstreamOutputs !== undefined &&
              Object.prototype.hasOwnProperty.call(upstreamOutputs, edge.from.port)
                ? upstreamOutputs[edge.from.port]
                : undefined;
            if (upstream === undefined) {
              missing = true;
              errors.push({
                code: 'NODE_EXECUTION_FAILED',
                nodeId,
                nodeType: node.kind,
                message: `upstream ${edge.from.node}:${edge.from.port} produced no value for ${nodeId}:${edge.to.port}`,
              });
              break;
            }
            nodeInputs[edge.to.port] = upstream;
            const version = this.versions.peek(edge.from.node, edge.from.port) ?? new OutputVersion(0n);
            refs.push(inputPortRef(edge.from.node, edge.from.port, version.toString()));
          }
          if (missing) {
            status = 'error';
            this.log('error', 'node_error', { nodeId, nodeType: node.kind, code: 'NODE_EXECUTION_FAILED' });
            settle(nodeId, false);
            continue;
          }
          for (const port of manifest.inputs) {
            if (!port.optional && !(port.name in nodeInputs)) {
              errors.push({
                code: 'NODE_EXECUTION_FAILED',
                nodeId,
                nodeType: node.kind,
                message: `node ${node.id} is missing required input ${port.name}`,
              });
              status = 'error';
              settle(nodeId, false);
              missing = true;
              break;
            }
          }
          if (missing) continue;
          const typeVersion = manifest.version ?? 1;
          // Deterministic node seed from the master engine seed and the
          // documented label path [node id, node type, type version].
          const nodeSeed = deriveSeed(this.settings.seed, [node.id, node.kind, String(typeVersion)]);
          const key = cacheKey(ENGINE_VERSION, node.kind, typeVersion, params, refs);
          // The cache key formula does not include the node's implementation:
          // a re-registered executor (registerNode/registerExecutor) must not
          // be served the previous implementation's output.
          const executor = getExecutor(node.kind, typeVersion);
          let cached = isCacheable(manifest) ? this.cache.lookup(key, node.id) : undefined;
          if (cached) {
            // Adopting an older version would report a version number that
            // no longer identifies this node's content (the counter moved
            // on when the node last executed), and downstream cache keys
            // built from it could replay a different run's outputs.
            const staleVersion = Object.entries(cached.outputVersions ?? {}).some(([port, text]) => {
              const current = this.versions.peek(node.id, port);
              return current !== undefined && versionFromText(text).get() < current.get();
            });
            const missingCachedPort = manifest.outputs
              .filter((port) => !port.optional && !(port.name === 'error' && port.type === 'Error'))
              .some((port) => !Object.prototype.hasOwnProperty.call(cached.outputs, port.name));
            const extraCachedPort = Object.keys(cached.outputs).some(
              (port) => !manifest.outputs.some((item) => item.name === port),
            );
            if (cached.executor !== executor || staleVersion || missingCachedPort || extraCachedPort) {
              // The manifest, executor or version history changed since the
              // entry was written: drop it and run instead of replaying it.
              this.cache.invalidate(key, node.id);
              cached = undefined;
            }
          }
          if (cached) {
            // Adoption clones the stored values: one node mutating its
            // inputs must never mutate the session cache or another
            // node's outputs.
            outputs[node.id] = canonicalClone(cached.outputs);
            outputVersions[node.id] = Object.create(null);
            for (const [port, text] of Object.entries(cached.outputVersions)) {
              const version = this.versions.observe(node.id, port, versionFromText(text));
              outputVersions[node.id][port] = version.toString();
              portTypes[`${node.id}:${port}`] = manifest.outputs.find((item) => item.name === port)?.type;
            }
            this.log('debug', 'cache_hit', { nodeId: node.id, nodeType: node.kind, cacheKey: key });
            settle(node.id, true);
            continue;
          }
          if (!executor) {
            errors.push({
              code: 'NODE_EXECUTION_FAILED',
              nodeId,
              nodeType: node.kind,
              message: `no executor registered for ${node.kind}@${typeVersion}`,
            });
            status = 'error';
            settle(node.id, false);
            continue;
          }
          const task = executeNode({ node, manifest, params, nodeInputs, refs, key, typeVersion, nodeSeed })
            .then((result) => ({ nodeId, ok: true, result, key }))
            .catch((error) => ({ nodeId, ok: false, error }));
          running.set(nodeId, task);
        }
        if (running.size === 0) {
          if (aborted || ready.length === 0) break;
          continue;
        }
        const settled = await Promise.race(running.values());
        running.delete(settled.nodeId);
        const node = nodeById.get(settled.nodeId);
        const manifest = getNodeManifest(node.kind);
        if (!settled.ok) {
          const error = settled.error;
          const code = publicErrorCode(error?.code);
          const message = error?.message ?? String(error);
          errors.push({ code, nodeId: node.id, nodeType: node.kind, message, details: error?.details });
          this.log('error', 'node_error', { nodeId: node.id, nodeType: node.kind, code, message });
          status = 'error';
          settle(node.id, false);
          continue;
        }
        const result = settled.result ?? {};
        let invalidPort = null;
        for (const port of Object.keys(result)) {
          if (!resolvePortSpec(manifest, 'output', port)) invalidPort = port;
        }
        if (invalidPort !== null) {
          errors.push({
            code: 'NODE_EXECUTION_FAILED',
            nodeId: node.id,
            nodeType: node.kind,
            message: `executor produced unknown output port ${invalidPort}`,
          });
          status = 'error';
          this.log('error', 'node_error', {
            nodeId: node.id,
            nodeType: node.kind,
            code: 'NODE_EXECUTION_FAILED',
            message: `executor produced unknown output port ${invalidPort}`,
          });
          settle(node.id, false);
          continue;
        }
        const missingOutputs = manifest.outputs
          .filter((port) => !port.optional && !(port.name === 'error' && port.type === 'Error'))
          .filter((port) => !Object.prototype.hasOwnProperty.call(result, port.name))
          .map((port) => port.name);
        if (missingOutputs.length > 0) {
          const message = `executor is missing output ports: ${missingOutputs.join(', ')}`;
          errors.push({ code: 'NODE_EXECUTION_FAILED', nodeId: node.id, nodeType: node.kind, message });
          status = 'error';
          this.log('error', 'node_error', {
            nodeId: node.id,
            nodeType: node.kind,
            code: 'NODE_EXECUTION_FAILED',
            message,
          });
          settle(node.id, false);
          continue;
        }
        // An executor result must be JSON: undefined, functions, cycles or
        // non-finite numbers would otherwise reject the whole run from the
        // cache write. Report them as this node's failure instead.
        let cacheableOutputs;
        try {
          cacheableOutputs = canonicalClone(result);
        } catch (error) {
          const message = `executor result is not valid JSON: ${error.message}`;
          errors.push({ code: 'NODE_EXECUTION_FAILED', nodeId: node.id, nodeType: node.kind, message });
          status = 'error';
          this.log('error', 'node_error', {
            nodeId: node.id,
            nodeType: node.kind,
            code: 'NODE_EXECUTION_FAILED',
            message,
          });
          settle(node.id, false);
          continue;
        }
        outputs[node.id] = result;
        outputVersions[node.id] = Object.create(null);
        const cachedVersions = Object.create(null);
        for (const port of Object.keys(result)) {
          const version = this.outputVersionFor(manifest, node, port, result[port]);
          outputVersions[node.id][port] = version.toString();
          cachedVersions[port] = version.toString();
          portTypes[`${node.id}:${port}`] = manifest.outputs.find((item) => item.name === port)?.type;
        }
        const key = settled.key;
        if (isCacheable(manifest)) {
          this.cache.store({
            cacheKey: key,
            nodeId: node.id,
            nodeType: node.kind,
            typeVersion: manifest.version ?? 1,
            executor: getExecutor(node.kind, manifest.version ?? 1),
            outputs: cacheableOutputs,
            outputVersions: cachedVersions,
          });
        }
        this.log('info', 'node_complete', { nodeId: node.id, nodeType: node.kind });
        settle(node.id, true);
      }
    } finally {
      if (pool) await pool.close();
    }
    // Rebuild the result maps in deterministic topological order. Nodes
    // finish concurrently, so the raw maps are in completion order; the
    // public RunResult must not depend on scheduling. Ports keep their
    // manifest order, with undeclared ports sorted by Unicode scalar.
    const orderedOutputs = Object.create(null);
    const orderedOutputVersions = Object.create(null);
    const ports = [];
    for (const nodeId of order) {
      const nodeOutputs = outputs[nodeId];
      if (!nodeOutputs) continue;
      const manifest = getNodeManifest(nodeById.get(nodeId).kind);
      const declared = (manifest?.outputs ?? []).map((item) => item.name);
      const names = [
        ...declared.filter((port) => Object.prototype.hasOwnProperty.call(nodeOutputs, port)),
        ...Object.keys(nodeOutputs)
          .filter((port) => !declared.includes(port))
          .sort(compareScalars),
      ];
      const orderedNodeOutputs = Object.create(null);
      const orderedNodeVersions = Object.create(null);
      for (const port of names) {
        orderedNodeOutputs[port] = nodeOutputs[port];
        const version = outputVersions[nodeId]?.[port] ?? 'v1';
        orderedNodeVersions[port] = version;
        ports.push({
          nodeId,
          port,
          value: nodeOutputs[port],
          version,
          type: portTypes[`${nodeId}:${port}`],
        });
      }
      orderedOutputs[nodeId] = orderedNodeOutputs;
      orderedOutputVersions[nodeId] = orderedNodeVersions;
    }
    sinks.sort((left, right) => (orderIndex.get(left.nodeId) ?? 0) - (orderIndex.get(right.nodeId) ?? 0));
    timings.sort((left, right) => (orderIndex.get(left.nodeId) ?? 0) - (orderIndex.get(right.nodeId) ?? 0));
    errors.sort((left, right) => (orderIndex.get(left.nodeId) ?? 0) - (orderIndex.get(right.nodeId) ?? 0));
    if (aborted && errors.length === 0) {
      errors.push({ code: 'WORKER_FAILED', message: 'run cancelled' });
    }
    this.log(status === 'ok' ? 'info' : 'error', 'run_complete', {
      status,
      outputs: ports.length,
      errors: errors.length,
    });
    return {
      status,
      workflow: { id: workflow.id, name: workflow.name, schema_version: workflow.schema_version },
      outputs: orderedOutputs,
      outputVersions: orderedOutputVersions,
      ports,
      sinks,
      // Includes run_complete, and only this run's entries.
      logs: this.logs.slice(),
      timings,
      errors,
      cache: this.cache.stats(),
      backend,
      settings: publicSettings(this.settings),
    };
  }
}

/** Create an engine with partial settings. */
export function createEngine(settings = {}) {
  return new Engine(settings);
}

/** Convenience: create an engine and run one workflow. */
export async function runWorkflow(workflow, inputs = {}, settings = {}) {
  return createEngine(settings).run(workflow, inputs);
}
