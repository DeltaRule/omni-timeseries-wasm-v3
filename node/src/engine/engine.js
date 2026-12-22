// Graph engine: deterministic topological scheduling over node executors
// and a pluggable worker adapter. The shared core is platform-neutral;
// worker_threads is only chosen in Node.
//
// Determinism rules:
// * nodes run in deterministic topological order (document order on ties);
// * ids, seeds, cache keys and output versions are pure functions of the
//   workflow and its inputs;
// * inputs are cached per session by the documented cache-key formula,
//   never by wall-clock time.

import '../nodes/builtin.js';
import { canonicalClone, canonicalJson } from '../json.js';
import { loadWorkflow, topologicalOrder } from '../schema.js';
import { effectiveParams, getExecutor, getNodeManifest } from '../registry.js';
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
  'WORKER_FAILED',
]);

function publicErrorCode(code) {
  if (code === 'WORKER_CRASHED' || code === 'WORKER_CANCELLED') return 'WORKER_FAILED';
  if (code !== undefined && PASSTHROUGH_CODES.has(code)) return code;
  return 'NODE_EXECUTION_FAILED';
}

function versionFromText(text) {
  const match = /^v(\d+)$/.exec(String(text));
  return new OutputVersion(match ? BigInt(match[1]) : 0n);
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
    const seedFingerprint = String(workflow.seed);
    if (this.seedFingerprint !== undefined && this.seedFingerprint !== seedFingerprint) {
      this.cache.clear();
    }
    this.seedFingerprint = seedFingerprint;
    this.log('info', 'run_start', { workflowId: workflow.id, workflowName: workflow.name, backend });
    let pool = null;
    if (backend === 'worker_threads') {
      // Dynamic import keeps node:worker_threads out of the browser
      // bundle: the shared core itself has no Node dependency.
      const { NodeWorkerPool } = await import('./worker-pool.js');
      pool = new NodeWorkerPool({ size: this.settings.max_workers });
    }
    const incoming = new Map(workflow.nodes.map((node) => [node.id, []]));
    for (const edge of workflow.edges) incoming.get(edge.to.node).push(edge);
    // Id-keyed maps are null-prototype: ids such as `__proto__` are
    // legal in the schema and must stay ordinary keys.
    const outputs = Object.create(null);
    const outputVersions = Object.create(null);
    const portTypes = Object.create(null);
    const errors = [];
    const timings = [];
    const sinks = [];
    const order = topologicalOrder(workflow);
    // Worker context is a complete NodeExecutionContext: the full
    // workflow document plus every cloneable engine setting (callbacks,
    // clocks and abort signals stay on the host side).
    const workerSettings = publicSettings(this.settings);
    let status = 'ok';
    try {
      for (const nodeId of order) {
        if (this.signal?.aborted) {
          const error = { code: publicErrorCode('WORKER_CANCELLED'), nodeId, message: 'run cancelled' };
          errors.push(error);
          status = 'error';
          this.log('warn', 'node_cancelled', { nodeId });
          break;
        }
        const node = workflow.nodes.find((item) => item.id === nodeId);
        const manifest = getNodeManifest(node.kind);
        const params = effectiveParams(manifest, node.params, node.id);
        const nodeInputs = Object.create(null);
        const refs = [];
        for (const edge of incoming.get(nodeId)) {
          const upstream = outputs[edge.from.node]?.[edge.from.port];
          if (upstream === undefined) {
            throw new Error(`upstream ${edge.from.node}:${edge.from.port} produced no value for ${nodeId}:${edge.to.port}`);
          }
          nodeInputs[edge.to.port] = upstream;
          const version = this.versions.peek(edge.from.node, edge.from.port) ?? new OutputVersion(0n);
          refs.push(inputPortRef(edge.from.node, edge.from.port, version.toString()));
        }
        for (const port of manifest.inputs) {
          if (!port.optional && !(port.name in nodeInputs)) {
            throw new Error(`node ${node.id} is missing required input ${port.name}`);
          }
        }
        const typeVersion = manifest.version ?? 1;
        // Deterministic node seed from the workflow seed and the
        // documented label path [node id, node type, type version].
        const nodeSeed = deriveSeed(workflow.seed, [node.id, node.kind, String(typeVersion)]);
        const key = cacheKey(ENGINE_VERSION, node.kind, typeVersion, params, refs);
        // Inputs are never cached (they own the run's input values) and
        // Outputs are side-effecting sinks: a cache hit would skip the
        // executor and silently drop sink() on a second run.
        const cacheable = manifest.category !== 'Input' && manifest.category !== 'Output';
        const cached = cacheable ? this.cache.lookup(key) : undefined;
        if (cached) {
          outputs[node.id] = cached.outputs;
          outputVersions[node.id] = {};
          for (const [port, text] of Object.entries(cached.outputVersions)) {
            const version = this.versions.observe(node.id, port, versionFromText(text));
            outputVersions[node.id][port] = version.toString();
            portTypes[`${node.id}:${port}`] = manifest.outputs.find((item) => item.name === port)?.type;
          }
          this.log('debug', 'cache_hit', { nodeId: node.id, nodeType: node.kind, cacheKey: key });
          continue;
        }
        const executor = getExecutor(node.kind, typeVersion);
        if (!executor) {
          throw new Error(`no executor registered for ${node.kind}@${typeVersion}`);
        }
        const started = this.clock();
        this.log('info', 'node_start', { nodeId: node.id, nodeType: node.kind });
        const context = {
          node,
          params,
          inputs: nodeInputs,
          inputValues: inputs,
          workflow,
          settings: this.settings,
          seed: nodeSeed,
          sink: (value) => sinks.push({ nodeId: node.id, nodeType: node.kind, value }),
        };
        let result;
        try {
          const useWorker = pool !== null && manifest.source?.kind === 'Curated' && !['Input', 'Output'].includes(manifest.category);
          if (useWorker) {
            this.log('debug', 'worker_dispatch', { nodeId: node.id, nodeType: node.kind });
            result = await pool.run({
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
          } else {
            result = await executor(context);
          }
        } catch (error) {
          const code = publicErrorCode(error?.code);
          const message = error?.message ?? String(error);
          errors.push({ code, nodeId: node.id, nodeType: node.kind, message, details: error?.details });
          this.log('error', 'node_error', { nodeId: node.id, nodeType: node.kind, code, message });
          timings.push({
            nodeId: node.id,
            nodeType: node.kind,
            startedAtMs: started,
            finishedAtMs: this.clock(),
            durationMs: Math.max(0, this.clock() - started),
            status: 'error',
          });
          status = 'error';
          break;
        }
        const finished = this.clock();
        result = result ?? {};
        for (const port of Object.keys(result)) {
          if (!manifest.outputs.some((item) => item.name === port)) {
            errors.push({ code: 'NODE_EXECUTION_FAILED', nodeId: node.id, nodeType: node.kind, message: `executor produced unknown output port ${port}` });
            status = 'error';
            break;
          }
        }
        if (status === 'error') break;
        outputs[node.id] = result;
        outputVersions[node.id] = {};
        const cachedVersions = {};
        for (const port of Object.keys(result)) {
          const version = this.outputVersionFor(manifest, node, port, result[port]);
          outputVersions[node.id][port] = version.toString();
          cachedVersions[port] = version.toString();
          portTypes[`${node.id}:${port}`] = manifest.outputs.find((item) => item.name === port)?.type;
        }
        if (cacheable) {
          this.cache.store({
            cacheKey: key,
            nodeId: node.id,
            nodeType: node.kind,
            typeVersion,
            outputs: canonicalClone(result),
            outputVersions: cachedVersions,
          });
        }
        timings.push({
          nodeId: node.id,
          nodeType: node.kind,
          startedAtMs: started,
          finishedAtMs: finished,
          durationMs: Math.max(0, finished - started),
          status: 'ok',
        });
        this.log('info', 'node_complete', { nodeId: node.id, nodeType: node.kind });
      }
    } catch (error) {
      const code = publicErrorCode(error?.code);
      errors.push({ code, message: error?.message ?? String(error), details: error?.details });
      this.log('error', 'run_error', { code, message: error?.message ?? String(error) });
      status = 'error';
    } finally {
      if (pool) await pool.close();
    }
    const ports = [];
    for (const [nodeId, nodeOutputs] of Object.entries(outputs)) {
      for (const [port, value] of Object.entries(nodeOutputs)) {
        ports.push({
          nodeId,
          port,
          value,
          version: outputVersions[nodeId]?.[port] ?? 'v1',
          type: portTypes[`${nodeId}:${port}`],
        });
      }
    }
    this.log(status === 'ok' ? 'info' : 'error', 'run_complete', {
      status,
      outputs: ports.length,
      errors: errors.length,
    });
    return {
      status,
      workflow: { id: workflow.id, name: workflow.name, schema_version: workflow.schema_version },
      outputs,
      outputVersions,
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
