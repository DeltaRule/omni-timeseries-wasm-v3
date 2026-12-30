// Live workflow runtime: deterministic topological scheduling over the
// documented node states, with per-node cancellation, force-rerun, logs and
// timings. Execution is delegated to a `NodeExecutor`, so the UI can run the
// real WASM-backed executor in the app and a fake one in tests.
//
// State rules (src/workflow/engine/state.rs):
//   unconfigured | ready | queued | running | success | error | blocked | stale
// A successful node keeps its state while its structural fingerprint is
// unchanged; when an upstream parameter or edge changes, the node becomes
// stale (its output is no longer fresh) and is rerun in live mode.

import { missingRequirements } from "./catalog";
import { edgeColor, type EdgeConditions } from "./state";
import { cyclicNodeIds, topologicalOrder } from "./graph";
import type { ManifestLookup } from "./graph";
import type {
  EdgeColor,
  GraphEdge,
  GraphNode,
  NodeManifest,
  NodeState,
  WorkflowGraph,
} from "./types";

export interface NodeRuntimeState {
  state: NodeState;
  durationMs: number | null;
  error: string | null;
  errorCode?: string | null;
  startedAt: number | null;
  finishedAt: number | null;
  runId: number;
}

export type LogLevel = "debug" | "info" | "warn" | "error";

export interface WorkflowLogEntry {
  id: number;
  timestamp: number;
  level: LogLevel;
  event: string;
  message: string;
  nodeId: string | null;
  nodeType: string | null;
  durationMs?: number;
}

export interface ExecutorContext {
  manifest: NodeManifest;
  signal: AbortSignal;
  log: (level: LogLevel, message: string, fields?: Record<string, unknown>) => void;
}

export type NodeExecutor = (
  node: GraphNode,
  inputs: Record<string, unknown>,
  context: ExecutorContext,
) => Promise<Record<string, unknown>>;

export interface WorkflowRuntimeSnapshot {
  version: number;
  nodeStates: Record<string, NodeRuntimeState>;
  edgeColors: Record<string, EdgeColor>;
  /** Last successful output per node, keyed by node id then port name. */
  outputs: Record<string, Record<string, unknown>>;
  logs: WorkflowLogEntry[];
  live: boolean;
  running: boolean;
}

export interface WorkflowRuntimeOptions {
  executor: NodeExecutor;
  manifests: ManifestLookup;
  maxConcurrent?: number;
  now?: () => number;
  maxLogs?: number;
}

const IDLE_STATE: NodeRuntimeState = {
  state: "unconfigured",
  durationMs: null,
  error: null,
  startedAt: null,
  finishedAt: null,
  runId: 0,
};

function sortKeys(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map(sortKeys);
  }
  if (value !== null && typeof value === "object") {
    const record = value as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(record).sort()) {
      sorted[key] = sortKeys(record[key]);
    }
    return sorted;
  }
  return value;
}

/** FNV-1a 32-bit hash, used to keep fingerprints a fixed size. */
function fnv1a(text: string, seed: number): string {
  let hash = seed >>> 0;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, "0");
}

/**
 * Stable structural fingerprint. The payload is hashed: embedding a whole
 * upstream fingerprint verbatim would make the string double at every
 * chain level and overflow V8's maximum string length on long graphs.
 */
export function structuralFingerprint(value: unknown): string {
  const text = JSON.stringify(sortKeys(value));
  return `${fnv1a(text, 0x811c9dc5)}${fnv1a(text, 0x9e3779b9)}`;
}


function extractErrorCode(message: string | null): string | null {
  if (!message) return null;
  const bracket = message.match(/^\[([A-Z0-9_]+)\]/);
  if (bracket) return bracket[1];
  const prefix = message.match(/^([A-Z0-9_]+):/);
  if (prefix) return prefix[1];
  return null;
}
export class WorkflowRuntime {
  private graph: WorkflowGraph = { nodes: [], edges: [] };
  private manifests: ManifestLookup;
  private readonly executor: NodeExecutor;
  private readonly maxConcurrent: number;
  private readonly now: () => number;
  private readonly maxLogs: number;
  /** Whether live scheduling is enabled (global Live switch). */
  private live = false;
  /** One-shot run requested while paused. */
  private runRequested = false;
  private readonly forced = new Set<string>();
  private readonly states = new Map<string, NodeRuntimeState>();
  private readonly outputs = new Map<string, Record<string, unknown>>();
  private readonly controllers = new Map<string, AbortController>();
  private readonly lastRunFingerprint = new Map<string, string>();
  /** Nodes whose in-flight run must be discarded (dirty/invalidated). */
  private readonly invalidated = new Set<string>();
  /**
   * Nodes explicitly cancelled by the user. Automatic restarts are
   * suppressed until a force rerun or a structural input change, mirroring
   * `NodeRuntime::suspended` in the shared engine.
   */
  private readonly suspended = new Set<string>();
  /** Nodes on a dependency cycle in the current graph. */
  private cycleNodes = new Set<string>();
  /** Last reported cycle membership, so the error is logged once per change. */
  private lastCycleSignature = "";
  private fingerprints = new Map<string, string>();
  private logs: WorkflowLogEntry[] = [];
  private logId = 0;
  private runId = 0;
  private version = 0;
  private snapshot: WorkflowRuntimeSnapshot | null = null;
  private readonly listeners = new Set<() => void>();
  private pumpScheduled = false;
  private disposed = false;

  constructor(options: WorkflowRuntimeOptions) {
    this.executor = options.executor;
    this.manifests = options.manifests;
    this.maxConcurrent = Math.max(1, options.maxConcurrent ?? 2);
    this.now = options.now ?? (() => Date.now());
    this.maxLogs = options.maxLogs ?? 500;
    this.log("info", "runtime_ready", "Workflow runtime ready");
  }

  // ---------------------------------------------------------------------
  // Subscription
  // ---------------------------------------------------------------------

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = (): WorkflowRuntimeSnapshot => {
    if (this.snapshot === null) {
      const nodeStates: Record<string, NodeRuntimeState> = {};
      for (const node of this.graph.nodes) {
        nodeStates[node.id] = this.states.get(node.id) ?? { ...IDLE_STATE };
      }
      const outputs: Record<string, Record<string, unknown>> = {};
      for (const [id, output] of this.outputs) {
        outputs[id] = output;
      }
      this.snapshot = {
        version: this.version,
        nodeStates,
        edgeColors: this.deriveEdgeColors(),
        outputs,
        logs: this.logs,
        live: this.live,
        running: this.controllers.size > 0,
      };
    }
    return this.snapshot;
  };

  private notify(): void {
    this.version += 1;
    this.snapshot = null;
    for (const listener of this.listeners) {
      listener();
    }
  }

  // ---------------------------------------------------------------------
  // Logs
  // ---------------------------------------------------------------------

  private log(
    level: LogLevel,
    event: string,
    message: string,
    fields: { nodeId?: string | null; nodeType?: string | null; durationMs?: number } = {},
  ): void {
    this.logId += 1;
    const entry: WorkflowLogEntry = {
      id: this.logId,
      timestamp: this.now(),
      level,
      event,
      message,
      nodeId: fields.nodeId ?? null,
      nodeType: fields.nodeType ?? null,
      ...(fields.durationMs !== undefined ? { durationMs: fields.durationMs } : {}),
    };
    this.logs = [...this.logs.slice(-(this.maxLogs - 1)), entry];
    this.notify();
  }

  /**
   * Report a cycle once per distinct membership. Called from recompute and
   * from the scheduler's topological-order failure path, so the coded error
   * is surfaced instead of being swallowed by the fallback ordering.
   */
  private noteCycle(cycleNodes: ReadonlySet<string>): void {
    const signature = [...cycleNodes].sort().join(",");
    if (signature === this.lastCycleSignature) {
      return;
    }
    this.lastCycleSignature = signature;
    if (signature === "") {
      return;
    }
    this.log(
      "error",
      "cycle_detected",
      `CYCLE_DETECTED: workflow contains a cycle involving ${signature}`,
    );
  }

  // ---------------------------------------------------------------------
  // Graph
  // ---------------------------------------------------------------------

  setManifests(manifests: ManifestLookup): void {
    this.manifests = manifests;
    this.recompute();
  }

  setGraph(graph: WorkflowGraph): void {
    // Position-only updates (dragging) do not change topology, params or
    // execution, so skip the O(n) recompute/pump that would otherwise run
    // on every pointer move and freeze large canvases.
    if (this.isPositionOnlyChange(graph)) {
      this.graph = graph;
      return;
    }
    this.graph = graph;
    const known = new Set(graph.nodes.map((node) => node.id));
    for (const id of [...this.states.keys()]) {
      if (!known.has(id)) {
        this.states.delete(id);
        this.outputs.delete(id);
        this.lastRunFingerprint.delete(id);
        this.suspended.delete(id);
        // Ids are reused by nextNodeId: a one-shot force or a pending
        // invalidation must not leak onto the next node that takes this id.
        this.forced.delete(id);
        this.invalidated.delete(id);
        this.controllers.get(id)?.abort();
        this.controllers.delete(id);
      }
    }
    for (const node of graph.nodes) {
      if (!this.states.has(node.id)) {
        this.states.set(node.id, { ...IDLE_STATE });
      }
    }
    this.recompute();
    if (this.live) {
      this.pump();
    }
  }

  private isPositionOnlyChange(graph: WorkflowGraph): boolean {
    if (this.graph.nodes.length !== graph.nodes.length) {
      return false;
    }
    if (this.graph.edges.length !== graph.edges.length) {
      return false;
    }
    const nodeById = new Map(this.graph.nodes.map((node) => [node.id, node]));
    for (const node of graph.nodes) {
      const previous = nodeById.get(node.id);
      if (!previous) {
        return false;
      }
      if (previous.kind !== node.kind) {
        return false;
      }
      // Params are immutable references in the editor: a position-only drag
      // keeps the same object, while an edit replaces it. Comparing by
      // reference avoids an O(n) JSON serialisation on every pointer move.
      if (previous.params !== node.params) {
        return false;
      }
      if (previous.position.x === node.position.x && previous.position.y === node.position.y) {
        // position unchanged is fine; any other difference handled below
      }
    }
    // Edges must be identical (ids, endpoints, invalidReason).
    const edgeKey = (edge: GraphEdge) =>
      `${edge.id}:${edge.from.node}:${edge.from.port}->${edge.to.node}:${edge.to.port}:${edge.invalidReason ?? ""}`;
    const previousEdges = this.graph.edges.map(edgeKey).sort().join("|");
    const nextEdges = graph.edges.map(edgeKey).sort().join("|");
    if (previousEdges !== nextEdges) {
      return false;
    }
    return true;
  }

  getGraph(): WorkflowGraph {
    return this.graph;
  }

  getNodeState(nodeId: string): NodeRuntimeState {
    return this.states.get(nodeId) ?? { ...IDLE_STATE };
  }

  getOutput(nodeId: string): Record<string, unknown> | undefined {
    return this.outputs.get(nodeId);
  }

  /** Structural fingerprints for the current graph (cache keys). */
  private computeFingerprints(): Map<string, string> {
    const memo = new Map<string, string>();
    const visiting = new Set<string>();
    const incoming = new Map<string, GraphEdge[]>();
    for (const edge of this.graph.edges) {
      if (edge.invalidReason) {
        continue;
      }
      const list = incoming.get(edge.to.node) ?? [];
      list.push(edge);
      incoming.set(edge.to.node, list);
    }
    const visit = (nodeId: string): string => {
      const cached = memo.get(nodeId);
      if (cached !== undefined) {
        return cached;
      }
      if (visiting.has(nodeId)) {
        return `cycle:${nodeId}`;
      }
      visiting.add(nodeId);
      const node = this.graph.nodes.find((entry) => entry.id === nodeId);
      const upstream = (incoming.get(nodeId) ?? [])
        .map(
          (edge) =>
            // The target port is part of the identity: rewiring one source
            // port to a different input must invalidate downstream caches.
            `${edge.from.node}:${edge.from.port}->${edge.to.port}:${visit(edge.from.node)}`,
        )
        .sort();
      const fingerprint = structuralFingerprint({
        kind: node?.kind ?? null,
        params: node?.params ?? {},
        upstream,
      });
      visiting.delete(nodeId);
      memo.set(nodeId, fingerprint);
      return fingerprint;
    };
    for (const node of this.graph.nodes) {
      visit(node.id);
    }
    return memo;
  }

  private validIncoming(nodeId: string): GraphEdge[] {
    return this.graph.edges.filter(
      (edge) => edge.to.node === nodeId && !edge.invalidReason,
    );
  }

  private upstreamNodeIds(nodeId: string): string[] {
    return this.validIncoming(nodeId).map((edge) => edge.from.node);
  }

  /**
   * Whether every upstream dependency has finished successfully for its
   * *current* configuration. A stale descendant must wait for this instead of
   * running on the previous upstream outputs.
   */
  private upstreamFresh(nodeId: string): boolean {
    for (const edge of this.validIncoming(nodeId)) {
      const upstream = edge.from.node;
      if (this.stateOf(upstream) !== "success") {
        return false;
      }
      if (
        this.lastRunFingerprint.get(upstream) !== this.fingerprints.get(upstream)
      ) {
        return false;
      }
    }
    return true;
  }

  /**
   * Mark everything downstream of `start` dirty: cancel in-flight work,
   * forget the freshness stamp and leave stale outputs visible. Mirrors
   * `mark_descendants_dirty` in src/workflow/engine/scheduler.rs.
   *
   * When `force` is true, descendants are also scheduled to rerun once
   * their upstreams are fresh (used by force-rerun).
   */
  private markDescendantsDirty(start: string, force = false): void {
    const outgoing = new Map<string, string[]>();
    for (const edge of this.graph.edges) {
      if (edge.invalidReason) {
        continue;
      }
      const list = outgoing.get(edge.from.node) ?? [];
      list.push(edge.to.node);
      outgoing.set(edge.from.node, list);
    }
    const queue = [...(outgoing.get(start) ?? [])];
    const visited = new Set<string>();
    while (queue.length > 0) {
      const id = queue.shift() as string;
      if (visited.has(id)) {
        continue;
      }
      visited.add(id);
      this.lastRunFingerprint.delete(id);
      // An upstream change is exactly the "inputs changed" event that
      // lifts a user cancel in the shared engine.
      this.suspended.delete(id);
      if (force) {
        this.forced.add(id);
      }
      if (this.controllers.has(id)) {
        this.invalidated.add(id);
        this.controllers.get(id)?.abort();
      }
      const current = this.states.get(id) ?? { ...IDLE_STATE };
      const hasOutput = this.outputs.has(id);
      this.states.set(id, {
        ...current,
        state:
          current.state === "error" || current.state === "blocked"
            ? "ready"
            : hasOutput
              ? "stale"
              : "ready",
        error: null,
      });
      queue.push(...(outgoing.get(id) ?? []));
    }
  }

  private stateOf(nodeId: string): NodeState {
    return this.states.get(nodeId)?.state ?? "unconfigured";
  }

  /** Base state from configuration and upstream, ignoring run history. */
  private baseState(node: GraphNode): NodeState {
    const manifest = this.manifests.get(node.kind);
    if (!manifest) {
      return "error";
    }
    const connected = new Set(
      this.validIncoming(node.id).map((edge) => edge.to.port),
    );
    if (missingRequirements(manifest, node.params, connected).length > 0) {
      return "unconfigured";
    }
    const upstreamIds = this.upstreamNodeIds(node.id);
    if (upstreamIds.some((id) => this.cycleNodes.has(id))) {
      return "blocked";
    }
    const upstream = upstreamIds.map((id) => this.stateOf(id));
    if (upstream.some((state) => state === "error" || state === "blocked")) {
      return "blocked";
    }
    if (upstream.some((state) => state === "unconfigured")) {
      return "unconfigured";
    }
    if (upstream.some((state) => state === "queued" || state === "running")) {
      return "queued";
    }
    if (upstream.some((state) => state === "stale")) {
      return "stale";
    }
    if (upstream.some((state) => state !== "success")) {
      // Waiting for an upstream that has not produced fresh output yet, but
      // the upstream is itself only runnable/unrun (not executing). Keep this
      // "ready" rather than "queued": "queued" means scheduled/waiting for a
      // worker, not merely not-yet-run. upstreamFresh() still prevents
      // premature scheduling until real outputs exist.
      return "ready";
    }
    return "ready";
  }

  private recompute(): void {
    this.cycleNodes = cyclicNodeIds(this.graph);
    this.noteCycle(this.cycleNodes);
    const previousFingerprints = this.fingerprints;
    const nextFingerprints = this.computeFingerprints();
    for (const [id, fingerprint] of nextFingerprints) {
      // A param or upstream change is an "inputs changed" event: it lifts a
      // user cancel, exactly like `mark_descendants_dirty` in the engine.
      if (previousFingerprints.get(id) !== fingerprint) {
        this.suspended.delete(id);
      }
    }
    this.fingerprints = nextFingerprints;
    let order: string[];
    try {
      order = topologicalOrder(this.graph);
    } catch (error) {
      order = this.graph.nodes.map((node) => node.id);
      this.noteCycle(this.cycleNodes);
      if (this.cycleNodes.size === 0) {
        this.log(
          "error",
          "topology_error",
          error instanceof Error ? error.message : String(error),
        );
      }
    }
    const byId = new Map(this.graph.nodes.map((node) => [node.id, node]));
    for (const id of order) {
      const node = byId.get(id);
      if (!node) {
        continue;
      }
      const current = this.states.get(id) ?? { ...IDLE_STATE };
      if (this.cycleNodes.has(id)) {
        // A cycle can never be scheduled. Abort any in-flight run and
        // forget any previous run stamp so the stored cycle error does not
        // masquerade as a settled result, and so it clears once the cycle
        // is removed.
        const controller = this.controllers.get(id);
        if (controller) {
          this.invalidated.add(id);
          controller.abort();
        }
        this.lastRunFingerprint.delete(id);
        this.states.set(id, {
          ...current,
          state: "error",
          error: `CYCLE_DETECTED: node ${id} is on a dependency cycle`,
        });
        continue;
      }
      if (this.controllers.has(id)) {
        continue; // running nodes keep their state until they settle
      }
      const manifest = this.manifests.get(node.kind);
      const fingerprint = this.fingerprints.get(node.id) ?? "";
      const lastRun = this.lastRunFingerprint.get(node.id);
      let state: NodeState;
      let error: string | null = null;
      if (!manifest) {
        state = "error";
        error = `NODE_TYPE_UNKNOWN: node type ${node.kind} is not in the catalogue`;
      } else if (current.state === "success" && lastRun === fingerprint) {
        state = "success";
      } else if (current.state === "success") {
        // A cached success is only stale while it can still run: a node
        // whose params were removed (or whose upstream broke) must fall
        // back to its base state instead of being scheduled as stale.
        const base = this.baseState(node);
        state = base === "ready" ? "stale" : base;
        if (state === "blocked") {
          error = "Blocked by an upstream error";
        }
      } else if (current.state === "error" && lastRun === fingerprint) {
        state = "error";
        error = current.error;
      } else if (current.state === "blocked" && lastRun === fingerprint) {
        const base = this.baseState(node);
        if (base === "ready") {
          // Execution-time block (e.g. missing upstream output port) that
          // is tied to this fingerprint; keep it until the graph changes
          // or a force rerun clears the stamp. Recompute would otherwise
          // reset it to "ready" and the scheduler would livelock.
          state = "blocked";
          error = current.error;
        } else {
          state = base;
          if (state === "blocked") {
            error = "Blocked by an upstream error";
          }
        }
      } else if (current.state === "stale") {
        // Keep the stale marker until the node actually reruns, but let
        // structural problems (missing params, blocked upstream) win.
        const base = this.baseState(node);
        state = base === "ready" ? "stale" : base;
        if (state === "blocked") {
          error = "Blocked by an upstream error";
        }
      } else {
        state = this.baseState(node);
        if (state === "blocked") {
          error = "Blocked by an upstream error";
        }
      }
      if (this.suspended.has(id) && state === "queued") {
        // A cancelled node waiting on upstream is not queued for work.
        state = this.outputs.has(id) ? "stale" : "ready";
      }
      this.states.set(node.id, {
        ...current,
        state,
        error,
      });
    }
    this.notify();
  }

  // ---------------------------------------------------------------------
  // Live controls
  // ---------------------------------------------------------------------

  isLive(): boolean {
    return this.live;
  }

  setLive(live: boolean): void {
    if (this.live === live) {
      return;
    }
    this.live = live;
    this.log(
      "info",
      live ? "live_started" : "live_paused",
      live ? "Live updates resumed" : "Live updates paused",
    );
    this.recompute();
    if (live) {
      this.pump();
    }
  }

  /** Run the whole graph once even while paused. */
  runOnce(): void {
    this.runRequested = true;
    this.log("info", "run_requested", "Run requested");
    this.pump();
  }

  /**
   * Force one node to rerun. Its descendants are invalidated too: they may
   * hold outputs derived from the old inputs, so they must not be treated as
   * fresh (the shared engine's dirty-propagation rule).
   */
  rerunNode(nodeId: string): void {
    if (!this.states.has(nodeId)) {
      return;
    }
    this.suspended.delete(nodeId);
    this.forced.add(nodeId);
    this.outputs.delete(nodeId);
    this.lastRunFingerprint.delete(nodeId);
    // Descendants must rerun too: their cached outputs were derived from the
    // old upstream value and must not be treated as fresh.
    this.markDescendantsDirty(nodeId, true);
    const controller = this.controllers.get(nodeId);
    if (controller) {
      // Discard the in-flight result; the forced flag starts a fresh run.
      this.invalidated.add(nodeId);
      controller.abort();
    } else {
      const current = this.states.get(nodeId) ?? { ...IDLE_STATE };
      this.states.set(nodeId, {
        ...current,
        state: "ready",
        error: null,
      });
    }
    this.log("info", "node_rerun", `Force rerun requested for ${nodeId}`, {
      nodeId,
    });
    this.recompute();
    this.pump();
  }

  /**
   * Discard every cached result, e.g. when the dataset feeding the graph
   * changes. Nodes become stale/ready and rerun in live mode.
   */
  invalidateAll(): void {
    for (const [id, state] of this.states) {
      this.lastRunFingerprint.delete(id);
      this.outputs.delete(id);
      // A dataset change is an input change: it lifts a user cancel, just
      // like a structural edit. Without this a cancelled node stays
      // suspended forever and never reruns on the new data.
      this.suspended.delete(id);
      if (this.controllers.has(id)) {
        this.invalidated.add(id);
        this.controllers.get(id)?.abort();
      } else if (state.state === "success" || state.state === "error") {
        this.states.set(id, { ...state, error: null });
      }
    }
    this.log(
      "info",
      "dataset_changed",
      "Dataset changed; cached node outputs invalidated",
    );
    this.recompute();
    this.pump();
  }

  /** Cancel one running/queued node without stopping the others. */
  cancelNode(nodeId: string): void {
    const controller = this.controllers.get(nodeId);
    const current = this.states.get(nodeId);
    if (controller) {
      // Suppress automatic restarts until a force rerun or an input change,
      // matching `NodeRuntime::suspended` in the shared engine.
      this.suspended.add(nodeId);
      controller.abort();
      this.log("warn", "node_cancel", `Cancellation requested for ${nodeId}`, {
        nodeId,
      });
      return;
    }
    if (current && current.state === "queued") {
      // A queued node has no job yet: remember the cancel so the scheduler
      // does not start it as soon as its upstream finishes.
      this.suspended.add(nodeId);
      this.states.set(nodeId, {
        ...current,
        state: this.outputs.has(nodeId) ? "stale" : "ready",
        error: null,
      });
      this.log("warn", "node_cancel", `Dequeued ${nodeId}`, { nodeId });
      this.notify();
      // Settle a one-shot run that has nothing left to do: otherwise the
      // stale run request would start the node later, when an unrelated
      // edit lifts the suspension.
      this.pump();
    }
  }

  /** Cancel every running node (Pause keeps running work; Stop does not). */
  cancelAll(): void {
    for (const controller of this.controllers.values()) {
      controller.abort();
    }
    this.runRequested = false;
  }

  dispose(): void {
    this.disposed = true;
    this.cancelAll();
    // Intentionally keep listeners: React StrictMode replays effects
    // (cleanup + setup) in development and the useSyncExternalStore
    // subscription must survive that cycle. Real unmounts unsubscribe via
    // the subscribe() return value, so this does not leak.
  }

  /**
   * Re-arm after a dispose. React StrictMode mounts, cleans up and mounts
   * effects again in development; without this the second cycle would keep a
   * permanently disposed runtime and Run/Live would silently do nothing.
   */
  resume(): void {
    if (!this.disposed) {
      return;
    }
    this.disposed = false;
    // StrictMode cleanup aborted in-flight work; the promise handlers bailed
    // out because `disposed` was set, which can leave nodes stuck as
    // "running"/"queued" with no controller. Heal them so scheduling resumes.
    for (const [id, state] of this.states) {
      if (
        (state.state === "running" || state.state === "queued") &&
        !this.controllers.has(id)
      ) {
        this.states.set(id, { ...state, state: "ready", error: null });
        this.lastRunFingerprint.delete(id);
      }
    }
    this.recompute();
    if (this.live || this.runRequested || this.forced.size > 0) {
      this.pump();
    }
  }

  // ---------------------------------------------------------------------
  // Scheduling
  // ---------------------------------------------------------------------

  private pump(): void {
    if (this.pumpScheduled || this.disposed) {
      return;
    }
    this.pumpScheduled = true;
    queueMicrotask(() => {
      this.pumpScheduled = false;
      this.pumpNow();
    });
  }

  private allowed(nodeId: string): boolean {
    return this.live || this.runRequested || this.forced.has(nodeId);
  }

  private pumpNow(): void {
    if (this.disposed) {
      return;
    }
    let order: string[];
    try {
      order = topologicalOrder(this.graph);
    } catch (error) {
      // Never silently schedule a cyclic graph in node order: report the
      // coded error and let recompute() paint the cycle nodes/edges. Live
      // mode may still run independent parts.
      order = this.graph.nodes.map((node) => node.id);
      this.noteCycle(this.cycleNodes);
      if (this.cycleNodes.size === 0) {
        this.log(
          "error",
          "topology_error",
          error instanceof Error ? error.message : String(error),
        );
      }
      // Only cycle nodes lose their forced one-shot intent; runnable nodes
      // keep running so a cycle in one part of the graph does not cancel
      // work elsewhere. runRequested is cleared by the completion check.
      for (const id of this.cycleNodes) {
        this.forced.delete(id);
      }
    }
    const byId = new Map(this.graph.nodes.map((node) => [node.id, node]));
    for (const id of order) {
      // Capacity is re-derived from the live controller count: startNode can
      // bail synchronously (missing inputs, unconfigured params, ...) without
      // creating a controller, and a pre-decremented counter would leak that
      // slot for the rest of the pass.
      if (this.maxConcurrent - this.controllers.size <= 0) {
        break;
      }
      const node = byId.get(id);
      const state = this.stateOf(id);
      if (
        node !== undefined &&
        (state === "ready" || state === "stale") &&
        this.allowed(id) &&
        !this.suspended.has(id) &&
        !this.controllers.has(id) &&
        // Never execute a node whose required inputs or params are still
        // missing, even if an old run left it looking schedulable.
        this.baseState(node) === "ready" &&
        this.upstreamFresh(id)
      ) {
        this.states.set(id, {
          ...(this.states.get(id) ?? IDLE_STATE),
          state: "queued",
        });
        this.notify();
        void this.startNode(id);
      }
    }
    if (
      this.controllers.size === 0 &&
      !this.graph.nodes.some(
        (node) =>
          this.allowed(node.id) &&
          !this.suspended.has(node.id) &&
          (this.stateOf(node.id) === "ready" ||
            this.stateOf(node.id) === "stale" ||
            this.stateOf(node.id) === "queued"),
      )
    ) {
      if (this.runRequested) {
        this.runRequested = false;
        this.log("info", "run_complete", "Run finished");
      }
      this.forced.clear();
    }
  }

  private gatherInputs(node: GraphNode): {
    inputs: Record<string, unknown>;
    missing: string[];
  } {
    const inputs: Record<string, unknown> = {};
    const missing: string[] = [];
    const connected = new Set<string>();
    for (const edge of this.validIncoming(node.id)) {
      connected.add(edge.to.port);
      const sourceOutputs = this.outputs.get(edge.from.node);
      if (
        !sourceOutputs ||
        typeof sourceOutputs !== "object" ||
        Array.isArray(sourceOutputs) ||
        !(edge.from.port in sourceOutputs)
      ) {
        missing.push(`${edge.from.node}:${edge.from.port} has no output yet`);
        continue;
      }
      inputs[edge.to.port] = (sourceOutputs as Record<string, unknown>)[edge.from.port];
    }
    // Literal values for unconnected inputs (raw WASM scalars/booleans have
    // no ParamSpec: the inspector stores them on the port name). A connected
    // edge always wins over a leftover literal.
    const manifest = this.manifests.get(node.kind);
    for (const port of manifest?.inputs ?? []) {
      if (!connected.has(port.name) && node.params[port.name] !== undefined) {
        inputs[port.name] = node.params[port.name];
      }
    }
    return { inputs, missing };
  }

  private async startNode(nodeId: string): Promise<void> {
    if (this.disposed) {
      return;
    }
    const node = this.graph.nodes.find((entry) => entry.id === nodeId);
    const manifest = node ? this.manifests.get(node.kind) : undefined;
    if (!node || !manifest) {
      return;
    }
    const connected = new Set(
      this.validIncoming(node.id).map((edge) => edge.to.port),
    );
    if (missingRequirements(manifest, node.params, connected).length > 0) {
      // Consume the one-shot force so a forced unconfigured node cannot be
      // considered for rescheduling on the next pump.
      this.forced.delete(nodeId);
      this.states.set(nodeId, {
        ...(this.states.get(nodeId) ?? IDLE_STATE),
        state: "unconfigured",
        error: null,
      });
      this.notify();
      this.recompute();
      this.pump();
      return;
    }
    const { inputs, missing } = this.gatherInputs(node);
    if (missing.length > 0) {
      // A required upstream output is missing by port name even though the
      // upstream node is marked fresh/success. This can happen when an edge
      // targets a port that the upstream did not actually produce. Treat it
      // as a blocked error for this fingerprint and consume the one-shot
      // force so we do not livelock (recompute would otherwise reset the
      // transient "blocked" state back to "ready" because baseState only
      // checks upstream node state, not output port presence).
      this.forced.delete(nodeId);
      this.lastRunFingerprint.set(nodeId, this.fingerprints.get(nodeId) ?? "");
      this.states.set(nodeId, {
        ...(this.states.get(nodeId) ?? IDLE_STATE),
        state: "blocked",
        error: `Blocked: ${missing.join("; ")}`,
      });
      this.notify();
      this.recompute();
      this.pump();
      return;
    }
    const controller = new AbortController();
    this.controllers.set(nodeId, controller);
    // A new run supersedes any invalidation aimed at an older attempt.
    this.invalidated.delete(nodeId);
    this.forced.delete(nodeId); // the one-shot force is consumed by this run
    this.runId += 1;
    const runId = this.runId;
    const startedAt = this.now();
    // The cache key this run actually executes against. A graph edit while
    // it is in flight must not be credited with this result.
    const runFingerprint = this.fingerprints.get(nodeId) ?? "";
    // Late settlement of a superseded attempt must never write this run's
    // state or remove its AbortController.
    const isCurrentRun = () => this.controllers.get(nodeId) === controller;
    this.states.set(nodeId, {
      state: "running",
      durationMs: null,
      error: null,
      startedAt,
      finishedAt: null,
      runId,
    });
    this.log("info", "node_start", `Running ${node.kind} (${nodeId})`, {
      nodeId,
      nodeType: node.kind,
    });
    // Recompute so downstream nodes see this upstream as running (and become
    // "queued" / waiting) rather than staying in their pre-run "ready" state.
    this.recompute();
    try {
      const result = await this.executor(node, inputs, {
        manifest,
        signal: controller.signal,
        log: (level, message) => {
          this.log(level, "node_log", message, {
            nodeId,
            nodeType: node.kind,
          });
        },
      });
      if (controller.signal.aborted) {
        throw new Error("Cancelled by user");
      }
      if (this.disposed || !isCurrentRun()) {
        return;
      }
      // The node may have been removed while its job was in flight.
      if (!this.graph.nodes.some((entry) => entry.id === nodeId)) {
        return;
      }
      const finishedAt = this.now();
      const duration = Math.max(0, finishedAt - startedAt);
      const discarded = this.invalidated.delete(nodeId);
      const configChanged =
        (this.fingerprints.get(nodeId) ?? "") !== runFingerprint;
      if (discarded || configChanged) {
        // Do not publish an output (or a freshness stamp) for a run that no
        // longer matches the graph. `stale` keeps the reason visible; the
        // scheduler reruns it once its upstream is fresh again.
        this.lastRunFingerprint.delete(nodeId);
        this.states.set(nodeId, {
          state: "stale",
          durationMs: duration,
          error: null,
          startedAt,
          finishedAt,
          runId,
        });
        this.log("warn", "node_stale", `${node.kind} (${nodeId}) discarded`, {
          nodeId,
          nodeType: node.kind,
          durationMs: duration,
        });
        return;
      }
      this.outputs.set(nodeId, result ?? {});
      this.lastRunFingerprint.set(nodeId, runFingerprint);
      this.states.set(nodeId, {
        state: "success",
        durationMs: duration,
        error: null,
        startedAt,
        finishedAt,
        runId,
      });
      this.log(
        "info",
        "node_success",
        `${node.kind} (${nodeId}) finished`,
        {
          nodeId,
          nodeType: node.kind,
          durationMs: duration,
        },
      );
    } catch (error) {
      if (this.disposed || !isCurrentRun()) {
        return;
      }
      if (!this.graph.nodes.some((entry) => entry.id === nodeId)) {
        return;
      }
      const finishedAt = this.now();
      const duration = Math.max(0, finishedAt - startedAt);
      const message = error instanceof Error ? error.message : String(error);
      const invalidated = this.invalidated.delete(nodeId);
      const cancelledByUser =
        controller.signal.aborted && this.suspended.has(nodeId);
      if (controller.signal.aborted && (invalidated || cancelledByUser)) {
        // Dirty propagation, an explicit rerun or the user's Cancel button
        // ended this attempt: keep any previous output as stale instead of
        // surfacing a fake error. A user cancel stays suspended until the
        // node is forced or its inputs change.
        this.lastRunFingerprint.delete(nodeId);
        this.states.set(nodeId, {
          state: this.outputs.has(nodeId) ? "stale" : "ready",
          durationMs: duration,
          error: null,
          startedAt,
          finishedAt,
          runId,
        });
        this.log(
          cancelledByUser ? "warn" : "debug",
          cancelledByUser ? "node_cancelled" : "node_discarded",
          cancelledByUser
            ? `${node.kind} (${nodeId}) cancelled`
            : `${node.kind} (${nodeId}) discarded`,
          {
            nodeId,
            nodeType: node.kind,
          },
        );
        return;
      }
      const finalError = controller.signal.aborted ? "Cancelled by user" : message;
      this.states.set(nodeId, {
        state: "error",
        durationMs: duration,
        error: finalError,
        errorCode: extractErrorCode(finalError),
        startedAt,
        finishedAt,
        runId,
      });
      // A failed attempt at a configuration stays failed until a rerun
      // clears it; a later graph edit changes the fingerprint and the node
      // falls back to its ready/blocked base state. Record the fingerprint
      // the attempt actually ran against, never the edited one.
      this.lastRunFingerprint.set(nodeId, runFingerprint);
      this.log(
        controller.signal.aborted ? "warn" : "error",
        controller.signal.aborted ? "node_cancelled" : "node_error",
        `${node.kind} (${nodeId}): ${
          controller.signal.aborted ? "cancelled" : message
        }`,
        {
          nodeId,
          nodeType: node.kind,
          durationMs: duration,
        },
      );
    } finally {
      // A superseded attempt must not delete the controller of the run that
      // replaced it, nor recompute on its behalf.
      if (this.controllers.get(nodeId) === controller) {
        this.controllers.delete(nodeId);
        this.recompute();
        this.pump();
      }
    }
  }

  // ---------------------------------------------------------------------
  // Edge colours
  // ---------------------------------------------------------------------

  private deriveEdgeColors(): Record<string, EdgeColor> {
    const colors: Record<string, EdgeColor> = {};
    for (const edge of this.graph.edges) {
      const source = this.stateOf(edge.from.node);
      const target = this.stateOf(edge.to.node);
      const sourceManifest = this.manifests.get(
        this.graph.nodes.find((node) => node.id === edge.from.node)?.kind ?? "",
      );
      const targetManifest = this.manifests.get(
        this.graph.nodes.find((node) => node.id === edge.to.node)?.kind ?? "",
      );
      const endpointsConfigured = Boolean(sourceManifest && targetManifest);
      const typeCompatible = !edge.invalidReason;
      const sourceStale = source === "stale";
      const cycleIncident =
        this.cycleNodes.has(edge.from.node) || this.cycleNodes.has(edge.to.node);
      const conditions: EdgeConditions = {
        connected: true,
        endpointsConfigured,
        typeCompatible,
        cycle:
          cycleIncident ||
          Boolean(edge.invalidReason?.includes("CYCLE_DETECTED")),
        source: sourceStale ? "success" : source,
        target,
        sourceOutputStale: sourceStale,
        targetWaitingOnUpstream: target === "stale",
      };
      colors[edge.id] = edgeColor(conditions);
    }
    return colors;
  }
}
