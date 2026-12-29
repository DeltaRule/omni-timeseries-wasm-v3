// Pure graph operations: strict connection validation, cycle detection,
// topological ordering and invalid-edge reconciliation.
//
// Validation happens at drag time (React Flow's isValidConnection calls
// validateConnection) and again when an edge is actually created, so an
// invalid edge can never enter the graph. The one deliberate exception is
// reconciliation: an edge whose endpoint port disappeared (a dynamic port
// change) is *kept* and marked red, because undo must be able to restore
// the previous port set together with the edge.

import { incompatiblePortReason, portTypeAccepts } from "./ports";
import {
  WORKFLOW_ERROR,
  WorkflowEditorError,
  type GraphEdge,
  type NodeManifest,
  type PortRef,
  type PortSpec,
  type WorkflowGraph,
} from "./types";

export type ManifestLookup = ReadonlyMap<string, NodeManifest>;

export function manifestMap(manifests: readonly NodeManifest[]): ManifestLookup {
  return new Map(manifests.map((manifest) => [manifest.name, manifest]));
}

export function findNode(graph: WorkflowGraph, nodeId: string) {
  return graph.nodes.find((node) => node.id === nodeId);
}

function normalizeSelectedKeyForMatch(key: unknown): string | null {
  if (typeof key !== "string") return null;
  return key;
}

function hasLoneSurrogate(value: string): boolean {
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

function encodeDynamicSuffix(value: string): string {
  // encodeURIComponent leaves !'()*~ unescaped, but port names only allow [A-Za-z0-9_.:%-] plus ':' / '%'.
  // It also throws on lone surrogates; reject them explicitly (invalid port segment).
  if (hasLoneSurrogate(value)) return "__invalid_lone_surrogate__";
  return encodeURIComponent(value).replace(/[!'()*~]/g, (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`);
}

function isValidEncodedPortSegment(segment: string): boolean {
  if (segment.length === 0) return false;
  for (let i = 0; i < segment.length; i++) {
    const ch = segment[i];
    if (ch === "%") {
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

function percentEncodeLabelPart(text: string): string {
  let out = "";
  const bytes = new TextEncoder().encode(String(text));
  for (const byte of bytes) {
    const ch = String.fromCharCode(byte);
    if (/[A-Za-z0-9_.~-]/.test(ch)) out += ch;
    else out += `%${byte.toString(16).toUpperCase().padStart(2, "0")}`;
  }
  return out;
}

function canonicalSeriesKeyFromLabels(labels: Record<string, string>): string {
  return Object.entries(labels)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([k, v]) => `${percentEncodeLabelPart(k)}=${percentEncodeLabelPart(v)}`)
    .join("|");
}

function parseCanonicalSeriesKeyString(key: string): Record<string, string> | null {
  // Accept "a=1|b=2" (canonical) form.
  if (!key.includes("=")) return null;
  const out: Record<string, string> = {};
  for (const part of key.split("|")) {
    const idx = part.indexOf("=");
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

function canonicalizeSelectedGroupKey(
  entry: string,
  keyColumns: readonly string[],
): string | null {
  // Mirror runtime: canonical "k=v|..." accepted; raw value accepted only when unambiguous.
  const parsed = parseCanonicalSeriesKeyString(entry);
  if (parsed) return canonicalSeriesKeyFromLabels(parsed);
  if (keyColumns.length === 1) {
    return canonicalSeriesKeyFromLabels({ [keyColumns[0]]: entry });
  }
  return null;
}

function isDynamicPortAllowed(
  manifest: NodeManifest,
  direction: "input" | "output",
  portName: string,
  params: Record<string, unknown> | undefined,
): PortSpec | undefined {
  const specs = direction === "input" ? manifest.dynamicInputs : manifest.dynamicOutputs;
  if (!specs || specs.length === 0) return undefined;
  for (const spec of specs) {
    if (!portName.startsWith(spec.prefix) || portName.length <= spec.prefix.length) continue;
    const suffix = portName.slice(spec.prefix.length);

    // Param-aware validation for known structural nodes.
    if (manifest.name === "transform.split_columns" && spec.prefix === "out:col:") {
      if (!isValidEncodedPortSegment(suffix)) return undefined;
      const cols = Array.isArray(params?.valueColumns) ? (params?.valueColumns as unknown[]) : [];
      // If no explicit selection is provided, we cannot prove the port from params alone; accept prefix.
      if (cols.length === 0) {
        return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
      }
      const ok = cols.some((c) => typeof c === "string" && encodeDynamicSuffix(c) === suffix);
      if (!ok) return undefined;
      return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
    }

    if (manifest.name === "transform.group_by_key" && spec.prefix === "out:series:") {
      if (!isValidEncodedPortSegment(suffix)) return undefined;
      const selected = params?.selectedKeys;
      if (selected === "all" || selected === undefined) {
        return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
      }
      if (Array.isArray(selected)) {
        const keyColumns = Array.isArray(params?.keyColumns) && (params?.keyColumns as unknown[]).length > 0
          ? (params?.keyColumns as unknown[]).filter((v): v is string => typeof v === "string")
          : ["series_id"];
        let hasUnresolvableRaw = false;
        const ok = selected.some((k) => {
          const s = normalizeSelectedKeyForMatch(k);
          if (s === null) return false;
          const canonical = canonicalizeSelectedGroupKey(s, keyColumns);
          if (canonical !== null && encodeDynamicSuffix(canonical) === suffix) return true;
          if (canonical === null && !s.includes("=") && keyColumns.length > 1) {
            // Raw value for multi-key grouping can only be resolved at runtime against actual data.
            hasUnresolvableRaw = true;
            return false;
          }
          // Fallback: allow exact encoded form of the entry itself.
          if (encodeDynamicSuffix(s) === suffix) return true;
          return false;
        });
        if (!ok && hasUnresolvableRaw) {
          // Cannot prove invalid from params alone.
          return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
        }
        if (!ok) return undefined;
        return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
      }
      return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
    }

    if (manifest.name === "transform.temporal_split" && spec.prefix === "fold_") {
      // fold_<i>_train or fold_<i>_test (only for kfold/rolling modes)
      const mode = typeof params?.mode === "string" ? params.mode : "fraction";
      if (mode !== "kfold" && mode !== "rolling") return undefined;
      const m = /^(0|[1-9]\d*)_(train|test)$/.exec(suffix);
      if (!m) return undefined;
      const idx = Number(m[1]);
      const foldsRaw = params?.folds;
      const folds = typeof foldsRaw === "number" && Number.isInteger(foldsRaw) ? foldsRaw : 5;
      if (idx < 0 || idx >= folds) return undefined;
      return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
    }

    if (manifest.name === "transform.merge" && spec.prefix === "in_") {
      if (!/^(0|[1-9]\d*)$/.test(suffix)) return undefined;
      return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
    }

    // Generic fallback: prefix match.
    return { name: portName, type: spec.type, optional: spec.optional, description: spec.description };
  }
  return undefined;
}

export function findPort(
  manifest: NodeManifest,
  direction: "input" | "output",
  portName: string,
  params?: Record<string, unknown>,
): PortSpec | undefined {
  const ports = direction === "input" ? manifest.inputs : manifest.outputs;
  const found = ports.find((port) => port.name === portName);
  if (found) return found;
  return isDynamicPortAllowed(manifest, direction, portName, params);
}

export interface ConnectionCheck {
  ok: boolean;
  /** Exact ticket code when `ok` is false. */
  code?: string;
  reason?: string;
  input?: PortSpec;
  output?: PortSpec;
  /** Existing edge occupying the target input, if any. */
  occupiedEdgeId?: string;
}

/** Whether adding `from -> to` would close a cycle. */
export function wouldCreateCycle(
  graph: WorkflowGraph,
  from: PortRef,
  to: PortRef,
): boolean {
  if (from.node === to.node) {
    return true;
  }
  const outgoing = new Map<string, string[]>();
  for (const edge of graph.edges) {
    // Invalid edges are preserved for undo only: they must not make a valid
    // connection look cyclic.
    if (edge.invalidReason) {
      continue;
    }
    const list = outgoing.get(edge.from.node) ?? [];
    list.push(edge.to.node);
    outgoing.set(edge.from.node, list);
  }
  // A cycle appears when the target already reaches the source.
  const stack = [to.node];
  const seen = new Set<string>();
  while (stack.length > 0) {
    const current = stack.pop() as string;
    if (current === from.node) {
      return true;
    }
    if (seen.has(current)) {
      continue;
    }
    seen.add(current);
    stack.push(...(outgoing.get(current) ?? []));
  }
  return false;
}

/**
 * Full drag-time validation: node types, port existence, strict type
 * compatibility, one edge per input and cycle freedom.
 */
export function validateConnection(
  graph: WorkflowGraph,
  manifests: ManifestLookup,
  from: PortRef,
  to: PortRef,
): ConnectionCheck {
  const fromNode = findNode(graph, from.node);
  const toNode = findNode(graph, to.node);
  if (!fromNode || !toNode) {
    return {
      ok: false,
      code: WORKFLOW_ERROR.NODE_TYPE_UNKNOWN,
      reason: `unknown node ${!fromNode ? from.node : to.node}`,
    };
  }
  const fromManifest = manifests.get(fromNode.kind);
  const toManifest = manifests.get(toNode.kind);
  if (!fromManifest || !toManifest) {
    return {
      ok: false,
      code: WORKFLOW_ERROR.NODE_TYPE_UNKNOWN,
      reason: `unknown node type ${
        !fromManifest ? fromNode.kind : toNode.kind
      }`,
    };
  }
  const output = findPort(fromManifest, "output", from.port, (fromNode.params ?? {}) as Record<string, unknown>);
  if (!output) {
    return {
      ok: false,
      code: WORKFLOW_ERROR.PORT_INCOMPATIBLE,
      reason: `${fromManifest.name} has no output port "${from.port}"`,
    };
  }
  const input = findPort(toManifest, "input", to.port, (toNode.params ?? {}) as Record<string, unknown>);
  if (!input) {
    return {
      ok: false,
      code: WORKFLOW_ERROR.PORT_INCOMPATIBLE,
      reason: `${toManifest.name} has no input port "${to.port}"`,
    };
  }
  if (!portTypeAccepts(input.type, output.type)) {
    return {
      ok: false,
      code: WORKFLOW_ERROR.PORT_INCOMPATIBLE,
      reason: incompatiblePortReason(input.type, output.type),
      input,
      output,
    };
  }
  // Invalid (preserved) edges still occupy their target input: a port that
  // currently carries a red preserved edge cannot accept a second
  // connection, otherwise undo could resurrect the preserved edge and leave
  // two valid edges into one input.
  const occupied = graph.edges.find(
    (edge) => edge.to.node === to.node && edge.to.port === to.port,
  );
  if (occupied) {
    return {
      ok: false,
      code: WORKFLOW_ERROR.PORT_INCOMPATIBLE,
      reason: `input ${to.node}:${to.port} is already connected`,
      input,
      output,
      occupiedEdgeId: occupied.id,
    };
  }
  if (wouldCreateCycle(graph, from, to)) {
    return {
      ok: false,
      code: WORKFLOW_ERROR.CYCLE_DETECTED,
      reason: `connecting ${from.node} -> ${to.node} would create a cycle`,
      input,
      output,
    };
  }
  return { ok: true, input, output };
}

/** Throw the coded error for a failed connection check. */
export function assertConnection(
  graph: WorkflowGraph,
  manifests: ManifestLookup,
  from: PortRef,
  to: PortRef,
): void {
  const check = validateConnection(graph, manifests, from, to);
  if (!check.ok) {
    const code =
      check.code === WORKFLOW_ERROR.CYCLE_DETECTED
        ? WORKFLOW_ERROR.CYCLE_DETECTED
        : check.code === WORKFLOW_ERROR.NODE_TYPE_UNKNOWN
          ? WORKFLOW_ERROR.NODE_TYPE_UNKNOWN
          : WORKFLOW_ERROR.PORT_INCOMPATIBLE;
    throw new WorkflowEditorError(code, check.reason ?? "invalid connection");
  }
}

function nextId(prefix: string, used: ReadonlySet<string>): string {
  let index = 1;
  while (used.has(`${prefix}-${index}`)) {
    index += 1;
  }
  return `${prefix}-${index}`;
}

export function nextNodeId(graph: WorkflowGraph): string {
  return nextId("node", new Set(graph.nodes.map((node) => node.id)));
}

export function nextEdgeId(graph: WorkflowGraph): string {
  return nextId("edge", new Set(graph.edges.map((edge) => edge.id)));
}

/** Add a validated edge; throws a coded error instead of creating one. */
export function addEdge(
  graph: WorkflowGraph,
  manifests: ManifestLookup,
  from: PortRef,
  to: PortRef,
): WorkflowGraph {
  assertConnection(graph, manifests, from, to);
  const edge: GraphEdge = { id: nextEdgeId(graph), from, to };
  return { ...graph, edges: [...graph.edges, edge] };
}

/** Deterministic topological order; throws CYCLE_DETECTED on a cycle. */
export function topologicalOrder(graph: WorkflowGraph): string[] {
  const known = new Set(graph.nodes.map((node) => node.id));
  const indegree = new Map(graph.nodes.map((node) => [node.id, 0]));
  const outgoing = new Map(graph.nodes.map((node) => [node.id, [] as string[]]));
  for (const edge of graph.edges) {
    // Preserved invalid edges (removed ports, dangling endpoints) are kept
    // for undo but are not part of execution or cycle detection.
    if (edge.invalidReason) {
      continue;
    }
    if (!known.has(edge.from.node) || !known.has(edge.to.node)) {
      throw new WorkflowEditorError(
        WORKFLOW_ERROR.NODE_TYPE_UNKNOWN,
        `dangling edge ${edge.id}`,
      );
    }
    indegree.set(edge.to.node, (indegree.get(edge.to.node) ?? 0) + 1);
    outgoing.get(edge.from.node)?.push(edge.to.node);
  }
  const ready = graph.nodes
    .filter((node) => indegree.get(node.id) === 0)
    .map((node) => node.id)
    .sort();
  const order: string[] = [];
  while (ready.length > 0) {
    const id = ready.shift() as string;
    order.push(id);
    for (const next of outgoing.get(id) ?? []) {
      const remaining = (indegree.get(next) ?? 0) - 1;
      indegree.set(next, remaining);
      if (remaining === 0) {
        ready.push(next);
        ready.sort();
      }
    }
  }
  if (order.length !== graph.nodes.length) {
    throw new WorkflowEditorError(
      WORKFLOW_ERROR.CYCLE_DETECTED,
      "workflow contains a cycle",
    );
  }
  return order;
}

/**
 * Node ids that lie on a dependency cycle (a strongly connected component
 * with more than one node, or a node with a self-loop). Nodes that merely
 * depend on a cycle are not included: they are blocked, not cyclic.
 *
 * `topologicalOrder` rejects a cyclic graph as a whole; this helper lets the
 * runtime and the canvas point at the actual offending nodes instead.
 */
export function cyclicNodeIds(graph: WorkflowGraph): Set<string> {
  const adjacency = new Map<string, string[]>();
  for (const node of graph.nodes) {
    adjacency.set(node.id, []);
  }
  for (const edge of graph.edges) {
    // An invalid preserved edge is not executed, so it cannot form a cycle.
    if (edge.invalidReason) {
      continue;
    }
    adjacency.get(edge.from.node)?.push(edge.to.node);
  }

  let index = 0;
  const indices = new Map<string, number>();
  const lowLinks = new Map<string, number>();
  const stack: string[] = [];
  const onStack = new Set<string>();
  const cyclic = new Set<string>();

  // Tarjan's strongly connected components (recursive; graphs here are
  // canvas-sized, and the depth is bounded by the node count).
  const visit = (id: string): void => {
    indices.set(id, index);
    lowLinks.set(id, index);
    index += 1;
    stack.push(id);
    onStack.add(id);
    for (const next of adjacency.get(id) ?? []) {
      if (!indices.has(next)) {
        visit(next);
        lowLinks.set(
          id,
          Math.min(lowLinks.get(id) as number, lowLinks.get(next) as number),
        );
      } else if (onStack.has(next)) {
        lowLinks.set(
          id,
          Math.min(lowLinks.get(id) as number, indices.get(next) as number),
        );
      }
    }
    if (lowLinks.get(id) !== indices.get(id)) {
      return;
    }
    const component: string[] = [];
    for (;;) {
      const member = stack.pop() as string;
      onStack.delete(member);
      component.push(member);
      if (member === id) {
        break;
      }
    }
    if (component.length > 1) {
      for (const member of component) {
        cyclic.add(member);
      }
    } else {
      const only = component[0];
      if ((adjacency.get(only) ?? []).includes(only)) {
        cyclic.add(only);
      }
    }
  };

  for (const id of adjacency.keys()) {
    if (!indices.has(id)) {
      visit(id);
    }
  }
  return cyclic;
}

/**
 * Mark edges whose endpoints no longer exist (or no longer type-check).
 * Invalid edges stay in the graph so an undo of the port change restores
 * them; the canvas paints them red and the inspector explains why.
 */
export function reconcileEdges(
  graph: WorkflowGraph,
  manifests: ManifestLookup,
): WorkflowGraph {
  let changed = false;
  const edges = graph.edges.map((edge) => {
    const source = findNode(graph, edge.from.node);
    const target = findNode(graph, edge.to.node);
    const sourceManifest = source ? manifests.get(source.kind) : undefined;
    const targetManifest = target ? manifests.get(target.kind) : undefined;
    let invalidReason: string | null = null;
    if (!source || !target) {
      invalidReason = `${WORKFLOW_ERROR.NODE_TYPE_UNKNOWN}: dangling edge endpoint`;
    } else if (!sourceManifest || !targetManifest) {
      invalidReason = `${WORKFLOW_ERROR.NODE_TYPE_UNKNOWN}: unknown node type`;
    } else {
      const output = findPort(sourceManifest, "output", edge.from.port, (source?.params ?? {}) as Record<string, unknown>);
      const input = findPort(targetManifest, "input", edge.to.port, (target?.params ?? {}) as Record<string, unknown>);
      if (!output || !input) {
        invalidReason = `${WORKFLOW_ERROR.PORT_INCOMPATIBLE}: port no longer exists`;
      } else if (!portTypeAccepts(input.type, output.type)) {
        invalidReason = `${WORKFLOW_ERROR.PORT_INCOMPATIBLE}: ${incompatiblePortReason(
          input.type,
          output.type,
        )}`;
      }
    }
    if ((edge.invalidReason ?? null) !== invalidReason) {
      changed = true;
      return { ...edge, invalidReason };
    }
    return edge;
  });
  return changed ? { ...graph, edges } : graph;
}

/** Edges whose endpoint port spec is missing (used by the inspector). */
export function invalidEdges(graph: WorkflowGraph): GraphEdge[] {
  return graph.edges.filter((edge) => Boolean(edge.invalidReason));
}

/** Incoming/outgoing edges of one node. */
export function edgesOfNode(
  graph: WorkflowGraph,
  nodeId: string,
): { incoming: GraphEdge[]; outgoing: GraphEdge[] } {
  return {
    incoming: graph.edges.filter((edge) => edge.to.node === nodeId),
    outgoing: graph.edges.filter((edge) => edge.from.node === nodeId),
  };
}

/** All nodes reachable downstream of `nodeId` (inclusive of the roots). */
export function downstreamOf(graph: WorkflowGraph, nodeIds: readonly string[]): Set<string> {
  const outgoing = new Map<string, string[]>();
  for (const edge of graph.edges) {
    if (edge.invalidReason) {
      continue;
    }
    const list = outgoing.get(edge.from.node) ?? [];
    list.push(edge.to.node);
    outgoing.set(edge.from.node, list);
  }
  const result = new Set<string>();
  const stack = [...nodeIds];
  while (stack.length > 0) {
    const id = stack.pop() as string;
    if (result.has(id)) {
      continue;
    }
    result.add(id);
    stack.push(...(outgoing.get(id) ?? []));
  }
  return result;
}
