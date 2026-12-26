// Copy / paste / duplicate with strict clipboard validation.
//
// The clipboard is an in-memory JSON payload (it can also be round-tripped
// through text). A pasted subgraph receives fresh node/edge ids, keeps
// internal edges only, and is offset from the source so it is visible.
// Malformed payloads raise the ticket's exact CLIPBOARD_INVALID code.

import { nextNodeId, validateConnection } from "./graph";
import type { ManifestLookup } from "./graph";
import {
  WORKFLOW_ERROR,
  WorkflowEditorError,
  type GraphEdge,
  type GraphNode,
  type JsonValue,
  type WorkflowGraph,
} from "./types";

export const CLIPBOARD_VERSION = 1 as const;

/** Reasonable import limits so a hostile/large clipboard cannot freeze the UI. */
export const CLIPBOARD_MAX_NODES = 1000;
export const CLIPBOARD_MAX_EDGES = 5000;
export const CLIPBOARD_MAX_STRING = 10_000;
export const CLIPBOARD_MAX_DEPTH = 32;

export interface ClipboardPayload {
  version: typeof CLIPBOARD_VERSION;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface PasteResult {
  graph: WorkflowGraph;
  nodeIds: string[];
  edgeIds: string[];
}

function invalid(message: string): never {
  throw new WorkflowEditorError(
    WORKFLOW_ERROR.CLIPBOARD_INVALID,
    `clipboard is invalid: ${message}`,
  );
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isJsonValue(value: unknown, depth = 0): value is JsonValue {
  if (depth > CLIPBOARD_MAX_DEPTH) {
    return false;
  }
  if (
    value === null ||
    typeof value === "string" ||
    typeof value === "boolean"
  ) {
    if (typeof value === "string" && value.length > CLIPBOARD_MAX_STRING) {
      return false;
    }
    return true;
  }
  if (typeof value === "number") {
    return Number.isFinite(value);
  }
  if (Array.isArray(value)) {
    return value.every((entry) => isJsonValue(entry, depth + 1));
  }
  if (isPlainObject(value)) {
    return Object.values(value).every((entry) => isJsonValue(entry, depth + 1));
  }
  return false;
}

/** Copy the selected nodes plus edges fully inside the selection. */
export function copySelection(
  graph: WorkflowGraph,
  nodeIds: readonly string[],
  edgeIds: readonly string[] = [],
): ClipboardPayload {
  const selected = new Set(nodeIds);
  const extraEdges = new Set(edgeIds);
  // An explicitly selected edge brings its endpoints along: an edge
  // without nodes would be unpasteable.
  for (const edge of graph.edges) {
    if (extraEdges.has(edge.id)) {
      const sourceExists = graph.nodes.some((node) => node.id === edge.from.node);
      const targetExists = graph.nodes.some((node) => node.id === edge.to.node);
      if (sourceExists && targetExists) {
        selected.add(edge.from.node);
        selected.add(edge.to.node);
      }
    }
  }
  const nodes = graph.nodes.filter((node) => selected.has(node.id));
  const edges = graph.edges.filter(
    (edge) => selected.has(edge.from.node) && selected.has(edge.to.node),
  );
  if (nodes.length === 0 && edges.length === 0) {
    invalid("nothing is selected");
  }
  return structuredCloneJson({ version: CLIPBOARD_VERSION, nodes, edges });
}

/** Deep JSON clone that rejects non-JSON content. */
function structuredCloneJson<T>(value: T): T {
  try {
    return JSON.parse(JSON.stringify(value)) as T;
  } catch {
    invalid("payload is not JSON");
  }
}

/** Validate an untrusted payload (parsed JSON or another tab's clipboard). */
export function parseClipboard(value: unknown): ClipboardPayload {
  if (!isPlainObject(value)) {
    invalid("expected an object");
  }
  if (value.version !== CLIPBOARD_VERSION) {
    invalid(`unsupported version ${String(value.version)}`);
  }
  if (!Array.isArray(value.nodes) || !Array.isArray(value.edges)) {
    invalid("nodes and edges must be arrays");
  }
  if (value.nodes.length > CLIPBOARD_MAX_NODES) {
    invalid(`too many nodes (${value.nodes.length} > ${CLIPBOARD_MAX_NODES})`);
  }
  if (value.edges.length > CLIPBOARD_MAX_EDGES) {
    invalid(`too many edges (${value.edges.length} > ${CLIPBOARD_MAX_EDGES})`);
  }
  const seen = new Set<string>();
  const nodes: GraphNode[] = value.nodes.map((raw) => {
    if (!isPlainObject(raw)) {
      invalid("node must be an object");
    }
    const { id, kind, params, position } = raw;
    if (typeof id !== "string" || id === "") {
      invalid("node id must be a non-empty string");
    }
    if (id.length > CLIPBOARD_MAX_STRING) {
      invalid("node id is too long");
    }
    if (seen.has(id)) {
      invalid(`duplicate node id ${id}`);
    }
    seen.add(id);
    if (typeof kind !== "string" || kind === "") {
      invalid("node kind must be a non-empty string");
    }
    if (kind.length > CLIPBOARD_MAX_STRING) {
      invalid("node kind is too long");
    }
    if (!isPlainObject(params) || !isJsonValue(params)) {
      invalid("node params must be finite JSON");
    }
    if (!isPlainObject(position)) {
      invalid("node position must be an object");
    }
    const x = position.x;
    const y = position.y;
    if (typeof x !== "number" || typeof y !== "number" || !Number.isFinite(x) || !Number.isFinite(y)) {
      invalid("node position must be finite x/y");
    }
    return {
      id,
      kind,
      params: params as Record<string, JsonValue>,
      position: { x, y },
    };
  });
  const edgeIds = new Set<string>();
  const edges: GraphEdge[] = value.edges.map((raw) => {
    if (!isPlainObject(raw)) {
      invalid("edge must be an object");
    }
    const { id, from, to, invalidReason } = raw;
    if (typeof id !== "string" || id === "") {
      invalid("edge id must be a non-empty string");
    }
    if (edgeIds.has(id)) {
      invalid(`duplicate edge id ${id}`);
    }
    edgeIds.add(id);
    const refs: Record<"from" | "to", { node: string; port: string }> = {
      from: { node: "", port: "" },
      to: { node: "", port: "" },
    };
    for (const [side, ref] of [
      ["from", from],
      ["to", to],
    ] as const) {
      if (
        !isPlainObject(ref) ||
        typeof ref.node !== "string" ||
        typeof ref.port !== "string" ||
        ref.node === "" ||
        ref.port === ""
      ) {
        invalid(`edge ${side} must be { node, port } strings`);
      }
      if (!seen.has(ref.node)) {
        invalid(`edge ${side} references uncopied node ${ref.node}`);
      }
      refs[side] = { node: ref.node, port: ref.port };
    }
    return {
      id,
      from: refs.from,
      to: refs.to,
      ...(typeof invalidReason === "string" ? { invalidReason } : {}),
    };
  });
  return { version: CLIPBOARD_VERSION, nodes, edges };
}

export function serializeClipboard(payload: ClipboardPayload): string {
  return JSON.stringify(payload);
}

export function deserializeClipboard(text: string): ClipboardPayload {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    invalid("not JSON text");
  }
  return parseClipboard(parsed);
}

function allocateIds(
  prefix: string,
  used: Set<string>,
  count: number,
): string[] {
  const ids: string[] = [];
  let index = 1;
  while (ids.length < count) {
    const candidate = `${prefix}-${index}`;
    index += 1;
    if (!used.has(candidate)) {
      used.add(candidate);
      ids.push(candidate);
    }
  }
  return ids;
}

/**
 * Nudge the paste offset until no pasted node lands exactly on an existing
 * one. Without this, pasting the same clipboard twice stacks the second copy
 * on the first and the user cannot tell that anything was pasted.
 */
function resolvePasteOffset(
  graph: WorkflowGraph,
  payload: ClipboardPayload,
  requested: number,
): number {
  const occupied = new Set(
    graph.nodes.map((node) => `${node.position.x}:${node.position.y}`),
  );
  const step = requested > 0 ? requested : 32;
  let offset = requested;
  let guard = 0;
  const collides = () =>
    payload.nodes.some((node) =>
      occupied.has(`${node.position.x + offset}:${node.position.y + offset}`),
    );
  while (collides() && guard < 1000) {
    offset += step;
    guard += 1;
  }
  return offset;
}

/**
 * Paste a validated payload into the graph with fresh ids and an offset.
 * `manifests` is used to reject node kinds this build no longer knows.
 */
export function pasteClipboard(
  graph: WorkflowGraph,
  payload: ClipboardPayload,
  manifests: ManifestLookup,
  offset = 32,
): PasteResult {
  offset = resolvePasteOffset(graph, payload, offset);
  const usedNodes = new Set(graph.nodes.map((node) => node.id));
  const nodeIds = allocateIds("node", usedNodes, payload.nodes.length);
  const idMap = new Map<string, string>();
  payload.nodes.forEach((node, index) => idMap.set(node.id, nodeIds[index]));
  for (const node of payload.nodes) {
    if (!manifests.has(node.kind)) {
      throw new WorkflowEditorError(
        WORKFLOW_ERROR.NODE_TYPE_UNKNOWN,
        `clipboard node type ${node.kind} is not in this catalogue`,
      );
    }
  }
  const pastedNodes: GraphNode[] = payload.nodes.map((node, index) => ({
    ...structuredCloneJson(node),
    id: nodeIds[index],
    position: { x: node.position.x + offset, y: node.position.y + offset },
  }));
  const usedEdges = new Set(graph.edges.map((edge) => edge.id));
  const edgeIds = allocateIds("edge", usedEdges, payload.edges.length);
  // Validate every preserved-valid pasted edge against the graph being
  // built so a hostile clipboard cannot introduce cycles, duplicate target
  // inputs or type-incompatible connections.
  const pastedEdges: GraphEdge[] = [];
  const workingGraph: WorkflowGraph = {
    nodes: [...graph.nodes, ...pastedNodes],
    edges: [...graph.edges],
  };
  for (let index = 0; index < payload.edges.length; index += 1) {
    const edge = payload.edges[index];
    const fromNode = idMap.get(edge.from.node) as string;
    const toNode = idMap.get(edge.to.node) as string;
    const pastedEdge: GraphEdge = {
      id: edgeIds[index],
      from: { node: fromNode, port: edge.from.port },
      to: { node: toNode, port: edge.to.port },
      ...(edge.invalidReason ? { invalidReason: edge.invalidReason } : {}),
    };
    if (!edge.invalidReason) {
      const check = validateConnection(workingGraph, manifests, pastedEdge.from, pastedEdge.to);
      if (!check.ok) {
        throw new WorkflowEditorError(
          (check.code ?? WORKFLOW_ERROR.PORT_INCOMPATIBLE) as any,
          check.reason ?? "invalid pasted connection",
        );
      }
    } else {
      // Preserved-invalid edges still occupy their target input, so a
      // pasted duplicate cannot land on top of an existing connection.
      const occupied = workingGraph.edges.find(
        (existing) =>
          existing.to.node === pastedEdge.to.node &&
          existing.to.port === pastedEdge.to.port,
      );
      if (occupied) {
        throw new WorkflowEditorError(
          WORKFLOW_ERROR.PORT_INCOMPATIBLE,
          `input ${pastedEdge.to.node}:${pastedEdge.to.port} is already connected`,
        );
      }
    }
    pastedEdges.push(pastedEdge);
    workingGraph.edges = [...workingGraph.edges, pastedEdge];
  }
  return {
    graph: {
      nodes: [...graph.nodes, ...pastedNodes],
      edges: [...graph.edges, ...pastedEdges],
    },
    nodeIds,
    edgeIds,
  };
}

/** Copy + paste the current selection in one step. */
export function duplicateSelection(
  graph: WorkflowGraph,
  manifests: ManifestLookup,
  nodeIds: readonly string[],
  edgeIds: readonly string[] = [],
  offset = 32,
): PasteResult {
  const payload = copySelection(graph, nodeIds, edgeIds);
  return pasteClipboard(graph, payload, manifests, offset);
}

/** Fresh id for a node being added (kept here for deterministic tests). */
export function newNodeId(graph: WorkflowGraph): string {
  return nextNodeId(graph);
}
