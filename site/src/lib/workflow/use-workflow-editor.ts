// The Workflow editor's headless state machine: graph + history + selection
// + clipboard + live runtime. Kept independent of React Flow so every
// interaction can be unit-tested with renderHook and reused by the canvas,
// the inspector and the accessible tree fallback.

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";

import { NODE_CATALOG, defaultParams } from "./catalog";
import {
  copySelection,
  duplicateSelection,
  pasteClipboard,
  type ClipboardPayload,
} from "./clipboard";
import {
  addEdge,
  manifestMap,
  nextNodeId,
  reconcileEdges,
  validateConnection,
  type ConnectionCheck,
  type ManifestLookup,
} from "./graph";
import { HistoryStack } from "./history";
import {
  WorkflowRuntime,
  type NodeExecutor,
  type NodeRuntimeState,
  type WorkflowRuntimeSnapshot,
} from "./runtime";
import {
  WORKFLOW_ERROR,
  workflowErrorText,
  type EdgeColor,
  type GraphEdge,
  type GraphNode,
  type NodeManifest,
  type Point,
  type PortRef,
  type WorkflowGraph,
} from "./types";

export interface WorkflowNotice {
  id: number;
  kind: "info" | "error";
  code: string | null;
  message: string;
}

export interface WorkflowEditorOptions {
  catalog?: readonly NodeManifest[];
  executor?: NodeExecutor;
  initialGraph?: WorkflowGraph;
  historyLimit?: number;
  maxConcurrent?: number;
}

export interface WorkflowEditor {
  graph: WorkflowGraph;
  manifests: ManifestLookup;
  catalog: readonly NodeManifest[];
  selectedNodeIds: string[];
  selectedEdgeIds: string[];
  live: boolean;
  notice: WorkflowNotice | null;
  nodeStates: Record<string, NodeRuntimeState>;
  edgeColors: Record<string, EdgeColor>;
  outputs: WorkflowRuntimeSnapshot["outputs"];
  logs: WorkflowRuntimeSnapshot["logs"];
  running: boolean;
  canUndo: boolean;
  canRedo: boolean;
  canPaste: boolean;
  checkConnection: (from: PortRef, to: PortRef) => ConnectionCheck;
  addNode: (kind: string, position?: Point) => string | null;
  connect: (from: PortRef, to: PortRef) => boolean;
  deleteItems: (nodeIds: readonly string[], edgeIds?: readonly string[]) => void;
  deleteSelection: () => void;
  select: (nodeIds: readonly string[], edgeIds?: readonly string[]) => void;
  beginNodeDrag: () => void;
  moveNodes: (positions: Record<string, Point>) => void;
  endNodeDrag: () => void;
  updateParams: (nodeId: string, params: Record<string, unknown>) => void;
  updateNodeUi: (nodeId: string, ui: Record<string, unknown>) => void;
  undo: () => void;
  redo: () => void;
  copySelection: () => void;
  paste: () => void;
  duplicate: () => void;
  setLive: (live: boolean) => void;
  toggleLive: () => void;
  runOnce: () => void;
  rerunNode: (nodeId: string) => void;
  cancelNode: (nodeId: string) => void;
  invalidateAll: () => void;
  dismissNotice: () => void;
  replaceGraph: (graph: WorkflowGraph) => void;
}

function sameGraph(left: WorkflowGraph, right: WorkflowGraph): boolean {
  return (
    left === right ||
    JSON.stringify(left) === JSON.stringify(right)
  );
}

function defaultPosition(graph: WorkflowGraph): Point {
  // Nodes may have been deleted, so `nodes.length` is not a free slot: scan
  // from that index for the first unoccupied grid cell instead of landing on
  // top of an existing node.
  const occupied = new Set(
    graph.nodes.map((node) => `${node.position.x}:${node.position.y}`),
  );
  let index = 0;
  for (let guard = 0; guard < 10_000; guard += 1, index += 1) {
    const candidate = {
      x: 80 + (index % 4) * 280,
      y: 80 + Math.floor(index / 4) * 200,
    };
    if (!occupied.has(`${candidate.x}:${candidate.y}`)) {
      return candidate;
    }
  }
  return { x: 80, y: 80 };
}


function isJsonValue(value: unknown): value is import("./types").JsonValue {
  if (value === null) return true;
  switch (typeof value) {
    case "string":
    case "boolean":
      return true;
    case "number":
      return Number.isFinite(value);
    case "object":
      if (Array.isArray(value)) return value.every(isJsonValue);
      if (value !== null) {
        return Object.values(value as Record<string, unknown>).every(isJsonValue);
      }
      return false;
    default:
      return false;
  }
}

export function useWorkflowEditor(
  options: WorkflowEditorOptions = {},
): WorkflowEditor {
  const catalog = options.catalog ?? NODE_CATALOG;
  const manifests = useMemo(() => manifestMap(catalog), [catalog]);
  const [graph, setGraph] = useState<WorkflowGraph>(
    () => options.initialGraph ?? { nodes: [], edges: [] },
  );
  const graphRef = useRef(graph);
  graphRef.current = graph;
  const historyRef = useRef<HistoryStack<WorkflowGraph> | null>(null);
  historyRef.current ??= new HistoryStack(options.historyLimit ?? 100);
  const [historyVersion, setHistoryVersion] = useState(0);
  const [selectedNodeIds, setSelectedNodeIds] = useState<string[]>([]);
  const [selectedEdgeIds, setSelectedEdgeIds] = useState<string[]>([]);
  const [notice, setNotice] = useState<WorkflowNotice | null>(null);
  const noticeIdRef = useRef(0);
  const clipboardRef = useRef<ClipboardPayload | null>(null);
  const pasteCountRef = useRef(0);
  const [canPaste, setCanPaste] = useState(false);
  const dragSnapshotRef = useRef<WorkflowGraph | null>(null);

  const executorRef = useRef<NodeExecutor | null>(options.executor ?? null);
  executorRef.current = options.executor ?? null;

  const [runtime] = useState(
    () =>
      new WorkflowRuntime({
        manifests,
        maxConcurrent: options.maxConcurrent ?? 2,
        executor: (node, inputs, context) => {
          const executor = executorRef.current;
          if (!executor) {
            return Promise.reject(
              new Error(`No executor is configured for ${node.kind}`),
            );
          }
          return executor(node, inputs, context);
        },
      }),
  );

  const runtimeSnapshot = useSyncExternalStore(
    runtime.subscribe,
    runtime.getSnapshot,
    runtime.getSnapshot,
  );

  // StrictMode replays effects (setup -> cleanup -> setup) in development;
  // resume() re-arms the runtime so the second setup is not permanently
  // disposed and Run/Live keep working.
  useEffect(() => {
    runtime.resume();
    return () => runtime.dispose();
  }, [runtime]);

  useEffect(() => {
    runtime.setManifests(manifests);
  }, [runtime, manifests]);

  useEffect(() => {
    runtime.setGraph(graph);
  }, [runtime, graph]);

  const showNotice = useCallback(
    (kind: WorkflowNotice["kind"], message: string, code: string | null = null) => {
      noticeIdRef.current += 1;
      setNotice({ id: noticeIdRef.current, kind, code, message });
    },
    [],
  );

  const showError = useCallback(
    (error: unknown) => {
      const code =
        error && typeof error === "object" && "code" in error
          ? String((error as { code?: unknown }).code)
          : null;
      showNotice("error", workflowErrorText(error), code);
    },
    [showNotice],
  );

  const applyGraph = useCallback((next: WorkflowGraph) => {
    graphRef.current = next;
    setGraph(next);
  }, []);

  const commit = useCallback((next: WorkflowGraph) => {
    historyRef.current?.record(graphRef.current);
    applyGraph(next);
    setHistoryVersion((version) => version + 1);
  }, [applyGraph]);

  // Dynamic ports: when a manifest changes, incident edges to removed ports
  // are kept (red) rather than deleted, so undo can restore both together.
  useEffect(() => {
    const reconciled = reconcileEdges(graphRef.current, manifests);
    if (reconciled !== graphRef.current) {
      applyGraph(reconciled);
    }
  }, [applyGraph, manifests]);

  const select = useCallback(
    (nodeIds: readonly string[], edgeIds: readonly string[] = []) => {
      setSelectedNodeIds((current) =>
        current.length === nodeIds.length &&
        current.every((id, index) => id === nodeIds[index])
          ? current
          : [...nodeIds],
      );
      setSelectedEdgeIds((current) =>
        current.length === edgeIds.length &&
        current.every((id, index) => id === edgeIds[index])
          ? current
          : [...edgeIds],
      );
    },
    [],
  );

  const checkConnection = useCallback(
    (from: PortRef, to: PortRef) =>
      validateConnection(graphRef.current, manifests, from, to),
    [manifests],
  );

  const addNode = useCallback(
    (kind: string, position?: Point): string | null => {
      const current = graphRef.current;
      const manifest = catalog.find((entry) => entry.name === kind);
      if (!manifest) {
        showNotice(
          "error",
          `[${WORKFLOW_ERROR.NODE_TYPE_UNKNOWN}] node type ${kind} is not in the catalogue`,
          WORKFLOW_ERROR.NODE_TYPE_UNKNOWN,
        );
        return null;
      }
      const id = nextNodeId(current);
      const node: GraphNode = {
        id,
        kind,
        params: defaultParams(manifest),
        position: position ?? defaultPosition(current),
      };
      commit({ ...current, nodes: [...current.nodes, node] });
      select([id]);
      showNotice("info", `Added ${kind} (${id})`);
      return id;
    },
    [catalog, commit, select, showNotice],
  );

  const connect = useCallback(
    (from: PortRef, to: PortRef): boolean => {
      try {
        const next = addEdge(graphRef.current, manifests, from, to);
        commit(next);
        showNotice("info", `Connected ${from.node}:${from.port} -> ${to.node}:${to.port}`);
        return true;
      } catch (error) {
        showError(error);
        return false;
      }
    },
    [commit, manifests, showError, showNotice],
  );

  const deleteItems = useCallback(
    (nodeIds: readonly string[], edgeIds: readonly string[] = []) => {
      const current = graphRef.current;
      const selectedNodes = new Set(nodeIds);
      const selectedEdges = new Set(edgeIds);
      if (selectedNodes.size === 0 && selectedEdges.size === 0) {
        return;
      }
      const nodes = current.nodes.filter((node) => !selectedNodes.has(node.id));
      const edges = current.edges.filter(
        (edge) =>
          !selectedEdges.has(edge.id) &&
          !selectedNodes.has(edge.from.node) &&
          !selectedNodes.has(edge.to.node),
      );
      const next = { nodes, edges };
      if (!sameGraph(next, current)) {
        commit(next);
      }
      select([], []);
    },
    [commit, select],
  );

  const deleteSelection = useCallback(() => {
    deleteItems(selectedNodeIds, selectedEdgeIds);
  }, [deleteItems, selectedEdgeIds, selectedNodeIds]);

  const beginNodeDrag = useCallback(() => {
    // Only the first drag start in a multi-node drag may capture the
    // pre-drag snapshot; later starts must not overwrite it.
    if (dragSnapshotRef.current === null) {
      dragSnapshotRef.current = graphRef.current;
    }
  }, []);

  const moveNodes = useCallback(
    (positions: Record<string, Point>) => {
      const current = graphRef.current;
      applyGraph({
        ...current,
        nodes: current.nodes.map((node) =>
          positions[node.id] ? { ...node, position: positions[node.id] } : node,
        ),
      });
    },
    [applyGraph],
  );

  const endNodeDrag = useCallback(() => {
    const snapshot = dragSnapshotRef.current;
    dragSnapshotRef.current = null;
    if (snapshot && !sameGraph(snapshot, graphRef.current)) {
      historyRef.current?.record(snapshot);
      setHistoryVersion((version) => version + 1);
    }
  }, []);

  const updateParams = useCallback(
    (nodeId: string, params: Record<string, unknown>) => {
      const current = graphRef.current;
      // `undefined` means "use the manifest default": drop the key instead
      // of storing an empty string or an undefined value.
      const cleaned: Record<string, unknown> = {};
      for (const [key, value] of Object.entries(params)) {
        if (value === undefined) {
          continue;
        }
        // Drop anything that is not finite JSON so fingerprints and
        // clipboard round-trips never throw on BigInt/circular/function.
        if (!isJsonValue(value)) {
          continue;
        }
        cleaned[key] = value;
      }
      const next: WorkflowGraph = {
        ...current,
        nodes: current.nodes.map((node) =>
          node.id === nodeId
            ? { ...node, params: cleaned as GraphNode["params"] }
            : node,
        ),
      };
      const reconciled = reconcileEdges(next, manifests);
      if (sameGraph(reconciled, current)) return;
      commit(reconciled);
    },
    [commit, manifests],
  );

  const updateNodeUi = useCallback(
    (nodeId: string, ui: Record<string, unknown>) => {
      const current = graphRef.current;
      const next: WorkflowGraph = {
        ...current,
        nodes: current.nodes.map((node) =>
          node.id === nodeId
            ? { ...node, ui: { ...(node.ui ?? {}), ...ui } as GraphNode["ui"] }
            : node,
        ),
      };
      // UI-only state (such as output visibility) must not pollute the undo stack.
      const reconciled = reconcileEdges(next, manifests);
      if (sameGraph(reconciled, current)) return;
      applyGraph(reconciled);
    },
    [applyGraph, manifests],
  );

  const undo = useCallback(() => {
    try {
      const previous = historyRef.current?.undo(graphRef.current);
      if (previous !== undefined) {
        // A manifest may have changed since the snapshot was recorded:
        // restore it through reconciliation so removed ports mark their
        // edges invalid (red) instead of resurrecting a silently valid edge.
        applyGraph(reconcileEdges(previous, manifests));
        setHistoryVersion((version) => version + 1);
        select([], []);
      }
    } catch (error) {
      showError(error);
    }
  }, [applyGraph, manifests, select, showError]);

  const redo = useCallback(() => {
    try {
      const next = historyRef.current?.redo(graphRef.current);
      if (next !== undefined) {
        applyGraph(reconcileEdges(next, manifests));
        setHistoryVersion((version) => version + 1);
        select([], []);
      }
    } catch (error) {
      showError(error);
    }
  }, [applyGraph, manifests, select, showError]);

  const copy = useCallback(() => {
    try {
      clipboardRef.current = copySelection(
        graphRef.current,
        selectedNodeIds,
        selectedEdgeIds,
      );
      pasteCountRef.current = 0;
      setCanPaste(true);
      showNotice(
        "info",
        `Copied ${clipboardRef.current.nodes.length} node(s) and ${clipboardRef.current.edges.length} edge(s)`,
      );
    } catch (error) {
      showError(error);
    }
  }, [selectedEdgeIds, selectedNodeIds, showError, showNotice]);

  const paste = useCallback(() => {
    const payload = clipboardRef.current;
    if (!payload) {
      showNotice(
        "error",
        `[${WORKFLOW_ERROR.CLIPBOARD_INVALID}] clipboard is empty`,
        WORKFLOW_ERROR.CLIPBOARD_INVALID,
      );
      return;
    }
    try {
      const nextPasteCount = pasteCountRef.current + 1;
      const result = pasteClipboard(
        graphRef.current,
        payload,
        manifests,
        32 * nextPasteCount,
      );
      pasteCountRef.current = nextPasteCount;
      commit(reconcileEdges(result.graph, manifests));
      select(result.nodeIds, result.edgeIds);
      showNotice("info", `Pasted ${result.nodeIds.length} node(s)`);
    } catch (error) {
      showError(error);
    }
  }, [commit, manifests, select, showError, showNotice]);

  const duplicate = useCallback(() => {
    try {
      const result = duplicateSelection(
        graphRef.current,
        manifests,
        selectedNodeIds,
        selectedEdgeIds,
      );
      commit(reconcileEdges(result.graph, manifests));
      select(result.nodeIds, result.edgeIds);
      showNotice("info", `Duplicated ${result.nodeIds.length} node(s)`);
    } catch (error) {
      showError(error);
    }
  }, [commit, manifests, select, selectedEdgeIds, selectedNodeIds, showError, showNotice]);

  const setLive = useCallback(
    (next: boolean) => {
      runtime.setLive(next);
    },
    [runtime],
  );

  const toggleLive = useCallback(() => {
    runtime.setLive(!runtime.isLive());
  }, [runtime]);

  const runOnce = useCallback(() => {
    runtime.runOnce();
  }, [runtime]);

  const rerunNode = useCallback(
    (nodeId: string) => {
      // The runtime invalidates and cancels descendants itself, in one
      // consistent step (see WorkflowRuntime.rerunNode).
      runtime.rerunNode(nodeId);
    },
    [runtime],
  );

  const invalidateAll = useCallback(() => {
    runtime.invalidateAll();
  }, [runtime]);

  const cancelNode = useCallback(
    (nodeId: string) => {
      runtime.cancelNode(nodeId);
    },
    [runtime],
  );

  const replaceGraph = useCallback(
    (next: WorkflowGraph) => {
      commit(reconcileEdges(next, manifests));
      select([], []);
    },
    [commit, manifests, select],
  );

  const dismissNotice = useCallback(() => setNotice(null), []);

  // Keep selections pointing at nodes that still exist after undo/delete.
  useEffect(() => {
    const nodeIds = new Set(graph.nodes.map((node) => node.id));
    const edgeIds = new Set(graph.edges.map((edge) => edge.id));
    setSelectedNodeIds((current) =>
      current.every((id) => nodeIds.has(id))
        ? current
        : current.filter((id) => nodeIds.has(id)),
    );
    setSelectedEdgeIds((current) =>
      current.every((id) => edgeIds.has(id))
        ? current
        : current.filter((id) => edgeIds.has(id)),
    );
  }, [graph]);

  void historyVersion;

  return {
    graph,
    manifests,
    catalog,
    selectedNodeIds,
    selectedEdgeIds,
    live: runtimeSnapshot.live,
    notice,
    nodeStates: runtimeSnapshot.nodeStates,
    edgeColors: runtimeSnapshot.edgeColors,
    outputs: runtimeSnapshot.outputs,
    logs: runtimeSnapshot.logs,
    running: runtimeSnapshot.running,
    canUndo: historyRef.current.canUndo(),
    canRedo: historyRef.current.canRedo(),
    canPaste,
    checkConnection,
    addNode,
    connect,
    deleteItems,
    deleteSelection,
    select,
    beginNodeDrag,
    moveNodes,
    endNodeDrag,
    updateParams,
    updateNodeUi,
    undo,
    redo,
    copySelection: copy,
    paste,
    duplicate,
    setLive,
    toggleLive,
    runOnce,
    rerunNode,
    cancelNode,
    invalidateAll,
    dismissNotice,
    replaceGraph,
  };
}

/** Edge ids of the currently selected nodes (for keyboard copy). */
export function edgesForSelection(
  graph: WorkflowGraph,
  nodeIds: readonly string[],
): GraphEdge[] {
  const selected = new Set(nodeIds);
  return graph.edges.filter(
    (edge) => selected.has(edge.from.node) || selected.has(edge.to.node),
  );
}
