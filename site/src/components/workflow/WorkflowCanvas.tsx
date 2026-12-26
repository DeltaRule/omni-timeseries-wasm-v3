// React Flow canvas: pan/zoom, minimap, grid, typed connection validation,
// palette drag-and-drop and the selected/coloured node and edge views.

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
} from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  useReactFlow,
  type Connection,
  type Edge,
  type EdgeTypes,
  type FinalConnectionState,
  type NodeTypes,
  type OnConnect,
  type OnConnectEnd,
  type OnEdgesChange,
  type OnNodesChange,
  type OnSelectionChangeParams,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";

import type { ConnectionCheck } from "@/lib/workflow/graph";
import { edgeColorLabel } from "@/lib/workflow/state";
import type {
  NodeManifest,
  WorkflowGraph,
} from "@/lib/workflow/types";
import type { WorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { WorkflowEdgeComponent, type WorkflowFlowEdge } from "./WorkflowEdge";
import {
  WorkflowNodeCard,
  type WorkflowFlowNode,
} from "./WorkflowNodeCard";
import { PALETTE_DRAG_TYPE } from "./WorkflowPalette";

const nodeTypes = {
  workflow: WorkflowNodeCard,
} as unknown as NodeTypes;

const edgeTypes = {
  workflow: WorkflowEdgeComponent,
} as unknown as EdgeTypes;

const EDGE_MARKER_COLORS: Record<string, string> = {
  grey: "#94a3b8",
  red: "#ef4444",
  blue: "#0ea5e9",
  amber: "#f59e0b",
  green: "#10b981",
};

const FALLBACK_MANIFEST: NodeManifest = {
  name: "unknown",
  category: "Advanced",
  description: "Unknown node type",
  inputs: [],
  outputs: [],
  params: [],
  source: { kind: "Curated" },
};

const STARTER_GRAPH: WorkflowGraph = {
  nodes: [
    {
      id: "node-1",
      kind: "input.timeseries",
      params: {},
      position: { x: 60, y: 120 },
    },
    {
      id: "node-2",
      kind: "transform.difference",
      params: { order: 1 },
      position: { x: 360, y: 120 },
    },
    {
      id: "node-3",
      kind: "output.table",
      params: {},
      position: { x: 660, y: 120 },
    },
  ],
  edges: [
    {
      id: "edge-1",
      from: { node: "node-1", port: "series" },
      to: { node: "node-2", port: "series" },
    },
    {
      id: "edge-2",
      from: { node: "node-2", port: "series" },
      to: { node: "node-3", port: "table" },
    },
  ],
};

interface WorkflowCanvasProps {
  editor: WorkflowEditor;
  reduceMotion: boolean;
}

export function WorkflowCanvas({ editor, reduceMotion }: WorkflowCanvasProps) {
  const { screenToFlowPosition } = useReactFlow();
  const lastCheckRef = useRef<ConnectionCheck | null>(null);
  const overHandleRef = useRef(false);
  const [hint, setHint] = useState<{ code: string; reason: string } | null>(null);

  useEffect(() => {
    if (!hint) {
      return;
    }
    const timer = window.setTimeout(() => setHint(null), 4000);
    return () => window.clearTimeout(timer);
  }, [hint]);

  const flowNodes = useMemo<WorkflowFlowNode[]>(
    () =>
      editor.graph.nodes.map((node) => ({
        id: node.id,
        type: "workflow" as const,
        position: node.position,
        selected: editor.selectedNodeIds.includes(node.id),
        data: {
          manifest: editor.manifests.get(node.kind) ?? FALLBACK_MANIFEST,
          runtime: editor.nodeStates[node.id] ?? {
            state: "unconfigured" as const,
            durationMs: null,
            error: null,
            startedAt: null,
            finishedAt: null,
            runId: 0,
          },
          onRerun: editor.rerunNode,
          onCancel: editor.cancelNode,
          reduceMotion,
        },
      })),
    [
      editor.graph.nodes,
      editor.manifests,
      editor.nodeStates,
      editor.selectedNodeIds,
      editor.rerunNode,
      editor.cancelNode,
      reduceMotion,
    ],
  );

  const flowEdges = useMemo<WorkflowFlowEdge[]>(
    () =>
      editor.graph.edges.map((edge) => {
        const color = editor.edgeColors[edge.id] ?? "grey";
        return {
          id: edge.id,
          type: "workflow" as const,
          source: edge.from.node,
          sourceHandle: edge.from.port,
          target: edge.to.node,
          targetHandle: edge.to.port,
          selected: editor.selectedEdgeIds.includes(edge.id),
          // React Flow focuses the edge's <g> wrapper, so the accessible
          // name must live on the edge object, not only the inner path.
          ariaLabel: `Workflow edge from ${edge.from.node} ${edge.from.port} to ${edge.to.node} ${edge.to.port}: ${color}, ${edgeColorLabel(color)}${
            edge.invalidReason ? `, ${edge.invalidReason}` : ""
          }`,
          data: {
            color,
            invalidReason: edge.invalidReason ?? null,
            reduceMotion,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            width: 14,
            height: 14,
            color: EDGE_MARKER_COLORS[color] ?? EDGE_MARKER_COLORS.grey,
          },
        };
      }),
    [
      editor.graph.edges,
      editor.edgeColors,
      editor.selectedEdgeIds,
      reduceMotion,
    ],
  );

  const onNodesChange = useCallback<OnNodesChange<WorkflowFlowNode>>(
    (changes) => {
      const positions: Record<string, { x: number; y: number }> = {};
      let dragStart = false;
      let dragEnd = false;
      let sawPosition = false;
      for (const change of changes) {
        if (change.type === "position") {
          if (change.position) {
            positions[change.id] = change.position;
            sawPosition = true;
          }
          if (change.dragging === true) {
            dragStart = true;
          }
          if (change.dragging === false) {
            dragEnd = true;
          }
        }
        // Selection is handled by onSelectionChange (authoritative full set)
        // to avoid stale incremental updates fighting the controlled state.
      }
      if (sawPosition) {
        // beginNodeDrag is idempotent: mouse drags call it on the first frame,
        // keyboard/one-shot moves call it here before the final position.
        editor.beginNodeDrag();
      }
      if (Object.keys(positions).length > 0) {
        editor.moveNodes(positions);
      }
      // End the history entry when React Flow signals drag end, or when this
      // is a one-shot position change (keyboard move, no dragging flag) so it
      // still produces an undo step.
      if (dragEnd || (sawPosition && !dragStart)) {
        editor.endNodeDrag();
      }
    },
    [editor],
  );

  const onEdgesChange = useCallback<OnEdgesChange<WorkflowFlowEdge>>(
    (_changes) => {
      // Selection is handled by onSelectionChange. Delete is handled by the
      // editor shortcuts (deleteKeyCode is disabled on the canvas).
    },
    [],
  );

  const isValidConnection = useCallback(
    (connection: Connection | Edge) => {
      const source = connection.source;
      const target = connection.target;
      const sourceHandle = connection.sourceHandle;
      const targetHandle = connection.targetHandle;
      if (!source || !target || !sourceHandle || !targetHandle) {
        // Keep the last handle validation result (the drag may still end on
        // that handle), but clear the "currently over a handle" flag so a
        // later pane/body drop is not mistaken for an invalid handle drop.
        overHandleRef.current = false;
        return false;
      }
      overHandleRef.current = true;
      const check = editor.checkConnection(
        { node: source, port: sourceHandle },
        { node: target, port: targetHandle },
      );
      lastCheckRef.current = check;
      return check.ok;
    },
    [editor],
  );

  const onConnect = useCallback<OnConnect>(
    (connection) => {
      if (
        !connection.source ||
        !connection.target ||
        !connection.sourceHandle ||
        !connection.targetHandle
      ) {
        return;
      }
      editor.connect(
        { node: connection.source, port: connection.sourceHandle },
        { node: connection.target, port: connection.targetHandle },
      );
    },
    [editor],
  );

  const onConnectStart = useCallback(() => {
    overHandleRef.current = false;
    lastCheckRef.current = null;
    setHint(null);
  }, []);

  const onConnectEnd = useCallback<OnConnectEnd>(
    (_event, connectionState: FinalConnectionState) => {
      if (connectionState.isValid) {
        lastCheckRef.current = null;
        overHandleRef.current = false;
        return;
      }
      const check = lastCheckRef.current;
      lastCheckRef.current = null;
      // Only show a reason when the drag ended on a real port target (an
      // actual invalid connection attempt). Dropping on the pane or a node
      // body cancels the drag without a specific port. The handle hover flag
      // is set by isValidConnection; toHandle is a defensive fallback when
      // React Flow reports the target handle but no hover callback ran.
      const toHandle = (connectionState as unknown as { toHandle?: unknown }).toHandle;
      const droppedOnHandle = overHandleRef.current || toHandle != null;
      overHandleRef.current = false;
      if (droppedOnHandle && check && !check.ok) {
        setHint({
          code: check.code ?? "PORT_INCOMPATIBLE",
          reason: check.reason ?? "connection is not allowed",
        });
      }
    },
    [],
  );

  const onDragOver = useCallback((event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  }, []);

  const onDrop = useCallback(
    (event: DragEvent<HTMLDivElement>) => {
      event.preventDefault();
      const kind = event.dataTransfer.getData(PALETTE_DRAG_TYPE);
      if (!kind) {
        return;
      }
      const position = screenToFlowPosition({
        x: event.clientX,
        y: event.clientY,
      });
      editor.addNode(kind, position);
    },
    [editor, screenToFlowPosition],
  );

  const onSelectionChange = useCallback(
    ({ nodes, edges }: OnSelectionChangeParams) => {
      editor.select(
        nodes.map((node) => node.id),
        edges.map((edge) => edge.id),
      );
    },
    [editor],
  );

  return (
    <div
      className="relative min-h-[420px] flex-1 overflow-hidden rounded-lg border border-slate-200 bg-slate-50"
      onDragOver={onDragOver}
      onDrop={onDrop}
      data-testid="workflow-canvas"
    >
      {hint ? (
        <div
          className="absolute left-1/2 top-2 z-20 w-max max-w-[90%] -translate-x-1/2 rounded border border-red-300 bg-red-50 px-2 py-1 text-[10px] text-red-900 shadow"
          role="tooltip"
          aria-live="assertive"
        >
          <strong className="font-mono">[{hint.code}]</strong> {hint.reason}
        </div>
      ) : null}
      <ReactFlow<WorkflowFlowNode, WorkflowFlowEdge>
        nodes={flowNodes}
        edges={flowEdges}
        nodeTypes={nodeTypes}
        edgeTypes={edgeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        onConnectStart={onConnectStart}
        isValidConnection={isValidConnection}
        onConnectEnd={onConnectEnd}
        onNodeDragStart={editor.beginNodeDrag}
        onNodeDragStop={editor.endNodeDrag}
        onSelectionChange={onSelectionChange}
        fitView
        fitViewOptions={{ padding: 0.2 }}
        minZoom={0.2}
        maxZoom={2}
        selectionOnDrag
        panOnDrag={false}
        panActivationKeyCode="Space"
        zoomOnScroll
        zoomActivationKeyCode={["Meta", "Control"]}
        zoomOnPinch
        zoomOnDoubleClick={false}
        deleteKeyCode={null}
        multiSelectionKeyCode={["Meta", "Control"]}
        connectionRadius={28}
        proOptions={{ hideAttribution: false }}
        aria-label="Workflow canvas"
      >
        <Background variant={BackgroundVariant.Dots} gap={18} size={1} />
        <MiniMap
          pannable
          zoomable
          ariaLabel="Workflow minimap"
          nodeColor={(node) => {
            const data = node.data as { runtime?: { state?: string } } | undefined;
            switch (data?.runtime?.state) {
              case "success":
                return "#10b981";
              case "error":
              case "blocked":
                return "#ef4444";
              case "running":
              case "queued":
                return "#0ea5e9";
              case "stale":
                return "#f59e0b";
              default:
                return "#cbd5e1";
            }
          }}
        />
        <Controls showInteractive={false} />
        {editor.graph.nodes.length === 0 ? (
          <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center p-4">
            <div className="pointer-events-auto max-w-sm rounded-lg border border-dashed border-slate-300 bg-white/90 p-4 text-center shadow-sm">
              <p className="text-sm font-semibold text-slate-800">
                Build a workflow
              </p>
              <p className="mt-1 text-[11px] text-slate-600">
                Drag a node from the palette, or start with a small example.
                Connect an output port (right) to a compatible input port
                (left).
              </p>
              <button
                type="button"
                onClick={() => editor.replaceGraph(STARTER_GRAPH)}
                className="mt-2 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
                aria-label="Add starter workflow example"
              >
                Add starter graph
              </button>
            </div>
          </div>
        ) : null}
      </ReactFlow>
    </div>
  );
}
