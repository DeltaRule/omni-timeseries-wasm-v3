// Custom React Flow node card: title, icon, status badge, typed ports with
// stable ids, duration and per-node rerun/cancel controls.
//
// Status is never colour-only: the badge always renders an icon and a text
// label. Port rows always show their concrete type badge (plus a hover
// tooltip); keyboard connection is handled by the accessible tree fallback,
// so the React Flow handles stay out of the tab order.

import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import {
  Play,
  Square,
  TriangleAlert,
} from "lucide-react";

import type { NodeRuntimeState } from "@/lib/workflow/runtime";
import { nodeStatusMeta } from "@/lib/workflow/state";
import type { NodeManifest } from "@/lib/workflow/types";

import {
  CATEGORY_ICONS,
  PORT_CLASSES,
  STATUS_CLASSES,
  STATUS_ICONS,
  formatDuration,
  nodeDisplayName,
} from "./workflow-meta";

export interface WorkflowNodeData extends Record<string, unknown> {
  manifest: NodeManifest;
  runtime: NodeRuntimeState;
  onRerun: (nodeId: string) => void;
  onCancel: (nodeId: string) => void;
  reduceMotion: boolean;
}

export type WorkflowFlowNode = Node<WorkflowNodeData, "workflow">;

interface PortRowProps {
  nodeId: string;
  direction: "input" | "output";
  name: string;
  type: string;
  optional: boolean;
  description: string;
}

export function PortRow({
  nodeId,
  direction,
  name,
  type,
  optional,
  description,
}: PortRowProps) {
  const isInput = direction === "input";
  const safe = (value: string) => value.replace(/[^A-Za-z0-9_-]/g, "_");
  const tooltipId = `port-tip-${safe(nodeId)}-${direction}-${safe(name)}`;
  const handle = (
    <Handle
      id={name}
      type={isInput ? "target" : "source"}
      position={isInput ? Position.Left : Position.Right}
      className="wf-handle pointer-events-auto"
      aria-label={`${name} ${direction} port, type ${type}${optional ? ", optional" : ""}`}
      title={`${name}: ${type}`}
      style={{ position: "relative", transform: "none", top: "auto", left: "auto", right: "auto" }}
    />
  );
  return (
    <div
      className={`group pointer-events-none relative flex items-center gap-1.5 text-[11px] ${
        isInput ? "" : "justify-end text-right"
      }`}
      tabIndex={0}
      aria-describedby={tooltipId}
    >
      {isInput && handle}
      <span className="truncate font-medium text-slate-700">{name}</span>
      <span
        className={`shrink-0 rounded border px-1 py-0.5 text-[9px] font-semibold uppercase tracking-wide ${
          PORT_CLASSES[type as keyof typeof PORT_CLASSES] ?? PORT_CLASSES.JSON
        }`}
      >
        {type}
      </span>
      {optional ? (
        <span className="text-[9px] text-slate-400">opt</span>
      ) : null}
      {!isInput && handle}
      <span
        id={tooltipId}
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-0 z-30 hidden w-max max-w-[240px] rounded border border-slate-300 bg-slate-900 px-2 py-1 text-[10px] leading-snug text-white shadow-lg group-hover:block group-focus-within:block"
      >
        <strong>{name}</strong>: {type}
        {optional ? " (optional)" : ""} — {description}
      </span>
    </div>
  );
}

export function NodeCardBody({
  nodeId,
  manifest,
  runtime,
  onRerun,
  onCancel,
  reduceMotion,
  selected = false,
}: {
  nodeId: string;
  manifest: NodeManifest;
  runtime: NodeRuntimeState;
  onRerun: (nodeId: string) => void;
  onCancel: (nodeId: string) => void;
  reduceMotion: boolean;
  selected?: boolean;
}) {
  const status = nodeStatusMeta(runtime.state);
  const StatusIcon = STATUS_ICONS[runtime.state];
  const CategoryIcon = CATEGORY_ICONS[manifest.category];
  const active = runtime.state === "running" || runtime.state === "queued";
  return (
    <article
      className={`wf-node-card ${selected ? "wf-node-selected" : ""} ${
        runtime.state === "error" ? "wf-node-error" : ""
      }`}
      aria-label={`${manifest.name} node, ${status.ariaLabel}`}
    >
      <header className="flex items-start gap-2 border-b border-slate-200 px-2.5 py-2">
        <span
          className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded bg-slate-100 text-slate-700"
          aria-hidden
        >
          <CategoryIcon className="h-3.5 w-3.5" aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <h3 className="truncate text-xs font-semibold text-slate-800">
            {nodeDisplayName(manifest.name)}
          </h3>
          <p className="truncate font-mono text-[9px] text-slate-500" title={manifest.name}>
            {manifest.name}
          </p>
        </div>
        <span
          className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-semibold ${
            STATUS_CLASSES[runtime.state]
          }`}
          aria-label={status.ariaLabel}
          title={status.description}
        >
          <StatusIcon
            className={`h-2.5 w-2.5 ${
              runtime.state === "running" && !reduceMotion ? "wf-spin" : ""
            }`}
            aria-hidden
          />
          {status.label}
        </span>
      </header>

      <div className="grid grid-cols-2 gap-2 px-2.5 py-2">
        <div className="space-y-1" aria-label="Input ports">
          {manifest.inputs.length === 0 ? (
            <p className="text-[10px] text-slate-400">no inputs</p>
          ) : (
            manifest.inputs.map((port) => (
              <PortRow
                key={`in:${port.name}`}
                nodeId={nodeId}
                direction="input"
                name={port.name}
                type={port.type}
                optional={port.optional}
                description={port.description}
              />
            ))
          )}
        </div>
        <div className="space-y-1" aria-label="Output ports">
          {manifest.outputs.length === 0 ? (
            <p className="text-right text-[10px] text-slate-400">no outputs</p>
          ) : (
            manifest.outputs.map((port) => (
              <PortRow
                key={`out:${port.name}`}
                nodeId={nodeId}
                direction="output"
                name={port.name}
                type={port.type}
                optional={port.optional}
                description={port.description}
              />
            ))
          )}
        </div>
      </div>

      {runtime.error ? (
        <p
          className="mx-2.5 mb-2 flex items-start gap-1 rounded border border-red-200 bg-red-50 px-1.5 py-1 text-[10px] leading-snug text-red-800"
          title={runtime.error}
          role="alert"
        >
          <TriangleAlert className="mt-0.5 h-3 w-3 shrink-0" aria-hidden />
          <span className="line-clamp-2">{runtime.error}</span>
        </p>
      ) : null}

      <footer className="flex items-center justify-between gap-2 border-t border-slate-200 px-2.5 py-1.5 text-[10px] text-slate-500">
        <span aria-label={`Duration ${formatDuration(runtime.durationMs)}`}>
          {formatDuration(runtime.durationMs)}
        </span>
        <span className="flex items-center gap-1">
          <button
            type="button"
            className="nodrag rounded p-1 text-slate-600 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 disabled:opacity-40"
            aria-label={`Force rerun ${manifest.name}`}
            title="Force rerun this node and stale downstream"
            onClick={(event) => {
              event.stopPropagation();
              onRerun(nodeId);
            }}
            disabled={active}
          >
            <Play className="h-3 w-3" aria-hidden />
          </button>
          <button
            type="button"
            className="nodrag rounded p-1 text-slate-600 hover:bg-red-50 hover:text-red-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500 disabled:opacity-40"
            aria-label={`Cancel ${manifest.name}`}
            title="Cancel this node"
            onClick={(event) => {
              event.stopPropagation();
              onCancel(nodeId);
            }}
            disabled={!active}
          >
            <Square className="h-3 w-3" aria-hidden />
          </button>
        </span>
      </footer>
    </article>
  );
}

/** React Flow adapter: reads the per-node data and forwards the node id. */
export function WorkflowNodeCard({ id, data, selected }: NodeProps<WorkflowFlowNode>) {
  return (
    <NodeCardBody
      nodeId={id}
      manifest={data.manifest}
      runtime={data.runtime}
      selected={selected}
      reduceMotion={data.reduceMotion}
      onRerun={data.onRerun}
      onCancel={data.onCancel}
    />
  );
}
