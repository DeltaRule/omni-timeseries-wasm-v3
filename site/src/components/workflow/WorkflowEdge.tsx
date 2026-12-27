// Coloured edge with an inline error badge for invalid connections.
// Colour is reinforced by the badge text and the edge's accessible label.

import {
  BaseEdge,
  EdgeLabelRenderer,
  getBezierPath,
  type Edge,
  type EdgeProps,
} from "@xyflow/react";

import type { EdgeColor } from "@/lib/workflow/types";

import { EDGE_COLOR_CLASSES } from "./workflow-meta";

export interface WorkflowEdgeData extends Record<string, unknown> {
  color: EdgeColor;
  invalidReason?: string | null;
  reduceMotion: boolean;
}

export type WorkflowFlowEdge = Edge<WorkflowEdgeData, "workflow">;

export function WorkflowEdgeComponent({
  id,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  markerEnd,
  data,
}: EdgeProps<WorkflowFlowEdge>) {
  const [path, labelX, labelY] = getBezierPath({
    sourceX,
    sourceY,
    sourcePosition,
    targetX,
    targetY,
    targetPosition,
  });
  const color = data?.color ?? "grey";
  const invalidReason = data?.invalidReason ?? null;
  return (
    <>
      <BaseEdge
        id={id}
        path={path}
        markerEnd={markerEnd}
        className={`wf-edge ${EDGE_COLOR_CLASSES[color] ?? "wf-edge-grey"} ${
          color === "blue" && !data?.reduceMotion ? "wf-edge-active" : ""
        }`}
        aria-label={`Workflow edge, ${color}${
          invalidReason ? `, ${invalidReason}` : ""
        }`}
      />
      {invalidReason ? (
        <EdgeLabelRenderer>
          <div
            className="nodrag nopan pointer-events-none absolute rounded border border-red-300 bg-red-50 px-1.5 py-0.5 text-[9px] font-semibold text-red-800 shadow-sm"
            style={{
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
            }}
            role="status"
          >
            {invalidReason}
          </div>
        </EdgeLabelRenderer>
      ) : null}
    </>
  );
}
