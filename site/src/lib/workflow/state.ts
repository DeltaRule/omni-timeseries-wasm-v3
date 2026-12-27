// Node states and the edge-colour truth table, ported from
// src/workflow/engine/state.rs. Priority is red > blue > amber > green > grey.
//
// * grey: unconnected edge or unconfigured endpoint;
// * red: type-incompatible connection, cycle, or an upstream error/blocked;
// * blue: source or target is queued/running;
// * amber: source succeeded but its output is stale, or the target waits on
//   a stale/queued upstream;
// * green: the source finished successfully with fresh output.
//
// Status is never colour-only: every state has an icon and a text label too.

import type { EdgeColor, NodeState } from "./types";

export interface EdgeConditions {
  connected: boolean;
  endpointsConfigured: boolean;
  typeCompatible: boolean;
  cycle: boolean;
  source: NodeState;
  target: NodeState;
  sourceOutputStale: boolean;
  targetWaitingOnUpstream: boolean;
}

/** A connected, configured, compatible, idle edge between two states. */
export function edgeConditions(
  source: NodeState,
  target: NodeState,
  overrides: Partial<EdgeConditions> = {},
): EdgeConditions {
  return {
    connected: true,
    endpointsConfigured: true,
    typeCompatible: true,
    cycle: false,
    source,
    target,
    sourceOutputStale: false,
    targetWaitingOnUpstream: false,
    ...overrides,
  };
}

/** Resolve the exact edge colour truth table. */
export function edgeColor(conditions: EdgeConditions): EdgeColor {
  const red =
    conditions.cycle ||
    (conditions.connected && !conditions.typeCompatible) ||
    conditions.source === "error" ||
    conditions.source === "blocked";
  if (red) {
    return "red";
  }
  if (
    !conditions.connected ||
    !conditions.endpointsConfigured ||
    conditions.source === "unconfigured" ||
    conditions.target === "unconfigured"
  ) {
    return "grey";
  }
  if (
    conditions.source === "queued" ||
    conditions.source === "running" ||
    conditions.target === "queued" ||
    conditions.target === "running"
  ) {
    return "blue";
  }
  if (
    (conditions.source === "success" && conditions.sourceOutputStale) ||
    conditions.targetWaitingOnUpstream
  ) {
    return "amber";
  }
  if (conditions.source === "success" && !conditions.sourceOutputStale) {
    return "green";
  }
  return "grey";
}

export interface NodeStatusMeta {
  label: string;
  /** Icon key resolved by the UI (kept framework-free here). */
  icon:
    | "dashed-circle"
    | "circle"
    | "clock"
    | "spinner"
    | "check"
    | "x"
    | "ban"
    | "refresh";
  /** Semantic tone, not the only carrier of the status. */
  tone: "muted" | "neutral" | "info" | "warn" | "danger" | "success";
  ariaLabel: string;
  description: string;
}

const STATUS: Record<NodeState, NodeStatusMeta> = {
  unconfigured: {
    label: "Unconfigured",
    icon: "dashed-circle",
    tone: "muted",
    ariaLabel: "Status: unconfigured",
    description: "A required input or parameter is missing.",
  },
  ready: {
    label: "Ready",
    icon: "circle",
    tone: "neutral",
    ariaLabel: "Status: ready",
    description: "Inputs are available and the node may run.",
  },
  queued: {
    label: "Queued",
    icon: "clock",
    tone: "warn",
    ariaLabel: "Status: queued",
    description: "Waiting for a worker, a debounce window or resume.",
  },
  running: {
    label: "Running",
    icon: "spinner",
    tone: "info",
    ariaLabel: "Status: running",
    description: "The node is executing.",
  },
  success: {
    label: "Success",
    icon: "check",
    tone: "success",
    ariaLabel: "Status: success",
    description: "The last run finished successfully.",
  },
  error: {
    label: "Error",
    icon: "x",
    tone: "danger",
    ariaLabel: "Status: error",
    description: "The last run failed.",
  },
  blocked: {
    label: "Blocked",
    icon: "ban",
    tone: "danger",
    ariaLabel: "Status: blocked",
    description: "An upstream dependency failed or is blocked.",
  },
  stale: {
    label: "Stale",
    icon: "refresh",
    tone: "warn",
    ariaLabel: "Status: stale",
    description: "A previous success whose upstream inputs changed.",
  },
};

export function nodeStatusMeta(state: NodeState): NodeStatusMeta {
  return STATUS[state];
}

/** Accessible edge description: colour is never the only information. */
export function edgeColorLabel(color: EdgeColor): string {
  switch (color) {
    case "red":
      return "invalid or failed";
    case "blue":
      return "queued or running";
    case "amber":
      return "stale or waiting upstream";
    case "green":
      return "fresh successful output";
    default:
      return "idle or unconfigured";
  }
}

/** Whether an edge colour means the edge is currently valid. */
export function edgeColorIsValid(color: EdgeColor): boolean {
  return color !== "red";
}
