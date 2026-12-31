// Shared frontend workflow contracts: the same port/state vocabulary the
// Rust foundation (src/workflow) and the Node engine (node/src) use, so a
// graph authored on this canvas stays portable with the other runtimes.

/** Strict port types (no `Any`, no implicit coercion). */
export const PORT_TYPES = [
  "Table",
  "Dataset",
  "TimeSeriesSet",
  "Number",
  "String",
  "JSON",
  "Forecast",
  "Residuals",
  "Metrics",
  "Analysis",
  "Chart",
  "Boolean",
  "Error",
] as const;

export type PortType = (typeof PORT_TYPES)[number];

/** One typed input/output port on a node manifest. */
export interface PortSpec {
  name: string;
  type: PortType;
  optional: boolean;
  description: string;
}

/** Dynamic port template resolved from node params / runtime selection. */
export interface DynamicPortSpec {
  prefix: string;
  type: PortType;
  optional: boolean;
  description: string;
}

/** Declarative parameter kinds accepted by a manifest. */
export type ParamType =
  | "Number"
  | "Integer"
  | "String"
  | "Boolean"
  | "JSON"
  | `Enum(${string})`;

export interface ParamSpec {
  name: string;
  type: ParamType;
  required: boolean;
  default?: unknown;
  description: string;
}

/** Broad grouping used by the palette. `Advanced` is the raw WASM section. */
export const NODE_CATEGORIES = [
  "Input",
  "Clean",
  "Transform",
  "Feature",
  "Model",
  "Forecast",
  "Evaluation",
  "Output",
  "Meta",
  "Advanced",
] as const;

export type NodeCategory = (typeof NODE_CATEGORIES)[number];

/** A raw Rust parameter, kept so the executor can pass the right JS shape. */
export interface RawPortSpec {
  name: string;
  rustType: string;
  optional: boolean;
}

/** One node type available in the palette and to validation. */
export interface NodeManifest {
  name: string;
  category: NodeCategory;
  description: string;
  inputs: PortSpec[];
  outputs: PortSpec[];
  params: ParamSpec[];
  source: { kind: "Curated" } | { kind: "RawWasm"; export: string };
  /** Raw WASM signatures: parameter order and concrete Rust types. */
  raw?: {
    params: RawPortSpec[];
    returnType: string | null;
  };
  /** Dynamic input port templates (e.g. merge in_0..in_N). */
  dynamicInputs?: DynamicPortSpec[];
  /** Dynamic output port templates (e.g. split out:col:*). */
  dynamicOutputs?: DynamicPortSpec[];
  /** Work-budget / cancellation metadata (required for raw WASM nodes). */
  workBudget?: { kind: string; [key: string]: unknown };
  cancellation?: { kind: string; [key: string]: unknown };
}

/** JSON-safe parameter/document value. */
export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export interface Point {
  x: number;
  y: number;
}

/** One node in the edited graph (canonical workflow shape). */
export interface GraphNode {
  id: string;
  kind: string;
  params: Record<string, JsonValue>;
  position: Point;
  ui?: {
    outputVisibility?: Record<string, boolean>;
    [key: string]: unknown;
  };
}

export interface PortRef {
  node: string;
  port: string;
}

/** One edge in the edited graph; `invalidReason` keeps bad edges for undo. */
export interface GraphEdge {
  id: string;
  from: PortRef;
  to: PortRef;
  invalidReason?: string | null;
}

export interface WorkflowGraph {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/** Exactly the documented execution states. */
export const NODE_STATES = [
  "unconfigured",
  "ready",
  "queued",
  "running",
  "success",
  "error",
  "blocked",
  "stale",
] as const;

export type NodeState = (typeof NODE_STATES)[number];

/** Exactly the documented edge colours. */
export const EDGE_COLORS = ["grey", "red", "blue", "amber", "green"] as const;

/** Node-level execution/validation error codes (ticket contract). */
export const NODE_ERROR = {
  STATS_UNSUPPORTED: "STATS_UNSUPPORTED",
  BACKTEST_MISMATCH: "BACKTEST_MISMATCH",
  DECOMPOSE_INVALID_PERIOD: "DECOMPOSE_INVALID_PERIOD",
  ANOMALY_THRESHOLD_INVALID: "ANOMALY_THRESHOLD_INVALID",
  ANOMALY_METHOD_INVALID: "ANOMALY_METHOD_INVALID",
  CHART_COLUMN_MISSING: "CHART_COLUMN_MISSING",
  DOWNLOAD_FORMAT_INVALID: "DOWNLOAD_FORMAT_INVALID",
  ASSERTION_FAILED: "ASSERTION_FAILED",
  RAW_NODE_GENERATION_FAILED: "RAW_NODE_GENERATION_FAILED",
  WASM_EXPORT_NOT_FOUND: "WASM_EXPORT_NOT_FOUND",
} as const;

export type NodeErrorCode = (typeof NODE_ERROR)[keyof typeof NODE_ERROR];

export class NodeExecutionError extends Error {
  readonly code: NodeErrorCode | string;
  constructor(code: NodeErrorCode | string, message: string) {
    super(`[${code}] ${message}`);
    this.name = "NodeExecutionError";
    this.code = code;
  }
}

export function nodeError(code: NodeErrorCode | string, message: string): NodeExecutionError {
  return new NodeExecutionError(code, message);
}

export function isNodeExecutionError(error: unknown): error is NodeExecutionError {
  return error instanceof NodeExecutionError;
}

export type EdgeColor = (typeof EDGE_COLORS)[number];

/** Highest first: red > blue > amber > green > grey. */
export const EDGE_COLOR_PRIORITY = [
  "red",
  "blue",
  "amber",
  "green",
  "grey",
] as const;

/**
 * The exact frontend error codes this ticket defines. They are separate
 * from the foundation's longer code list: the canvas reports these five
 * for editor-level failures.
 */
export const WORKFLOW_ERROR = {
  PORT_INCOMPATIBLE: "PORT_INCOMPATIBLE",
  CYCLE_DETECTED: "CYCLE_DETECTED",
  NODE_TYPE_UNKNOWN: "NODE_TYPE_UNKNOWN",
  CLIPBOARD_INVALID: "CLIPBOARD_INVALID",
  UNDO_STACK_EMPTY: "UNDO_STACK_EMPTY",
} as const;

export type WorkflowErrorCode =
  (typeof WORKFLOW_ERROR)[keyof typeof WORKFLOW_ERROR];

/** Coded editor error, mirroring the foundation's `[CODE] message` shape. */
export class WorkflowEditorError extends Error {
  readonly code: WorkflowErrorCode;

  constructor(code: WorkflowErrorCode, message: string) {
    super(`${code}: ${message}`);
    this.name = "WorkflowEditorError";
    this.code = code;
  }
}

/** Render any thrown value as the stable `[CODE] message` form. */
export function workflowErrorText(error: unknown): string {
  if (error instanceof WorkflowEditorError) {
    return `[${error.code}] ${error.message.replace(`${error.code}: `, "")}`;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
}


/** Global engine/workflow settings (shared contract). */
export interface EngineSettings {
  timezone: string;
  seed: number;
  maxWorkers: number;
  debounceMs: number;
  previewMaxPoints: number;
  workBudget: number | null;
  theme: "system" | "light" | "dark";
  reduceMotion: boolean;
  defaultOutputFormat?: "csv" | "tsv" | "json";
}

/** Back-compat alias for the settings panel value. */
export type WorkflowSettingsValue = EngineSettings;

export const DEFAULT_ENGINE_SETTINGS: EngineSettings = {
  timezone: "UTC",
  seed: 42,
  maxWorkers: 2,
  debounceMs: 300,
  previewMaxPoints: 2000,
  workBudget: null,
  theme: "system",
  reduceMotion: false,
  defaultOutputFormat: "csv",
};
