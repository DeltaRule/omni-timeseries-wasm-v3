// Shared visual vocabulary for the Workflow tab: category icons, status
// badges (always icon + text) and port-type colours.

import type { ComponentType } from "react";
import {
  Ban,
  Boxes,
  Brain,
  CheckCircle2,
  Circle,
  CircleDashed,
  Clock,
  Database,
  Download,
  Gauge,
  Loader2,
  RefreshCw,
  Sigma,
  Terminal,
  TrendingUp,
  Wrench,
  XCircle,
} from "lucide-react";

import type { NodeState, NodeCategory, PortType } from "@/lib/workflow/types";

export type CategoryIcon = ComponentType<{ className?: string; "aria-hidden"?: boolean }>;

export const CATEGORY_ICONS: Record<NodeCategory, CategoryIcon> = {
  Input: Database,
  Clean: Wrench,
  Transform: Wrench,
  Feature: Sigma,
  Model: Brain,
  Forecast: TrendingUp,
  Evaluation: Gauge,
  Output: Download,
  Meta: Boxes,
  Advanced: Terminal,
};

export const CATEGORY_LABELS: Record<NodeCategory, string> = {
  Input: "Input",
  Clean: "Clean",
  Transform: "Transform",
  Feature: "Feature",
  Model: "Model",
  Forecast: "Forecast",
  Evaluation: "Evaluation",
  Output: "Output",
  Meta: "Meta",
  Advanced: "Advanced (raw WASM)",
};

export const STATUS_ICONS: Record<NodeState, CategoryIcon> = {
  unconfigured: CircleDashed,
  ready: Circle,
  queued: Clock,
  running: Loader2,
  success: CheckCircle2,
  error: XCircle,
  blocked: Ban,
  stale: RefreshCw,
};

/** Static classes per state (Tailwind cannot see dynamic fragments). */
export const STATUS_CLASSES: Record<NodeState, string> = {
  unconfigured: "border-slate-300 bg-slate-50 text-slate-600",
  ready: "border-slate-300 bg-white text-slate-700",
  queued: "border-amber-300 bg-amber-50 text-amber-800",
  running: "border-sky-300 bg-sky-50 text-sky-800",
  success: "border-emerald-300 bg-emerald-50 text-emerald-800",
  error: "border-red-300 bg-red-50 text-red-800",
  blocked: "border-red-300 bg-red-50 text-red-800",
  stale: "border-amber-300 bg-amber-50 text-amber-800",
};

/** Static classes per port type. */
export const PORT_CLASSES: Record<PortType, string> = {
  Table: "border-emerald-300 bg-emerald-50 text-emerald-800",
  Dataset: "border-violet-300 bg-violet-50 text-violet-800",
  TimeSeriesSet: "border-sky-300 bg-sky-50 text-sky-800",
  Number: "border-amber-300 bg-amber-50 text-amber-800",
  String: "border-pink-300 bg-pink-50 text-pink-800",
  JSON: "border-orange-300 bg-orange-50 text-orange-800",
  Forecast: "border-blue-300 bg-blue-50 text-blue-800",
  Residuals: "border-rose-300 bg-rose-50 text-rose-800",
  Metrics: "border-teal-300 bg-teal-50 text-teal-800",
  Analysis: "border-indigo-300 bg-indigo-50 text-indigo-800",
  Chart: "border-cyan-300 bg-cyan-50 text-cyan-800",
  Boolean: "border-lime-300 bg-lime-50 text-lime-800",
  Error: "border-red-300 bg-red-50 text-red-800",
};

export const EDGE_COLOR_CLASSES: Record<string, string> = {
  grey: "wf-edge-grey",
  red: "wf-edge-red",
  blue: "wf-edge-blue",
  amber: "wf-edge-amber",
  green: "wf-edge-green",
};

/** Static dot classes (Tailwind cannot see dynamic fragments). */
export const EDGE_DOT_CLASSES: Record<string, string> = {
  grey: "bg-slate-400",
  red: "bg-red-500",
  blue: "bg-sky-500",
  amber: "bg-amber-500",
  green: "bg-emerald-500",
};

/** Short human title for a node type: `forecast.ar` -> `AR forecast`. */
export function nodeDisplayName(name: string): string {
  const known: Record<string, string> = {
    "input.timeseries": "Time series input",
    "input.dataset": "Dataset input",
    "input.raw": "Raw JSON input",
    "transform.difference": "Difference",
    "transform.rolling_mean": "Rolling mean",
    "transform.sort": "Sort series",
    "model.ar": "AR model",
    "forecast.ar": "AR forecast",
    "evaluate.mae": "MAE",
    "metrics.summary": "Metrics summary",
    "convert.dataset_to_table": "Dataset → table",
    "convert.timeseries_to_table": "Series → table",
    "convert.table_to_json": "Table → JSON",
    "output.table": "Table output",
    "output.dataset": "Dataset output",
    "output.download": "Download output",
    "meta.constant": "Constant",
    "meta.series_key": "Series key",
  };
  return known[name] ?? name;
}

/** Compact duration label shared by cards, inspector and logs. */
export function formatDuration(durationMs: number | null | undefined): string {
  if (durationMs === null || durationMs === undefined) {
    return "–";
  }
  if (durationMs < 1000) {
    return `${Math.round(durationMs)} ms`;
  }
  return `${(durationMs / 1000).toFixed(2)} s`;
}

/** Compact, BigInt-safe preview of a node output value. */
export function formatOutputValue(value: unknown): string {
  if (value === undefined) {
    return "not produced yet";
  }
  if (typeof value === "bigint") {
    return `${value}n`;
  }
  try {
    const text = JSON.stringify(value, (_key, entry) =>
      typeof entry === "bigint" ? `${entry}n` : entry,
    );
    if (text === undefined) {
      return String(value);
    }
    return text.length > 400 ? `${text.slice(0, 400)}…` : text;
  } catch {
    return String(value);
  }
}
