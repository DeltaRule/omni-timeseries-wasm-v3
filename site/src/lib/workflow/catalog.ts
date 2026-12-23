// The node catalogue shown in the Workflow palette.
//
// Two populations share one manifest shape:
// * curated semantic nodes, mirrored from the shared registry
//   (src/workflow/registry.rs / node/src/registry.js);
// * Advanced raw WASM export nodes, generated from src/ffi.rs
//   (see ffi-catalog.ts) so the count can never drift from the boundary.

import { rawWasmManifests } from "./ffi-catalog";
import {
  NODE_CATEGORIES,
  type JsonValue,
  type NodeCategory,
  type NodeManifest,
  type ParamSpec,
  type PortSpec,
  type PortType,
} from "./types";

function port(
  name: string,
  type: PortType,
  description: string,
  optional = false,
): PortSpec {
  return { name, type, optional, description };
}

function param(
  name: string,
  type: ParamSpec["type"],
  required: boolean,
  defaultValue: JsonValue | undefined,
  description: string,
): ParamSpec {
  return { name, type, required, default: defaultValue, description };
}

function curated(
  name: string,
  category: NodeCategory,
  description: string,
  inputs: PortSpec[],
  outputs: PortSpec[],
  params: ParamSpec[],
): NodeManifest {
  return {
    name,
    category,
    description,
    inputs,
    outputs,
    params,
    source: { kind: "Curated" },
  };
}

/** The curated semantic catalogue (mirrors the shared Rust/Node registry). */
export const CURATED_MANIFESTS: readonly NodeManifest[] = Object.freeze([
  curated(
    "input.timeseries",
    "Input",
    "Raw input: one time series from the workflow's raw input reference.",
    [],
    [port("series", "TimeSeriesSet", "Loaded time series")],
    [],
  ),
  curated(
    "input.dataset",
    "Input",
    "Raw input: a partitioned multi-series dataset.",
    [],
    [port("dataset", "Dataset", "Loaded dataset")],
    [],
  ),
  curated(
    "input.raw",
    "Input",
    "Raw input: an opaque JSON document from the raw input reference.",
    [],
    [port("raw", "JSON", "Raw JSON document")],
    [
      param(
        "reference",
        "String",
        true,
        undefined,
        "Raw input id declared by the workflow",
      ),
    ],
  ),
  curated(
    "transform.difference",
    "Transform",
    "Difference a series `order` times.",
    [port("series", "TimeSeriesSet", "Input series")],
    [port("series", "TimeSeriesSet", "Differenced series")],
    [param("order", "Integer", true, 1, "Differencing order (>= 1)")],
  ),
  curated(
    "transform.rolling_mean",
    "Transform",
    "Trailing time-window rolling mean.",
    [port("series", "TimeSeriesSet", "Input series")],
    [port("series", "TimeSeriesSet", "Rolling mean")],
    [
      param(
        "window_ms",
        "Integer",
        true,
        undefined,
        "Trailing window width in milliseconds",
      ),
      param(
        "min_periods",
        "Integer",
        false,
        1,
        "Minimum observations per window",
      ),
    ],
  ),
  curated(
    "transform.sort",
    "Transform",
    "Stable sort of a series by timestamp.",
    [port("series", "TimeSeriesSet", "Input series")],
    [port("series", "TimeSeriesSet", "Sorted series")],
    [
      param(
        "direction",
        "Enum(ascending|descending)",
        false,
        "ascending",
        "Sort direction",
      ),
    ],
  ),
  curated(
    "model.ar",
    "Model",
    "Fit an autoregressive model.",
    [port("series", "TimeSeriesSet", "Training series")],
    [port("model", "JSON", "Fitted model descriptor")],
    [param("order", "Integer", true, undefined, "AR order (1-100)")],
  ),
  curated(
    "forecast.ar",
    "Forecast",
    "Forecast with an AR model, returning the forecast and its metrics.",
    [
      port("series", "TimeSeriesSet", "History to condition on"),
      port("model", "JSON", "Fitted model; refit when absent", true),
    ],
    [
      port("forecast", "Forecast", "Point forecasts and intervals"),
      port("metrics", "Metrics", "Training/backtest metrics"),
    ],
    [
      param(
        "horizon",
        "Integer",
        true,
        undefined,
        "Forecast horizon in observations (>= 1)",
      ),
    ],
  ),
  curated(
    "evaluate.mae",
    "Evaluation",
    "Mean absolute error of a forecast.",
    [port("forecast", "Forecast", "Forecast to score")],
    [port("metrics", "Metrics", "MAE and related metrics")],
    [],
  ),
  curated(
    "metrics.summary",
    "Evaluation",
    "Render a metrics record as a JSON summary.",
    [port("metrics", "Metrics", "Metrics to summarise")],
    [port("summary", "JSON", "JSON summary")],
    [],
  ),
  curated(
    "convert.dataset_to_table",
    "Transform",
    "Explicitly widen a dataset to a table (no implicit coercion at ports).",
    [port("dataset", "Dataset", "Input dataset")],
    [port("table", "Table", "Long table (timestamp, series_id, value)")],
    [],
  ),
  curated(
    "convert.timeseries_to_table",
    "Transform",
    "Explicitly widen a time series to a table.",
    [port("series", "TimeSeriesSet", "Input series")],
    [port("table", "Table", "Long table (timestamp, series_id, value)")],
    [],
  ),
  curated(
    "convert.table_to_json",
    "Transform",
    "Explicitly encode a table as JSON.",
    [port("table", "Table", "Input table")],
    [port("json", "JSON", "JSON rows")],
    [],
  ),
  curated(
    "output.table",
    "Output",
    "Terminal output: a table.",
    [port("table", "Table", "Table to display")],
    [],
    [],
  ),
  curated(
    "output.dataset",
    "Output",
    "Terminal output: a dataset.",
    [port("dataset", "Dataset", "Dataset to display")],
    [],
    [],
  ),
  curated(
    "output.download",
    "Output",
    "Terminal output: a JSON document offered for download.",
    [port("json", "JSON", "Document to download")],
    [],
    [
      param(
        "filename",
        "String",
        true,
        undefined,
        "Suggested download filename",
      ),
    ],
  ),
  curated(
    "meta.constant",
    "Meta",
    "Emit a constant JSON value.",
    [],
    [port("value", "JSON", "The constant")],
    [param("value", "JSON", true, undefined, "Any finite JSON value")],
  ),
  curated(
    "meta.series_key",
    "Meta",
    "Build a canonical composite series key from label pairs.",
    [],
    [port("key", "String", "Canonical key text")],
    [
      param(
        "labels",
        "JSON",
        true,
        undefined,
        "Object of label -> value strings",
      ),
    ],
  ),
]);

/** Every palette entry: curated semantic nodes first, Advanced raw last. */
export const NODE_CATALOG: readonly NodeManifest[] = Object.freeze([
  ...CURATED_MANIFESTS,
  ...rawWasmManifests(),
]);

export const CATALOG_BY_NAME: ReadonlyMap<string, NodeManifest> = new Map(
  NODE_CATALOG.map((manifest) => [manifest.name, manifest]),
);

export function getManifest(name: string): NodeManifest | undefined {
  return CATALOG_BY_NAME.get(name);
}

/** Category display order: semantic groups, then Advanced. */
export function categoryOrder(): readonly NodeCategory[] {
  return NODE_CATEGORIES;
}

/**
 * Case-insensitive token search over name, description and category.
 * Results keep catalogue order inside a relevance band: name prefix,
 * name substring, then description/category matches.
 */
export function searchManifests(
  manifests: readonly NodeManifest[],
  query: string,
): NodeManifest[] {
  const needle = query.trim().toLowerCase();
  if (needle === "") {
    return [...manifests];
  }
  const terms = needle.split(/\s+/);
  const scored: { manifest: NodeManifest; score: number }[] = [];
  for (const manifest of manifests) {
    const name = manifest.name.toLowerCase();
    const haystack = `${name} ${manifest.category.toLowerCase()} ${manifest.description.toLowerCase()}`;
    if (!terms.every((term) => haystack.includes(term))) {
      continue;
    }
    let score = 10;
    if (name === needle) {
      score = 0;
    } else if (name.startsWith(needle)) {
      score = 1;
    } else if (name.includes(needle)) {
      score = 2;
    }
    scored.push({ manifest, score });
  }
  scored.sort(
    (left, right) =>
      left.score - right.score ||
      left.manifest.name.localeCompare(right.manifest.name),
  );
  return scored.map((entry) => entry.manifest);
}

export interface CategoryGroup {
  category: NodeCategory;
  manifests: NodeManifest[];
}

/** Group in palette order, dropping empty categories. */
export function groupByCategory(
  manifests: readonly NodeManifest[],
): CategoryGroup[] {
  const groups: CategoryGroup[] = [];
  for (const category of NODE_CATEGORIES) {
    const entries = manifests.filter(
      (manifest) => manifest.category === category,
    );
    if (entries.length > 0) {
      groups.push({ category, manifests: entries });
    }
  }
  return groups;
}

/** Initial params for a new node: declared defaults only. */
export function defaultParams(
  manifest: NodeManifest,
): Record<string, JsonValue> {
  const params: Record<string, JsonValue> = {};
  for (const spec of manifest.params) {
    if (spec.default !== undefined) {
      params[spec.name] = spec.default as JsonValue;
    }
  }
  return params;
}

/** Required params/inputs still missing (drives `unconfigured`). */
export function missingRequirements(
  manifest: NodeManifest,
  params: Record<string, JsonValue>,
  connectedInputs: ReadonlySet<string>,
): string[] {
  const missing: string[] = [];
  for (const input of manifest.inputs) {
    // A literal value stored under the port name satisfies the input: raw
    // WASM scalars (numbers, strings, booleans) have no ParamSpec of their
    // own and are edited directly on the port.
    if (
      !input.optional &&
      !connectedInputs.has(input.name) &&
      params[input.name] === undefined
    ) {
      missing.push(`input ${input.name}`);
    }
  }
  for (const spec of manifest.params) {
    if (
      spec.required &&
      params[spec.name] === undefined &&
      spec.default === undefined
    ) {
      missing.push(`parameter ${spec.name}`);
    }
  }
  return missing;
}

/** Allowed values of an Enum(...) parameter, or null for other kinds. */
export function enumOptions(spec: ParamSpec): string[] | null {
  if (!spec.type.startsWith("Enum(") || !spec.type.endsWith(")")) {
    return null;
  }
  return spec.type.slice("Enum(".length, -1).split("|");
}
