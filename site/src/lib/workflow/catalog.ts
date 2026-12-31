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
  extra: Partial<Pick<NodeManifest, "dynamicInputs" | "dynamicOutputs">> = {},
): NodeManifest {
  return {
    name,
    category,
    description,
    inputs,
    outputs,
    params,
    source: { kind: "Curated" },
    ...extra,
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
  curated(
    "input.table",
    "Input",
    "Load a table from local input and emit a dataset or series set.",
    [],
    [port("data", "TimeSeriesSet", "Loaded series set (or table when no time column is detected)")],
    [
      param("format", "Enum(auto|csv|tsv|json)", false, "auto", "Input format"),
      param("delimiter", "Enum(auto|,|\t|;)", false, "auto", "Field delimiter"),
      param("hasHeader", "Boolean", false, true, "Whether the first row is a header"),
      param("timeColumn", "String", false, undefined, "Time column name"),
      param("timeFormat", "Enum(auto|iso|epoch_ms|epoch_s|custom)", false, "auto", "Timestamp parse mode"),
      param("timezone", "String", false, "UTC", "Timezone for parsed timestamps"),
      param("wideOrLong", "Enum(auto|wide|long)", false, "auto", "Layout detection hint"),
      param("seriesKeyColumns", "JSON", false, [], "Columns identifying a series in long layout"),
      param("valueColumns", "JSON", false, [], "Value columns to load"),
      param("missingMarkers", "JSON", false, ["", "NA", "NaN", "null"], "Strings treated as missing"),
    ],
  ),
  curated(
    "transform.add_dates",
    "Transform",
    "Parse or synthesize a UTC time column and add calendar/Fourier/holiday date features.",
    [port("data", "Table", "Input table or series set")],
    [port("data", "TimeSeriesSet", "Series set with canonical time and date features")],
    [
      param("timeColumn", "String", false, undefined, "Existing time column to parse"),
      param("timeFormat", "Enum(auto|iso|epoch_ms|epoch_s|custom)", false, "auto", "Timestamp parse mode when parsing"),
      param("valueColumns", "JSON", false, [], "Value columns to parse from table input"),
      param("timezone", "String", false, "UTC", "Timezone for parsing/local calendar features"),
      param("parseMode", "Enum(parse|synthesize)", false, "parse", "Parse existing timestamps or synthesize a grid"),
      param("frequency", "Enum(auto|fixed|calendar)", false, "auto", "Synthesis frequency mode"),
      param("fixedStepMs", "Number", false, undefined, "Fixed synthesis step in milliseconds"),
      param("calendarRule", "Enum(hourly|daily|weekly|monthly|quarterly|yearly)", false, undefined, "Calendar synthesis rule"),
      param("features", "JSON", false, ["year","month","week","day","hour","minute","second","dayOfWeek","dayOfYear","isWeekend","isBusinessDay","fourier","holiday"], "Date features to emit"),
      param("fourierPeriods", "JSON", false, [], "Fourier periods"),
      param("fourierOrder", "Integer", false, 2, "Fourier harmonics per period"),
      param("holidayRegion", "String", false, undefined, "Holiday calendar region code"),
    ],
  ),
  curated(
    "clean.remove_nans",
    "Clean",
    "Handle missing values and NaNs with a configurable per-series policy.",
    [port("data", "TimeSeriesSet", "Input series set")],
    [port("data", "TimeSeriesSet", "Cleaned series set")],
    [
      param("policy", "Enum(linear|dropRows|dropSeries|ffill|bfill|nearest|zero|mean|error)", false, "linear", "Missing-value policy"),
      param("columns", "JSON", false, "all-value", "Columns to clean or \"all-value\""),
      param("maxGap", "JSON", false, undefined, "Maximum gap to fill as row count or duration string (null = no max)"),
      param("perSeries", "Boolean", false, true, "Apply policy per series"),
      param("reportCounts", "Boolean", false, true, "Report affected/filled/dropped counts"),
    ],
  ),
  curated(
    "feature.select",
    "Feature",
    "Rank/select features against a target with leakage linting.",
    [port("data", "TimeSeriesSet", "Input series set")],
    [port("data", "TimeSeriesSet", "Dataset with selected features"), port("ranking", "Table", "Feature ranking table")],
    [
      param("target", "String", false, undefined, "Target column name"),
      param("method", "Enum(pearson|spearman|mutualInformation|fRegression|randomForest|rfe)", false, "pearson", "Ranking method"),
      param("mode", "Enum(supervised|unsupervised)", false, "supervised", "Selection mode"),
      param("topK", "Integer", false, undefined, "Keep top K features"),
      param("threshold", "Number", false, undefined, "Minimum score threshold"),
      param("maxLag", "Integer", false, undefined, "Max lag for leakage/lag checks"),
      param("features", "JSON", false, [], "Candidate feature columns (empty = all non-target)"),
      param("leakageLint", "Boolean", false, true, "Warn on target-derived/leaky features"),
    ],
  ),
  curated(
    "transform.select_rename_role",
    "Transform",
    "Select, rename, and assign roles to columns.",
    [port("data", "Table", "Input table or series set")],
    [port("data", "Table", "Transformed table")],
    [
      param("select", "JSON", false, [], "Columns to keep (empty = keep all)"),
      param("renames", "JSON", false, {}, "Map of oldName -> newName"),
      param("roles", "JSON", false, {}, "Map of column -> role"),
    ],
  ),
  curated(
    "transform.sort_dedupe",
    "Transform",
    "Sort rows and resolve duplicate keys with a configurable policy.",
    [port("data", "Table", "Input table or series set")],
    [port("data", "Table", "Sorted/deduped table")],
    [
      param("sortBy", "JSON", false, ["time"], "Sort columns in order"),
      param("duplicatePolicy", "Enum(error|dropFirst|dropLast|mean|sum)", false, "error", "Duplicate key policy"),
    ],
  ),
  curated(
    "transform.filter_rows",
    "Transform",
    "Filter rows by typed predicates (no expression eval).",
    [port("data", "Table", "Input table or series set")],
    [port("data", "Table", "Filtered table")],
    [param("predicates", "JSON", false, [], "List of {column, operator, value} predicates")],
  ),
  curated(
    "transform.resample",
    "Transform",
    "Resample series to a fixed frequency with aggregation and gap policy.",
    [port("data", "Table", "Input table or series set")],
    [port("data", "TimeSeriesSet", "Resampled series set")],
    [
      param("frequency", "String", true, undefined, "Target frequency (e.g. 1h, 1d, 3600000ms)"),
      param("aggregation", "Enum(mean|sum|min|max|count|last)", false, "mean", "Aggregation for buckets"),
      param("gapPolicy", "Enum(null|ffill|bfill|zero|linear|error)", false, "null", "Policy for empty buckets"),
    ],
  ),
  curated(
    "transform.normalize",
    "Transform",
    "Normalize/scale numeric columns.",
    [port("data", "Table", "Input table or series set")],
    [port("data", "TimeSeriesSet", "Scaled series set")],
    [
      param("method", "Enum(zscore|minmax|robust)", false, "zscore", "Scaling method"),
      param("fitOn", "Enum(full|train)", false, "full", "Partition to fit statistics on"),
      param("lintLeakage", "Boolean", false, true, "Warn when fitOn may leak"),
      param("columns", "JSON", false, "all-value", "Columns to scale"),
    ],
  ),
  curated(
    "transform.rolling_lag",
    "Transform",
    "Create rolling window and lag/lead features with leakage warnings.",
    [port("data", "Table", "Input table or series set")],
    [port("data", "TimeSeriesSet", "Series set with rolling/lag features")],
    [
      param("window", "Integer", false, undefined, "Rolling window size (rows)"),
      param("minPeriods", "Integer", false, 1, "Minimum observations per window"),
      param("aggregations", "JSON", false, ["mean"], "Rolling aggregations"),
      param("lags", "JSON", false, [], "Lag steps (positive integers)"),
      param("leads", "JSON", false, [], "Lead steps (positive integers)"),
      param("columns", "JSON", false, "all-value", "Source columns"),
    ],
  ),
  curated(
    "transform.split_columns",
    "Transform",
    "Split a series set into one output per selected value column, keeping shared columns.",
    [port("data", "TimeSeriesSet", "Input series set")],
    [],
    [
      param("valueColumns", "JSON", false, [], "Value/feature columns to emit as separate outputs"),
      param("sharedColumns", "JSON", false, null, "Columns to keep in every output (default: time + date_* columns)"),
      param("includeSeriesMetadata", "Boolean", false, true, "Preserve series metadata on each output"),
    ],
    {
      dynamicOutputs: [
        { prefix: "out:col:", type: "TimeSeriesSet", optional: false, description: "One output per selected column (out:col:<encoded column>)" },
      ],
    },
  ),
  curated(
    "transform.group_by_key",
    "Transform",
    "Partition a long-format series set by key columns into a partitioned dataset and optional per-key outputs.",
    [port("data", "TimeSeriesSet", "Input long-format series set")],
    [port("partitioned", "TimeSeriesSet", "Partitioned series set containing all groups")],
    [
      param("keyColumns", "JSON", false, ["series_id"], "Columns/labels that identify a series group"),
      param("selectedKeys", "JSON", false, "all", "Keys to expose as dynamic outputs (\"all\" or array of key strings)"),
      param("maxDynamicOutputs", "Integer", false, 50, "Maximum number of dynamic per-key outputs when selectedKeys=\"all\""),
    ],
    {
      dynamicOutputs: [
        { prefix: "out:series:", type: "TimeSeriesSet", optional: false, description: "One output per selected series key (out:series:<encoded key>)" },
      ],
    },
  ),
  curated(
    "transform.temporal_split",
    "Transform",
    "Split a time series by time into train/test (and optional folds) with deterministic semantics.",
    [port("data", "TimeSeriesSet", "Input series set")],
    [
      port("train", "TimeSeriesSet", "Training split"),
      port("test", "TimeSeriesSet", "Test split"),
    ],
    [
      param("mode", "Enum(cutoff|fraction|rolling|kfold|group)", false, "fraction", "Temporal split mode"),
      param("cutoffTime", "JSON", false, null, "Cutoff timestamp (ms number/string/bigint) for cutoff mode"),
      param("trainFraction", "Number", false, 0.8, "Train fraction for fraction mode"),
      param("testHorizon", "JSON", false, null, "Test horizon (row count)"),
      param("folds", "Integer", false, 5, "Number of folds for kfold/rolling modes"),
      param("gap", "Integer", false, 0, "Gap (rows) between train and test"),
      param("seriesMode", "Enum(global|perSeries)", false, "global", "Apply split globally or per series"),
      param("seed", "Integer", false, 42, "Deterministic seed"),
      param("shuffle", "Boolean", false, false, "Deterministic shuffle (only where allowed)"),
      param("groupColumn", "JSON", false, null, "Group/date_feature column for group mode"),
    ],
    {
      dynamicOutputs: [
        { prefix: "fold_", type: "TimeSeriesSet", optional: true, description: "Fold outputs named fold_<i>_train / fold_<i>_test" },
      ],
    },
  ),
  curated(
    "transform.merge",
    "Transform",
    "Merge or concatenate multiple series-set inputs with explicit join/fill/collision semantics.",
    [
      port("in_0", "TimeSeriesSet", "First input series set"),
      port("in_1", "TimeSeriesSet", "Second input series set"),
    ],
    [port("data", "TimeSeriesSet", "Merged/concatenated series set")],
    [
      param("mode", "Enum(join|concat)", false, "join", "Merge mode"),
      param("joinType", "Enum(outer|inner|left|right)", false, "outer", "Join type for join mode"),
      param("joinKeys", "JSON", false, ["time"], "Join keys (time, seriesKey, ...)"),
      param("fill", "Enum(none|ffill|bfill|linear|nearest|asof|extrapolate|resample)", false, "none", "Fill strategy for missing aligned values"),
      param("ffillMaxGap", "JSON", false, null, "Max gap for forward fill"),
      param("bfillMaxGap", "JSON", false, null, "Max gap for backward fill"),
      param("linearMaxGap", "JSON", false, null, "Max gap for linear interpolation"),
      param("asofToleranceMs", "JSON", false, null, "As-of tolerance in ms"),
      param("extrapolateMaxGap", "JSON", false, null, "Max gap for extrapolation"),
      param("resampleFrequency", "JSON", false, null, "Resample frequency when fill=resample"),
      param("resampleAggregation", "Enum(mean|sum|min|max|count|last)", false, "mean", "Aggregation for resample fill"),
      param("columnCollisionPolicy", "Enum(error|coalesce|suffix)", false, "coalesce", "Policy for same-name value columns"),
      param("seriesKeyCollisionPolicy", "Enum(error|rename)", false, "error", "Policy for series key collisions in concat mode"),
      param("columnUnion", "Boolean", false, false, "Allow concat of inputs with different column schemas by unioning columns (missing values become null)"),
      param("unitMismatch", "Enum(error|allow|convert)", false, "error", "Resolution when input units differ: error (default), allow (keep mixed units), or convert (adopt first input unit metadata; no numeric value conversion)"),
      param("timezoneMismatch", "Enum(error|allow|align)", false, "error", "Resolution when input timezones differ: error (default), allow (keep mixed timezones), or align (adopt first input timezone metadata; timestamps remain epoch ms)"),
    ],
    {
      dynamicInputs: [
        { prefix: "in_", type: "TimeSeriesSet", optional: true, description: "Additional merge inputs (in_0, in_1, ..., in_N)" },
      ],
    },
  ),
  curated(
    "analyze.stats",
    "Evaluation",
    "Analyze a time series and emit summary statistics plus an analysis payload.",
    [port("data", "TimeSeriesSet", "Input time series set")],
    [port("summary", "Table", "Summary statistics table"), port("analysis", "Analysis", "Analysis payload")],
    [
      param("columns", "JSON", false, "all-numeric", 'Columns to analyze ("all-numeric" or array)'),
      param("stats", "JSON", false, ["mean","median","std","min","max","sum","count","missing","quantiles"], "Statistics to compute"),
      param("quantiles", "JSON", false, [0.25, 0.5, 0.75], "Quantiles to compute"),
      param("perSeries", "Boolean", false, true, "Include per-series analysis"),
      param("groupBySeries", "Boolean", false, true, "Group results by series"),
    ],
  ),
  curated(
    "evaluate.backtest",
    "Evaluation",
    "Evaluate predictions against actuals (backtest).",
    [port("actual", "TimeSeriesSet", "Actual values"), port("predicted", "TimeSeriesSet", "Predicted values", true)],
    [port("metrics", "Metrics", "Evaluation metrics"), port("residuals", "Residuals", "Residuals")],
    [
      param("actualColumn", "String", false, null, "Actual column name"),
      param("predictedColumn", "String", false, null, "Predicted column name"),
      param("metrics", "JSON", false, ["mae","rmse","mape","smape","bias","r2"], "Metrics to compute"),
      param("evaluation", "Enum(holdout|in_sample)", false, "in_sample", "Evaluation mode"),
    ],
  ),
  curated(
    "transform.decompose",
    "Transform",
    "Decompose a series into trend, seasonal and residual components.",
    [port("data", "TimeSeriesSet", "Input time series set")],
    [port("data", "TimeSeriesSet", "Series with decomposed components")],
    [
      param("targetColumn", "String", false, null, "Target column"),
      param("method", "Enum(additive|multiplicative)", false, "additive", "Decomposition method"),
      param("period", "Number", true, null, "Seasonal period"),
      param("model", "Enum(classical)", false, "classical", "Decomposition model (classical only; STL is available as the raw WASM node)"),
    ],
  ),
  curated(
    "transform.anomaly",
    "Transform",
    "Detect anomalies in a series.",
    [port("data", "TimeSeriesSet", "Input time series set")],
    [port("data", "TimeSeriesSet", "Series with anomaly flags and scores")],
    [
      param("targetColumn", "String", false, null, "Target column"),
      param("method", "Enum(zscore|iqr|rolling)", false, "zscore", "Anomaly method"),
      param("threshold", "Number", false, 3, "Anomaly threshold"),
      param("window", "JSON", false, null, "Rolling window size"),
    ],
  ),
  curated(
    "output.chart",
    "Output",
    "Render a chart specification from a payload.",
    [port("data", "JSON", "Input data (TimeSeriesSet, Forecast, Residuals or Metrics)")],
    [port("chart", "Chart", "Chart specification")],
    [
      param("chartType", "Enum(line|bar|area|area-band|multi)", false, "line", "Chart type"),
      param("xColumn", "String", false, "time", "X column"),
      param("yColumns", "JSON", false, [], "Y columns"),
      param("lowerColumn", "JSON", false, null, "Lower bound column"),
      param("upperColumn", "JSON", false, null, "Upper bound column"),
      param("yScale", "Enum(linear|log)", false, "linear", "Y scale"),
      param("legend", "Boolean", false, true, "Show legend"),
    ],
  ),
  curated(
    "download",
    "Output",
    "Offer a payload for download. Browser triggers explicit download only; CLI writes automatically.",
    [port("data", "JSON", "Payload to download (Table/TimeSeriesSet/Forecast/Residuals/Metrics/Analysis/JSON/Chart)")],
    [port("download", "JSON", "Download payload (content + metadata)")],
    [
      param("format", "Enum(csv|tsv|json)", false, "json", "Download format"),
      param("fileName", "String", false, "download", "File name"),
      param("filename", "String", false, undefined, "Legacy filename alias"),
      param("includeMetadata", "Boolean", false, true, "Include metadata"),
    ],
  ),
  curated(
    "meta.assert",
    "Meta",
    "Assert conditions on a payload and emit status.",
    [port("data", "JSON", "Payload to validate")],
    [port("status", "JSON", "Validation status"), port("data", "JSON", "Passthrough data", true)],
    [
      param("assertions", "JSON", false, [], "Assertions to check"),
      param("logLevel", "Enum(info|warn|error)", false, "info", "Log level"),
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

const SITE_ALIASES = new Map<string, string>([
  ["analyze", "analyze.stats"],
  ["stats", "analyze.stats"],
  ["analysis", "analyze.stats"],
  ["backtest", "evaluate.backtest"],
  ["evaluate", "evaluate.backtest"],
  ["decompose", "transform.decompose"],
  ["anomaly", "transform.anomaly"],
  ["anomaly.detect", "transform.anomaly"],
  ["chart", "output.chart"],
  ["download", "download"],
  ["assert", "meta.assert"],
  ["validate", "meta.assert"],
  ["log", "meta.assert"],
]);

export function getManifest(name: string): NodeManifest | undefined {
  const direct = CATALOG_BY_NAME.get(name);
  if (direct) return direct;
  const aliased = SITE_ALIASES.get(name);
  if (aliased) {
    return CATALOG_BY_NAME.get(aliased);
  }
  return undefined;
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
