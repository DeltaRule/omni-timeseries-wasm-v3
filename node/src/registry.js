// Node manifest and registry: the single source of truth for every node
// type a workflow may use. Curated semantic nodes are declared here;
// programmatic custom nodes are added through registerNode().

import { assertJsonValue, canonicalClone, copyNumberSpelling } from './json.js';
import { validateId, validatePortName } from './ids.js';
import { isPortType } from './ports.js';
import { ERROR_CODES, WorkflowError } from './errors.js';

import { rawWasmManifests as _rawWasmManifests, executeRawWasmNode as _executeRawWasmNode, setRawWasmModule as _setRawWasmModule, getRawWasmModule as _getRawWasmModule } from './nodes/raw-wasm.js';

export const NODE_CATEGORIES = Object.freeze([
  'Input',
  'Clean',
  'Transform',
  'Feature',
  'Model',
  'Forecast',
  'Evaluation',
  'Output',
  'Advanced',
  'Meta',
  'Custom',
]);

function port(name, type, description, optional = false) {
  return { name, type, optional, description };
}

function param(name, type, required, defaultValue, description) {
  return { name, type, required, default: defaultValue, description };
}

const unbounded = { kind: 'Unbounded' };
const crateLimits = {
  kind: 'CrateLimits',
  notes: "bounded by the crate's documented MAX_* work budgets",
};
const computeCancellation = {
  kind: 'Supported',
  check_interval: 'cooperatively between documented work units',
};
const noCancellation = (reason) => ({ kind: 'Unsupported', reason });

function curated(name, category, description, inputs, outputs, params, workBudget, cancellation, extra = {}) {
  return {
    name,
    version: 1,
    category,
    description,
    inputs,
    outputs,
    params,
    work_budget: workBudget,
    cancellation,
    docs_link: 'docs/workflow-foundation.md',
    source: { kind: 'Curated' },
    ...extra,
  };
}

/** The curated semantic node catalogue (mirrors the Rust registry). */
export const BUILTIN_MANIFESTS = Object.freeze([
  curated(
    'input.timeseries',
    'Input',
    "Raw input: one time series from the workflow's raw input reference.",
    [],
    [port('series', 'TimeSeriesSet', 'Loaded time series')],
    [param('reference', 'String', false, undefined, 'Raw input id (defaults to workflow raw_input)')],
    unbounded,
    noCancellation('input loading is a single bounded read'),
  ),
  curated(
    'input.dataset',
    'Input',
    "Raw input: a partitioned multi-series dataset.",
    [],
    [port('dataset', 'Dataset', 'Loaded dataset')],
    [param('reference', 'String', false, undefined, 'Raw input id (defaults to workflow raw_input)')],
    unbounded,
    noCancellation('input loading is a single bounded read'),
  ),
  curated(
    'input.raw',
    'Input',
    'Raw input: an opaque JSON document from the raw input reference.',
    [],
    [port('raw', 'JSON', 'Raw JSON document')],
    [param('reference', 'String', true, undefined, 'Raw input id declared by the workflow')],
    unbounded,
    noCancellation('input loading is a single bounded read'),
  ),
  curated(
    'transform.difference',
    'Transform',
    'Difference a series `order` times.',
    [port('series', 'TimeSeriesSet', 'Input series')],
    [port('series', 'TimeSeriesSet', 'Differenced series')],
    [param('order', 'Integer', true, 1, 'Differencing order (>= 1)')],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'transform.rolling_mean',
    'Transform',
    'Trailing time-window rolling mean.',
    [port('series', 'TimeSeriesSet', 'Input series')],
    [port('series', 'TimeSeriesSet', 'Rolling mean')],
    [
      param('window_ms', 'Integer', true, undefined, 'Trailing window width in milliseconds'),
      param('min_periods', 'Integer', false, 1, 'Minimum observations per window'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'transform.sort',
    'Transform',
    'Stable sort of a series by timestamp.',
    [port('series', 'TimeSeriesSet', 'Input series')],
    [port('series', 'TimeSeriesSet', 'Sorted series')],
    [
      param('direction', 'Enum(ascending|descending)', false, 'ascending', 'Sort direction'),
    ],
    unbounded,
    computeCancellation,
  ),
  curated(
    'model.ar',
    'Model',
    'Fit an autoregressive model.',
    [port('series', 'TimeSeriesSet', 'Training series')],
    [port('model', 'JSON', 'Fitted model descriptor')],
    [param('order', 'Integer', true, undefined, 'AR order (>= 1)')],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'forecast.ar',
    'Forecast',
    'Forecast with an AR model, returning the forecast and its metrics.',
    [
      port('series', 'TimeSeriesSet', 'History to condition on'),
      port('model', 'JSON', 'Fitted model; refit when absent', true),
    ],
    [
      port('forecast', 'Forecast', 'Point forecasts and intervals'),
      port('metrics', 'Metrics', 'Training/backtest metrics'),
    ],
    [param('horizon', 'Integer', true, undefined, 'Forecast horizon in observations (>= 1)')],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'model.predict',
    'Forecast',
    'Predict node: forecast a target with optional exogenous inputs.',
    [port('data', 'TimeSeriesSet', 'Input time series set')],
    [
      port('forecast', 'Forecast', 'Forecasts and intervals'),
      port('residuals', 'Residuals', 'Residuals'),
      port('metrics', 'Metrics', 'Metrics'),
      port('analysis', 'Analysis', 'Analysis', true),
    ],
    [
      param('targetColumn', 'String', true, undefined, 'Target column'),
      param('timeColumn', 'String', false, null, 'Time column'),
      param('seriesColumns', 'JSON', false, 'auto', 'Series columns'),
      param('exogColumns', 'JSON', false, 'auto', 'Exogenous columns'),
      param('model', 'String', false, 'arima', 'Forecast model'),
      param('modelParams', 'JSON', false, {}, 'Model params'),
      param('horizon', 'Number', false, null, 'Forecast horizon'),
      param('horizonMode', 'Enum(config|futureRows|auto)', false, 'auto', 'Horizon mode'),
      param('frequency', 'Enum(auto|fixed|calendar)', false, 'auto', 'Frequency'),
      param('intervalLevel', 'Number', false, 0.95, 'Interval level'),
      param('seasonalPeriod', 'Number', false, null, 'Seasonal period'),
      param('seed', 'Number', false, 42, 'Seed'),
      param('evaluation', 'JSON', false, { enabled: false, mode: 'holdout', holdoutFraction: 0.2, holdoutCutoff: null, minTrainRows: 10, minTestRows: 3 }, 'Evaluation config'),
      param('outputVisibility', 'JSON', false, { forecast: true, residuals: true, metrics: true, analysis: false }, 'Output visibility'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'predict',
    'Forecast',
    'Predict node (alias).',
    [port('data', 'TimeSeriesSet', 'Input time series set')],
    [
      port('forecast', 'Forecast', 'Forecasts and intervals'),
      port('residuals', 'Residuals', 'Residuals'),
      port('metrics', 'Metrics', 'Metrics'),
      port('analysis', 'Analysis', 'Analysis', true),
    ],
    [
      param('targetColumn', 'String', true, undefined, 'Target column'),
      param('timeColumn', 'String', false, null, 'Time column'),
      param('seriesColumns', 'JSON', false, 'auto', 'Series columns'),
      param('exogColumns', 'JSON', false, 'auto', 'Exogenous columns'),
      param('model', 'String', false, 'arima', 'Forecast model'),
      param('modelParams', 'JSON', false, {}, 'Model params'),
      param('horizon', 'Number', false, null, 'Forecast horizon'),
      param('horizonMode', 'Enum(config|futureRows|auto)', false, 'auto', 'Horizon mode'),
      param('frequency', 'Enum(auto|fixed|calendar)', false, 'auto', 'Frequency'),
      param('intervalLevel', 'Number', false, 0.95, 'Interval level'),
      param('seasonalPeriod', 'Number', false, null, 'Seasonal period'),
      param('seed', 'Number', false, 42, 'Seed'),
      param('evaluation', 'JSON', false, { enabled: false, mode: 'holdout', holdoutFraction: 0.2, holdoutCutoff: null, minTrainRows: 10, minTestRows: 3 }, 'Evaluation config'),
      param('outputVisibility', 'JSON', false, { forecast: true, residuals: true, metrics: true, analysis: false }, 'Output visibility'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'evaluate.mae',
    'Evaluation',
    'Mean absolute error of a forecast.',
    [port('forecast', 'Forecast', 'Forecast to score')],
    [port('metrics', 'Metrics', 'MAE and related metrics')],
    [],
    unbounded,
    computeCancellation,
  ),
  curated(
    'metrics.summary',
    'Evaluation',
    'Render a metrics record as a JSON summary.',
    [port('metrics', 'Metrics', 'Metrics to summarise')],
    [port('summary', 'JSON', 'JSON summary')],
    [],
    unbounded,
    computeCancellation,
  ),
  curated(
    'convert.dataset_to_table',
    'Transform',
    'Explicitly widen a dataset to a table (no implicit coercion at ports).',
    [port('dataset', 'Dataset', 'Input dataset')],
    [port('table', 'Table', 'Long table (timestamp, series_id, value)')],
    [],
    unbounded,
    computeCancellation,
  ),
  curated(
    'convert.timeseries_to_table',
    'Transform',
    'Explicitly widen a time series to a table.',
    [port('series', 'TimeSeriesSet', 'Input series')],
    [port('table', 'Table', 'Long table (timestamp, series_id, value)')],
    [],
    unbounded,
    computeCancellation,
  ),
  curated(
    'convert.table_to_json',
    'Transform',
    'Explicitly encode a table as JSON.',
    [port('table', 'Table', 'Input table')],
    [port('json', 'JSON', 'JSON rows')],
    [],
    unbounded,
    computeCancellation,
  ),
  curated(
    'output.table',
    'Output',
    'Terminal output: a table.',
    [port('table', 'Table', 'Table to display')],
    [],
    [],
    unbounded,
    noCancellation('terminal sinks do not compute'),
  ),
  curated(
    'output.dataset',
    'Output',
    'Terminal output: a dataset.',
    [port('dataset', 'Dataset', 'Dataset to display')],
    [],
    [],
    unbounded,
    noCancellation('terminal sinks do not compute'),
  ),

  curated(
    'meta.constant',
    'Meta',
    'Emit a constant JSON value.',
    [],
    [port('value', 'JSON', 'The constant')],
    [param('value', 'JSON', true, undefined, 'Any finite JSON value')],
    unbounded,
    noCancellation('constant emission does not compute'),
  ),
  curated(
    'meta.series_key',
    'Meta',
    'Build a canonical composite series key from label pairs.',
    [],
    [port('key', 'String', 'Canonical key text')],
    [param('labels', 'JSON', true, undefined, 'Object of label -> value strings')],
    unbounded,
    noCancellation('key formatting is linear and bounded'),
  ),

  // -----------------------------------------------------------------------
  // Core data / date / cleaning / feature nodes (ticket da6fb91e)
  // -----------------------------------------------------------------------
  curated(
    'input.table',
    'Input',
    'Load a table from local upload/paste/drop/sample input and emit a dataset or series set.',
    [],
    [port('data', 'TimeSeriesSet', 'Loaded series set (or table when no time column is detected)')],
    [
      param('format', 'Enum(auto|csv|tsv|json)', false, 'auto', 'Input format'),
      param('delimiter', 'Enum(auto|,|\\t|;)', false, 'auto', 'Field delimiter'),
      param('hasHeader', 'Boolean', false, true, 'Whether the first row is a header'),
      param('timeColumn', 'String', false, undefined, 'Time column name'),
      param('timeFormat', 'Enum(auto|iso|epoch_ms|epoch_s|custom)', false, 'auto', 'Timestamp parse mode'),
      param('timezone', 'String', false, 'UTC', 'Timezone for parsed timestamps'),
      param('wideOrLong', 'Enum(auto|wide|long)', false, 'auto', 'Layout detection hint'),
      param('seriesKeyColumns', 'JSON', false, [], 'Columns identifying a series in long layout'),
      param('valueColumns', 'JSON', false, [], 'Value columns to load'),
      param('missingMarkers', 'JSON', false, ['', 'NA', 'NaN', 'null'], 'Strings treated as missing'),
    ],
    unbounded,
    noCancellation('input loading is a single bounded read'),
  ),
  curated(
    'transform.add_dates',
    'Transform',
    'Parse or synthesize a UTC time column and add calendar/Fourier/holiday date features.',
    [port('data', 'Table', 'Input table or series set')],
    [port('data', 'TimeSeriesSet', 'Series set with canonical time and date features')],
    [
      param('timeColumn', 'String', false, undefined, 'Existing time column to parse'),
      param('timeFormat', 'Enum(auto|iso|epoch_ms|epoch_s|custom)', false, 'auto', 'Timestamp parse mode when parsing'),
      param('valueColumns', 'JSON', false, [], 'Value columns to parse from table input'),
      param('timezone', 'String', false, 'UTC', 'Timezone for parsing/local calendar features'),
      param('parseMode', 'Enum(parse|synthesize)', false, 'parse', 'Parse existing timestamps or synthesize a grid'),
      param('frequency', 'Enum(auto|fixed|calendar)', false, 'auto', 'Synthesis frequency mode'),
      param('fixedStepMs', 'Number', false, undefined, 'Fixed synthesis step in milliseconds'),
      param('calendarRule', 'Enum(hourly|daily|weekly|monthly|quarterly|yearly)', false, undefined, 'Calendar synthesis rule'),
      param('features', 'JSON', false, ['year','month','week','day','hour','minute','second','dayOfWeek','dayOfYear','isWeekend','isBusinessDay','fourier','holiday'], 'Date features to emit'),
      param('fourierPeriods', 'JSON', false, [], 'Fourier periods'),
      param('fourierOrder', 'Integer', false, 2, 'Fourier harmonics per period'),
      param('holidayRegion', 'String', false, undefined, 'Holiday calendar region code'),
    ],
    unbounded,
    computeCancellation,
  ),
  curated(
    'clean.remove_nans',
    'Clean',
    'Handle missing values and NaNs with a configurable per-series policy.',
    [port('data', 'TimeSeriesSet', 'Input series set')],
    [port('data', 'TimeSeriesSet', 'Cleaned series set')],
    [
      param('policy', 'Enum(linear|dropRows|dropSeries|ffill|bfill|nearest|zero|mean|error)', false, 'linear', 'Missing-value policy'),
      param('columns', 'JSON', false, 'all-value', 'Columns to clean or "all-value"'),
      param('maxGap', 'JSON', false, undefined, 'Maximum gap to fill as row count or duration string (null = no max)'),
      param('perSeries', 'Boolean', false, true, 'Apply policy per series'),
      param('reportCounts', 'Boolean', false, true, 'Report affected/filled/dropped counts'),
    ],
    unbounded,
    computeCancellation,
  ),
  curated(
    'feature.select',
    'Feature',
    'Rank/select features against a target with leakage linting.',
    [port('data', 'TimeSeriesSet', 'Input series set')],
    [port('data', 'TimeSeriesSet', 'Dataset with selected features'), port('ranking', 'Table', 'Feature ranking table')],
    [
      param('target', 'String', false, undefined, 'Target column name'),
      param('method', 'Enum(pearson|spearman|mutualInformation|fRegression|randomForest|rfe)', false, 'pearson', 'Ranking method'),
      param('mode', 'Enum(supervised|unsupervised)', false, 'supervised', 'Selection mode'),
      param('topK', 'Integer', false, undefined, 'Keep top K features'),
      param('threshold', 'Number', false, undefined, 'Minimum score threshold'),
      param('maxLag', 'Integer', false, undefined, 'Max lag for leakage/lag checks'),
      param('features', 'JSON', false, [], 'Candidate feature columns (empty = all non-target)'),
      param('leakageLint', 'Boolean', false, true, 'Warn on target-derived/leaky features'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'transform.select_rename_role',
    'Transform',
    'Select, rename, and assign roles to columns.',
    [port('data', 'Table', 'Input table or series set')],
    [port('data', 'Table', 'Transformed table')],
    [
      param('select', 'JSON', false, [], 'Columns to keep (empty = keep all)'),
      param('renames', 'JSON', false, {}, 'Map of oldName -> newName'),
      param('roles', 'JSON', false, {}, 'Map of column -> role (time|target|feature|id|ignore)'),
    ],
    unbounded,
    computeCancellation,
  ),
  curated(
    'transform.sort_dedupe',
    'Transform',
    'Sort rows and resolve duplicate keys with a configurable policy.',
    [port('data', 'Table', 'Input table or series set')],
    [port('data', 'Table', 'Sorted/deduped table')],
    [
      param('sortBy', 'JSON', false, ['time'], 'Sort columns in order'),
      param('duplicatePolicy', 'Enum(error|dropFirst|dropLast|mean|sum)', false, 'error', 'Duplicate key policy'),
    ],
    unbounded,
    computeCancellation,
  ),
  curated(
    'transform.filter_rows',
    'Transform',
    'Filter rows by typed predicates (no expression eval).',
    [port('data', 'Table', 'Input table or series set')],
    [port('data', 'Table', 'Filtered table')],
    [param('predicates', 'JSON', false, [], 'List of {column, operator, value} predicates')],
    unbounded,
    computeCancellation,
  ),
  curated(
    'transform.resample',
    'Transform',
    'Resample series to a fixed frequency with aggregation and gap policy.',
    [port('data', 'Table', 'Input table or series set')],
    [port('data', 'TimeSeriesSet', 'Resampled series set')],
    [
      param('frequency', 'String', true, undefined, 'Target frequency (e.g. 1h, 1d, 3600000ms)'),
      param('aggregation', 'Enum(mean|sum|min|max|count|last)', false, 'mean', 'Aggregation for buckets'),
      param('gapPolicy', 'Enum(null|ffill|bfill|zero|linear|error)', false, 'null', 'Policy for empty buckets'),
    ],
    unbounded,
    computeCancellation,
  ),
  curated(
    'transform.normalize',
    'Transform',
    'Normalize/scale numeric columns.',
    [port('data', 'Table', 'Input table or series set')],
    [port('data', 'TimeSeriesSet', 'Scaled series set')],
    [
      param('method', 'Enum(zscore|minmax|robust)', false, 'zscore', 'Scaling method'),
      param('fitOn', 'Enum(full|train)', false, 'full', 'Partition to fit statistics on'),
      param('lintLeakage', 'Boolean', false, true, 'Warn when fitOn may leak'),
      param('columns', 'JSON', false, 'all-value', 'Columns to scale'),
    ],
    unbounded,
    computeCancellation,
  ),
  curated(
    'transform.rolling_lag',
    'Transform',
    'Create rolling window and lag/lead features with leakage warnings.',
    [port('data', 'Table', 'Input table or series set')],
    [port('data', 'TimeSeriesSet', 'Series set with rolling/lag features')],
    [
      param('window', 'Integer', false, undefined, 'Rolling window size (rows)'),
      param('minPeriods', 'Integer', false, 1, 'Minimum observations per window'),
      param('aggregations', 'JSON', false, ['mean'], 'Rolling aggregations: mean|sum|min|max|std'),
      param('lags', 'JSON', false, [], 'Lag steps (positive integers)'),
      param('leads', 'JSON', false, [], 'Lead steps (positive integers) - leakage risk'),
      param('columns', 'JSON', false, 'all-value', 'Source columns'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'transform.split_columns',
    'Transform',
    'Split a series set into one output per selected value column, keeping shared columns.',
    [port('data', 'TimeSeriesSet', 'Input series set')],
    [],
    [
      param('valueColumns', 'JSON', false, [], 'Value/feature columns to emit as separate outputs'),
      param('sharedColumns', 'JSON', false, null, 'Columns to keep in every output (default: time + date_* columns)'),
      param('includeSeriesMetadata', 'Boolean', false, true, 'Preserve series metadata on each output'),
    ],
    unbounded,
    noCancellation('column split is a bounded in-memory projection'),
    {
      dynamicOutputs: [
        { prefix: 'out:col:', type: 'TimeSeriesSet', optional: false, description: 'One output per selected column (out:col:<encoded column>)' },
      ],
    },
  ),
  curated(
    'transform.group_by_key',
    'Transform',
    'Partition a long-format series set by key columns into a partitioned dataset and optional per-key outputs.',
    [port('data', 'TimeSeriesSet', 'Input long-format series set')],
    [port('partitioned', 'TimeSeriesSet', 'Partitioned series set containing all groups')],
    [
      param('keyColumns', 'JSON', false, ['series_id'], 'Columns/labels that identify a series group'),
      param('selectedKeys', 'JSON', false, 'all', 'Keys to expose as dynamic outputs ("all" or array of key strings)'),
      param('maxDynamicOutputs', 'Integer', false, 50, 'Maximum number of dynamic per-key outputs when selectedKeys="all"'),
    ],
    unbounded,
    noCancellation('grouping is a bounded in-memory partition'),
    {
      dynamicOutputs: [
        { prefix: 'out:series:', type: 'TimeSeriesSet', optional: false, description: 'One output per selected series key (out:series:<encoded key>)' },
      ],
    },
  ),
  curated(
    'transform.temporal_split',
    'Transform',
    'Split a time series by time into train/test (and optional folds) with deterministic semantics.',
    [port('data', 'TimeSeriesSet', 'Input series set')],
    [
      port('train', 'TimeSeriesSet', 'Training split'),
      port('test', 'TimeSeriesSet', 'Test split'),
    ],
    [
      param('mode', 'Enum(cutoff|fraction|rolling|kfold|group)', false, 'fraction', 'Temporal split mode'),
      param('cutoffTime', 'JSON', false, null, 'Cutoff timestamp (ms number/string/bigint) for cutoff mode'),
      param('trainFraction', 'Number', false, 0.8, 'Train fraction for fraction mode'),
      param('testHorizon', 'JSON', false, null, 'Test horizon (row count) for rolling/fraction helpers'),
      param('folds', 'Integer', false, 5, 'Number of folds for kfold/rolling modes'),
      param('gap', 'Integer', false, 0, 'Gap (rows) between train and test'),
      param('seriesMode', 'Enum(global|perSeries)', false, 'global', 'Apply split globally or per series'),
      param('seed', 'Integer', false, 42, 'Deterministic seed'),
      param('shuffle', 'Boolean', false, false, 'Deterministic shuffle (only where allowed)'),
      param('groupColumn', 'JSON', false, null, 'Group/date_feature column for group mode'),
    ],
    unbounded,
    noCancellation('temporal split is a bounded in-memory partition'),
    {
      dynamicOutputs: [
        { prefix: 'fold_', type: 'TimeSeriesSet', optional: true, description: 'Fold outputs named fold_<i>_train / fold_<i>_test' },
      ],
    },
  ),
  curated(
    'transform.merge',
    'Transform',
    'Merge or concatenate multiple series-set inputs with explicit join/fill/collision semantics.',
    [port('in_0', 'TimeSeriesSet', 'First input series set'), port('in_1', 'TimeSeriesSet', 'Second input series set')],
    [port('data', 'TimeSeriesSet', 'Merged/concatenated series set')],
    [
      param('mode', 'Enum(join|concat)', false, 'join', 'Merge mode'),
      param('joinType', 'Enum(outer|inner|left|right)', false, 'outer', 'Join type for join mode'),
      param('joinKeys', 'JSON', false, ['time'], 'Join keys (time, seriesKey, ...)'),
      param('fill', 'Enum(none|ffill|bfill|linear|nearest|asof|extrapolate|resample)', false, 'none', 'Fill strategy for missing aligned values'),
      param('ffillMaxGap', 'JSON', false, null, 'Max gap for forward fill'),
      param('bfillMaxGap', 'JSON', false, null, 'Max gap for backward fill'),
      param('linearMaxGap', 'JSON', false, null, 'Max gap for linear interpolation'),
      param('asofToleranceMs', 'JSON', false, null, 'As-of tolerance in ms'),
      param('extrapolateMaxGap', 'JSON', false, null, 'Max gap for extrapolation'),
      param('resampleFrequency', 'JSON', false, null, 'Resample frequency when fill=resample'),
      param('resampleAggregation', 'Enum(mean|sum|min|max|count|last)', false, 'mean', 'Aggregation for resample fill'),
      param('columnCollisionPolicy', 'Enum(error|coalesce|suffix)', false, 'coalesce', 'Policy for same-name value columns'),
      param('seriesKeyCollisionPolicy', 'Enum(error|rename)', false, 'error', 'Policy for series key collisions in concat mode'),
      param('columnUnion', 'Boolean', false, false, 'Allow concat of inputs with different column schemas by unioning columns (missing values become null)'),
      param('unitMismatch', 'Enum(error|allow|convert)', false, 'error', 'Resolution when input units differ: error (default), allow (keep mixed units), or convert (adopt first input unit metadata; no numeric value conversion)'),
      param('timezoneMismatch', 'Enum(error|allow|align)', false, 'error', 'Resolution when input timezones differ: error (default), allow (keep mixed timezones), or align (adopt first input timezone metadata; timestamps remain epoch ms)'),
    ],
    unbounded,
    noCancellation('merge is a bounded in-memory operation'),
    {
      dynamicInputs: [
        { prefix: 'in_', type: 'TimeSeriesSet', optional: true, description: 'Additional merge inputs (in_0, in_1, ..., in_N)' },
      ],
    },
  ),
  curated(
    'analyze.stats',
    'Evaluation',
    'Analyze a time series and emit summary statistics plus an analysis payload.',
    [port('data', 'TimeSeriesSet', 'Input time series set')],
    [port('summary', 'Table', 'Summary statistics table'), port('analysis', 'Analysis', 'Analysis payload')],
    [
      param('columns', 'JSON', false, 'all-numeric', 'Columns to analyze ("all-numeric" or array)'),
      param('stats', 'JSON', false, ['mean','median','std','min','max','sum','count','missing','quantiles'], 'Statistics to compute'),
      param('quantiles', 'JSON', false, [0.25, 0.5, 0.75], 'Quantiles to compute'),
      param('perSeries', 'Boolean', false, true, 'Include per-series analysis'),
      param('groupBySeries', 'Boolean', false, true, 'Group results by series'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'evaluate.backtest',
    'Evaluation',
    'Evaluate predictions against actuals (backtest).',
    [port('actual', 'TimeSeriesSet', 'Actual values'), port('predicted', 'TimeSeriesSet', 'Predicted values', true)],
    [port('metrics', 'Metrics', 'Evaluation metrics'), port('residuals', 'Residuals', 'Residuals')],
    [
      param('actualColumn', 'String', false, null, 'Actual column name'),
      param('predictedColumn', 'String', false, null, 'Predicted column name'),
      param('metrics', 'JSON', false, ['mae','rmse','mape','smape','bias','r2'], 'Metrics to compute'),
      param('evaluation', 'Enum(holdout|in_sample)', false, 'in_sample', 'Evaluation mode'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'transform.decompose',
    'Transform',
    'Decompose a series into trend, seasonal and residual components.',
    [port('data', 'TimeSeriesSet', 'Input time series set')],
    [port('data', 'TimeSeriesSet', 'Series with decomposed components')],
    [
      param('targetColumn', 'String', false, null, 'Target column'),
      param('method', 'Enum(additive|multiplicative)', false, 'additive', 'Decomposition method'),
      param('period', 'Number', true, null, 'Seasonal period'),
      param('model', 'Enum(classical|stl)', false, 'classical', 'Decomposition model'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'transform.anomaly',
    'Transform',
    'Detect anomalies in a series.',
    [port('data', 'TimeSeriesSet', 'Input time series set')],
    [port('data', 'TimeSeriesSet', 'Series with anomaly flags and scores')],
    [
      param('targetColumn', 'String', false, null, 'Target column'),
      param('method', 'Enum(zscore|iqr|rolling)', false, 'zscore', 'Anomaly method'),
      param('threshold', 'Number', false, 3, 'Anomaly threshold'),
      param('window', 'JSON', false, null, 'Rolling window size'),
    ],
    crateLimits,
    computeCancellation,
  ),
  curated(
    'output.chart',
    'Output',
    'Render a chart specification from a payload.',
    [port('data', 'JSON', 'Input data (TimeSeriesSet, Forecast, Residuals or Metrics)')],
    [port('chart', 'Chart', 'Chart specification')],
    [
      param('chartType', 'Enum(line|bar|area|area-band|multi)', false, 'line', 'Chart type'),
      param('xColumn', 'String', false, 'time', 'X column'),
      param('yColumns', 'JSON', false, [], 'Y columns'),
      param('lowerColumn', 'JSON', false, null, 'Lower bound column'),
      param('upperColumn', 'JSON', false, null, 'Upper bound column'),
      param('yScale', 'Enum(linear|log)', false, 'linear', 'Y scale'),
      param('legend', 'Boolean', false, true, 'Show legend'),
    ],
    unbounded,
    noCancellation('chart rendering is a bounded projection'),
  ),
  curated(
    'download',
    'Output',
    'Offer a payload for download. Browser triggers explicit download only; CLI writes automatically.',
    [
      port('data', 'JSON', 'Payload to download (Table/TimeSeriesSet/Forecast/Residuals/Metrics/Analysis/JSON/Chart)', true),
      port('json', 'JSON', 'Legacy JSON input (alias for data)', true),
    ],
    [port('download', 'JSON', 'Download payload (content + metadata)')],
    [
      param('format', 'Enum(csv|tsv|json)', false, 'json', 'Download format'),
      param('fileName', 'String', false, 'download', 'File name'),
      param('filename', 'String', false, undefined, 'Legacy filename alias'),
      param('includeMetadata', 'Boolean', false, true, 'Include metadata'),
    ],
    unbounded,
    noCancellation('download is a terminal sink'),
  ),
  curated(
    'meta.assert',
    'Meta',
    'Assert conditions on a payload and emit status.',
    [port('data', 'JSON', 'Payload to validate')],
    [port('status', 'JSON', 'Validation status'), port('data', 'JSON', 'Passthrough data', true)],
    [
      param('assertions', 'JSON', false, [], 'Assertions to check'),
      param('logLevel', 'Enum(info|warn|error)', false, 'info', 'Log level'),
    ],
    unbounded,
    noCancellation('assertion check is a bounded scan'),
  ),
]);

function failManifest(name, message) {
  return new WorkflowError(ERROR_CODES.INVALID_NODE_MANIFEST, `node manifest ${name}: ${message}`, { name });
}

function failCustom(name, message) {
  return new WorkflowError(ERROR_CODES.CUSTOM_NODE_INVALID, `custom node ${name}: ${message}`, { name });
}

function isParamType(type) {
  if (['Number', 'Integer', 'String', 'Boolean', 'JSON'].includes(type)) return true;
  const match = /^Enum\((.*)\)$/.exec(type);
  if (!match) return false;
  const options = match[1].split('|');
  return options.length > 0 && options.every((option) => option !== '') && new Set(options).size === options.length;
}

function validateParamValue(manifestName, spec, value) {
  const fail = (message) =>
    new WorkflowError(ERROR_CODES.INVALID_PARAM, `${manifestName}.${spec.name}: ${message}`, {
      param: spec.name,
    });
  switch (spec.type) {
    case 'Number':
      if (typeof value === 'bigint') return;
      if (typeof value !== 'number' || !Number.isFinite(value)) throw fail('expected a finite number');
      return;
    case 'Integer':
      if (typeof value === 'bigint') {
        if (value < -(2n ** 63n) || value > 2n ** 63n - 1n) throw fail('expected a signed 64-bit integer');
        return;
      }
      if (!Number.isInteger(value)) throw fail('expected an integer');
      return;
    case 'String':
      if (typeof value !== 'string') throw fail('expected a string');
      return;
    case 'Boolean':
      if (typeof value !== 'boolean') throw fail('expected a boolean');
      return;
    case 'JSON':
      // JSON params are an exact contract too: non-finite numbers,
      // undefined, functions and cycles have no canonical form and
      // would fail later when the cache key is written.
      try {
        assertJsonValue(value);
      } catch (error) {
        throw fail(error.message);
      }
      return;
    default: {
      const match = /^Enum\((.*)\)$/.exec(spec.type);
      if (!match) throw fail(`unknown parameter type ${spec.type}`);
      const options = match[1].split('|');
      if (!options.includes(value)) throw fail(`expected one of ${options.join(', ')}`);
    }
  }
}

/** Validate a manifest structurally. */
export function validateManifest(manifest) {
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw failManifest(String(manifest), 'expected an object');
  }
  const name = String(manifest.name ?? '');
  const reason = validateId(name);
  if (reason) throw failManifest(name, reason);
  for (const key of Object.keys(manifest)) {
    if (
      ![
        'name',
        'version',
        'category',
        'description',
        'inputs',
        'outputs',
        'params',
        'work_budget',
        'cancellation',
        'docs_link',
        'source',
        'dynamicInputs',
        'dynamicOutputs',
        'raw',
      ].includes(key)
    ) {
      throw failManifest(name, `unknown field ${key}`);
    }
  }
  if (!Number.isInteger(manifest.version ?? 1) || (manifest.version ?? 1) < 1) {
    throw failManifest(name, 'version must be a positive integer');
  }
  if (!NODE_CATEGORIES.includes(manifest.category)) {
    throw failManifest(name, `unknown category ${manifest.category}`);
  }
  if (typeof manifest.description !== 'string' || manifest.description.trim() === '') {
    throw failManifest(name, 'description must not be empty');
  }
  if (typeof manifest.docs_link !== 'string' || manifest.docs_link.trim() === '') {
    throw failManifest(name, 'docs_link must not be empty');
  }
  for (const direction of ['inputs', 'outputs']) {
    if (!Array.isArray(manifest[direction])) throw failManifest(name, `${direction} must be an array`);
    const seen = new Set();
    for (const item of manifest[direction]) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        throw failManifest(name, `${direction} entries must be objects`);
      }
      const portReason = validatePortName(item.name);
      if (portReason) throw failManifest(name, `${direction} port ${item.name}: ${portReason}`);
      if (!isPortType(item.type)) throw failManifest(name, `${direction} port ${item.name}: unknown type ${item.type}`);
      if (typeof item.optional !== 'boolean') {
        throw failManifest(name, `${direction} port ${item.name}: optional must be a boolean`);
      }
      if (typeof item.description !== 'string') {
        throw failManifest(name, `${direction} port ${item.name}: description must be a string`);
      }
      if (seen.has(item.name)) throw failManifest(name, `duplicate ${direction} port ${item.name}`);
      seen.add(item.name);
    }
  }
  for (const key of ['dynamicInputs', 'dynamicOutputs']) {
    if (manifest[key] === undefined) continue;
    if (!Array.isArray(manifest[key])) throw failManifest(name, `${key} must be an array`);
    for (const item of manifest[key]) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) throw failManifest(name, `${key} entries must be objects`);
      if (typeof item.prefix !== 'string' || item.prefix.length === 0) throw failManifest(name, `${key} entry prefix must be a non-empty string`);
      if (!isPortType(item.type)) throw failManifest(name, `${key} entry has unknown type ${item.type}`);
      if (item.optional !== undefined && typeof item.optional !== 'boolean') throw failManifest(name, `${key} entry optional must be a boolean`);
    }
  }
  if (!Array.isArray(manifest.params)) throw failManifest(name, 'params must be an array');
  const paramNames = new Set();
  for (const item of manifest.params) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw failManifest(name, 'parameter entries must be objects');
    }
    if (typeof item.name !== 'string' || item.name.trim() === '') {
      throw failManifest(name, 'parameter names must not be empty');
    }
    if (paramNames.has(item.name)) throw failManifest(name, `duplicate parameter ${item.name}`);
    paramNames.add(item.name);
    if (typeof item.type !== 'string' || item.type.trim() === '') {
      throw failManifest(name, `parameter ${item.name}: type must not be empty`);
    }
    if (!isParamType(item.type)) {
      throw failManifest(name, `parameter ${item.name}: unknown type ${item.type}`);
    }
    if (typeof item.required !== 'boolean') {
      throw failManifest(name, `parameter ${item.name}: required must be a boolean`);
    }
    if (typeof item.description !== 'string') {
      throw failManifest(name, `parameter ${item.name}: description must be a string`);
    }
    if (item.default !== undefined) validateParamValue(name, item, item.default);
  }
  const budget = manifest.work_budget;
  if (!budget || typeof budget !== 'object' || Array.isArray(budget)) {
    throw failManifest(name, 'work_budget must be an object');
  }
  if (budget.kind === 'Unbounded') {
    // no extra fields
  } else if (budget.kind === 'CrateLimits') {
    if (typeof budget.notes !== 'string' || budget.notes.trim() === '') {
      throw failManifest(name, 'CrateLimits work_budget needs notes');
    }
  } else if (budget.kind === 'Explicit') {
    if (typeof budget.operation !== 'string' || budget.operation.trim() === '') {
      throw failManifest(name, 'Explicit work_budget needs an operation');
    }
    if (!Number.isInteger(budget.limit) || budget.limit < 1) {
      throw failManifest(name, 'Explicit work_budget needs a positive integer limit');
    }
  } else {
    throw failManifest(name, `unknown work_budget kind ${budget.kind}`);
  }
  const cancellation = manifest.cancellation;
  if (!cancellation || typeof cancellation !== 'object' || Array.isArray(cancellation)) {
    throw failManifest(name, 'cancellation must be an object');
  }
  if (cancellation.kind === 'Supported') {
    if (typeof cancellation.check_interval !== 'string' || cancellation.check_interval.trim() === '') {
      throw failManifest(name, 'Supported cancellation needs a check_interval');
    }
  } else if (cancellation.kind === 'Unsupported') {
    if (typeof cancellation.reason !== 'string' || cancellation.reason.trim() === '') {
      throw failManifest(name, 'Unsupported cancellation needs a reason');
    }
  } else {
    throw failManifest(name, `unknown cancellation kind ${cancellation.kind}`);
  }
  if (manifest.source !== undefined) {
    const source = manifest.source;
    if (!source || typeof source !== 'object' || Array.isArray(source)) {
      throw failManifest(name, 'source must be an object');
    }
    if (!['Curated', 'RawWasm', 'Custom'].includes(source.kind)) {
      throw failManifest(name, `unknown source kind ${source.kind}`);
    }
    if (source.kind === 'RawWasm' && (typeof source.export !== 'string' || source.export === '')) {
      throw failManifest(name, 'RawWasm source needs an export name');
    }
  }
  if (manifest.source?.kind === 'RawWasm') {
    if (manifest.category !== 'Advanced') {
      throw failManifest(name, 'RawWasm node must be in Advanced category');
    }
    if (!manifest.raw || typeof manifest.raw !== 'object' || Array.isArray(manifest.raw)) {
      throw failManifest(name, 'RawWasm node must include raw signature metadata');
    }
    if (!Array.isArray(manifest.raw.params)) {
      throw failManifest(name, 'RawWasm raw.params must be an array');
    }
    const isArrayRustTypeLocal = (rustType) => {
      const c = String(rustType ?? '').replace(/\s+/g, '');
      return ['&[i64]', 'Vec<i64>', '&[f64]', 'Vec<f64>', '&[u32]', 'Vec<u32>', '&[bool]', 'Vec<bool>'].includes(c);
    };
    for (const rp of manifest.raw.params) {
      if (!rp || typeof rp !== 'object' || Array.isArray(rp)) {
        throw failManifest(name, 'RawWasm raw.params entries must be objects');
      }
      if (typeof rp.name !== 'string' || rp.name.trim() === '') {
        throw failManifest(name, 'RawWasm raw param name must be a non-empty string');
      }
      if (typeof rp.rustType !== 'string' || rp.rustType.trim() === '') {
        throw failManifest(name, `RawWasm raw param ${rp.name} rustType must be a non-empty string`);
      }
      if (typeof rp.optional !== 'boolean') {
        throw failManifest(name, `RawWasm raw param ${rp.name} optional must be a boolean`);
      }
      if (isArrayRustTypeLocal(rp.rustType)) {
        const selector = (manifest.params ?? []).find((p) => p && p.name === `${rp.name}Column`);
        if (!selector) throw failManifest(name, `RawWasm array arg ${rp.name} missing ${rp.name}Column selector param`);
        if (selector.type !== 'String') {
          throw failManifest(name, `RawWasm array arg ${rp.name} selector param must be String`);
        }
        const input = (manifest.inputs ?? []).find((p) => p && p.name === rp.name);
        if (!input) throw failManifest(name, `RawWasm array arg ${rp.name} missing input port`);
      } else {
        const param = (manifest.params ?? []).find((p) => p && p.name === rp.name);
        if (!param) throw failManifest(name, `RawWasm scalar arg ${rp.name} missing node param`);
      }
    }
    if (manifest.raw.returnType !== undefined && manifest.raw.returnType !== null && typeof manifest.raw.returnType !== 'string') {
      throw failManifest(name, 'RawWasm raw.returnType must be a string, null, or undefined');
    }
  }
  return manifest;
}

/** Merge defaults with provided parameters, validating each value. */
export function effectiveParams(manifest, provided = {}, nodeId = '?') {
  // Parameter names come from user-registered manifests: a null
  // prototype keeps a name such as `__proto__` an ordinary key.
  const effective = Object.create(null);
  for (const spec of manifest.params ?? []) {
    if (spec.default !== undefined) effective[spec.name] = canonicalClone(spec.default);
  }
  for (const [name, value] of Object.entries(provided)) {
    const spec = (manifest.params ?? []).find((item) => item.name === name);
    if (!spec) {
      throw new WorkflowError(ERROR_CODES.UNKNOWN_PARAM, `node ${nodeId} has no parameter ${name}`, {
        nodeId,
        param: name,
      });
    }
    validateParamValue(manifest.name, spec, value);
    effective[name] = value;
  }
  // Keep the source document's integer-vs-float spelling for canonical
  // cache keys; the values themselves are unchanged.
  copyNumberSpelling(provided, effective);
  for (const spec of manifest.params ?? []) {
    if (spec.required && !Object.prototype.hasOwnProperty.call(effective, spec.name)) {
      throw new WorkflowError(ERROR_CODES.MISSING_PARAM, `node ${nodeId} is missing required parameter ${spec.name}`, {
        nodeId,
        param: spec.name,
      });
    }
  }
  return effective;
}

const manifests = new Map(); // name -> Map(version -> manifest)
const executors = new Map(); // `${name}@${version}` -> executor

for (const manifest of BUILTIN_MANIFESTS) {
  const version = manifest.version ?? 1;
  if (!manifests.has(manifest.name)) manifests.set(manifest.name, new Map());
  manifests.get(manifest.name).set(version, manifest);
}

let _rawWasmModule = undefined;
/** Configure the WASM module used by generated raw WASM export nodes. */
export function setRawWasmModule(module) { _setRawWasmModule(module); _rawWasmModule = module; }
/** Get the configured raw WASM module (if any). */
export function getRawWasmModule() { return _getRawWasmModule(); }

function registerRawWasmNodes() {
  let raws = [];
  try {
    raws = _rawWasmManifests();
  } catch (error) {
    // Keep registry importable in realms where src/ffi.rs is unavailable.
    if (error && error.code === 'RAW_WASM_FFI_UNAVAILABLE') return;
    // Real generation failures must surface as RAW_NODE_GENERATION_FAILED.
    throw error;
  }
  for (const manifest of raws) {
    try {
      validateManifest(manifest);
    } catch (error) {
      const message = error && error.message ? error.message : String(error);
      throw new WorkflowError('RAW_NODE_GENERATION_FAILED', `failed to validate raw WASM node manifest ${manifest?.name ?? '?'}: ${message}`, {
        name: manifest?.name,
      });
    }
    const version = manifest.version ?? 1;
    if (!manifests.has(manifest.name)) manifests.set(manifest.name, new Map());
    const versions = manifests.get(manifest.name);
    if (!versions.has(version)) {
      versions.set(version, manifest);
    }
    const key = `${manifest.name}@${version}`;
    if (!executors.has(key)) {
      executors.set(key, (context) => {
        const mod = _getRawWasmModule();
        return _executeRawWasmNode(manifest, context.node, context.inputs, mod);
      });
    }
  }
}

registerRawWasmNodes();


// A manifest is a JSON document, but `default: undefined` is how a
// required parameter with no default is spelled in JS (the built-in
// param() helper produces exactly that shape). Undefined properties are
// semantically absent, so drop them before canonical JSON rejects them.
function stripUndefined(value) {
  if (Array.isArray(value)) return value.map(stripUndefined);
  if (value !== null && typeof value === 'object') {
    // Manifest keys are user-controlled: keep `__proto__` an own key.
    const output = Object.create(null);
    for (const [key, item] of Object.entries(value)) {
      if (item !== undefined) output[key] = stripUndefined(item);
    }
    return output;
  }
  return value;
}

/**
 * Register a node type and its executor.
 *
 * The manifest is validated first; an invalid manifest or a non-function
 * executor throws CUSTOM_NODE_INVALID. Re-registering the same
 * name+version replaces the custom entry (useful for tests), while a
 * built-in name+version is immutable.
 */
export function registerNode(manifest, executor) {
  if (typeof executor !== 'function') {
    throw failCustom(manifest?.name ?? '?', 'executor must be a function');
  }
  try {
    validateManifest(manifest);
  } catch (error) {
    throw new WorkflowError(ERROR_CODES.CUSTOM_NODE_INVALID, error.message, {
      name: manifest?.name,
      cause: error.code,
    });
  }
  const version = manifest.version ?? 1;
  const existing = manifests.get(manifest.name)?.get(version);
  if (existing && existing.source?.kind === 'Curated') {
    throw failCustom(manifest.name, `built-in node ${manifest.name}@${version} cannot be replaced`);
  }
  let stored;
  try {
    stored = canonicalClone(stripUndefined({ ...manifest, version, source: { kind: 'Custom' } }));
  } catch (error) {
    // A bad JSON default is a custom-node problem, not a raw JSON_TYPE.
    throw failCustom(manifest.name, error.message);
  }
  if (!manifests.has(manifest.name)) manifests.set(manifest.name, new Map());
  manifests.get(manifest.name).set(version, stored);
  executors.set(`${manifest.name}@${version}`, executor);
  return stored;
}

/** Register an executor for an already-declared node (internal use). */
export function registerExecutor(name, version, executor) {
  executors.set(`${name}@${version}`, executor);
}

// Snapshot of the executors the shared core ships with, taken once the
// curated nodes have registered themselves. A later registerExecutor()
// replacement has a different identity, which the engine uses to keep
// such overrides in-process (a worker has its own module instance).
const curatedExecutors = new Map();

/** Record the currently registered executors as the curated baseline. */
export function sealCuratedExecutors() {
  curatedExecutors.clear();
  for (const [key, executor] of executors) curatedExecutors.set(key, executor);
}

/** Whether name@version still runs the shared core's own executor. */
export function isCuratedExecutor(name, version) {
  const key = `${name}@${version}`;
  return curatedExecutors.has(key) && curatedExecutors.get(key) === executors.get(key);
}

/** Look up an executor. */
export function getExecutor(name, version) {
  const canonical = NODE_ALIASES.get(name) || name;
  return executors.get(`${canonical}@${version}`);
}

/** Whether a node type is implemented in the shared core. */
export function isBuiltinNode(name, version = 1) {
  const manifest = getNodeManifest(name, version);
  return manifest !== undefined && manifest.source?.kind === 'Curated' && executors.has(`${name}@${version}`);
}

/** All manifests, name-sorted, optionally filtered. */
export function listNodes(filter = {}) {
  const result = [];
  for (const versions of manifests.values()) {
    for (const manifest of versions.values()) result.push(manifest);
  }
  const category = filter.category?.toLowerCase();
  const search = filter.search?.toLowerCase();
  return result
    .filter((manifest) => (category ? manifest.category.toLowerCase() === category : true))
    .filter((manifest) =>
      search
        ? `${manifest.name} ${manifest.description} ${manifest.category}`.toLowerCase().includes(search)
        : true,
    )
    .sort((left, right) =>
      left.name === right.name ? left.version - right.version : left.name < right.name ? -1 : 1,
    );
}

function hasLoneSurrogate(value) {
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code >= 0xD800 && code <= 0xDBFF) {
      const next = value.charCodeAt(i + 1);
      if (!(next >= 0xDC00 && next <= 0xDFFF)) return true;
      i++;
    } else if (code >= 0xDC00 && code <= 0xDFFF) {
      return true;
    }
  }
  return false;
}

function isValidEncodedPortSegment(segment) {
  if (typeof segment !== 'string' || segment.length === 0) return false;
  for (let i = 0; i < segment.length; i++) {
    const ch = segment[i];
    if (ch === '%') {
      if (i + 2 >= segment.length) return false;
      const a = segment[i + 1];
      const b = segment[i + 2];
      if (!/[0-9A-Fa-f]/.test(a) || !/[0-9A-Fa-f]/.test(b)) return false;
      i += 2;
      continue;
    }
    if (!/[A-Za-z0-9_.-]/.test(ch)) return false;
  }
  try {
    const decoded = decodeURIComponent(segment);
    if (hasLoneSurrogate(decoded)) return false;
  } catch {
    return false;
  }
  return true;
}

function isValidDynamicPortSuffix(prefix, suffix) {
  if (suffix.length === 0) return false;
  if (prefix === 'in_') return /^(0|[1-9]\d*)$/.test(suffix);
  if (prefix === 'fold_') return /^(0|[1-9]\d*)_(train|test)$/.test(suffix);
  if (prefix === 'out:col:' || prefix === 'out:series:') return isValidEncodedPortSegment(suffix);
  return suffix.length > 0;
}

function matchDynamicPort(dynamicSpecs, name) {
  if (!Array.isArray(dynamicSpecs)) return undefined;
  for (const spec of dynamicSpecs) {
    if (!spec || typeof spec.prefix !== 'string') continue;
    if (name.startsWith(spec.prefix) && name.length > spec.prefix.length) {
      const suffix = name.slice(spec.prefix.length);
      if (!isValidDynamicPortSuffix(spec.prefix, suffix)) continue;
      return {
        name,
        type: spec.type,
        optional: Boolean(spec.optional),
        description: spec.description ?? `Dynamic port matching ${spec.prefix}*`,
        dynamic: true,
        dynamicPrefix: spec.prefix,
      };
    }
  }
  return undefined;
}

export function resolvePortSpec(manifest, direction, name) {
  if (!manifest) return undefined;
  const ports = direction === 'input' ? manifest.inputs : manifest.outputs;
  const found = (ports || []).find((item) => item.name === name);
  if (found) return found;
  const dynamic = direction === 'input' ? manifest.dynamicInputs : manifest.dynamicOutputs;
  return matchDynamicPort(dynamic, name);
}

const NODE_ALIASES = new Map([
  ['analyze', 'analyze.stats'],
  ['stats', 'analyze.stats'],
  ['stats.analyze', 'analyze.stats'],
  ['analysis', 'analyze.stats'],
  ['analysis.stats', 'analyze.stats'],
  ['analyze.stats', 'analyze.stats'],
  ['backtest', 'evaluate.backtest'],
  ['evaluate', 'evaluate.backtest'],
  ['evaluate.backtest', 'evaluate.backtest'],
  ['decompose', 'transform.decompose'],
  ['transform.decompose', 'transform.decompose'],
  ['anomaly.detect', 'transform.anomaly'],
  ['anomaly', 'transform.anomaly'],
  ['transform.anomaly', 'transform.anomaly'],
  ['detect.anomalies', 'transform.anomaly'],
  ['chart', 'output.chart'],
  ['output.chart', 'output.chart'],
  ['download', 'download'],
  ['output.download', 'download'],
  ['assert', 'meta.assert'],
  ['validate', 'meta.assert'],
  ['log', 'meta.assert'],
  ['assert.validate', 'meta.assert'],
  ['assert.validate.log', 'meta.assert'],
  ['meta.assert', 'meta.assert'],
]);

/** One manifest by name; the highest version when `version` is omitted. */
export function getNodeManifest(id, version) {
  let key = id;
  if (!manifests.has(key) && NODE_ALIASES.has(key)) key = NODE_ALIASES.get(key);
  const versions = manifests.get(key);
  if (!versions) return undefined;
  const aliased = key !== id;
  if (version !== undefined) {
    const m = versions.get(version);
    if (!m) return undefined;
    return aliased ? { ...m, name: id } : m;
  }
  const highest = Math.max(...versions.keys());
  const m = versions.get(highest);
  if (!m) return undefined;
  return aliased ? { ...m, name: id } : m;
}

/** The registry facade (a manifest collection today). */
export function getRegistry() {
  return {
    list: listNodes,
    get: getNodeManifest,
    manifests,
  };
}
