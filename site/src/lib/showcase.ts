// The function showcase: one live runner per exported WASM function
// (all 91), each executed against the currently loaded cleaned series
// when the page renders. The pre-commit `site-wasm-coverage` hook
// (site/scripts/check-wasm-coverage.mjs) parses src/ffi.rs, extracts
// the `name: "<export>"` entries below, and verifies every export both
// has a showcase entry here AND is actually called (`wasm.<name>(`)
// from a non-test source file under site/src — so the showcase cannot
// silently drift behind the Rust surface when an export is added.
//
// A runner that cannot run on the current dataset (too few samples, an
// irregular axis, a constant series, a work budget) returns an error
// result carrying the stable `[CODE]` prefix instead of throwing: the
// card shows the caught code, which is itself the demonstration that
// the boundary returns Result rather than aborting.
import {
  CALENDAR_SINE_PERIODS,
  FALLBACK_SEASONAL_PERIOD,
  arForecastWithFallback,
  arOrderForTrainCount,
  bucketStartTimestamps,
  callForecastWithZeroActualShift,
  cleanColumnOptions,
  estimatePeriod,
  exclusiveEndAfterMs,
  featureMaxLagForLength,
  forecastTrainCount,
  gridStartTimestamps,
  hasRegularGridInAnyZone,
  isConstantForecast,
  medianGapMs,
  runAdfTest,
  sesOneStepFitted,
  tryZones,
  type CleanSeries,
  type WasmForecastFlat,
} from "./pipeline";
import { ComputeCancelledError } from "./compute-progress";

// Re-exported so existing imports from "./showcase" keep working; the
// implementation lives in pipeline.ts (shared with the analysis
// bundle's calendar sections, avoiding an import cycle).
export { isConstantForecast, tryZones };
import {
  errorMessage,
  extractErrorCode,
  formatDateMs,
  formatDurationMs,
  formatNumber,
  stridedIndices,
  timestampsNeedTimeLabels,
} from "./format";
import type { TimeSeriesWasm } from "./wasm";

export interface ChartPoint {
  index: number;
  label: string;
  value: number;
}

export interface ChartSeries {
  name: string;
  dashed?: boolean;
  data: ChartPoint[];
}

export interface ShowcaseContext {
  wasm: TimeSeriesWasm;
  timestamps: BigInt64Array;
  values: Float64Array;
  clean: CleanSeries;
  /** Detected seasonal period, or null when none was detected. */
  period: number | null;
  medianGap: bigint;
  /** Display units of the loaded series, when the dataset declares them. */
  units?: string;
  /**
   * Inputs for the entry being run, already merged with its declared
   * defaults (see `ShowcaseParam`). Runners read them through
   * `numberParam` / `textParam` / `booleanParam`; `runShowcase` fills
   * this per entry, so a runner never sees another entry's values.
   */
  params: Readonly<Record<string, ShowcaseParamValue>>;
}

/** One editable input value: number inputs may arrive as strings from the UI. */
export type ShowcaseParamValue = number | string | boolean;

export type ShowcaseParamKind = "number" | "text" | "boolean" | "select";

/**
 * Declarative description of one function input the showcase exposes
 * in the UI. `defaultValue` reproduces the value the runner used
 * before it was configurable, so leaving everything untouched changes
 * nothing.
 */
export interface ShowcaseParam {
  key: string;
  label: string;
  kind: ShowcaseParamKind;
  defaultValue: ShowcaseParamValue;
  min?: number;
  max?: number;
  step?: number;
  /** Allowed values for `kind: "select"`. */
  options?: readonly string[];
  help?: string;
}

/** A parameter's spec plus the value it ran with. */
export interface ShowcaseParamState {
  spec: ShowcaseParam;
  value: ShowcaseParamValue;
}

/** Per-function overrides keyed by export name, then parameter key. */
export type ShowcaseParamOverrides = Record<
  string,
  Record<string, ShowcaseParamValue>
>;

export interface ShowcaseResult {
  name: string;
  family: string;
  blurb: string;
  status: "ok" | "error";
  summary: string;
  code: string | null;
  details?: { label: string; value: string }[];
  series?: ChartSeries[];
  table?: { head: string[]; rows: string[][] };
  /** Wall-clock milliseconds spent inside this entry's runner. */
  durationMs: number;
  /** The entry's inputs and the values used for this run. */
  params: ShowcaseParamState[];
}

interface RunnerOutput {
  summary: string;
  details?: { label: string; value: string }[];
  series?: ChartSeries[];
  table?: { head: string[]; rows: string[][] };
}

export interface ShowcaseEntry {
  name: string;
  family: string;
  blurb: string;
  /** Editable inputs rendered on the function's card; omit for no-arg exports. */
  params?: ShowcaseParam[];
  run: (ctx: ShowcaseContext) => RunnerOutput;
}

function numberInput(
  key: string,
  label: string,
  defaultValue: number,
  extra: Omit<ShowcaseParam, "key" | "label" | "kind" | "defaultValue"> = {},
): ShowcaseParam {
  return { key, label, kind: "number", defaultValue, ...extra };
}

function textInput(
  key: string,
  label: string,
  defaultValue: string,
  extra: Omit<ShowcaseParam, "key" | "label" | "kind" | "defaultValue"> = {},
): ShowcaseParam {
  return { key, label, kind: "text", defaultValue, ...extra };
}

function booleanInput(
  key: string,
  label: string,
  defaultValue: boolean,
  extra: Omit<ShowcaseParam, "key" | "label" | "kind" | "defaultValue"> = {},
): ShowcaseParam {
  return { key, label, kind: "boolean", defaultValue, ...extra };
}

function selectInput(
  key: string,
  label: string,
  defaultValue: string,
  options: readonly string[],
  extra: Omit<ShowcaseParam, "key" | "label" | "kind" | "defaultValue" | "options"> = {},
): ShowcaseParam {
  return { key, label, kind: "select", defaultValue, options, ...extra };
}

/** Copy of a parameter list with the given defaults replaced. */
function withDefaults(
  params: readonly ShowcaseParam[],
  defaults: Record<string, ShowcaseParamValue>,
): ShowcaseParam[] {
  return params.map((spec) =>
    spec.key in defaults
      ? { ...spec, defaultValue: defaults[spec.key] as ShowcaseParamValue }
      : spec,
  );
}

/** Raw parameter value for the running entry, or undefined when not declared. */
function rawParam(
  ctx: ShowcaseContext,
  key: string,
): ShowcaseParamValue | undefined {
  return ctx.params[key];
}

/**
 * Read a numeric input. UI number fields deliver strings (and "" while
 * the field is cleared), so parse and reject non-finite values with a
 * message that names the parameter instead of passing NaN into WASM.
 */
export function numberParam(ctx: ShowcaseContext, key: string): number {
  const raw = rawParam(ctx, key);
  const value =
    typeof raw === "number" ? raw : typeof raw === "string" && raw.trim() !== "" ? Number(raw) : Number.NaN;
  if (!Number.isFinite(value)) {
    throw new Error(
      `parameter "${key}" needs a finite number (got ${raw === undefined ? "no value" : JSON.stringify(raw)})`,
    );
  }
  return value;
}

/** Like `numberParam`, but null when the entry did not declare the input. */
export function optionalNumberParam(
  ctx: ShowcaseContext,
  key: string,
): number | null {
  if (rawParam(ctx, key) === undefined) {
    return null;
  }
  return numberParam(ctx, key);
}

/** Largest value a WASM `u32` argument can carry. */
export const MAX_U32 = 0xffff_ffff;

/**
 * Read a numeric input that must be an integer in `[min, max]`:
 * observation counts index result arrays and cross the WASM boundary as
 * `u32`, so a fraction would be silently truncated there while the
 * JS-side matrix slicing kept splitting rows, and a value beyond the
 * `u32` range wraps modulo 2^32 (4294967296 becomes 0, -1 becomes
 * 4294967295) instead of being rejected by the boundary.
 */
function integerParam(
  ctx: ShowcaseContext,
  key: string,
  min = 0,
  max = MAX_U32,
): number {
  const value = numberParam(ctx, key);
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new Error(
      `parameter "${key}" must be an integer in [${min}, ${max}] (got ${value})`,
    );
  }
  return value;
}

/**
 * Read a numeric input that must be a fraction in `[min, max]`. The UI
 * number field advertises its range but still accepts typed values
 * outside it; the fit-fraction runners used to clamp those silently
 * (and a zero fit slice made one-hot encoding fail with a misleading
 * UNKNOWN_CATEGORY), so reject them instead, naming the parameter.
 */
function fractionParam(
  ctx: ShowcaseContext,
  key: string,
  min: number,
  max: number,
): number {
  const value = numberParam(ctx, key);
  if (!(value >= min && value <= max)) {
    throw new Error(
      `parameter "${key}" must be a fraction in [${min}, ${max}] (got ${value})`,
    );
  }
  return value;
}

export function textParam(ctx: ShowcaseContext, key: string): string {
  const raw = rawParam(ctx, key);
  if (typeof raw === "string") {
    return raw;
  }
  if (raw === undefined) {
    throw new Error(`parameter "${key}" is not set`);
  }
  return String(raw);
}

export function booleanParam(ctx: ShowcaseContext, key: string): boolean {
  const raw = rawParam(ctx, key);
  if (typeof raw === "boolean") {
    return raw;
  }
  if (raw === "true" || raw === "false") {
    return raw === "true";
  }
  throw new Error(
    `parameter "${key}" needs a boolean (got ${raw === undefined ? "no value" : JSON.stringify(raw)})`,
  );
}

/** Merge an entry's declared defaults with the user's overrides. */
export function resolveShowcaseParams(
  entry: ShowcaseEntry,
  overrides: Record<string, ShowcaseParamValue> | undefined,
): Record<string, ShowcaseParamValue> {
  const resolved: Record<string, ShowcaseParamValue> = {};
  for (const spec of entry.params ?? []) {
    resolved[spec.key] = spec.defaultValue;
  }
  for (const [key, value] of Object.entries(overrides ?? {})) {
    // Ignore stale overrides for inputs that no longer exist.
    if (entry.params?.some((spec) => spec.key === key)) {
      resolved[key] = value;
    }
  }
  return resolved;
}

/**
 * Whether a parameter's current value is its declared default. Number
 * fields hand back strings ("5", "" while cleared), so a plain
 * `Object.is` would count retyping the default as a change; compare
 * numbers numerically instead (an empty field means the NaN default
 * of an "empty = estimate" input).
 */
export function isDefaultShowcaseValue(
  spec: ShowcaseParam,
  value: ShowcaseParamValue,
): boolean {
  if (spec.kind === "number") {
    const fallback =
      typeof spec.defaultValue === "number"
        ? spec.defaultValue
        : Number(spec.defaultValue);
    if (Number.isNaN(fallback)) {
      return value === "" || (typeof value === "number" && Number.isNaN(value));
    }
    const numeric =
      typeof value === "number"
        ? value
        : typeof value === "string" && value.trim() !== ""
          ? Number(value)
          : Number.NaN;
    return numeric === fallback;
  }
  if (spec.kind === "boolean") {
    return String(value) === String(spec.defaultValue);
  }
  return String(value) === String(spec.defaultValue);
}

/** Monotonic clock where available (browsers, Node); Date.now otherwise. */
function nowMs(): number {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

const MAX_CHART_POINTS = 240;

function points(
  values: readonly number[],
  timestamps?: readonly bigint[],
  offset = 0,
): ChartPoint[] {
  // ceil-based stride via stridedIndices: at most MAX_CHART_POINTS
  // points (floor(len/cap) plotted 250 for len=1000) and the final
  // point is always included (the old walk stopped at 996).
  const includeTime = timestamps ? timestampsNeedTimeLabels(timestamps) : false;
  const out: ChartPoint[] = [];
  for (const i of stridedIndices(values.length, MAX_CHART_POINTS)) {
    const index = offset + i;
    out.push({
      index,
      label: timestamps?.[index] !== undefined ? formatDateMs(timestamps[index] as bigint, includeTime) : String(index),
      value: values[i] as number,
    });
  }
  return out;
}

function series(
  name: string,
  values: readonly number[],
  timestamps?: readonly bigint[],
  offset = 0,
  dashed = false,
): ChartSeries {
  return { name, dashed, data: points(values, timestamps, offset) };
}

/**
 * One-line summary of a (possibly very large) result array. Min/max are
 * found with an explicit loop: spreading a large dropped CSV's worth of
 * values into `Math.min(...values)` overflows the call stack
 * (`RangeError: Maximum call stack size exceeded`), which would turn a
 * legitimate large input into a spurious error card.
 */
export function summarizeArray(label: string, values: readonly number[]): string {
  if (values.length === 0) {
    return `${label}: empty`;
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let hasFinite = false;
  for (const value of values) {
    if (Number.isFinite(value)) {
      hasFinite = true;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  const minText = hasFinite ? formatNumber(min) : "none";
  const maxText = hasFinite ? formatNumber(max) : "none";
  return (
    `${label}: n=${values.length}, first=${formatNumber(values[0] as number)}, ` +
    `last=${formatNumber(values[values.length - 1] as number)}, ` +
    `min=${minText}, max=${maxText}`
  );
}

/**
 * Copy of the series with two interior samples holed to NaN, for the
 * missing-data showcase runners. Needs at least four samples so the hole
 * keeps an observed sample on both sides (`mid-1` and `mid+2`): with
 * fewer, writing `holed[mid+1]` falls off the end of the typed array and
 * reading the fill back yields `undefined`, which must never be reported
 * as a successful ("ok") result — throw here and let the runner's error
 * card carry the explanation instead. For larger series the hole stays
 * near the middle but never so far along that `mid+2` runs past the end.
 */
function holedInteriorPair(values: Float64Array): { holed: Float64Array; mid: number } {
  if (values.length < 4) {
    throw new Error(
      `needs at least 4 samples to hole two interior samples with observed brackets on both sides (got ${values.length})`,
    );
  }
  const mid = Math.min(Math.floor(values.length / 2), values.length - 3);
  const holed = Float64Array.from(values);
  holed[mid] = Number.NaN;
  holed[mid + 1] = Number.NaN;
  return { holed, mid };
}

function labelledDetails(
  labels: readonly string[],
  values: readonly number[],
  digits = 3,
): { label: string; value: string }[] {
  return labels.map((label, i) => ({
    label,
    value: formatNumber(values[i] as number, digits),
  }));
}

/** Whether `values` holds at least two distinct entries. */
function hasVariation(values: ArrayLike<number>): boolean {
  if (values.length === 0) {
    return false;
  }
  const first = values[0] as number;
  for (let index = 1; index < values.length; index += 1) {
    if (values[index] !== first) {
      return true;
    }
  }
  return false;
}

/**
 * Whether `candidate` is an exact affine copy of `values`
 * (`candidate[t] ≈ a + b·values[t]` for every t), constant columns
 * included (b = 0) and non-finite entries treated as unusable. Such a
 * column is collinear with the loaded series once the design has an
 * intercept, so it cannot serve as an independent second regressor: VAR's
 * residual covariance and Granger's joint design stay singular however
 * the data varies. The tolerance is relative to the column's magnitude so
 * a scaled copy with floating-point rounding is still recognised.
 */
function isAffineCopyOf(
  values: ArrayLike<number>,
  candidate: ArrayLike<number>,
): boolean {
  const n = values.length;
  if (candidate.length !== n) {
    return true;
  }
  for (let i = 0; i < n; i += 1) {
    if (!Number.isFinite(candidate[i] as number)) {
      return true;
    }
  }
  // Two points with distinct primary values determine the affine map.
  let second = -1;
  for (let i = 1; i < n; i += 1) {
    if (values[i] !== values[0]) {
      second = i;
      break;
    }
  }
  if (second < 0) {
    // Constant primary column: only a constant candidate is collinear.
    return !hasVariation(candidate);
  }
  const x0 = values[0] as number;
  const slope =
    ((candidate[second] as number) - (candidate[0] as number)) /
    ((values[second] as number) - x0);
  const intercept = (candidate[0] as number) - slope * x0;
  let scale = 1;
  for (let i = 0; i < n; i += 1) {
    scale = Math.max(scale, Math.abs(candidate[i] as number));
  }
  const tolerance = 1e-9 * scale;
  for (let i = 0; i < n; i += 1) {
    if (
      Math.abs(
        (candidate[i] as number) - (intercept + slope * (values[i] as number)),
      ) > tolerance
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Two aligned companion series for the bivariate runners: the loaded
 * series and the first extra CSV column that can act as an independent
 * second variable (weather's humidity for temperature) — same length,
 * varying, and not an affine copy of the loaded series (a constant or
 * scaled copy is collinear with it once the design has an intercept).
 * Scanning every extra column matters because the file's first extra
 * column is often a duplicate or constant one that would hide a later
 * usable variable. Otherwise the companion is the one-step-lagged copy
 * with a small deterministic wiggle.
 *
 * The exact lag copy alone is a perfect regressor of itself: in a VAR
 * one equation then fits perfectly, so the residual covariance is
 * singular (order selection, Johansen and VECM all report
 * SINGULAR_RESIDUAL_COVARIANCE), and in Granger the candidate's lags
 * are exactly the target's own lags (SINGULAR_DESIGN). That is an
 * artefact of the input mapping, not a property of the data, so the
 * default inputs must avoid it.
 */
function companionSeries(ctx: ShowcaseContext): {
  first: number[];
  second: number[];
  /** Human label for the second series, used in card summaries. */
  label: string;
} {
  const n = ctx.values.length;
  const first = Array.from(ctx.values);
  const extra = ctx.clean.extraColumns.find(
    (column) =>
      column.values.length === n &&
      hasVariation(column.values) &&
      !isAffineCopyOf(ctx.values, column.values),
  );
  if (extra) {
    return {
      first,
      second: Array.from(extra.values),
      label: extra.name,
    };
  }
  const second = first.map((value, t) =>
    t === 0
      ? value
      : (first[t - 1] as number) +
        0.05 * Math.sin(t / 3) * (1 + Math.abs(first[t - 1] as number)),
  );
  return {
    first,
    second,
    label: "one-step lagged companion",
  };
}

/** Two-series VAR inputs: two aligned companion series (a real second
 * CSV column when available), and a normalised time exog path with
 * `futureSteps` continuation rows (one per forecast step, matching the
 * `steps x n_exog` future-exog contract). */
function varInputs(
  ctx: ShowcaseContext,
  futureSteps = 3,
): {
  endog: number[];
  exog: number[];
  futureExog: number[];
} {
  const n = ctx.values.length;
  const companion = companionSeries(ctx);
  const endog: number[] = [];
  for (let t = 0; t < n; t += 1) {
    endog.push(companion.first[t] as number);
    endog.push(companion.second[t] as number);
  }
  const scale = Math.max(1, n);
  const exog = Array.from({ length: n }, (_, t) => t / scale);
  const futureExog = Array.from({ length: futureSteps }, (_, h) => (n + h) / scale);
  return { endog, exog, futureExog };
}

/**
 * VARMAX inputs: the same two-series VAR matrix as `varInputs` (which
 * already keeps the columns from being exactly collinear).
 */
function varmaxInputs(
  ctx: ShowcaseContext,
  futureSteps = 3,
): {
  endog: number[];
  exog: number[];
  futureExog: number[];
} {
  return varInputs(ctx, futureSteps);
}

function twoSeries(ctx: ShowcaseContext): {
  timestamps: BigInt64Array;
  values: Float64Array;
  lengths: number[];
  grid: BigInt64Array;
  description: string;
} {
  const extra = ctx.clean.extraColumns[0];
  if (extra && extra.values.length === ctx.values.length) {
    return {
      timestamps: BigInt64Array.from([...ctx.timestamps, ...ctx.timestamps]),
      values: Float64Array.from([...ctx.values, ...extra.values]),
      lengths: [ctx.values.length, extra.values.length],
      grid: BigInt64Array.from(ctx.timestamps),
      description: `primary column vs "${extra.name}" (same timestamps)`,
    };
  }
  const n = ctx.values.length;
  const bStart = Math.floor(n * 0.25);
  const aEnd = Math.max(bStart + 1, Math.ceil(n * 0.75));
  const aTs = ctx.timestamps.slice(0, aEnd);
  const bTs = ctx.timestamps.slice(bStart);
  return {
    timestamps: BigInt64Array.from([...aTs, ...bTs]),
    values: Float64Array.from([
      ...ctx.values.slice(0, aEnd),
      ...ctx.values.slice(bStart),
    ]),
    lengths: [aTs.length, bTs.length],
    grid: BigInt64Array.from(bTs),
    description:
      "two overlapping time slices of the primary column (first 75% and last 75%)",
  };
}

// tryZones is implemented in pipeline.ts (first successful zone wins,
// the first error is thrown when every zone fails) and imported above.

/**
 * Period actually passed to period-requiring exports for this
 * context: the entry's `period` input when it declares one and the
 * value is positive, else the detected period, else the labelled
 * fallback.
 */
function effectivePeriod(ctx: ShowcaseContext): number {
  const override = optionalNumberParam(ctx, "period");
  if (override !== null) {
    if (
      !Number.isInteger(override) ||
      override < 0 ||
      override > MAX_U32
    ) {
      throw new Error(
        `parameter "period" must be an integer in [0, ${MAX_U32}] (got ${override})`,
      );
    }
    if (override > 0) {
      return override;
    }
  }
  return ctx.period ?? FALLBACK_SEASONAL_PERIOD;
}

/** Positive millisecond window from a multiple of the median gap. */
function rollingWindowMs(ctx: ShowcaseContext, multiplier: number): bigint {
  if (!(multiplier > 0)) {
    throw new Error(`window multiplier must be positive (got ${multiplier})`);
  }
  if (ctx.medianGap <= 0n) {
    return 1n;
  }
  const window = BigInt(Math.round(Number(ctx.medianGap) * multiplier));
  return window > 0n ? window : 1n;
}

/**
 * Run `call` in the entry's `zone` input when it names one (explicit
 * errors surface as-is), else trial the standard zones as usual.
 */
function inZone<T>(
  ctx: ShowcaseContext,
  call: (zone: string) => T,
): { value: T; zone: string } {
  const requested = textParam(ctx, "zone").trim();
  if (requested !== "") {
    return { value: call(requested), zone: requested };
  }
  return tryZones(call);
}

/** Parse a comma-separated list of positive integer observation offsets. */
function parseOffsets(text: string): number[] {
  const offsets: number[] = [];
  for (const part of text.split(",")) {
    const trimmed = part.trim();
    if (trimmed === "") {
      continue;
    }
    const value = Number(trimmed);
    if (!Number.isInteger(value) || value < 1 || value > MAX_U32) {
      throw new Error(
        `offsets must be integers in [1, ${MAX_U32}] (got ${JSON.stringify(trimmed)})`,
      );
    }
    if (!offsets.includes(value)) {
      offsets.push(value);
    }
  }
  return offsets;
}

/**
 * Clipped sample count of the count window anchored at `anchor`, the
 * same `[lo, hi)` range the export aggregates: centred windows are
 * `[anchor - window/2, anchor - window/2 + window)` (pandas
 * `center=True`), forward `[anchor, anchor + window)` and trailing
 * `[anchor - window + 1, anchor + 1)`, each clipped to `[0, n)`.
 */
function countWindowSize(
  kind: string,
  anchor: number,
  n: number,
  window: number,
): number {
  const nominalLo =
    kind === "centred"
      ? anchor - Math.floor(window / 2)
      : kind === "forward"
        ? anchor
        : anchor - window + 1;
  const nominalHi =
    kind === "centred"
      ? nominalLo + window
      : kind === "forward"
        ? anchor + window
        : anchor + 1;
  const lo = Math.max(0, Math.min(n, nominalLo));
  const hi = Math.max(0, Math.min(n, nominalHi));
  return hi - lo;
}

/**
 * Anchor timestamps for a count-window result of the given kind,
 * window and minimum periods. The export emits one value per anchor
 * whose *clipped* window holds at least `minPeriods` samples, so the
 * first emitted anchor depends on `minPeriods`, not just the
 * full-window offset (pandas keeps early partial windows when
 * `min_periods` is smaller than the window). Emitted anchors are
 * contiguous, so the timestamps are the `emitted` entries starting at
 * the first anchor that satisfies the same clipping rule.
 */
function countWindowAnchors(
  ctx: ShowcaseContext,
  kind: string,
  emitted: number,
  window: number,
  minPeriods: number,
): BigInt64Array {
  const n = ctx.timestamps.length;
  let first = 0;
  while (first < n && countWindowSize(kind, first, n, window) < minPeriods) {
    first += 1;
  }
  return ctx.timestamps.slice(first, first + emitted);
}

/**
 * Validated integer window inputs shared by the four count-window
 * runners. The export takes `u32` window/min_periods, so fractional or
 * out-of-range values would be silently truncated by the WASM boundary
 * (and then disagree with the chart math); reject them with a message
 * naming the parameter instead. `min_periods` must be in `[1, window]`.
 */
function countWindowArgs(ctx: ShowcaseContext): {
  kind: string;
  window: number;
  minPeriods: number;
} {
  const kind = textParam(ctx, "kind");
  const window = numberParam(ctx, "window");
  const minPeriods = numberParam(ctx, "minPeriods");
  if (!Number.isInteger(window) || window < 1 || window > MAX_U32) {
    throw new Error(
      `parameter "window" must be an integer in [1, ${MAX_U32}] (got ${window})`,
    );
  }
  if (
    !Number.isInteger(minPeriods) ||
    minPeriods < 1 ||
    minPeriods > window
  ) {
    throw new Error(
      `parameter "minPeriods" must be an integer in [1, window=${window}] (got ${minPeriods})`,
    );
  }
  return { kind, window, minPeriods };
}

/**
 * Validated Welch/spectrogram segment shape shared by both runners.
 * `nperseg` is capped at the series length (the export needs it <= n)
 * and `noverlap` defaults to half a segment for any negative input
 * (the UI advertises -1). Both are u32 at the boundary, so fractions
 * are rejected instead of silently truncated.
 */
function segmentArgs(
  ctx: ShowcaseContext,
  label: string,
): { nperseg: number; noverlap: number } {
  const requested = numberParam(ctx, "nperseg");
  if (!Number.isInteger(requested) || requested < 2) {
    throw new Error(
      `parameter "nperseg" must be an integer >= 2 (got ${requested})`,
    );
  }
  const nperseg = Math.min(requested, ctx.values.length);
  if (nperseg < 2) {
    throw new Error(`${label} needs at least 2 samples (got n=${ctx.values.length})`);
  }
  const overlapInput = numberParam(ctx, "noverlap");
  const noverlap = overlapInput < 0 ? Math.floor(nperseg / 2) : overlapInput;
  if (!Number.isInteger(noverlap) || noverlap < 0 || noverlap >= nperseg) {
    throw new Error(
      `parameter "noverlap" must be an integer in [0, ${nperseg - 1}] (or negative for half a segment) (got ${overlapInput})`,
    );
  }
  return { nperseg, noverlap };
}

/**
 * Parse comma-separated seasonal period candidates. Empty text means
 * no candidates; every other token must be an integer >= 2, so a typo
 * is a clear error instead of silently searching a different set.
 */
function parsePeriodCandidates(text: string): number[] {
  const candidates: number[] = [];
  for (const part of text.split(",")) {
    const trimmed = part.trim();
    if (trimmed === "") {
      continue;
    }
    const value = Number(trimmed);
    if (!Number.isInteger(value) || value < 2 || value > MAX_U32) {
      throw new Error(
        `period candidates must be integers in [2, ${MAX_U32}] (got ${JSON.stringify(trimmed)})`,
      );
    }
    if (!candidates.includes(value)) {
      candidates.push(value);
    }
  }
  return candidates;
}

/**
 * Run `call`, appending `hint` to a caught work-budget error. The
 * stable `[TOO_MUCH_WORK]` prefix is preserved (the card's code badge
 * and the auto stage summary read it), and the hint names the input
 * that actually drives the cost instead of leaving a bare huge number.
 */
function withTooMuchWorkHint<T>(hint: string, call: () => T): T {
  try {
    return call();
  } catch (error) {
    const message = errorMessage(error);
    if (extractErrorCode(message) === "TOO_MUCH_WORK") {
      throw new Error(`${message} (${hint})`);
    }
    throw error;
  }
}

function periodNote(ctx: ShowcaseContext): string {
  const override = optionalNumberParam(ctx, "period");
  if (override !== null && override > 0) {
    return ` (period ${override} chosen in the inputs)`;
  }
  return ctx.period === null
    ? ` (fallback period ${FALLBACK_SEASONAL_PERIOD}: no seasonal period detected)`
    : ` (period ${ctx.period})`;
}

/**
 * Training slice and horizon for the forecast runners. Both are
 * optional per-entry inputs (`trainFraction`, `horizon`); their
 * defaults are the 80% split and 12 steps the showcase used before.
 */
function forecastSlice(ctx: ShowcaseContext, horizon = 12): {
  trainTimestamps: BigInt64Array;
  trainValues: Float64Array;
  horizon: number;
} {
  const fraction = optionalNumberParam(ctx, "trainFraction") ?? 0.8;
  if (!(fraction > 0 && fraction < 1)) {
    throw new Error(
      `parameter "trainFraction" must be strictly between 0 and 1 (got ${fraction})`,
    );
  }
  const n = ctx.values.length;
  const trainCount = Math.max(1, Math.floor(n * fraction));
  const resolvedHorizon = optionalNumberParam(ctx, "horizon") ?? horizon;
  if (
    !Number.isInteger(resolvedHorizon) ||
    resolvedHorizon < 1 ||
    resolvedHorizon > MAX_U32
  ) {
    throw new Error(
      `parameter "horizon" must be an integer in [1, ${MAX_U32}] (got ${resolvedHorizon})`,
    );
  }
  return {
    trainTimestamps: ctx.timestamps.slice(0, trainCount),
    trainValues: ctx.values.slice(0, trainCount),
    horizon: resolvedHorizon,
  };
}

function forecastSummary(
  flat: WasmForecastFlat,
  constantReason = "the model's multi-step path has no variation on this data",
): string {
  const mapeText =
    flat.mape !== null ? `${formatNumber(flat.mape)}%` : "unavailable (zero actual in training window)";
  const base =
    `${summarizeArray("forecasts", flat.forecasts)}; training MAE=${formatNumber(flat.mae)}, ` +
    `RMSE=${formatNumber(flat.rmse)}, MAPE=${mapeText}`;
  const shifted =
    flat.shiftedBy !== null
      ? `${base}; zero actual in training window: fitted on the series shifted by +${formatNumber(flat.shiftedBy)} and shifted back (exact for additive models)`
      : base;
  const flatNote = constantForecastNote(flat.forecasts, constantReason);
  return flatNote ? `${shifted}; ${flatNote}` : shifted;
}

/** Human label for the loaded value column (units appended when known). */
function seriesLabel(ctx: ShowcaseContext): string {
  const column =
    ctx.clean.columnNames[ctx.clean.selectedColumnIndex] ?? "value";
  return ctx.units ? `${column} (${ctx.units})` : column;
}

/**
 * Timestamps for observation indices `0..count-1`: the loaded ones while
 * they exist, then the median-gap grid beyond the end of the series (the
 * same extrapolation the main chart uses for future steps).
 */
function observationTimestamps(ctx: ShowcaseContext, count: number): bigint[] {
  const out: bigint[] = [];
  const known = ctx.timestamps.length;
  const lastKnown = known > 0 ? (ctx.timestamps[known - 1] as bigint) : 0n;
  const lastGap =
    known >= 2 ? lastKnown - (ctx.timestamps[known - 2] as bigint) : 0n;
  const gap = ctx.medianGap > 0n ? ctx.medianGap : lastGap > 0n ? lastGap : 1n;
  for (let i = 0; i < count; i += 1) {
    out.push(
      i < known
        ? (ctx.timestamps[i] as bigint)
        : lastKnown + BigInt(i - known + 1) * gap,
    );
  }
  return out;
}

/** Interval label ("95% ") for a significance level, or "" when unset. */
export function intervalPercent(alpha: number | undefined): string {
  if (alpha === undefined || !(alpha > 0 && alpha < 1)) {
    return "";
  }
  return `${formatNumber((1 - alpha) * 100, 0)}% `;
}

/**
 * Significance level an export actually used. ETS and unobserved
 * components treat `alpha = 0` as their documented `0.05` default (their
 * bounds are always returned), so labels must name the level the bounds
 * were computed at rather than omitting it. Exports where `0` means "no
 * intervals" (ARIMA, AR-exog, AR-direct) pass their alpha through
 * unchanged.
 */
export function resolvedIntervalAlpha(
  alpha: number | undefined,
  fallback = 0.05,
): number | undefined {
  if (alpha === undefined) {
    return undefined;
  }
  return alpha === 0 ? fallback : alpha;
}

/** Mean of consecutive complete groups of `stride` values. */
function aggregateMean(values: ArrayLike<number>, stride: number): Float64Array {
  const count = Math.floor(values.length / stride);
  const out = new Float64Array(count);
  for (let group = 0; group < count; group += 1) {
    let sum = 0;
    for (let offset = 0; offset < stride; offset += 1) {
      sum += values[group * stride + offset] as number;
    }
    out[group] = sum / stride;
  }
  return out;
}

interface BudgetedUcForecast {
  flat: Float64Array;
  trainValues: Float64Array;
  horizon: number;
  /** Seasonal period actually passed after aggregation. */
  period: number;
  /** Observations averaged per step (1 = the raw series). */
  stride: number;
  /** Aggregated training timestamps plus the forecast steps. */
  timestamps: bigint[];
}

/**
 * UnobservedComponents with an automatically aggregated input when the
 * structural state is too wide for the documented per-call work budget.
 *
 * The dense Kalman covariance costs `n * m^3` visits per evaluation, so
 * at a daily period of 24 on hourly data the minimum evaluation count
 * alone exceeds the budget however the training fraction is reduced (a
 * 24-state covariance leaves room for only a few dozen points). Mean
 * aggregation keeps the daily cycle (`period / stride`) while shrinking
 * both `n` and `m`; the smallest stride that fits is used and its effect
 * is reported in the card, never applied silently. Strides are divisors
 * of the period, so the aggregated period is exact rather than a
 * truncated non-harmonic.
 */
function unobservedComponentsWithinBudget(
  ctx: ShowcaseContext,
  slice: {
    trainTimestamps: BigInt64Array;
    trainValues: Float64Array;
    horizon: number;
  },
  options: {
    model: string;
    period: number;
    cycle: boolean;
    arOrder: number;
    alpha: number;
  },
): BudgetedUcForecast {
  const gap = ctx.medianGap > 0n ? ctx.medianGap : 1n;
  let lastError: unknown = null;
  for (let stride = 1; stride <= options.period; stride += 1) {
    if (options.period % stride !== 0) {
      continue;
    }
    const period = options.period / stride;
    if (period < 2) {
      continue;
    }
    const trainValues =
      stride === 1 ? slice.trainValues : aggregateMean(slice.trainValues, stride);
    if (trainValues.length < 10 || trainValues.length < 2 * period) {
      continue;
    }
    const horizon = Math.max(1, Math.ceil(slice.horizon / stride));
    const starts: bigint[] = [];
    for (let index = 0; index < trainValues.length; index += 1) {
      starts.push(slice.trainTimestamps[index * stride] as bigint);
    }
    const trainTimestamps = BigInt64Array.from(starts);
    const timestamps: bigint[] = [...starts];
    const lastTimestamp = starts[starts.length - 1] as bigint;
    for (let step = 1; step <= horizon; step += 1) {
      timestamps.push(lastTimestamp + BigInt(step * stride) * gap);
    }
    try {
      const flat = ctx.wasm.unobserved_components_forecast_series(
        trainTimestamps,
        trainValues,
        options.model,
        period,
        options.cycle,
        options.arOrder,
        horizon,
        options.alpha,
      );
      return { flat, trainValues, horizon, period, stride, timestamps };
    } catch (error) {
      if (extractErrorCode(errorMessage(error)) !== "TOO_MUCH_WORK") {
        throw error;
      }
      lastError = error;
    }
  }
  throw new Error(
    `${
      lastError === null
        ? "no divisor stride of the period leaves enough training points for the structural seasonal state"
        : errorMessage(lastError)
    } (the structural seasonal state is too wide even after aggregating the training series; reduce the model's cycle/AR components or the training fraction, not the detected daily period)`,
  );
}

/**
 * Explicit note for a legitimately flat forecast, so a constant line is
 * never silently presented as if it varied. `reason` names why the model
 * is flat by construction.
 */
export function constantForecastNote(
  forecasts: readonly number[],
  reason: string,
): string | null {
  return isConstantForecast(forecasts)
    ? `multi-step forecast is constant (${reason})`
    : null;
}

/** Aggregates read from a `forecast_backtest_series` flat result. */
export interface BacktestSummary {
  folds: number;
  origins: number[];
  mae: number;
  rmse: number;
  /** Null when a zero scored actual made the WASM MAPE aggregate NaN. */
  mape: number | null;
  /** Zero-safe alternative `100 · mean(2|e| / (|actual| + |forecast|))`. */
  smape: number;
  /**
   * Folds whose one-step and h-step forecasts are identical. With
   * horizon 2 those are the whole path, so equality means a constant
   * path; for horizon > 2 only the endpoints are visible in the flat
   * result and intermediate steps are unknown, so this is endpoint
   * agreement, not proof of a constant path.
   */
  matchingEndpointFolds: number;
}

/**
 * Unpack a `forecast_backtest_series` flat result
 * (`[origin, one-step forecast/error, h-step forecast/error]` blocks +
 * `mae, rmse, mape`).
 *
 * The WASM MAPE aggregate is `NaN` when any scored actual is zero (MAPE
 * is undefined there); it is reported as `null` here so the UI can say
 * "unavailable" instead of rendering `NaN`, while MAE/RMSE and the
 * zero-safe sMAPE (computed from each fold's recovered actual
 * `forecast + error`) stay available. `matchingEndpointFolds` counts
 * folds whose one-step and h-step forecasts coincide: the whole path for
 * horizon 2, but only the endpoints for a longer horizon, so a flat path
 * is diagnosed rather than silently drawn without overclaiming.
 */
export function summarizeBacktest(raw: readonly number[]): BacktestSummary {
  if (raw.length < 3 + 5 || (raw.length - 3) % 5 !== 0) {
    throw new Error(
      `forecast_backtest_series returned ${raw.length} values: expected fold blocks plus 3 aggregates`,
    );
  }
  const folds = (raw.length - 3) / 5;
  const aggregate = raw.length - 3;
  const origins: number[] = [];
  let symmetric = 0;
  let matchingEndpointFolds = 0;
  for (let fold = 0; fold < folds; fold += 1) {
    const base = fold * 5;
    origins.push(raw[base] as number);
    const oneStepForecast = raw[base + 1] as number;
    const oneStepError = raw[base + 2] as number;
    const hStepForecast = raw[base + 3] as number;
    const hStepError = raw[base + 4] as number;
    if (oneStepForecast === hStepForecast) {
      matchingEndpointFolds += 1;
    }
    for (const [forecast, error] of [
      [oneStepForecast, oneStepError],
      [hStepForecast, hStepError],
    ] as const) {
      const actual = forecast + error;
      const denominator = Math.abs(actual) + Math.abs(forecast);
      if (denominator !== 0) {
        symmetric += (2 * Math.abs(error)) / denominator;
      }
    }
  }
  const scored = 2 * folds;
  const wasmMape = raw[aggregate + 2] as number;
  return {
    folds,
    origins,
    mae: raw[aggregate] as number,
    rmse: raw[aggregate + 1] as number,
    mape: Number.isNaN(wasmMape) ? null : wasmMape,
    smape: (100 * symmetric) / scored,
    matchingEndpointFolds,
  };
}

/**
 * One-line backtest summary: MAPE is labelled unavailable (never `NaN`)
 * when a zero actual makes it undefined, sMAPE is always offered as the
 * zero-safe alternative, and matching forecast endpoints are named with
 * the model's reason. Endpoint equality is only called a constant path
 * for horizon 2 (where the endpoints are the whole path); for a longer
 * horizon the intermediate steps are not in the flat result, so the
 * summary says so instead of overclaiming.
 */
export function backtestSummaryText(
  summary: BacktestSummary,
  options: { model?: string; horizon?: number } = {},
): string {
  const mapeText =
    summary.mape === null
      ? "MAPE=unavailable (zero actual in scored window)"
      : `MAPE=${formatNumber(summary.mape)}%`;
  const horizon = options.horizon ?? 0;
  const endpointMatches = summary.matchingEndpointFolds === summary.folds;
  const flatness =
    horizon <= 1
      ? ""
      : endpointMatches
        ? options.model === "ses"
          ? "; every fold's one-step and h-step forecast coincide (SES repeats its final level by definition)"
          : horizon === 2
            ? "; every fold's one-step and h-step forecast coincide (a constant path, not a varying forecast)"
            : "; every fold's one-step and h-step forecast coincide (endpoints only: with horizon > 2 the intermediate steps are not reported, so the whole path is not proven flat)"
        : summary.matchingEndpointFolds > 0
          ? `; ${summary.matchingEndpointFolds}/${summary.folds} folds have identical one-step and h-step forecasts`
          : "";
  return (
    `${summary.folds} fold(s) at origins [${summary.origins.join(", ")}]; ` +
    `MAE=${formatNumber(summary.mae)}, RMSE=${formatNumber(summary.rmse)}, ` +
    `${mapeText}, sMAPE=${formatNumber(summary.smape)}%${flatness}`
  );
}

export interface ForecastChartInput {
  trainValues: ArrayLike<number>;
  horizon: number;
  forecasts: readonly number[];
  lower?: readonly number[] | null;
  upper?: readonly number[] | null;
  /** Significance level behind lower/upper (0.05 → "95%"). */
  intervalAlpha?: number;
  /** Optional varying fitted path over the training slice. */
  fitted?: readonly number[] | null;
  fittedName?: string;
  /**
   * Time grid of the training slice plus the forecast steps, when the
   * model did not run on the raw observation grid (e.g. the aggregated
   * UnobservedComponents input). Defaults to the context's timestamps
   * extended by its median gap.
   */
  timestamps?: readonly bigint[];
}

/**
 * Chart data for a forecast-model output: the observed/training history,
 * the forecast trajectory continuing from the last training sample, and
 * the prediction-interval bounds when the export returned them. Series
 * names carry the loaded column's units and the horizon, and
 * SeriesLineChart distinguishes every series by dash pattern as well as
 * colour.
 */
export function forecastChartSeries(
  ctx: ShowcaseContext,
  modelLabel: string,
  input: ForecastChartInput,
): ChartSeries[] {
  const { horizon, forecasts } = input;
  if (forecasts.length < horizon) {
    throw new Error(
      `${modelLabel} returned ${forecasts.length} forecast step(s) for horizon ${horizon}`,
    );
  }
  const trainCount = input.trainValues.length;
  if (
    input.timestamps !== undefined &&
    input.timestamps.length < trainCount + horizon
  ) {
    throw new Error(
      `${modelLabel} timestamp grid has ${input.timestamps.length} entries for ${trainCount + horizon} points`,
    );
  }
  const extended =
    input.timestamps !== undefined
      ? [...input.timestamps]
      : observationTimestamps(ctx, trainCount + horizon);
  const label = seriesLabel(ctx);
  const horizonText = `${horizon}-step`;
  const seriesList: ChartSeries[] = [
    series(`${label} observed`, Array.from(input.trainValues), extended, 0),
  ];
  if (input.fitted && input.fitted.length > 0) {
    seriesList.push(
      series(
        input.fittedName ?? `${modelLabel} one-step fitted`,
        input.fitted,
        extended,
        0,
        true,
      ),
    );
  }
  seriesList.push(
    series(
      `${modelLabel} ${horizonText} forecast`,
      forecasts.slice(0, horizon),
      extended,
      trainCount,
      true,
    ),
  );
  const level = intervalPercent(input.intervalAlpha);
  for (const [boundName, bound] of [
    ["lower", input.lower],
    ["upper", input.upper],
  ] as const) {
    if (!bound) {
      continue;
    }
    if (bound.length < horizon) {
      throw new Error(
        `${modelLabel} returned ${bound.length} ${boundName} bound(s) for horizon ${horizon}`,
      );
    }
    seriesList.push(
      series(
        `${level}interval ${boundName} (${horizonText})`,
        bound.slice(0, horizon),
        extended,
        trainCount,
        true,
      ),
    );
  }
  return seriesList;
}

// Inputs shared by many runners. Each default reproduces the value the
// runner used before the showcase became configurable.
const HORIZON_PARAM = numberInput("horizon", "Forecast horizon", 12, { min: 1 });
const TRAIN_FRACTION_PARAM = numberInput("trainFraction", "Training fraction", 0.8, {
  min: 0.1,
  max: 0.99,
  step: 0.05,
});
const PERIOD_PARAM = numberInput("period", "Seasonal period (0 = detected/fallback)", 0, {
  min: 0,
});
const PREPROCESSING_PARAMS: ShowcaseParam[] = [
  // Exactly what parse_forecast_transform accepts: ""/"none", "log",
  // "boxcox". "sqrt" is not a WASM transform and would only produce a
  // guaranteed [INVALID_ARGUMENT] card.
  selectInput("transform", "Transform", "", ["", "log", "boxcox"]),
  numberInput("boxcoxLambda", "Box-Cox lambda (empty = estimate)", Number.NaN),
  selectInput("scale", "Scale", "", ["", "standard", "minmax"]),
  booleanInput("detrend", "Detrend", false),
  booleanInput("deseasonalise", "Deseasonalise", false),
];

/** The preprocessing options in the export's argument order. */
function preprocessingArgs(
  ctx: ShowcaseContext,
): [string, number, string, boolean, boolean] {
  const rawLambda = ctx.params.boxcoxLambda;
  const lambda =
    typeof rawLambda === "string" && rawLambda.trim() === ""
      ? Number.NaN
      : typeof rawLambda === "number" && Number.isNaN(rawLambda)
        ? Number.NaN
        : numberParam(ctx, "boxcoxLambda");
  return [
    textParam(ctx, "transform"),
    lambda,
    textParam(ctx, "scale"),
    booleanParam(ctx, "detrend"),
    booleanParam(ctx, "deseasonalise"),
  ];
}

/** Period-requiring entries get the detected period unless overridden. */
const periodArgs = (ctx: ShowcaseContext): number => effectivePeriod(ctx);

export const SHOWCASE_FAMILIES = [
  "Identity & placeholders",
  "Gaps, windows & resampling",
  "Missing data",
  "Statistics & decomposition",
  "Features",
  "Forecasts",
  "Calendar & frequency",
  "Multi-series",
] as const;

export const SHOWCASE: ShowcaseEntry[] = [
  // --- Identity & placeholders -------------------------------------------
  {
    name: "crate_version",
    family: "Identity & placeholders",
    blurb: "Crate version string (CARGO_PKG_VERSION).",
    run: (ctx) => ({
      summary: ctx.wasm.crate_version(),
    }),
  },
  {
    name: "placeholder_summary",
    family: "Identity & placeholders",
    blurb: "count/start/end/mean/min/max summary string.",
    params: [
      selectInput("options", "Summary options", "summary", ["summary", "mean", ""], {
        help: '"summary" = all facts, "mean" = mean only, "" = the export default',
      }),
    ],
    run: (ctx) => ({
      summary: ctx.wasm.placeholder_summary(
        ctx.timestamps,
        ctx.values,
        textParam(ctx, "options"),
      ),
    }),
  },
  {
    name: "placeholder_mean",
    family: "Identity & placeholders",
    blurb: "Mean of an owned flat values array.",
    run: (ctx) => ({
      summary: `mean=${formatNumber(ctx.wasm.placeholder_mean([...ctx.values]), 6)}`,
    }),
  },
  {
    name: "placeholder_count_in_window",
    family: "Identity & placeholders",
    blurb: "Samples in the half-open window [first, end fraction of the series).",
    params: [
      numberInput("endFraction", "Window end (fraction of samples)", 0.5, {
        min: 0.01,
        max: 1,
        step: 0.05,
        help: "0.5 = midpoint (default); 1 = the whole series",
      }),
    ],
    run: (ctx) => {
      const n = ctx.values.length;
      const fraction = numberParam(ctx, "endFraction");
      // The export requires start < end, so the window must hold at
      // least one sample: fraction 0 (or any fraction below 1/n) would
      // silently become an empty window and always error in WASM.
      if (!(fraction > 0 && fraction <= 1)) {
        throw new Error(
          `parameter "endFraction" must be in (0, 1] (got ${fraction})`,
        );
      }
      const endIndex = Math.floor(n * fraction);
      if (endIndex < 1) {
        throw new Error(
          `parameter "endFraction" selects no samples: floor(${n} × ${fraction}) = 0; use a fraction >= 1/${n}`,
        );
      }
      const end =
        endIndex >= n
          ? (ctx.timestamps[n - 1] as bigint) + 1n
          : (ctx.timestamps[endIndex] as bigint);
      const count = ctx.wasm.placeholder_count_in_window(
        ctx.timestamps,
        ctx.timestamps[0] as bigint,
        end,
      );
      // Describe the window by the samples it actually selects: rounding
      // the requested fraction to a whole percent printed "100%" for e.g.
      // 0.999 while the last sample was still excluded.
      return {
        summary: `count in [first, ${endIndex} of ${n} samples) = ${count}`,
      };
    },
  },

  // --- Gaps, windows & resampling -----------------------------------------
  {
    name: "largest_gap_ms",
    family: "Gaps, windows & resampling",
    blurb: "Largest gap between consecutive timestamps.",
    run: (ctx) => ({
      summary: `${String(ctx.wasm.largest_gap_ms(ctx.timestamps))}ms is the widest gap in this axis`,
    }),
  },
  {
    name: "count_gaps_over_ms",
    family: "Gaps, windows & resampling",
    blurb: "Gaps strictly greater than a chosen multiple of the median gap.",
    params: [
      numberInput("thresholdMultiplier", "Threshold (× median gap)", 1, {
        min: 0,
        step: 0.5,
      }),
    ],
    run: (ctx) => {
      const multiplier = numberParam(ctx, "thresholdMultiplier");
      const threshold = BigInt(Math.round(Number(ctx.medianGap) * multiplier));
      return {
        summary: `${ctx.wasm.count_gaps_over_ms(ctx.timestamps, threshold)} gap(s) exceed ${String(threshold)}ms (${multiplier}× the median gap of ${String(ctx.medianGap)}ms)`,
      };
    },
  },
  {
    name: "rolling_mean_series",
    family: "Gaps, windows & resampling",
    blurb: "Trailing rolling mean over (t - window, t], window a multiple of the median gap.",
    params: [
      numberInput("windowMultiplier", "Window (× median gap)", 3, { min: 0.1, step: 0.5 }),
    ],
    run: (ctx) => {
      const window = rollingWindowMs(ctx, numberParam(ctx, "windowMultiplier"));
      const rolled = ctx.wasm.rolling_mean_series(ctx.timestamps, ctx.values, window);
      return {
        summary: summarizeArray("rolling mean", [...rolled]),
        series: [
          series("observed", [...ctx.values], [...ctx.timestamps]),
          series("rolling mean", [...rolled], [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "rolling_mean_window_series",
    family: "Gaps, windows & resampling",
    blurb: "Count-window mean over a chosen kind/window (edges omitted, never NaN).",
    params: [
      selectInput("kind", "Window kind", "centred", ["centred", "trailing_count", "forward"]),
      numberInput("window", "Window (observations)", 5, { min: 1, step: 1 }),
      numberInput("minPeriods", "Minimum periods", 5, { min: 1, step: 1 }),
    ],
    run: (ctx) => {
      const { kind, window, minPeriods } = countWindowArgs(ctx);
      const rolled = ctx.wasm.rolling_mean_window_series(
        ctx.timestamps,
        ctx.values,
        kind,
        window,
        minPeriods,
      );
      const anchors = countWindowAnchors(ctx, kind, rolled.length, window, minPeriods);
      return {
        summary: summarizeArray(`${kind} rolling mean`, [...rolled]),
        series: [
          series("observed", [...ctx.values], [...ctx.timestamps]),
          series(`${kind} rolling mean`, [...rolled], [...anchors]),
        ],
      };
    },
  },
  {
    name: "rolling_std_window_series",
    family: "Gaps, windows & resampling",
    blurb: "Count-window population std over a chosen kind/window.",
    params: [
      selectInput("kind", "Window kind", "trailing_count", ["centred", "trailing_count", "forward"]),
      numberInput("window", "Window (observations)", 5, { min: 1, step: 1 }),
      numberInput("minPeriods", "Minimum periods", 5, { min: 1, step: 1 }),
    ],
    run: (ctx) => {
      const { kind, window, minPeriods } = countWindowArgs(ctx);
      const rolled = ctx.wasm.rolling_std_window_series(
        ctx.timestamps,
        ctx.values,
        kind,
        window,
        minPeriods,
      );
      const anchors = countWindowAnchors(ctx, kind, rolled.length, window, minPeriods);
      return {
        summary: summarizeArray(`${kind} rolling std`, [...rolled]),
        series: [series(`${kind} rolling std`, [...rolled], [...anchors])],
      };
    },
  },
  {
    name: "rolling_features_window_series",
    family: "Gaps, windows & resampling",
    blurb: "Count-window feature rows over a chosen kind/window (mean column charted).",
    params: [
      selectInput("kind", "Window kind", "forward", ["centred", "trailing_count", "forward"]),
      numberInput("window", "Window (observations)", 4, { min: 1, step: 1 }),
      numberInput("minPeriods", "Minimum periods", 4, { min: 1, step: 1 }),
    ],
    run: (ctx) => {
      const { kind, window, minPeriods } = countWindowArgs(ctx);
      const rows = ctx.wasm.rolling_features_window_series(
        ctx.timestamps,
        ctx.values,
        kind,
        window,
        minPeriods,
      );
      const means: number[] = [];
      for (let index = 0; index + 7 <= rows.length; index += 7) {
        means.push(rows[index] as number);
      }
      const anchors = countWindowAnchors(ctx, kind, means.length, window, minPeriods);
      return {
        summary: `${means.length} ${kind} feature rows (mean charted; full rows are 7-wide)`,
        series: [series(`${kind} feature mean`, means, [...anchors])],
      };
    },
  },
  {
    name: "rolling_features_window_selected_series",
    family: "Gaps, windows & resampling",
    blurb: "Count-window selected columns (first selected column charted, rows follow caller order).",
    params: [
      selectInput("kind", "Window kind", "trailing_count", ["centred", "trailing_count", "forward"]),
      numberInput("window", "Window (observations)", 4, { min: 1, step: 1 }),
      numberInput("minPeriods", "Minimum periods", 4, { min: 1, step: 1 }),
      textInput("columns", "Columns (comma-separated)", "mean,slope", {
        help: "Subset/order of mean,std,min,max,median,slope,autocorr_lag1",
      }),
    ],
    run: (ctx) => {
      const columns = textParam(ctx, "columns");
      const { kind, window, minPeriods } = countWindowArgs(ctx);
      const rows = ctx.wasm.rolling_features_window_selected_series(
        ctx.timestamps,
        ctx.values,
        kind,
        window,
        minPeriods,
        columns,
      );
      const selected = columns
        .split(",")
        .map((column) => column.trim())
        .filter((column) => column !== "");
      const width = Math.max(1, selected.length);
      // The chart plots the first column of every row, so name the series
      // after that column instead of always claiming it is the mean (the
      // default column order starts with median).
      const charted = selected[0] ?? "value";
      const firstColumn: number[] = [];
      for (let index = 0; index + width <= rows.length; index += width) {
        firstColumn.push(rows[index] as number);
      }
      const anchors = countWindowAnchors(ctx, kind, firstColumn.length, window, minPeriods);
      return {
        summary: `${firstColumn.length} ${kind} feature rows × ${width} selected column(s) (${columns}); charting "${charted}"`,
        series: [series(`${kind} selected ${charted}`, firstColumn, [...anchors])],
      };
    },
  },
  {
    name: "ewma_series",
    family: "Gaps, windows & resampling",
    blurb: "EWMA mean per observation (pandas ewm parameter modes).",
    params: [
      selectInput("mode", "Parameter mode", "span", ["span", "alpha", "halflife"]),
      numberInput("parameter", "Parameter", 10, { min: 0.0001 }),
      booleanInput("adjust", "Adjust", true),
    ],
    run: (ctx) => {
      const smoothed = ctx.wasm.ewma_series(
        ctx.timestamps,
        ctx.values,
        textParam(ctx, "mode"),
        numberParam(ctx, "parameter"),
        booleanParam(ctx, "adjust"),
      );
      return {
        summary: summarizeArray("ewma mean", [...smoothed]),
        series: [
          series("observed", [...ctx.values], [...ctx.timestamps]),
          series("ewma mean", [...smoothed], [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "ewma_std_series",
    family: "Gaps, windows & resampling",
    blurb: "EWMA std, pandas ewm formula (resolved alpha must be < 1).",
    params: [
      selectInput("mode", "Parameter mode", "alpha", ["alpha", "span", "halflife"]),
      numberInput("parameter", "Parameter", 0.3, { min: 0.0001 }),
      booleanInput("adjust", "Adjust", false),
    ],
    run: (ctx) => {
      const spread = ctx.wasm.ewma_std_series(
        ctx.timestamps,
        ctx.values,
        textParam(ctx, "mode"),
        numberParam(ctx, "parameter"),
        booleanParam(ctx, "adjust"),
      );
      return {
        summary: summarizeArray("ewma std", [...spread]),
        series: [series("ewma std", [...spread], [...ctx.timestamps])],
      };
    },
  },
  {
    name: "downsample_series",
    family: "Gaps, windows & resampling",
    blurb: "Aggregate per median-gap-multiple bucket (empty buckets are errors).",
    params: [
      numberInput("bucketMultiplier", "Bucket (× median gap)", 4, { min: 1 }),
      selectInput("aggregation", "Aggregation", "mean", ["mean", "sum", "min", "max", "count"]),
    ],
    run: (ctx) => {
      const bucket = rollingWindowMs(ctx, numberParam(ctx, "bucketMultiplier"));
      const firstTs = ctx.timestamps[0] as bigint;
      const lastTs = ctx.timestamps[ctx.timestamps.length - 1] as bigint;
      // Half-open [first, end): end just past the last sample so the
      // bucket containing it is the final bucket. Ending at
      // last + medianGap left a trailing bucket that starts after the
      // last sample whenever bucket did not divide the range, and the
      // export rejects that empty bucket for the whole call.
      const end = exclusiveEndAfterMs(lastTs);
      const aggregation = textParam(ctx, "aggregation");
      const out = ctx.wasm.downsample_series(ctx.timestamps, ctx.values, firstTs, end, bucket, aggregation);
      // Bucket k is labelled by its bucket start (first + k*bucket), not
      // by observation k: pass the starts so the chart axis is bucket time.
      const bucketStarts = bucketStartTimestamps(firstTs, bucket, out.length);
      return {
        summary: summarizeArray(`bucket ${aggregation}`, [...out]),
        series: [series(`downsampled ${aggregation}`, [...out], bucketStarts)],
      };
    },
  },
  {
    name: "upsample_series_linear",
    family: "Gaps, windows & resampling",
    blurb: "Linear interpolation back onto a median-gap-multiple grid.",
    params: [
      numberInput("stepMultiplier", "Grid step (× median gap)", 1, { min: 0.1 }),
    ],
    run: (ctx) => {
      const last = ctx.timestamps[ctx.timestamps.length - 1] as bigint;
      const first = ctx.timestamps[0] as bigint;
      const step = rollingWindowMs(ctx, numberParam(ctx, "stepMultiplier"));
      // Half-open grid (`first + k*step < grid_end`): pass
      // last + 1 (i64-guarded) or the final observed point is
      // dropped (n=2 yielded a 1-point "upsampled" series).
      const out = ctx.wasm.upsample_series_linear(
        ctx.timestamps,
        ctx.values,
        first,
        exclusiveEndAfterMs(last),
        step,
        ctx.wasm.largest_gap_ms(ctx.timestamps),
      );
      // Upsampled point k sits on the grid we requested (first + k*step):
      // label it with that date, never a bare 0,1,2,... index.
      const grid = gridStartTimestamps(first, step, out.length);
      return {
        summary: summarizeArray("upsampled (linear)", [...out]),
        series: [series("upsampled linear", [...out], grid)],
      };
    },
  },

  // --- Missing data --------------------------------------------------------
  {
    name: "impute_series",
    family: "Missing data",
    blurb: "Fill an artificially holed copy (middle samples set NaN).",
    params: [
      selectInput("method", "Impute method", "forward_fill", ["forward_fill", "back_fill", "zero_fill"]),
    ],
    run: (ctx) => {
      const { holed, mid } = holedInteriorPair(ctx.values);
      const filled = ctx.wasm.impute_series(
        ctx.timestamps,
        holed,
        textParam(ctx, "method"),
      );
      const method = textParam(ctx, "method");
      return {
        summary: `${method}: holed samples ${formatNumber(filled[mid] as number)} and ${formatNumber(filled[mid + 1] as number)} (originals ${formatNumber(ctx.values[mid] as number)}, ${formatNumber(ctx.values[mid + 1] as number)})`,
        series: [
          series("original", [...ctx.values], [...ctx.timestamps]),
          series(`${method} filled`, [...filled], [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "interpolate_series",
    family: "Missing data",
    blurb: "Interpolation of an artificially holed copy with a gap gate.",
    params: [
      selectInput("kind", "Interpolation kind", "linear", [
        "linear",
        "nearest",
        "previous",
        "next",
        "cubic_spline",
      ]),
      numberInput("maxGapMs", "Max gap (ms; 0 = the hole's bracket)", 0, {
        min: 0,
        help: "0 uses the exact bracketing gap, so the default hole is always bridged",
      }),
    ],
    run: (ctx) => {
      const { holed, mid } = holedInteriorPair(ctx.values);
      // The gate must cover the bracket around the two holed samples;
      // holedInteriorPair guarantees observed samples at mid-1 and mid+2.
      const bracket =
        (ctx.timestamps[mid + 2] as bigint) - (ctx.timestamps[mid - 1] as bigint);
      const maxGap = numberParam(ctx, "maxGapMs");
      const filled = ctx.wasm.interpolate_series(
        ctx.timestamps,
        holed,
        textParam(ctx, "kind"),
        maxGap > 0 ? BigInt(Math.round(maxGap)) : bracket,
      );
      return {
        summary: `${summarizeArray("interpolated copy", [...filled])}; recovered ${formatNumber(filled[mid] as number)}, ${formatNumber(filled[mid + 1] as number)}`,
        series: [series("interpolated", [...filled], [...ctx.timestamps])],
      };
    },
  },
  {
    name: "upsample_series",
    family: "Missing data",
    blurb: "Upsampling onto a median-gap-multiple grid (kind selectable).",
    params: [
      selectInput("kind", "Upsample kind", "nearest", [
        "nearest",
        "linear",
        "previous",
        "next",
        "cubic_spline",
      ]),
      numberInput("stepMultiplier", "Grid step (× median gap)", 1, { min: 0.1 }),
    ],
    run: (ctx) => {
      const last = ctx.timestamps[ctx.timestamps.length - 1] as bigint;
      const first = ctx.timestamps[0] as bigint;
      const step = rollingWindowMs(ctx, numberParam(ctx, "stepMultiplier"));
      // Half-open grid, as in upsample_series_linear above: the
      // exclusive end must be last + 1 (i64-guarded) to include
      // the final observed point.
      const kind = textParam(ctx, "kind");
      const out = ctx.wasm.upsample_series(
        ctx.timestamps,
        ctx.values,
        first,
        exclusiveEndAfterMs(last),
        step,
        ctx.wasm.largest_gap_ms(ctx.timestamps),
        kind,
      );
      // Same requested grid as upsample_series_linear: date labels,
      // not bare indices.
      const grid = gridStartTimestamps(first, step, out.length);
      return {
        summary: summarizeArray(`upsampled (${kind})`, [...out]),
        series: [series(`upsampled ${kind}`, [...out], grid)],
      };
    },
  },

  // --- Statistics & decomposition ------------------------------------------
  {
    name: "descriptive_stats_series",
    family: "Statistics & decomposition",
    blurb: "Moments matching SciPy defaults, with ddof/bias-correction opt-ins.",
    params: [
      numberInput("ddof", "Delta degrees of freedom", 0, { min: 0, max: 1, step: 1 }),
      booleanInput("biasCorrected", "Bias corrected (SciPy bias=False)", false),
    ],
    run: (ctx) => {
      const ddof = integerParam(ctx, "ddof", 0);
      const biasCorrected = booleanParam(ctx, "biasCorrected");
      return {
        summary: `Moments over the cleaned series (ddof=${ddof}, bias corrected=${biasCorrected}).`,
        details: labelledDetails(
          ["count", "sum", "min", "max", "mean", "std", "skew", "kurtosis excess"],
          [...ctx.wasm.descriptive_stats_series(ctx.timestamps, ctx.values, ddof, biasCorrected)],
        ),
      };
    },
  },
  {
    name: "rolling_std_series",
    family: "Statistics & decomposition",
    blurb: "Trailing rolling population std over (t - window, t], window a multiple of the median gap.",
    params: [
      numberInput("windowMultiplier", "Window (× median gap)", 3, { min: 0.1, step: 0.5 }),
    ],
    run: (ctx) => {
      const window = rollingWindowMs(ctx, numberParam(ctx, "windowMultiplier"));
      const out = ctx.wasm.rolling_std_series(ctx.timestamps, ctx.values, window);
      return {
        summary: summarizeArray("rolling std", [...out]),
        series: [series("rolling std", [...out], [...ctx.timestamps])],
      };
    },
  },
  {
    name: "autocorrelation_series",
    family: "Statistics & decomposition",
    blurb: "ACF at observation lags 0 up to lag 20 (capped by series length), adjusted/fft/bands selectable.",
    params: [
      numberInput("maxLag", "Max lag (observations)", 20, { min: 0 }),
      booleanInput("adjusted", "Adjusted", false),
      booleanInput("fft", "FFT path", false),
      numberInput("alpha", "Confidence alpha (0 = no bands)", 0, { min: 0, max: 0.99, step: 0.05 }),
      booleanInput("bartlettConfint", "Bartlett confidence interval", true),
    ],
    run: (ctx) => {
      const maxLag = Math.min(
        integerParam(ctx, "maxLag", 0),
        Math.max(0, ctx.values.length - 1),
      );
      const alpha = numberParam(ctx, "alpha");
      const raw = [
        ...ctx.wasm.autocorrelation_series(
          ctx.timestamps,
          ctx.values,
          maxLag,
          booleanParam(ctx, "adjusted"),
          booleanParam(ctx, "fft"),
          alpha,
          booleanParam(ctx, "bartlettConfint"),
        ),
      ];
      // With alpha > 0 the export returns [acf, lower, upper]; chart the
      // ACF block only so bands never masquerade as lag values.
      const acf = alpha > 0 ? raw.slice(0, maxLag + 1) : raw;
      if (maxLag > 0 && acf[1] === undefined) {
        throw new Error(
          `ACF returned no lag-1 value for n=${ctx.values.length} (maxLag=${maxLag})`,
        );
      }
      // maxLag=0 is a valid request (the export returns [1.0], plus its
      // length-1 bands): summarise the lag-0 value instead of claiming the
      // series is too short. The band at lag 0 starts one block after the
      // ACF; at lag >= 1 the summary keeps showing the lag-1 band.
      const bandLag = maxLag === 0 ? 0 : 1;
      const band =
        alpha > 0 && raw.length === 3 * (maxLag + 1)
          ? ` (${Math.round((1 - alpha) * 100)}% band: ${formatNumber(raw[maxLag + 1 + bandLag] as number)} … ${formatNumber(raw[2 * (maxLag + 1) + bandLag] as number)})`
          : "";
      return {
        summary:
          maxLag === 0
            ? `lag-0 ACF = ${formatNumber(acf[0] as number)}${band}`
            : `lag-1 ACF = ${formatNumber(acf[1])}${band}`,
        series: [series("ACF", acf)],
      };
    },
  },
  {
    name: "partial_autocorrelation_series",
    family: "Statistics & decomposition",
    blurb: "PACF at observation lags 0 up to lag 20 (capped by series length), method and bands selectable.",
    params: [
      numberInput("maxLag", "Max lag (observations)", 20, { min: 0 }),
      selectInput("method", "Method", "ywadjusted", ["ywadjusted", "ld", "ols", ""]),
      numberInput("alpha", "Confidence alpha (0 = no bands)", 0, { min: 0, max: 0.99, step: 0.05 }),
    ],
    run: (ctx) => {
      const maxLag = Math.min(
        integerParam(ctx, "maxLag", 0),
        Math.floor(ctx.values.length / 2),
      );
      const alpha = numberParam(ctx, "alpha");
      const raw = [
        ...ctx.wasm.partial_autocorrelation_series(
          ctx.timestamps,
          ctx.values,
          maxLag,
          textParam(ctx, "method"),
          alpha,
        ),
      ];
      const pacf = alpha > 0 ? raw.slice(0, maxLag + 1) : raw;
      if (maxLag > 0 && pacf[1] === undefined) {
        throw new Error(
          `PACF returned no lag-1 value for n=${ctx.values.length} (maxLag=${maxLag})`,
        );
      }
      // maxLag=0 is valid and returns [1.0]: report the lag-0 value rather
      // than the old "needs 2 samples" error that a UI-offered 0 hit.
      return {
        summary:
          maxLag === 0
            ? `lag-0 PACF = ${formatNumber(pacf[0] as number)}`
            : `lag-1 PACF = ${formatNumber(pacf[1])}`,
        series: [series("PACF", pacf)],
      };
    },
  },
  {
    name: "augmented_dickey_fuller_series",
    family: "Statistics & decomposition",
    blurb: "ADF unit-root test with lag fallback on singular designs, selectable regression/autolag (MacKinnon p).",
    params: [
      numberInput("maxLag", "Max lag (0 = default 4)", 4, {
        min: 0,
        help: "Explicit lags are honoured up to the series' valid lag domain",
      }),
      selectInput("regression", "Regression", "c", ["c", "ct", "ctt", "n"]),
      selectInput("autolag", "Autolag", "", ["", "AIC", "BIC", "t-stat"], {
        help: "Empty = use the explicit lag (with fallback); otherwise the export searches the lag",
      }),
    ],
    run: (ctx) => {
      const outcome = runAdfTest(ctx.wasm, ctx.timestamps, ctx.values, {
        maxLag: integerParam(ctx, "maxLag", 0),
        regression: textParam(ctx, "regression"),
        autolag: textParam(ctx, "autolag"),
      });
      return {
        summary: `Unit-root test, lag ${outcome.lag} (null: non-stationary).`,
        details: labelledDetails(
          ["statistic", "p-value", "critical 1%", "critical 5%", "critical 10%"],
          outcome.values,
        ),
      };
    },
  },
  {
    name: "kpss_test_series",
    family: "Statistics & decomposition",
    blurb: "KPSS stationarity test (null: level-stationary), regression and truncation-lag mode selectable (statsmodels kpss).",
    params: [
      selectInput("regression", "Regression", "c", ["c", "ct"]),
      selectInput("nlagsMode", "Truncation-lag mode", "", ["", "auto", "legacy", "explicit"]),
      numberInput("nlags", "Explicit lags (mode \"explicit\")", 0, { min: 0 }),
    ],
    run: (ctx) => {
      const raw = [
        ...ctx.wasm.kpss_test_series(
          ctx.timestamps,
          ctx.values,
          textParam(ctx, "regression"),
          textParam(ctx, "nlagsMode"),
          integerParam(ctx, "nlags", 0),
        ),
      ];
      return {
        summary: `Stationarity test, lags ${raw[2]} (null: level-stationary).`,
        details: labelledDetails(
          ["statistic", "p-value", "lags", "critical 10%", "critical 5%", "critical 2.5%", "critical 1%"],
          raw,
        ),
      };
    },
  },
  {
    name: "phillips_perron_series",
    family: "Statistics & decomposition",
    blurb: "Phillips-Perron unit-root test (null: unit root), regression and Newey-West truncation-lag mode selectable (arch PhillipsPerron, Z-tau).",
    params: [
      selectInput("regression", "Regression", "c", ["c", "ct"]),
      selectInput("lagsMode", "Truncation-lag mode", "", ["", "auto", "legacy", "explicit"]),
      numberInput("lags", "Explicit lags (mode \"explicit\")", 0, { min: 0 }),
    ],
    run: (ctx) => {
      const raw = [
        ...ctx.wasm.phillips_perron_series(
          ctx.timestamps,
          ctx.values,
          textParam(ctx, "regression"),
          textParam(ctx, "lagsMode"),
          integerParam(ctx, "lags", 0),
        ),
      ];
      return {
        summary: `Unit-root test, lags ${raw[2]} (null: unit root).`,
        details: labelledDetails(
          ["statistic", "p-value", "lags", "critical 10%", "critical 5%", "critical 2.5%", "critical 1%"],
          raw,
        ),
      };
    },
  },
  {
    name: "zivot_andrews_test_series",
    family: "Statistics & decomposition",
    blurb: "Zivot-Andrews structural-break unit-root test (null: unit root with one break), break surface and lag search selectable (statsmodels zivot_andrews).",
    params: [
      numberInput("maxLag", "Max lag (0 = inferred)", 1, { min: 0 }),
      selectInput("regression", "Break surface", "c", ["c", "t", "ct"]),
      selectInput("autolag", "Autolag", "AIC", ["", "AIC", "BIC", "t-stat"]),
      numberInput("trim", "Trim fraction", 0.15, {
        min: 0,
        max: 1 / 3,
        step: 0.05,
        help: "Fraction of the series excluded at each end from the break search",
      }),
    ],
    run: (ctx) => {
      const raw = [
        ...ctx.wasm.zivot_andrews_test_series(
          ctx.timestamps,
          ctx.values,
          integerParam(ctx, "maxLag"),
          textParam(ctx, "regression"),
          textParam(ctx, "autolag"),
          fractionParam(ctx, "trim", 0, 1 / 3),
        ),
      ];
      return {
        summary: `Unit-root test with break at index ${raw[6]}, lag ${raw[5]} (null: unit root).`,
        details: labelledDetails(
          ["statistic", "p-value", "critical 1%", "critical 5%", "critical 10%", "used lag", "break index"],
          raw,
        ),
      };
    },
  },
  {
    name: "arch_lm_test_series",
    family: "Statistics & decomposition",
    blurb: "Engle ARCH-LM test for conditional heteroskedasticity: LM/F statistics and p-values (statsmodels het_arch).",
    params: [
      numberInput("lags", "Squared lags (0 = statsmodels default)", 0, { min: 0 }),
    ],
    run: (ctx) => {
      const raw = [
        ...ctx.wasm.arch_lm_test_series(
          ctx.timestamps,
          ctx.values,
          integerParam(ctx, "lags", 0),
        ),
      ];
      return {
        summary: `ARCH-LM ${formatNumber(raw[0])} at ${raw[4]} lags (null: no ARCH effects).`,
        details: labelledDetails(
          ["LM statistic", "LM p-value", "F statistic", "F p-value", "lags"],
          raw,
        ),
      };
    },
  },
  {
    name: "garch_volatility_series",
    family: "Statistics & decomposition",
    blurb: "GARCH(1,1) constant-mean volatility fit and variance forecasts: parameters, persistence, log-likelihood, AIC/BIC and the conditional-variance path (arch).",
    params: [HORIZON_PARAM],
    run: (ctx) => {
      // A horizon above the forecast-point cap is the documented error;
      // clamp so the demo card runs on the loaded series.
      const horizon = Math.min(integerParam(ctx, "horizon", 1), 1_000_000);
      const raw = [
        ...ctx.wasm.garch_volatility_series(
          ctx.timestamps,
          ctx.values,
          horizon,
        ),
      ];
      const n = ctx.values.length;
      const header = raw.slice(0, 8);
      const forecasts = raw.slice(8 + n);
      return {
        summary: `GARCH(1,1) persistence ${formatNumber(header[4])} (alpha ${formatNumber(header[2])}, beta ${formatNumber(header[3])}).`,
        details: [
          ...labelledDetails(
            ["mu", "omega", "alpha", "beta", "persistence", "log-likelihood", "AIC", "BIC"],
            header,
          ),
          ...labelledDetails(
            forecasts.map((_, index) => `variance forecast h=${index + 1}`),
            forecasts,
          ),
        ],
      };
    },
  },
  {
    name: "gjr_garch_volatility_series",
    family: "Statistics & decomposition",
    blurb: "GJR-GARCH(1,1) asymmetric constant-mean volatility fit and variance forecasts: parameters (including the leverage gamma), persistence, log-likelihood, AIC/BIC and the conditional-variance path (arch).",
    params: [HORIZON_PARAM],
    run: (ctx) => {
      // A horizon above the forecast-point cap is the documented error;
      // clamp so the demo card runs on the loaded series.
      const horizon = Math.min(integerParam(ctx, "horizon", 1), 1_000_000);
      const raw = [
        ...ctx.wasm.gjr_garch_volatility_series(
          ctx.timestamps,
          ctx.values,
          horizon,
        ),
      ];
      const n = ctx.values.length;
      const header = raw.slice(0, 9);
      const forecasts = raw.slice(9 + n);
      return {
        summary: `GJR-GARCH(1,1) persistence ${formatNumber(header[5])} (alpha ${formatNumber(header[2])}, gamma ${formatNumber(header[3])}, beta ${formatNumber(header[4])}).`,
        details: [
          ...labelledDetails(
            ["mu", "omega", "alpha", "gamma", "beta", "persistence", "log-likelihood", "AIC", "BIC"],
            header,
          ),
          ...labelledDetails(
            forecasts.map((_, index) => `variance forecast h=${index + 1}`),
            forecasts,
          ),
        ],
      };
    },
  },
  {
    name: "egarch_volatility_series",
    family: "Statistics & decomposition",
    blurb: "EGARCH(1,1) log-variance constant-mean volatility fit and variance forecasts: omega/alpha/gamma/beta, persistence beta, log-likelihood, AIC/BIC and the conditional-variance path (arch).",
    params: [HORIZON_PARAM],
    run: (ctx) => {
      // A horizon above the forecast-point cap is the documented error;
      // clamp so the demo card runs on the loaded series.
      const horizon = Math.min(integerParam(ctx, "horizon", 1), 1_000_000);
      const raw = [
        ...ctx.wasm.egarch_volatility_series(
          ctx.timestamps,
          ctx.values,
          horizon,
        ),
      ];
      const n = ctx.values.length;
      const header = raw.slice(0, 9);
      const forecasts = raw.slice(9 + n);
      return {
        summary: `EGARCH(1,1) persistence ${formatNumber(header[5])} (alpha ${formatNumber(header[2])}, gamma ${formatNumber(header[3])}, beta ${formatNumber(header[4])}).`,
        details: [
          ...labelledDetails(
            ["mu", "omega", "alpha", "gamma", "beta", "persistence", "log-likelihood", "AIC", "BIC"],
            header,
          ),
          ...labelledDetails(
            forecasts.map((_, index) => `variance forecast h=${index + 1}`),
            forecasts,
          ),
        ],
      };
    },
  },
  {
    name: "granger_causality_series",
    family: "Statistics & decomposition",
    blurb: "Lag-wise Granger causality on two series (the loaded column and the first usable extra CSV column, else a wiggled one-step lag companion): F, chi-square, LR and Wald p-values per lag (statsmodels grangercausalitytests).",
    params: [
      numberInput("maxLag", "Max lag (observations)", 4, { min: 1 }),
    ],
    run: (ctx) => {
      const n = ctx.values.length;
      // Domain: n > 3 * max_lag + 1 with max_lag >= 1.
      const domainMax = Math.max(0, Math.floor((n - 2) / 3));
      if (domainMax < 1) {
        throw new Error(
          `Granger needs n > 3 * max_lag + 1 with max_lag >= 1 (got n=${n})`,
        );
      }
      const maxLag = Math.min(integerParam(ctx, "maxLag", 1), domainMax);
      // Candidate cause: a genuinely distinct companion series (the
      // first extra CSV column when present, else the wiggled lagged
      // copy). An exact lag copy of the target would make the
      // candidate's lags collinear with the target's own lags, so the
      // joint design is singular no matter what the data says.
      const companion = companionSeries(ctx);
      const raw = [
        ...ctx.wasm.granger_causality_series(
          ctx.timestamps,
          Float64Array.from(companion.first),
          Float64Array.from(companion.second),
          maxLag,
        ),
      ];
      const labels = ["F", "chi2", "LR", "Wald F"];
      const details = [];
      let best = Number.POSITIVE_INFINITY;
      let bestLag = 0;
      for (let lag = 1; lag <= maxLag; lag += 1) {
        const block = raw.slice((lag - 1) * 9, lag * 9);
        const pValues = [block[2], block[4], block[6], block[8]];
        const minP = Math.min(...pValues);
        if (minP < best) {
          best = minP;
          bestLag = lag;
        }
        details.push({
          label: `lag ${lag}`,
          value: labels
            .map((label, index) => `${label} p=${formatNumber(pValues[index])}`)
            .join(", "),
        });
      }
      return {
        summary: `Smallest p-value ${formatNumber(best)} at lag ${bestLag} (null: ${companion.label} does not Granger-cause the series).`,
        details,
      };
    },
  },
  {
    name: "seasonal_decompose_series",
    family: "Statistics & decomposition",
    blurb: "Classical decomposition at the estimated (or chosen) period.",
    params: [
      numberInput("period", "Period (0 = detected/fallback)", 0, { min: 0 }),
      selectInput("model", "Model", "additive", ["additive", "multiplicative"]),
      booleanInput("twoSided", "Two-sided filter", true),
      textInput("extrapolateTrend", "Extrapolate trend", "0", {
        help: '""/"0", a count, or "period"/"freq"',
      }),
      textInput("zone", "Zone", "UTC"),
    ],
    run: (ctx) => {
      const period = effectivePeriod(ctx);
      const twoSided = booleanParam(ctx, "twoSided");
      const extrapolate = textParam(ctx, "extrapolateTrend").trim();
      const raw = [
        ...ctx.wasm.seasonal_decompose_series(
          ctx.timestamps,
          ctx.values,
          period,
          textParam(ctx, "model"),
          twoSided,
          extrapolate,
          textParam(ctx, "zone"),
        ),
      ];
      const n = ctx.values.length;
      const filterLength = period % 2 === 0 ? period + 1 : period;
      // The export returns [seasonal (n), trend (m), resid (m)]. Without
      // extrapolation the trend omits the undefined edges: a centred
      // filter starts at filterLength/2, the one-sided (past-only)
      // filter at filterLength-1. Extrapolation fills both edges, so the
      // trend is full-length and starts at 0. Charting the two-sided
      // offset in every case mislabelled the one-sided and truncated the
      // extrapolated trend.
      const extrapolated = extrapolate !== "" && extrapolate !== "0";
      const offset = extrapolated
        ? 0
        : twoSided
          ? Math.floor(filterLength / 2)
          : filterLength - 1;
      const trendLength = extrapolated ? n : n - filterLength + 1;
      const trend = raw.slice(n, n + trendLength);
      return {
        summary:
          `period=${period}${periodNote(ctx)}; ${twoSided ? "two-sided" : "one-sided"} trend, ` +
          (extrapolated
            ? "extrapolated to the full series"
            : `trend/resid start at index ${offset} (statsmodels NaN edges omitted)`),
        series: [
          series("trend", trend, [...ctx.timestamps], offset),
          series("seasonal", raw.slice(0, n), [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "stl_decompose_series",
    family: "Statistics & decomposition",
    blurb: "STL decomposition (LOESS seasonal/trend/low-pass) with robust fitting; full-length components.",
    params: [
      numberInput("period", "Period (0 = detected/fallback)", 0, { min: 0 }),
      numberInput("seasonal", "Seasonal window (0 = default 7)", 0, { min: 0 }),
      numberInput("trend", "Trend window (0 = default)", 0, { min: 0 }),
      numberInput("lowPass", "Low-pass window (0 = default)", 0, { min: 0 }),
      booleanInput("robust", "Robust fitting", false),
      numberInput("innerIter", "Inner iterations (0 = default)", 0, { min: 0 }),
      numberInput("outerIter", "Outer iterations (0 = default)", 0, { min: 0 }),
    ],
    run: (ctx) => {
      const period = effectivePeriod(ctx);
      const raw = [
        ...ctx.wasm.stl_decompose_series(
          ctx.timestamps,
          ctx.values,
          period,
          integerParam(ctx, "seasonal", 0),
          integerParam(ctx, "trend", 0),
          integerParam(ctx, "lowPass", 0),
          booleanParam(ctx, "robust"),
          integerParam(ctx, "innerIter", 0),
          integerParam(ctx, "outerIter", 0),
        ),
      ];
      const n = ctx.values.length;
      // Full-length flat layout: [seasonal (n), trend (n), resid (n)].
      return {
        summary: `period=${period}${periodNote(ctx)}; STL seasonal/trend/residual (${n} points each).`,
        series: [
          series("trend", raw.slice(n, 2 * n), [...ctx.timestamps]),
          series("seasonal", raw.slice(0, n), [...ctx.timestamps]),
          series("resid", raw.slice(2 * n), [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "mstl_decompose_series",
    family: "Statistics & decomposition",
    blurb: "MSTL multiple seasonal-trend decomposition: one STL pass per period, full-length trend, per-period seasonal components and remainder.",
    params: [
      numberInput("iterate", "Refinement iterations (0 = default 2)", 0, { min: 0 }),
      numberInput("innerIter", "Inner iterations (0 = default)", 0, { min: 0 }),
      numberInput("outerIter", "Outer iterations (0 = default)", 0, { min: 0 }),
    ],
    run: (ctx) => {
      const n = ctx.values.length;
      const cap = Math.max(2, Math.floor((n - 1) / 2));
      const first = Math.max(2, Math.min(effectivePeriod(ctx), cap));
      const second = Math.min(2 * first, cap);
      const periods = second > first ? [first, second] : [first];
      const raw = [
        ...ctx.wasm.mstl_decompose_series(
          ctx.timestamps,
          ctx.values,
          periods,
          [],
          0,
          0,
          integerParam(ctx, "iterate", 0),
          integerParam(ctx, "innerIter", 0),
          integerParam(ctx, "outerIter", 0),
        ),
      ];
      // Flat layout: [trend (n), seasonal_1 (n), ..., seasonal_k (n), resid (n)].
      return {
        summary: `periods=${periods.join(",")}; MSTL trend, ${periods.length} seasonal component(s) and remainder (${n} points each).`,
        series: [
          series("trend", raw.slice(0, n), [...ctx.timestamps]),
          ...periods.map((periodValue, index) =>
            series(
              `seasonal ${periodValue}`,
              raw.slice((index + 1) * n, (index + 2) * n),
              [...ctx.timestamps],
            ),
          ),
          series("resid", raw.slice((periods.length + 1) * n), [...ctx.timestamps]),
        ],
      };
    },
  },

  // --- Features --------------------------------------------------------------
  {
    name: "lag_features_series",
    family: "Features",
    blurb: "Past-only lag matrix (lags 1 up to lag 12 by default, capped by series length) aligned to its targets.",
    params: [
      numberInput("maxLag", "Max lag (observations)", 12, { min: 1 }),
    ],
    run: (ctx) => {
      if (ctx.values.length < 2) {
        throw new Error(
          `lag features need at least 2 samples (max_lag must be >= 1 and < n; got n=${ctx.values.length})`,
        );
      }
      const maxLag = Math.min(integerParam(ctx, "maxLag", 1), ctx.values.length - 1);
      const matrix = [...ctx.wasm.lag_features_series(ctx.timestamps, ctx.values, maxLag)];
      const rows = ctx.values.length - maxLag;
      // Show only rows/lags that exist: at small n the matrix can
      // have a single row (n=2..12 give rows=1) and/or fewer than 3
      // lag columns. Mapping a fixed [0, 1, 2] produced empty
      // segments ("1.000 |  | ") and claimed "(lag1,lag2,lag3)"
      // when maxLag=1.
      const shownRows = Math.min(3, rows);
      const shownLags = Math.min(3, maxLag);
      const head = Array.from({ length: shownRows }, (_, r) =>
        matrix
          .slice(r * maxLag, r * maxLag + shownLags)
          .map((v) => formatNumber(v))
          .join(", "),
      );
      const lagLabel = Array.from(
        { length: shownLags },
        (_, i) => `lag${i + 1}`,
      ).join(",");
      return {
        summary: `${rows} rows × ${maxLag} lags; first ${shownRows} row(s) (${lagLabel}): ${head.join(" | ")}`,
      };
    },
  },
  {
    name: "differenced_series",
    family: "Features",
    blurb: "Lag-k differences x_t - x_{t-k}.",
    params: [
      numberInput("lag", "Lag (observations)", 1, { min: 1 }),
    ],
    run: (ctx) => {
      const lag = integerParam(ctx, "lag", 1);
      const out = [...ctx.wasm.differenced_series(ctx.timestamps, ctx.values, lag)];
      return {
        summary: summarizeArray(`differences (lag ${lag})`, out),
        series: [series(`differenced (lag ${lag})`, out, [...ctx.timestamps], lag)],
      };
    },
  },
  {
    name: "rolling_features_series",
    family: "Features",
    blurb: "Per-sample [mean,std,min,max,median,slope,autocorr1] rows over a chosen window.",
    params: [
      numberInput("windowMultiplier", "Window (× median gap)", 3, { min: 0.1, step: 0.5 }),
    ],
    run: (ctx) => {
      const window = rollingWindowMs(ctx, numberParam(ctx, "windowMultiplier"));
      const flat = [...ctx.wasm.rolling_features_series(ctx.timestamps, ctx.values, window)];
      const rows: string[][] = [];
      for (let i = 0; i < Math.min(5, ctx.values.length); i += 1) {
        rows.push(flat.slice(i * 7, i * 7 + 7).map((v) => formatNumber(v)));
      }
      return {
        summary: `${fmtRowsCount(ctx.values.length)} rolling-feature rows × 7 columns`,
        table: {
          head: ["mean", "std", "min", "max", "median", "slope", "ac1"],
          rows,
        },
      };
    },
  },
  {
    name: "dominant_fft_series",
    family: "Features",
    blurb: "Dominant non-DC periodogram bin (Bluestein FFT above 1024).",
    run: (ctx) => {
      const flat = [...ctx.wasm.dominant_fft_series(ctx.timestamps, ctx.values)];
      const periodSamples = flat[0] as number;
      // The export deliberately reports observation-order periods (no
      // cadence is inferred), so the card states the axis's time unit
      // and the pipeline's cadence-aware period next to it instead of
      // pretending the raw bin is the seasonal period.
      const periodSpan =
        Number.isFinite(periodSamples) && ctx.medianGap > 0n
          ? formatDurationMs(periodSamples * Number(ctx.medianGap))
          : "unknown";
      let frequency = "unavailable";
      try {
        frequency = tryZones((zone) =>
          ctx.wasm.infer_frequency_series(ctx.timestamps, zone),
        ).value;
      } catch {
        // Irregular / unmappable axis: leave the label unavailable.
      }
      return {
        summary:
          "Largest raw periodogram power over non-DC bins (period is in observation steps; the cadence-aware rows reconcile it with the pipeline's seasonal period).",
        details: [
          ...labelledDetails(
            ["period (samples)", "power", "bin index", "frequency"],
            flat,
          ),
          { label: "median sample interval", value: formatDurationMs(ctx.medianGap) },
          { label: "period span (samples x interval)", value: periodSpan },
          { label: "inferred frequency", value: frequency },
          {
            label: "pipeline seasonal period (observations)",
            value: ctx.period === null ? "none detected" : String(ctx.period),
          },
        ],
      };
    },
  },
  {
    name: "lag_lead_features_series",
    family: "Features",
    blurb: "Non-contiguous lag(s) + explicit lead(s) (leads read the future: leakage-prone, opt-in only).",
    params: [
      textInput("lags", "Lags (comma-separated)", "3"),
      textInput("leads", "Leads (comma-separated)", "1"),
    ],
    run: (ctx) => {
      const lags = parseOffsets(textParam(ctx, "lags"));
      const leads = parseOffsets(textParam(ctx, "leads"));
      if (lags.length === 0 && leads.length === 0) {
        throw new Error("lag/lead features need at least one lag or lead");
      }
      const maxLag = Math.max(0, ...lags);
      const maxLead = Math.max(0, ...leads);
      if (ctx.values.length <= maxLag + maxLead) {
        throw new Error(
          `lag/lead features need n > max lag + max lead (${maxLag + maxLead}); got n=${ctx.values.length}`,
        );
      }
      const matrix = [
        ...ctx.wasm.lag_lead_features_series(ctx.timestamps, ctx.values, lags, leads),
      ];
      const rows = ctx.values.length - maxLag - maxLead;
      const width = lags.length + leads.length;
      return {
        summary: `${rows} rows × ${width} cols (lag ${lags.join("/") || "none"}, lead ${leads.join("/") || "none"}); first row = ${matrix
          .slice(0, width)
          .map((value) => formatNumber(value))
          .join(", ")} (leads are future reads — leakage-prone)`,
      };
    },
  },
  {
    name: "rolling_features_selected_series",
    family: "Features",
    blurb: "Per-sample selected columns over the trailing time window.",
    params: [
      textInput("columns", "Columns (comma-separated)", "median,mean", {
        help: "Subset/order of mean,std,min,max,median,slope,autocorr_lag1",
      }),
      numberInput("windowMultiplier", "Window (× median gap)", 3, { min: 0.1, step: 0.5 }),
    ],
    run: (ctx) => {
      const window = rollingWindowMs(ctx, numberParam(ctx, "windowMultiplier"));
      const columns = textParam(ctx, "columns");
      const flat = [
        ...ctx.wasm.rolling_features_selected_series(ctx.timestamps, ctx.values, window, columns),
      ];
      const head = columns.split(",").map((column) => column.trim()).filter(Boolean);
      const width = Math.max(1, head.length);
      const rows: string[][] = [];
      for (let i = 0; i < Math.min(5, ctx.values.length); i += 1) {
        rows.push(flat.slice(i * width, i * width + width).map((v) => formatNumber(v)));
      }
      return {
        summary: `${fmtRowsCount(ctx.values.length)} rolling-feature rows × ${width} selected columns`,
        table: { head, rows },
      };
    },
  },
  {
    name: "scale_matrix_series",
    family: "Features",
    blurb: "Scaling of the lag matrix, fitted on a training-row fraction only.",
    params: [
      numberInput("maxLag", "Max lag (observations)", 3, { min: 1 }),
      selectInput("method", "Scaler", "standard", ["standard", "minmax"]),
      numberInput("fitFraction", "Fit fraction of rows", 0.7, { min: 0.1, max: 1, step: 0.05 }),
    ],
    run: (ctx) => {
      if (ctx.values.length < 5) {
        throw new Error(`scaling needs at least 5 samples for a lag matrix and a fit slice (got n=${ctx.values.length})`);
      }
      const maxLag = Math.min(integerParam(ctx, "maxLag", 1), ctx.values.length - 2);
      const method = textParam(ctx, "method");
      const fitFraction = fractionParam(ctx, "fitFraction", 0.1, 1);
      const matrix = ctx.wasm.lag_features_series(ctx.timestamps, ctx.values, maxLag);
      const rows = ctx.values.length - maxLag;
      const fitRows = Math.max(1, Math.floor(rows * fitFraction));
      const scaled = ctx.wasm.scale_matrix_series(
        matrix.slice(0, fitRows * maxLag),
        matrix,
        maxLag,
        method,
      );
      return {
        summary: `${summarizeArray(`${method}-scaled lag matrix (fit first ${Math.round((fitRows / rows) * 100)}%)`, [...scaled])}; fit rows ${fitRows} of ${rows}`,
      };
    },
  },
  {
    name: "one_hot_encode_series",
    family: "Features",
    blurb: "One-hot encoding of one calendar field, categories fitted on a training fraction.",
    params: [
      textInput("features", "Calendar features", "dayofweek", {
        help: "e.g. dayofweek, month, hour",
      }),
      numberInput("fitFraction", "Fit fraction of rows", 0.5, { min: 0.1, max: 1, step: 0.05 }),
      textInput("zone", "Zone (empty = auto-trial)", ""),
    ],
    run: (ctx) => {
      const features = textParam(ctx, "features");
      const fitFraction = fractionParam(ctx, "fitFraction", 0.1, 1);
      const zoneInput = textParam(ctx, "zone").trim();
      const { value, zone } = zoneInput
        ? { value: ctx.wasm.calendar_features_series(ctx.timestamps, features, zoneInput), zone: zoneInput }
        : tryZones((z) => ctx.wasm.calendar_features_series(ctx.timestamps, features, z));
      const nFeatures = features.split(",").filter((feature) => feature.trim() !== "").length;
      if (nFeatures < 1) {
        throw new Error("one-hot encoding needs at least one calendar feature");
      }
      const fitRows = Math.max(1, Math.floor(ctx.values.length * fitFraction));
      const encoded = ctx.wasm.one_hot_encode_series(
        value.slice(0, fitRows * nFeatures),
        value,
        nFeatures,
      );
      const width = ctx.values.length > 0 ? encoded.length / ctx.values.length : 0;
      return {
        summary: `${ctx.values.length} rows × ${width} categories (${features} in zone ${zone}; fit first ${fitRows} rows)`,
      };
    },
  },
  {
    name: "dominant_windowed_fft_series",
    family: "Features",
    blurb: "Windowed periodogram dominant bin with phase and normalised power.",
    params: [
      selectInput("window", "Window", "hann", ["hann", "boxcar", "hamming", "blackman", "bartlett", "flattop"]),
      booleanInput("normalised", "Normalised power", false),
    ],
    run: (ctx) => {
      const window = textParam(ctx, "window");
      const normalised = booleanParam(ctx, "normalised");
      const flat = [
        ...ctx.wasm.dominant_windowed_fft_series(
          ctx.timestamps,
          ctx.values,
          window,
          normalised,
        ),
      ];
      const periodSamples = flat[0] as number;
      const periodSpan =
        Number.isFinite(periodSamples) && ctx.medianGap > 0n
          ? formatDurationMs(periodSamples * Number(ctx.medianGap))
          : "unknown";
      return {
        summary: `${window}-windowed dominant bin of the centred series${normalised ? " (normalised power)" : ""} (period in observation steps; cadence-aware rows below).`,
        details: [
          ...labelledDetails(
            ["period (samples)", "power", "bin index", "frequency", "phase (rad)", "normalised power"],
            flat,
          ),
          { label: "median sample interval", value: formatDurationMs(ctx.medianGap) },
          { label: "period span (samples x interval)", value: periodSpan },
          {
            label: "pipeline seasonal period (observations)",
            value: ctx.period === null ? "none detected" : String(ctx.period),
          },
        ],
      };
    },
  },
  {
    name: "welch_psd_series",
    family: "Features",
    blurb: "Welch PSD with selectable window, segment length, overlap, scaling and fs.",
    params: [
      numberInput("fs", "Sampling frequency", 1, { min: 0.0001 }),
      selectInput("window", "Window", "hann", ["hann", "boxcar", "hamming", "blackman", "bartlett", "flattop"]),
      numberInput("nperseg", "Segment length (capped at n)", 16, { min: 2 }),
      numberInput("noverlap", "Overlap (-1 = half segment)", -1),
      selectInput("scaling", "Scaling", "density", ["density", "spectrum"]),
      booleanInput("normalised", "Normalised", false),
    ],
    run: (ctx) => {
      const { nperseg, noverlap } = segmentArgs(ctx, "Welch PSD");
      const scaling = textParam(ctx, "scaling");
      const fs = numberParam(ctx, "fs");
      const flat = [
        ...ctx.wasm.welch_psd_series(
          ctx.timestamps,
          ctx.values,
          fs,
          textParam(ctx, "window"),
          nperseg,
          noverlap,
          scaling,
          booleanParam(ctx, "normalised"),
        ),
      ];
      const bins = Math.floor(nperseg / 2) + 1;
      const frequencies = flat.slice(0, bins);
      const psd = flat.slice(bins);
      let peak = 0;
      for (let i = 1; i < psd.length; i += 1) {
        if ((psd[i] as number) > (psd[peak] as number)) peak = i;
      }
      return {
        summary: `peak PSD ${formatNumber(psd[peak] as number)} at frequency ${formatNumber(frequencies[peak] as number)} cycles/observation (nperseg ${nperseg}, overlap ${noverlap}, ${scaling})`,
        series: [series(`Welch PSD (${scaling})`, psd)],
      };
    },
  },
  {
    name: "spectrogram_series",
    family: "Features",
    blurb: "Spectrogram with selectable window, segment length, overlap, scaling and fs; first segment charted.",
    params: [
      numberInput("fs", "Sampling frequency", 1, { min: 0.0001 }),
      selectInput("window", "Window", "hann", ["hann", "boxcar", "hamming", "blackman", "bartlett", "flattop"]),
      numberInput("nperseg", "Segment length (capped at n)", 16, { min: 2 }),
      numberInput("noverlap", "Overlap (-1 = half segment)", -1),
      selectInput("scaling", "Scaling", "density", ["density", "spectrum"]),
      booleanInput("normalised", "Normalised", false),
    ],
    run: (ctx) => {
      const { nperseg, noverlap } = segmentArgs(ctx, "spectrogram");
      const scaling = textParam(ctx, "scaling");
      const flat = [
        ...ctx.wasm.spectrogram_series(
          ctx.timestamps,
          ctx.values,
          numberParam(ctx, "fs"),
          textParam(ctx, "window"),
          nperseg,
          noverlap,
          scaling,
          booleanParam(ctx, "normalised"),
        ),
      ];
      const bins = Math.floor(nperseg / 2) + 1;
      const step = nperseg - noverlap;
      const segments = 1 + Math.floor((ctx.values.length - nperseg) / step);
      const firstSegment: number[] = [];
      for (let k = 0; k < bins; k += 1) {
        firstSegment.push(flat[bins + segments + k * segments] as number);
      }
      return {
        summary: `${bins} bins × ${segments} segments (nperseg ${nperseg}, overlap ${noverlap}, ${scaling}); first segment charted`,
        series: [series(`spectrogram segment 0 (${scaling})`, firstSegment)],
      };
    },
  },
  {
    name: "lomb_scargle_series",
    family: "Features",
    blurb:
      "Lomb-Scargle periodogram for unevenly sampled series, from an explicit angular-frequency grid or a range.",
    params: [
      selectInput("mode", "Grid source", "grid", ["grid", "range"]),
      numberInput("count", "Frequency count", 8, { min: 2, max: 64 }),
      booleanInput("normalised", "Normalised", false),
      booleanInput("includePeak", "Include peak", true),
    ],
    run: (ctx) => {
      const mode = textParam(ctx, "mode");
      const count = Math.max(2, Math.round(numberParam(ctx, "count")));
      const n = ctx.timestamps.length;
      const spanMs =
        n > 1 ? Number(ctx.timestamps[n - 1] - ctx.timestamps[0]) : 0;
      const spanSeconds = spanMs > 0 ? spanMs / 1000 : 1;
      const step = (2 * Math.PI) / spanSeconds;
      const frequencies =
        mode === "grid"
          ? Array.from({ length: count }, (_, index) => step * (index + 1))
          : [];
      const start = mode === "grid" ? 0 : step;
      const end = mode === "grid" ? 0 : step + 4.5 * step;
      const frequencyStep = mode === "grid" ? 0 : step;
      const includePeak = booleanParam(ctx, "includePeak");
      const flat = [
        ...ctx.wasm.lomb_scargle_series(
          ctx.timestamps,
          ctx.values,
          frequencies,
          start,
          end,
          frequencyStep,
          booleanParam(ctx, "normalised"),
          includePeak,
        ),
      ];
      const bins = mode === "grid" ? frequencies.length : 5;
      const powers = flat.slice(bins, 2 * bins);
      let peak = 0;
      for (let index = 1; index < powers.length; index += 1) {
        if ((powers[index] as number) > (powers[peak] as number)) peak = index;
      }
      return {
        summary: `${powers.length} angular frequencies (${mode}${includePeak ? `, peak ${formatNumber(flat[2 * bins] as number)}` : ""}); max power ${formatNumber(powers[peak] as number)}`,
        series: [series("Lomb-Scargle power", powers)],
      };
    },
  },
  {
    name: "feature_selection_series",
    family: "Features",
    blurb: "Ranking of the lag columns (lag 1 up to lag 12 by default, capped by series length) against their target.",
    params: [
      selectInput("method", "Method", "pearson", ["pearson", "spearman", "f_regression", "mutual_info"]),
      numberInput("maxLag", "Max lag (observations)", 12, { min: 1 }),
    ],
    run: (ctx) => {
      const method = textParam(ctx, "method");
      const maxLag = Math.min(
        integerParam(ctx, "maxLag", 1),
        featureMaxLagForLength(ctx.values.length, method),
      );
      const matrix = ctx.wasm.lag_features_series(ctx.timestamps, ctx.values, maxLag);
      const raw = [...ctx.wasm.feature_selection_series(matrix, ctx.values.slice(maxLag), maxLag, method)];
      const scores = raw.slice(0, maxLag);
      const ranking = raw.slice(maxLag);
      return {
        summary: `best lag = ${formatNumber((ranking[0] as number) + 1, 0)} (${method} score ${formatNumber(scores[ranking[0] as number] as number)})`,
        series: [
          // scores[0] is lag 1: offset the bare index axis by one so
          // the chart labels read 1, 2, 3, … (the lag), not 0, 1, 2, …
          series(
            `${method} score by lag`,
            scores,
            undefined,
            1,
          ),
        ],
        table: {
          head: ["Rank", "Feature", "Score"],
          rows: ranking.slice(0, 5).map((featureIndex, i) => [
            String(i + 1),
            `lag ${featureIndex + 1}`,
            formatNumber(scores[featureIndex] as number),
          ]),
        },
      };
    },
  },

  {
    name: "rfe_series",
    family: "Features",
    blurb: "Recursive elimination of the lag columns by smallest OLS coefficient (scikit-learn RFE); the mask keeps the requested count.",
    params: [
      numberInput("maxLag", "Max lag (observations)", 12, { min: 1 }),
      numberInput("keep", "Features to keep", 3, { min: 0 }),
    ],
    run: (ctx) => {
      const maxLag = Math.min(
        integerParam(ctx, "maxLag", 1),
        featureMaxLagForLength(ctx.values.length, "pearson"),
      );
      const keep = integerParam(ctx, "keep", 0, maxLag);
      const matrix = ctx.wasm.lag_features_series(ctx.timestamps, ctx.values, maxLag);
      const raw = [
        ...ctx.wasm.rfe_series(matrix, ctx.values.slice(maxLag), maxLag, keep),
      ];
      const ranking = raw.slice(0, maxLag);
      const support = raw.slice(maxLag);
      const kept = support.filter((flag) => flag === 1).length;
      const elimination = ranking
        .map((rank, feature) => ({ rank, feature }))
        .sort((a, b) => b.rank - a.rank);
      const firstEliminated = elimination.find((entry) => entry.rank > 1);
      return {
        summary:
          `${kept} of ${maxLag} lag features kept` +
          (firstEliminated ? `; first eliminated = lag ${firstEliminated.feature + 1}` : ""),
        table: {
          head: ["Rank", "Feature", "Kept"],
          rows: elimination.slice(0, 5).map(({ rank, feature }) => [
            formatNumber(rank, 0),
            `lag ${feature + 1}`,
            support[feature] === 1 ? "yes" : "no",
          ]),
        },
      };
    },
  },

  {
    name: "multi_series_feature_selection_series",
    family: "Features",
    blurb: "Ranking of every other cleaned column (a lag-1 copy when the CSV has one column) against a chosen target column.",
    params: [
      selectInput("method", "Method", "pearson", ["pearson", "spearman", "f_regression", "mutual_info"]),
      numberInput("targetIndex", "Target entry index", 0, { min: 0, help: "0 = the selected main column" }),
    ],
    run: (ctx) => {
      const columns = cleanColumnOptions(ctx.clean);
      const selectedName = "value";
      const selected = columns[ctx.clean.selectedColumnIndex] ?? {
        name: selectedName,
        values: ctx.values,
      };
      const others = columns.filter((_, i) => i !== ctx.clean.selectedColumnIndex);
      const lagged = Float64Array.from(ctx.values, (value, i) =>
        i === 0 ? value : (ctx.values[i - 1] as number),
      );
      const entries = [
        { name: selected.name, values: selected.values },
        ...(others.length > 0
          ? others
          : [{ name: "lag-1 copy of the selected column", values: lagged }]),
      ];
      const targetIndex = numberParam(ctx, "targetIndex");
      if (!Number.isInteger(targetIndex) || targetIndex < 0 || targetIndex >= entries.length) {
        throw new Error(`target index ${targetIndex} is outside the ${entries.length} available entries`);
      }
      const method = textParam(ctx, "method");
      const flat: number[] = [];
      for (let row = 0; row < entries[0]?.values.length; row += 1) {
        for (const entry of entries) {
          flat.push(entry.values[row] as number);
        }
      }
      const raw = [
        ...ctx.wasm.multi_series_feature_selection_series(
          Float64Array.from(flat),
          entries.length,
          targetIndex,
          method,
        ),
      ];
      const candidateCount = entries.length - 1;
      const scores = raw.slice(0, candidateCount);
      const ranking = raw.slice(candidateCount);
      // Scores follow ascending column order with the target skipped;
      // ranking encodes original column indices.
      const scoreOf = (columnIndex: number): number =>
        scores[columnIndex < targetIndex ? columnIndex : columnIndex - 1] as number;
      const bestIndex = ranking[0] as number;
      const best = entries[bestIndex];
      return {
        summary: `best ${method} correlate of "${entries[targetIndex]?.name ?? "?"}": ${best?.name ?? "?"} (score ${formatNumber(scoreOf(bestIndex))})`,
        table: {
          head: ["Rank", "Entry", "Score"],
          rows: ranking.slice(0, 5).map((matrixIndex, i) => [
            String(i + 1),
            entries[matrixIndex]?.name ?? `column ${matrixIndex}`,
            formatNumber(scoreOf(matrixIndex)),
          ]),
        },
      };
    },
  },

  // --- Forecasts -------------------------------------------------------------
  {
    name: "seasonal_naive_forecast_series",
    family: "Forecasts",
    blurb: "Seasonal-naive forecast fitted on a training fraction of the series.",
    params: [PERIOD_PARAM, HORIZON_PARAM, TRAIN_FRACTION_PARAM],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.seasonal_naive_forecast_series(slice.trainTimestamps, vals, periodArgs(ctx), slice.horizon),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: `${forecastSummary(flat, "seasonal-naive repeats the last cycle")}; seasonal-naive period${periodNote(ctx)}`,
        series: forecastChartSeries(ctx, "Seasonal naive", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "simple_exponential_smoothing_forecast_series",
    family: "Forecasts",
    blurb: "SES forecast on a training fraction (constant final level by definition; the varying one-step fitted path is drawn alongside).",
    params: [HORIZON_PARAM, TRAIN_FRACTION_PARAM],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.simple_exponential_smoothing_forecast_series(slice.trainTimestamps, vals, slice.horizon),
        slice.trainValues,
        slice.horizon,
      );
      // SES's multi-step forecast is the final level at every step, so the
      // chart also carries the varying one-step fitted path at the same
      // optimal alpha: a flat line alone would look like a failure.
      const fitted = sesOneStepFitted(Array.from(slice.trainValues));
      return {
        summary: `${forecastSummary(flat, "SES repeats its final level")}; fitted alpha=${formatNumber(fitted.alpha)}`,
        series: forecastChartSeries(ctx, "SES", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
          fitted: fitted.values,
          fittedName: `SES one-step fitted (alpha=${formatNumber(fitted.alpha)})`,
        }),
      };
    },
  },
  {
    name: "holt_forecast_series",
    family: "Forecasts",
    blurb: "Holt linear-trend forecast on a training fraction.",
    params: [HORIZON_PARAM, TRAIN_FRACTION_PARAM],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_forecast_series(slice.trainTimestamps, vals, slice.horizon),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: forecastSummary(flat),
        series: forecastChartSeries(ctx, "Holt", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "holt_winters_forecast_series",
    family: "Forecasts",
    blurb: "Holt-Winters forecast on a training fraction (seasonal model selectable).",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      selectInput("model", "Seasonal model", "additive", ["additive", "multiplicative"]),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_winters_forecast_series(slice.trainTimestamps, vals, periodArgs(ctx), slice.horizon, textParam(ctx, "model")),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: `${forecastSummary(flat)}; Holt-Winters period${periodNote(ctx)}`,
        series: forecastChartSeries(ctx, "Holt-Winters", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "ar_forecast_series",
    family: "Forecasts",
    blurb: "AR(p) by conditional OLS on a training fraction (order auto-capped or chosen).",
    params: [
      numberInput("maxOrder", "Max AR order (0 = auto for slice)", 0, { min: 0 }),
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const requestedOrder = integerParam(ctx, "maxOrder", 0);
      let fittedOrder: number | null = null;
      const flat = callForecastWithZeroActualShift(
        (vals) => {
          const fitted = arForecastWithFallback(
            ctx.wasm,
            slice.trainTimestamps,
            vals,
            requestedOrder > 0
              ? Math.min(requestedOrder, arOrderForTrainCount(slice.trainValues.length))
              : arOrderForTrainCount(slice.trainValues.length),
            slice.horizon,
          );
          fittedOrder = fitted.order;
          return fitted.raw;
        },
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: `AR(${fittedOrder}) ${forecastSummary(flat)}`,
        series: forecastChartSeries(ctx, `AR(${fittedOrder})`, {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "forecast_backtest_series",
    family: "Forecasts",
    blurb: "Rolling-origin backtest: refits a forecast model at expanding or sliding origins and reports per-fold one-step/h-step errors plus pooled MAE/RMSE/MAPE.",
    params: [
      selectInput("model", "Backtest model", "ar", [
        "seasonal_naive",
        "ses",
        "holt",
        "holt_winters_additive",
        "holt_winters_multiplicative",
        "ar",
        "theta",
      ]),
      selectInput("mode", "Origin mode", "expanding", ["expanding", "sliding"]),
      numberInput("horizon", "Backtest horizon", 2, { min: 1 }),
      numberInput("initialTrain", "Initial training samples", 4, { min: 1 }),
      numberInput("step", "Origin step", 4, { min: 1 }),
      PERIOD_PARAM,
      numberInput("order", "AR order", 1, { min: 1 }),
    ],
    run: (ctx) => {
      const horizon = integerParam(ctx, "horizon", 2);
      const model = textParam(ctx, "model");
      const raw = ctx.wasm.forecast_backtest_series(
        ctx.timestamps,
        ctx.values,
        model,
        horizon,
        textParam(ctx, "mode"),
        integerParam(ctx, "initialTrain", 4),
        integerParam(ctx, "step", 4),
        periodArgs(ctx),
        integerParam(ctx, "order", 1),
      );
      return {
        summary: backtestSummaryText(summarizeBacktest([...raw]), {
          model,
          horizon,
        }),
      };
    },
  },
  {
    name: "var_fit_series",
    family: "Statistics & decomposition",
    blurb: "VAR(p) fit on a two-series matrix by equation-wise OLS: coefficients (intercept, exog, lag rows), residuals, residual covariance and AIC/BIC/HQIC/FPE.",
    params: [numberInput("order", "Lag order", 1, { min: 1 })],
    run: (ctx) => {
      const { endog, exog } = varInputs(ctx);
      const order = integerParam(ctx, "order", 1);
      const raw = ctx.wasm.var_fit_series(endog, 2, exog, 1, order);
      const k = 2;
      const params = (1 + 1 + k * order) * k;
      const rows = endog.length / k;
      const offset = params + Math.max(0, rows - order) * k + k * k;
      return {
        summary:
          `VAR(${order}) on 2 series, ${rows} rows: ` +
          `AIC=${formatNumber(raw[offset] as number)}, ` +
          `BIC=${formatNumber(raw[offset + 1] as number)}, ` +
          `FPE=${formatNumber(raw[offset + 3] as number)}`,
      };
    },
  },
  {
    name: "var_select_order_series",
    family: "Statistics & decomposition",
    blurb: "VAR order selection by AIC/BIC/HQIC/FPE over 1..=maxlags, each candidate scored on the same target window.",
    params: [numberInput("maxlags", "Max lags", 2, { min: 1 })],
    run: (ctx) => {
      const { endog, exog } = varInputs(ctx);
      const maxlags = integerParam(ctx, "maxlags", 2);
      const raw = ctx.wasm.var_select_order_series(endog, 2, exog, 1, maxlags);
      const selected = Array.from(raw.slice(Math.max(0, raw.length - 4)));
      return {
        summary:
          `Selected orders over 1..=${maxlags}: ` +
          `AIC=${selected[0]}, BIC=${selected[1]}, HQIC=${selected[2]}, FPE=${selected[3]}`,
      };
    },
  },
  {
    name: "var_forecast_series",
    family: "Forecasts",
    blurb: "Multi-step VAR(p) forecasts on a two-series matrix with a caller-supplied future exog path.",
    params: [
      numberInput("order", "Lag order", 1, { min: 1 }),
      numberInput("steps", "Forecast steps", 3, { min: 1 }),
    ],
    run: (ctx) => {
      const steps = integerParam(ctx, "steps", 3);
      const { endog, exog, futureExog } = varInputs(ctx, steps);
      const raw = ctx.wasm.var_forecast_series(
        endog,
        2,
        exog,
        1,
        integerParam(ctx, "order", 1),
        steps,
        futureExog,
      );
      const rows = endog.length / 2;
      const extended = observationTimestamps(ctx, rows + steps);
      const label = seriesLabel(ctx);
      const forecastSeries = (index: number): number[] =>
        Array.from({ length: steps }, (_, h) => raw[h * 2 + index] as number);
      return {
        summary:
          `${steps}-step VAR forecast (series 0): ` +
          Array.from({ length: steps }, (_, h) =>
            formatNumber(raw[h * 2] as number),
          ).join(", "),
        series: [
          series(`${label} series 0 observed`, Array.from({ length: rows }, (_, i) => endog[i * 2] as number), extended, 0),
          series(`${label} series 1 observed`, Array.from({ length: rows }, (_, i) => endog[i * 2 + 1] as number), extended, 0, true),
          series(`VAR ${steps}-step forecast series 0`, forecastSeries(0), extended, rows, true),
          series(`VAR ${steps}-step forecast series 1`, forecastSeries(1), extended, rows, true),
        ],
      };
    },
  },
  {
    name: "var_irf_fevd_series",
    family: "Statistics & decomposition",
    blurb: "Orthogonalised impulse responses (Cholesky in the given variable order) and forecast-error variance decompositions of a two-series VAR(p).",
    params: [
      numberInput("order", "Lag order", 1, { min: 1 }),
      numberInput("periods", "IRF periods", 3, { min: 1 }),
    ],
    run: (ctx) => {
      const { endog, exog } = varInputs(ctx, 0);
      const periods = integerParam(ctx, "periods", 3);
      const raw = ctx.wasm.var_irf_fevd_series(endog, 2, exog, 1, integerParam(ctx, "order", 1), periods);
      const fevdOffset = (periods + 1) * 4;
      const base = fevdOffset + (periods - 1) * 2;
      return {
        summary:
          `FEVD of series 0 at h=${periods - 1}: ` +
          `shock0=${formatNumber((raw[base] as number) * 100)}%, ` +
          `shock1=${formatNumber((raw[base + 1] as number) * 100)}%`,
      };
    },
  },
  {
    name: "johansen_cointegration_series",
    family: "Statistics & decomposition",
    blurb: "Johansen cointegration rank test on a two-series matrix: eigenvalues (descending), sign-pinned eigenvectors, trace/max-eigenvalue statistics and 90/95/99% critical values per rank.",
    params: [
      numberInput("kArDiff", "Lagged differences", 1, { min: 0 }),
      selectInput("detOrder", "Deterministic terms", "0", ["-1", "0", "1"]),
    ],
    run: (ctx) => {
      const { endog } = varInputs(ctx);
      const raw = ctx.wasm.johansen_cointegration_series(
        endog,
        2,
        integerParam(ctx, "kArDiff", 0),
        integerParam(ctx, "detOrder", -1, 1),
      );
      const k = 2;
      const traceOffset = k + k * k;
      const cvOffset = traceOffset + 2 * k;
      return {
        summary:
          `Johansen (k=2): lambda=[${formatNumber(raw[0] as number)}, ${formatNumber(raw[1] as number)}]; ` +
          `trace(rank 0)=${formatNumber(raw[traceOffset] as number)} vs 95% CV ${formatNumber(raw[cvOffset + 1] as number)}`,
      };
    },
  },
  {
    name: "vecm_fit_series",
    family: "Statistics & decomposition",
    blurb:
      "VECM fit on a two-series matrix by the two-step reduced-rank estimator: normalised beta, alpha, the short-run Gamma matrices, deterministic/exogenous coefficients, residual covariance and AIC/BIC/HQIC.",
    params: [
      numberInput("kArDiff", "Lagged differences", 1, { min: 0 }),
      numberInput("cointRank", "Cointegration rank", 1, { min: 0 }),
      selectInput("deterministic", "Deterministic terms", "co", [
        "nc",
        "co",
        "ci",
        "lo",
        "li",
        "cili",
        "colo",
      ]),
    ],
    run: (ctx) => {
      const { endog } = varInputs(ctx);
      const kArDiff = integerParam(ctx, "kArDiff", 0);
      const cointRank = integerParam(ctx, "cointRank", 0);
      const deterministic = textParam(ctx, "deterministic");
      const raw = ctx.wasm.vecm_fit_series(
        endog,
        2,
        [],
        0,
        kArDiff,
        cointRank,
        deterministic,
      );
      const criteria = Array.from(raw.slice(Math.max(0, raw.length - 3)));
      return {
        summary:
          `VECM (${kArDiff} lagged differences, rank ${cointRank}, ${deterministic}): ` +
          `AIC=${formatNumber(criteria[0] as number)}, ` +
          `BIC=${formatNumber(criteria[1] as number)}, ` +
          `HQIC=${formatNumber(criteria[2] as number)} (${raw.length} entries)`,
      };
    },
  },
  {
    name: "vecm_forecast_series",
    family: "Forecasts",
    blurb:
      "Multi-step level forecasts from a VECM by its level VAR recursion (future exogenous path supplied by the caller).",
    params: [
      numberInput("kArDiff", "Lagged differences", 1, { min: 0 }),
      numberInput("cointRank", "Cointegration rank", 1, { min: 0 }),
      numberInput("steps", "Forecast steps", 3, { min: 1 }),
    ],
    run: (ctx) => {
      const { endog } = varInputs(ctx);
      const steps = integerParam(ctx, "steps", 3);
      const raw = ctx.wasm.vecm_forecast_series(
        endog,
        2,
        [],
        0,
        integerParam(ctx, "kArDiff", 0),
        integerParam(ctx, "cointRank", 0),
        "co",
        steps,
        [],
      );
      const rows = endog.length / 2;
      const extended = observationTimestamps(ctx, rows + steps);
      const label = seriesLabel(ctx);
      const forecastSeries = (index: number): number[] =>
        Array.from({ length: steps }, (_, h) => raw[h * 2 + index] as number);
      return {
        summary:
          `${steps}-step VECM level forecast (series 0): ` +
          Array.from({ length: steps }, (_, h) =>
            formatNumber(raw[h * 2] as number),
          ).join(", "),
        series: [
          series(`${label} series 0 observed`, Array.from({ length: rows }, (_, i) => endog[i * 2] as number), extended, 0),
          series(`${label} series 1 observed`, Array.from({ length: rows }, (_, i) => endog[i * 2 + 1] as number), extended, 0, true),
          series(`VECM ${steps}-step forecast series 0`, forecastSeries(0), extended, rows, true),
          series(`VECM ${steps}-step forecast series 1`, forecastSeries(1), extended, rows, true),
        ],
      };
    },
  },
  {
    name: "varmax_fit_series",
    family: "Statistics & decomposition",
    blurb:
      "VARMAX(p, q) fit on a two-series matrix by multivariate Kalman-filter MLE: trend/AR/MA/exog/covariance parameters, standard errors, log-likelihood and AIC/BIC/HQIC.",
    params: [
      numberInput("arOrder", "AR order", 1, { min: 1 }),
      numberInput("maOrder", "MA order", 1, { min: 0 }),
      selectInput("trend", "Trend", "c", ["n", "c", "t", "ct"]),
    ],
    run: (ctx) => {
      const { endog, exog } = varmaxInputs(ctx);
      const arOrder = integerParam(ctx, "arOrder", 1);
      const maOrder = integerParam(ctx, "maOrder", 1);
      const trend = textParam(ctx, "trend");
      const raw = ctx.wasm.varmax_fit_series(
        endog,
        2,
        exog,
        1,
        arOrder,
        maOrder,
        trend,
      );
      const trendTerms = trend === "ct" ? 2 : trend === "n" ? 0 : 1;
      // k = 2, one exogenous column: m = k*d + (p + q)*k^2 + k*e + k(k+1)/2.
      const parameters = 2 * trendTerms + (arOrder + maOrder) * 4 + 2 + 3;
      const offset = 2 * parameters;
      return {
        summary:
          `VARMAX(${arOrder}, ${maOrder}) trend "${trend}": ` +
          `loglik=${formatNumber(raw[offset] as number)}, ` +
          `AIC=${formatNumber(raw[offset + 1] as number)}, ` +
          `BIC=${formatNumber(raw[offset + 2] as number)}, ` +
          `HQIC=${formatNumber(raw[offset + 3] as number)}`,
      };
    },
  },
  {
    name: "varmax_forecast_series",
    family: "Forecasts",
    blurb:
      "Multi-step VARMAX(p, q) forecasts with 95% prediction intervals on a two-series matrix (explicit trend and future exogenous path).",
    params: [
      numberInput("arOrder", "AR order", 1, { min: 1 }),
      numberInput("maOrder", "MA order", 1, { min: 0 }),
      selectInput("trend", "Trend", "c", ["n", "c", "t", "ct"]),
      numberInput("steps", "Forecast steps", 3, { min: 1 }),
    ],
    run: (ctx) => {
      const steps = integerParam(ctx, "steps", 3);
      const inputs = varmaxInputs(ctx, steps);
      const endog = inputs.endog;
      const rows = endog.length / 2;
      const raw = ctx.wasm.varmax_forecast_series(
        endog,
        2,
        inputs.exog,
        1,
        integerParam(ctx, "arOrder", 1),
        integerParam(ctx, "maOrder", 1),
        textParam(ctx, "trend"),
        steps,
        inputs.futureExog,
        0.05,
      );
      const extended = observationTimestamps(ctx, rows + steps);
      const label = seriesLabel(ctx);
      const points = 2 * steps;
      const block = (base: number, index: number): number[] =>
        Array.from({ length: steps }, (_, h) => raw[base + h * 2 + index] as number);
      return {
        summary:
          `${steps}-step VARMAX forecast (series 0): ` +
          block(0, 0)
            .map((value) => formatNumber(value))
            .join(", "),
        series: [
          series(`${label} series 0 observed`, Array.from({ length: rows }, (_, i) => endog[i * 2] as number), extended, 0),
          series(`${label} series 1 observed`, Array.from({ length: rows }, (_, i) => endog[i * 2 + 1] as number), extended, 0, true),
          series(`VARMAX ${steps}-step forecast series 0`, block(0, 0), extended, rows, true),
          series(`VARMAX 95% interval lower series 0`, block(points, 0), extended, rows, true),
          series(`VARMAX 95% interval upper series 0`, block(2 * points, 0), extended, rows, true),
        ],
      };
    },
  },
  {
    name: "theta_forecast_series",
    family: "Forecasts",
    blurb: "Theta-method forecast on a training fraction (optional classical deseasonalisation).",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      booleanInput("deseasonalize", "Deseasonalize", true),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.theta_forecast_series(
          slice.trainTimestamps,
          vals,
          periodArgs(ctx),
          slice.horizon,
          booleanParam(ctx, "deseasonalize"),
        ),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: `${forecastSummary(flat)}; Theta period${periodNote(ctx)}`,
        series: forecastChartSeries(ctx, "Theta", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },

  {
    name: "ets_forecast_series",
    family: "Forecasts",
    blurb: "ETS model selection (error/trend/seasonal) by AIC/AICc/BIC with prediction intervals, on a training fraction.",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      selectInput("criterion", "Selection criterion", "AIC", ["AIC", "AICc", "BIC"]),
      numberInput("alpha", "Interval significance (0 = 0.05)", 0.05, {
        min: 0,
        max: 1,
        step: 0.01,
      }),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const period = periodArgs(ctx);
      const flat = withTooMuchWorkHint(
        `ETS cost grows with the candidate grid and the interval state dimension; period ${period} with ${slice.trainValues.length} training samples exceeds the per-call budget, so reduce the training fraction or the horizon`,
        () =>
          ctx.wasm.ets_forecast_series(
            slice.trainTimestamps,
            slice.trainValues,
            period,
            slice.horizon,
            textParam(ctx, "criterion"),
            numberParam(ctx, "alpha"),
          ),
      );
      const horizon = slice.horizon;
      const labels = [
        "ANN", "ANA", "ANM", "AAN", "AAA", "AAM",
        "MNN", "MNA", "MNM", "MAN", "MAA", "MAM",
      ];
      const selected = labels[flat[3 * horizon] as number] ?? "?";
      const forecasts = Array.from(flat.slice(0, horizon));
      const lower = Array.from(flat.slice(horizon, 2 * horizon));
      const upper = Array.from(flat.slice(2 * horizon, 3 * horizon));
      const flatNote = constantForecastNote(forecasts, "the selected ETS model has a flat level path");
      // The export reads 0 as its 0.05 default; the label must name the
      // level the bounds were actually computed at.
      const intervalAlpha = resolvedIntervalAlpha(numberParam(ctx, "alpha"));
      return {
        summary:
          `ETS selected ${selected}; AIC=${formatNumber(flat[3 * horizon + 1] as number)}, ` +
          `BIC=${formatNumber(flat[3 * horizon + 2] as number)}; ` +
          summarizeArray("forecasts", forecasts) +
          `; ${intervalPercent(intervalAlpha)}interval half-widths ${summarizeArray(
            "half-widths",
            Array.from({ length: horizon }, (_, step) =>
              ((upper[step] as number) - (lower[step] as number)) / 2,
            ),
          )}${flatNote ? `; ${flatNote}` : ""}`,
        series: forecastChartSeries(ctx, `ETS ${selected}`, {
          trainValues: slice.trainValues,
          horizon,
          forecasts,
          lower,
          upper,
          intervalAlpha,
        }),
      };
    },
  },

  {
    name: "unobserved_components_forecast_series",
    family: "Forecasts",
    blurb: "Structural state-space MLE (level/trend/seasonal/cycle/AR) with prediction intervals, on a training fraction.",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      selectInput("model", "Structural model", "local linear trend", [
        "irregular",
        "local level",
        "local linear trend",
        "smooth trend",
      ]),
      booleanInput("cycle", "Cycle component", false),
      numberInput("arOrder", "AR order (0-3)", 0, { min: 0, max: 3, step: 1 }),
      numberInput("alpha", "Interval significance (0 = 0.05)", 0.05, {
        min: 0,
        max: 1,
        step: 0.01,
      }),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const period = periodArgs(ctx);
      const budgeted = unobservedComponentsWithinBudget(ctx, slice, {
        model: textParam(ctx, "model"),
        period,
        cycle: booleanParam(ctx, "cycle"),
        arOrder: integerParam(ctx, "arOrder", 0, 3),
        alpha: numberParam(ctx, "alpha"),
      });
      const horizon = budgeted.horizon;
      const flat = budgeted.flat;
      const forecasts = Array.from(flat.slice(0, horizon));
      const lower = Array.from(flat.slice(horizon, 2 * horizon));
      const upper = Array.from(flat.slice(2 * horizon, 3 * horizon));
      const flatNote = constantForecastNote(forecasts, "the structural state has no trend/seasonal update");
      // The export reads 0 as its 0.05 default; the label must name the
      // level the bounds were actually computed at.
      const intervalAlpha = resolvedIntervalAlpha(numberParam(ctx, "alpha"));
      const aggregation =
        budgeted.stride === 1
          ? `; seasonal period ${budgeted.period} on the raw grid`
          : `; aggregated every ${budgeted.stride} samples by mean (${budgeted.trainValues.length} training points, seasonal period ${period} → ${budgeted.period}) to stay within the work budget`;
      return {
        summary:
          `logL=${formatNumber(flat[3 * horizon] as number)}, ` +
          `AIC=${formatNumber(flat[3 * horizon + 1] as number)}, ` +
          `BIC=${formatNumber(flat[3 * horizon + 2] as number)}; ` +
          summarizeArray("forecasts", forecasts) +
          `; ${intervalPercent(intervalAlpha)}interval half-widths ${summarizeArray(
            "half-widths",
            Array.from({ length: horizon }, (_, step) =>
              ((upper[step] as number) - (lower[step] as number)) / 2,
            ),
          )}` +
          `; ${flat.length - (3 * horizon + 3)} fitted parameters` +
          aggregation +
          (flatNote ? `; ${flatNote}` : ""),
        series: forecastChartSeries(ctx, "Unobserved components", {
          trainValues: budgeted.trainValues,
          horizon,
          forecasts,
          lower,
          upper,
          intervalAlpha,
          timestamps: budgeted.timestamps,
        }),
      };
    },
  },

  {
    name: "seasonal_naive_forecast_options_series",
    family: "Forecasts",
    blurb: "Seasonal-naive with optional period search and preprocessing, fitted on a training fraction (selected period appended).",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      selectInput("criterion", "Period-search criterion", "BIC", ["", "AIC", "BIC"]),
      textInput("periodCandidates", "Period candidates (comma-separated; empty = period)", ""),
      ...PREPROCESSING_PARAMS,
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const period = periodArgs(ctx);
      const candidates = parsePeriodCandidates(textParam(ctx, "periodCandidates"));
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.seasonal_naive_forecast_options_series(
          slice.trainTimestamps,
          vals,
          period,
          slice.horizon,
          textParam(ctx, "criterion"),
          candidates.length > 0 ? candidates : [period],
          ...preprocessingArgs(ctx),
        ),
        slice.trainValues,
        slice.horizon,
        // The export appends its selected period after the metrics.
        1,
      );
      return {
        summary: `${forecastSummary(flat)}; seasonal-naive selected period ${formatNumber(flat.trailing[0] as number, 0)}`,
        series: forecastChartSeries(ctx, "Seasonal naive (options)", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "simple_exponential_smoothing_forecast_options_series",
    family: "Forecasts",
    blurb: "SES with preprocessing options fitted on a training fraction (expanded multi-start search).",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      // Keep the original demo's standard scaling as the default; it is
      // still freely changeable like every other preprocessing input.
      ...withDefaults(PREPROCESSING_PARAMS, { scale: "standard" }),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.simple_exponential_smoothing_forecast_options_series(slice.trainTimestamps, vals, slice.horizon, ...preprocessingArgs(ctx), periodArgs(ctx)),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: forecastSummary(flat, "SES repeats its final level"),
        series: forecastChartSeries(ctx, "SES (options)", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "holt_forecast_options_series",
    family: "Forecasts",
    blurb: "Holt with optional damped trend and preprocessing on a training fraction.",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      booleanInput("dampedTrend", "Damped trend", true),
      ...PREPROCESSING_PARAMS,
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_forecast_options_series(slice.trainTimestamps, vals, slice.horizon, booleanParam(ctx, "dampedTrend"), ...preprocessingArgs(ctx), periodArgs(ctx)),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: forecastSummary(flat),
        series: forecastChartSeries(ctx, "Holt (options)", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "holt_winters_forecast_options_series",
    family: "Forecasts",
    blurb: "Holt-Winters with damped trend, period search and preprocessing on a training fraction (selected period appended).",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      selectInput("model", "Seasonal model", "additive", ["additive", "multiplicative"]),
      booleanInput("dampedTrend", "Damped trend", true),
      selectInput("criterion", "Period-search criterion", "", ["", "AIC", "BIC"]),
      textInput("periodCandidates", "Period candidates (comma-separated; empty = none)", ""),
      ...PREPROCESSING_PARAMS,
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const candidates = parsePeriodCandidates(textParam(ctx, "periodCandidates"));
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_winters_forecast_options_series(
          slice.trainTimestamps,
          vals,
          periodArgs(ctx),
          slice.horizon,
          textParam(ctx, "model"),
          booleanParam(ctx, "dampedTrend"),
          textParam(ctx, "criterion"),
          candidates,
          ...preprocessingArgs(ctx),
        ),
        slice.trainValues,
        slice.horizon,
        // The export appends its selected period after the metrics.
        1,
      );
      return {
        summary: `${forecastSummary(flat)}; Holt-Winters selected period ${formatNumber(flat.trailing[0] as number, 0)}`,
        series: forecastChartSeries(ctx, "Holt-Winters (options)", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "ar_forecast_options_series",
    family: "Forecasts",
    blurb: "AR with order search and preprocessing on a training fraction (selected order appended).",
    params: [
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      numberInput("order", "Explicit order", 1, { min: 0 }),
      // parse_forecast_criterion accepts only ""/"none", "AIC", "BIC";
      // "t-stat" is an ADF autolag value, not an AR order criterion.
      selectInput("criterion", "Order-search criterion", "AIC", ["", "AIC", "BIC"]),
      numberInput("maxOrder", "Max searched order", 3, { min: 1 }),
      ...PREPROCESSING_PARAMS,
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.ar_forecast_options_series(
          slice.trainTimestamps,
          vals,
          integerParam(ctx, "order", 0),
          slice.horizon,
          textParam(ctx, "criterion"),
          integerParam(ctx, "maxOrder", 1),
          ...preprocessingArgs(ctx),
          periodArgs(ctx),
        ),
        slice.trainValues,
        slice.horizon,
        // The export appends its selected order after the metrics.
        1,
      );
      return {
        summary: `${forecastSummary(flat)}; AR selected order ${formatNumber(flat.trailing[0] as number, 0)}`,
        series: forecastChartSeries(ctx, "AR (options)", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
        }),
      };
    },
  },
  {
    name: "arima_forecast_series",
    family: "Forecasts",
    blurb: "ARIMA/SARIMA by conditional sum of squares on a training fraction (AIC/BIC and selected orders appended; airline form is the default).",
    params: [
      numberInput("p", "AR order p", 0, { min: 0 }),
      numberInput("d", "Difference order d", 1, { min: 0 }),
      numberInput("q", "MA order q", 1, { min: 0 }),
      numberInput("bigP", "Seasonal AR order P", 0, { min: 0 }),
      numberInput("bigD", "Seasonal difference order D", 1, { min: 0 }),
      numberInput("bigQ", "Seasonal MA order Q", 1, { min: 0 }),
      PERIOD_PARAM,
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      selectInput("criterion", "Order-search criterion", "", ["", "AIC", "BIC"]),
      numberInput("maxOrder", "Max searched order", 0, { min: 0 }),
      numberInput("alpha", "Prediction-interval alpha (0 = none)", 0, { min: 0, max: 0.99, step: 0.05 }),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const period = periodArgs(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.arima_forecast_series(
          slice.trainTimestamps,
          vals,
          integerParam(ctx, "p", 0),
          integerParam(ctx, "d", 0),
          integerParam(ctx, "q", 0),
          integerParam(ctx, "bigP", 0),
          integerParam(ctx, "bigD", 0),
          integerParam(ctx, "bigQ", 0),
          period,
          slice.horizon,
          textParam(ctx, "criterion"),
          integerParam(ctx, "maxOrder", 0),
          new Float64Array(0),
          new Float64Array(0),
          0,
          numberParam(ctx, "alpha"),
        ),
        slice.trainValues,
        slice.horizon,
        // aic, bic, p, q, P, Q follow the metrics.
        6,
      );
      const [aic, bic, p, q, bigP, bigQ] = flat.trailing;
      return {
        // Report the orders the export actually selected (trailing
        // values), not just the period that was fed in.
        summary:
          `${forecastSummary(flat, "the selected ARIMA/SARIMA orders integrate to a flat path")}; ` +
          `selected ARIMA orders p=${formatNumber(p as number, 0)}, ` +
          `q=${formatNumber(q as number, 0)}, P=${formatNumber(bigP as number, 0)}, ` +
          `Q=${formatNumber(bigQ as number, 0)} (AIC ${formatNumber(aic as number, 1)}, ` +
          `BIC ${formatNumber(bic as number, 1)}); seasonal period${periodNote(ctx)}`,
        series: forecastChartSeries(ctx, "ARIMA/SARIMA", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
          lower: flat.lower,
          upper: flat.upper,
          intervalAlpha: numberParam(ctx, "alpha"),
        }),
      };
    },
  },
  {
    name: "ar_exog_forecast_series",
    family: "Forecasts",
    blurb: "Recursive AR with a sine exogenous regressor (known future rows supplied) on a training fraction.",
    params: [
      numberInput("order", "AR order", 2, { min: 1 }),
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      numberInput("alpha", "Prediction-interval alpha (0 = none)", 0, { min: 0, max: 0.99, step: 0.05 }),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const n = slice.trainValues.length;
      const exog = Float64Array.from({ length: n }, (_, i) => Math.sin(i / 5));
      const futureExog = Float64Array.from({ length: slice.horizon }, (_, i) => Math.sin((n + i) / 5));
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.ar_exog_forecast_series(slice.trainTimestamps, vals, integerParam(ctx, "order", 1), slice.horizon, exog, 1, futureExog, numberParam(ctx, "alpha")),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: forecastSummary(flat),
        series: forecastChartSeries(ctx, "AR with exog", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
          lower: flat.lower,
          upper: flat.upper,
          intervalAlpha: numberParam(ctx, "alpha"),
        }),
      };
    },
  },
  {
    name: "ar_direct_forecast_series",
    family: "Forecasts",
    blurb: "Direct multi-step AR: one OLS model per forecast step (no recursive feeding) on a training fraction.",
    params: [
      numberInput("order", "AR order", 2, { min: 1 }),
      HORIZON_PARAM,
      TRAIN_FRACTION_PARAM,
      numberInput("alpha", "Prediction-interval alpha (0 = none)", 0, { min: 0, max: 0.99, step: 0.05 }),
    ],
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.ar_direct_forecast_series(slice.trainTimestamps, vals, integerParam(ctx, "order", 1), slice.horizon, new Float64Array(0), 0, new Float64Array(0), numberParam(ctx, "alpha")),
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: forecastSummary(flat),
        series: forecastChartSeries(ctx, "Direct AR", {
          trainValues: slice.trainValues,
          horizon: slice.horizon,
          forecasts: flat.forecasts,
          lower: flat.lower,
          upper: flat.upper,
          intervalAlpha: numberParam(ctx, "alpha"),
        }),
      };
    },
  },
  {
    name: "residual_diagnostics_series",
    family: "Forecasts",
    blurb: "Ljung-Box portmanteau test on first-difference residuals of the loaded series (lags/model_df selectable).",
    params: [
      numberInput("maxLag", "Max lag", 10, { min: 1 }),
      numberInput("modelDf", "Model degrees of freedom", 2, { min: 0 }),
    ],
    run: (ctx) => {
      const residuals = Float64Array.from(
        { length: Math.max(0, ctx.values.length - 1) },
        (_, i) => ctx.values[i + 1] - ctx.values[i],
      );
      const out = ctx.wasm.residual_diagnostics_series(
        ctx.timestamps.slice(1),
        residuals,
        integerParam(ctx, "maxLag", 1),
        integerParam(ctx, "modelDf", 0),
      );
      const q = out[out.length - 3];
      const pValue = out[out.length - 2];
      const df = out[out.length - 1];
      return {
        summary: `Ljung-Box Q=${formatNumber(q)}, p=${formatNumber(pValue)} (df=${formatNumber(df)})`,
      };
    },
  },

  // --- Calendar & frequency --------------------------------------------------
  {
    name: "infer_frequency_series",
    family: "Calendar & frequency",
    blurb: "pandas-style frequency label, or an IRREGULAR_FREQUENCY error.",
    params: [textInput("zone", "Zone (empty = auto-trial)", "")],
    run: (ctx) => {
      const { value, zone } = inZone(ctx, (z) => ctx.wasm.infer_frequency_series(ctx.timestamps, z));
      return { summary: `frequency "${value}" (zone ${zone})` };
    },
  },
  {
    name: "has_regular_grid_series",
    family: "Calendar & frequency",
    blurb: "The regular-grid gate over the observation-order exports.",
    params: [textInput("zone", "Zone (empty = auto-trial)", "")],
    run: (ctx) => {
      const requested = textParam(ctx, "zone").trim();
      const { value, zone } = requested
        ? { value: ctx.wasm.has_regular_grid_series(ctx.timestamps, requested), zone: requested }
        : hasRegularGridInAnyZone(ctx.wasm, ctx.timestamps);
      return { summary: `regular grid in ${zone}: ${value}` };
    },
  },
  {
    name: "iso_timestamp_to_epoch_ms",
    family: "Calendar & frequency",
    blurb: "ISO text parsed to epoch-ms (empty = the first sample's ISO text).",
    params: [
      textInput("text", "ISO timestamp", "", {
        help: "YYYY-MM-DD[THH:MM[:SS[.fff]][Z|±HH:MM]]; naive means UTC",
      }),
    ],
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const text = textParam(ctx, "text").trim() || new Date(Number(first)).toISOString();
      const parsed = ctx.wasm.iso_timestamp_to_epoch_ms(text);
      return { summary: `"${text}" -> ${String(parsed)}ms (round-trip diff ${String(parsed - first)}ms)` };
    },
  },
  {
    name: "zoned_timestamp_to_epoch_ms",
    family: "Calendar & frequency",
    blurb: "Zone-local wall time (no offset) parsed in the chosen zone.",
    params: [
      textInput("text", "Wall time", "", { help: "empty = the first sample's ISO text without offset" }),
      textInput("zone", "Zone", "UTC"),
    ],
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const wall = textParam(ctx, "text").trim() || new Date(Number(first)).toISOString().replace("Z", "");
      const zone = textParam(ctx, "zone");
      const parsed = ctx.wasm.zoned_timestamp_to_epoch_ms(wall, zone);
      return { summary: `"${wall}" in ${zone} -> ${String(parsed)}ms (diff ${String(parsed - first)}ms)` };
    },
  },
  {
    name: "epoch_ms_to_iso_timestamp",
    family: "Calendar & frequency",
    blurb: "First sample formatted as ISO in an explicit (or auto-trialled) zone.",
    params: [textInput("zone", "Zone (empty = auto-trial)", "")],
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const { value, zone } = inZone(ctx, (z) => ctx.wasm.epoch_ms_to_iso_timestamp(first, z));
      return { summary: `${String(first)}ms -> "${value}" (zone ${zone})` };
    },
  },
  {
    name: "business_day_grid_series",
    family: "Calendar & frequency",
    blurb: "Mon–Fri midnights in the days after the first sample.",
    params: [
      numberInput("days", "Days after first sample", 31, { min: 1 }),
      textInput("zone", "Zone", "UTC"),
    ],
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const days = numberParam(ctx, "days");
      const grid = ctx.wasm.business_day_grid_series(
        first,
        first + BigInt(Math.round(days)) * 86_400_000n,
        textParam(ctx, "zone"),
      );
      return {
        summary: `${grid.length} business-day midnight(s); first ${grid.length ? formatDateMs(grid[0] as bigint) : "—"}, last ${grid.length ? formatDateMs(grid[grid.length - 1] as bigint) : "—"}`,
      };
    },
  },
  {
    name: "resample_onto_inferred_grid_series",
    family: "Calendar & frequency",
    blurb: "Aggregate (or interpolate) onto the lattice inferred from the axis itself.",
    params: [
      selectInput("mode", "Mode", "aggregate", ["aggregate", "interpolate"]),
      selectInput("aggregation", "Aggregation", "mean", ["mean", "sum", "min", "max", "count"]),
      numberInput("maxGapMs", "Max gap ms (interpolate gate)", 0, { min: 0 }),
      textInput("zone", "Zone (empty = auto-trial)", ""),
    ],
    run: (ctx) => {
      const mode = textParam(ctx, "mode");
      const aggregation = textParam(ctx, "aggregation");
      const maxGap = numberParam(ctx, "maxGapMs");
      const { value, zone } = inZone(ctx, (z) =>
        ctx.wasm.resample_onto_inferred_grid_series(
          ctx.timestamps,
          ctx.values,
          z,
          mode,
          aggregation,
          maxGap > 0 ? BigInt(Math.round(maxGap)) : 0n,
        ),
      );
      return {
        // This export returns values only (its timestamps are the
        // inferred lattice points, not a returned axis), so the chart
        // x-axis is the lattice-step index — unlike the upsample
        // runners above, whose grid we chose and can date exactly.
        summary: `${summarizeArray("inferred-grid aggregates", [...value])} (zone ${zone}; x-axis is lattice index)`,
        series: [series("inferred-grid resample", [...value])],
      };
    },
  },

  {
    name: "calendar_sine_series",
    family: "Calendar & frequency",
    blurb: "sin(pi*f) over the zone-local day/week/month/year of each timestamp — the date candidates for multi-entry feature selection.",
    params: [
      textInput("periods", "Periods (comma-separated)", "day,week,month,year"),
      textInput("zone", "Zone (empty = auto-trial)", ""),
    ],
    run: (ctx) => {
      // All four periods by default, not just year: each is a separate
      // date candidate, and a period can be constant on a given axis
      // (monthly midnights under "day") while another varies. A typo is
      // an error, never silently a shorter candidate list.
      const periods: (typeof CALENDAR_SINE_PERIODS)[number][] = [];
      for (const part of textParam(ctx, "periods").split(",")) {
        const period = part.trim();
        if (period === "") {
          continue;
        }
        if (!(CALENDAR_SINE_PERIODS as readonly string[]).includes(period)) {
          throw new Error(
            `unknown period ${JSON.stringify(period)} (allowed: ${CALENDAR_SINE_PERIODS.join(", ")})`,
          );
        }
        if (!periods.includes(period as (typeof CALENDAR_SINE_PERIODS)[number])) {
          periods.push(period as (typeof CALENDAR_SINE_PERIODS)[number]);
        }
      }
      if (periods.length === 0) {
        throw new Error(
          `no period chosen (allowed: ${CALENDAR_SINE_PERIODS.join(", ")})`,
        );
      }
      const { value, zone } = inZone(ctx, (z) =>
        periods.map((period) => ({
          period,
          values: [...ctx.wasm.calendar_sine_series(ctx.timestamps, period, z)],
        })),
      );
      const varying = value
        .filter(({ values }) => values.some((sine) => sine !== values[0]))
        .map(({ period }) => period);
      return {
        // Name the periods actually requested: a subset selection must
        // not be reported as the full day/week/month/year set.
        summary: `${periods.join("/")} sines (zone ${zone}); varying on this axis: ${varying.length > 0 ? varying.join(", ") : "none"}`,
        series: value.map(({ period, values }) =>
          series(`${period} sine`, values, [...ctx.timestamps]),
        ),
        table: {
          head: ["Period", "Sine values"],
          rows: value.map(({ period, values }) => [
            period,
            summarizeArray(period, values),
          ]),
        },
      };
    },
  },

  {
    name: "calendar_features_series",
    family: "Calendar & frequency",
    blurb: "Zone-local calendar fields per timestamp (explicit or auto-trialled zone).",
    params: [
      textInput("features", "Features (comma-separated)", "hour,dayofweek,hour_sin", {
        help: "hour, minute, second, millisecond, day, month, year, dayofyear, dayofweek, quarter, weekend and *_sin/*_cos",
      }),
      textInput("zone", "Zone (empty = auto-trial)", ""),
    ],
    run: (ctx) => {
      const features = textParam(ctx, "features");
      const width = Math.max(
        1,
        features.split(",").filter((feature) => feature.trim() !== "").length,
      );
      const { value, zone } = inZone(ctx, (z) =>
        ctx.wasm.calendar_features_series(ctx.timestamps, features, z),
      );
      const firstColumn: number[] = [];
      for (let i = 0; i + width <= value.length; i += width) {
        firstColumn.push(value[i] as number);
      }
      return {
        summary: `${features} in ${zone}: ${summarizeArray("first column", firstColumn)}`,
        series: [series(`first column of ${features}`, firstColumn, [...ctx.timestamps])],
      };
    },
  },

  // --- Multi-series ------------------------------------------------------------
  {
    name: "sort_series",
    family: "Multi-series",
    blurb: "Stable sort of a reversed slice in either direction.",
    params: [
      selectInput("direction", "Direction", "ascending", ["ascending", "descending"]),
      numberInput("sampleCount", "Slice length", 60, { min: 1 }),
    ],
    run: (ctx) => {
      const count = Math.min(ctx.values.length, integerParam(ctx, "sampleCount", 1));
      const direction = textParam(ctx, "direction");
      const reversedTs = BigInt64Array.from([...ctx.timestamps.slice(0, count)].reverse());
      const reversedValues = Float64Array.from([...ctx.values.slice(0, count)].reverse());
      const sorted = ctx.wasm.sort_series(reversedTs, reversedValues, direction);
      // Independent oracle for the export's documented stable timestamp
      // sort: order the (timestamp, index) pairs in the requested
      // direction (ties keep input order), then map to values. Comparing
      // against the reversed input for "descending" only restated the
      // input; this derives the descending order itself.
      const descending = direction === "descending";
      const order = Array.from(reversedTs.keys()).sort((a, b) => {
        const ta = reversedTs[a] as bigint;
        const tb = reversedTs[b] as bigint;
        const byTimestamp = ta === tb ? 0 : (ta < tb) !== descending ? -1 : 1;
        return byTimestamp !== 0 ? byTimestamp : a - b;
      });
      const expected = order.map((index) => reversedValues[index] as number);
      const matches =
        sorted.length === expected.length &&
        [...sorted].every((value, i) => value === expected[i]);
      return {
        summary: `${direction} sort of the reversed slice matches the expected ${direction} order: ${matches}`,
      };
    },
  },
  {
    name: "deduplicate_series",
    family: "Multi-series",
    blurb: "Collapse a slice with one injected duplicate timestamp under the chosen policy.",
    params: [
      selectInput("policy", "Policy", "mean", ["error", "first", "last", "mean", "sum", "min", "max", "count"]),
      numberInput("sampleCount", "Slice length", 60, { min: 1 }),
    ],
    run: (ctx) => {
      const count = Math.min(ctx.values.length, integerParam(ctx, "sampleCount", 1));
      const policy = textParam(ctx, "policy");
      const ts = ctx.timestamps.slice(0, count);
      const vals = ctx.values.slice(0, count);
      const dupTs = BigInt64Array.from([ts[0] as bigint, ...ts]);
      const dupVals = Float64Array.from([(vals[0] as number) + 2, ...vals]);
      const out = ctx.wasm.deduplicate_series(dupTs, dupVals, policy);
      return {
        summary: `${dupTs.length} inputs -> ${out.length} unique timestamps under "${policy}"; first collapsed value=${formatNumber(out[0] as number)} (inputs ${formatNumber(vals[0] as number)} and ${formatNumber((vals[0] as number) + 2)})`,
      };
    },
  },
  {
    name: "concat_series",
    family: "Multi-series",
    blurb: "Stack a two-part partition back into one flat series.",
    params: [
      numberInput("firstFraction", "First part fraction", 0.5, { min: 0, max: 1, step: 0.05 }),
    ],
    run: (ctx) => {
      const n = ctx.values.length;
      const fraction = numberParam(ctx, "firstFraction");
      // The export rejects zero-length partitions, so a fraction of 0 or
      // 1 (or any fraction below 1/n) can only ever error: validate here
      // and name the input instead of passing an empty part to WASM.
      if (!(fraction > 0 && fraction < 1)) {
        throw new Error(
          `parameter "firstFraction" must be in (0, 1) so both parts are non-empty (got ${fraction})`,
        );
      }
      if (n < 2) {
        throw new Error(
          `concat_series needs at least 2 samples to split into two non-empty parts (got ${n})`,
        );
      }
      const first = Math.floor(n * fraction);
      if (first < 1 || first >= n) {
        throw new Error(
          `parameter "firstFraction" leaves a part empty: floor(${n} × ${fraction}) = ${first}; use a fraction >= 1/${n} and < 1`,
        );
      }
      const second = n - first;
      const out = ctx.wasm.concat_series(ctx.timestamps, ctx.values, [first, second]);
      const matches = [...out].every((v, i) => v === ctx.values[i]);
      return { summary: `concat of parts [${first}, ${second}] reproduces the series: ${matches}` };
    },
  },
  {
    name: "merge_series",
    family: "Multi-series",
    blurb: "Join of two series on timestamps (row-major output), join and missing policy selectable.",
    params: [
      selectInput("joinMode", "Join mode", "inner", ["inner", "outer", "left"]),
      selectInput("missingPolicy", "Missing policy", "drop_row", ["error", "drop_row"]),
    ],
    run: (ctx) => {
      const two = twoSeries(ctx);
      const out = [
        ...ctx.wasm.merge_series(
          two.timestamps,
          two.values,
          two.lengths,
          textParam(ctx, "joinMode"),
          textParam(ctx, "missingPolicy"),
        ),
      ];
      const rows = out.length / 2;
      return {
        summary: `${rows} joined row(s) from ${two.description}; first row = ${formatNumber(out[0] as number)}, ${formatNumber(out[1] as number)}`,
      };
    },
  },
  {
    name: "align_series",
    family: "Multi-series",
    blurb: "Exact-match alignment of two series onto an explicit grid, missing policy selectable.",
    params: [
      selectInput("missingPolicy", "Missing policy", "drop_row", ["error", "drop_row"]),
    ],
    run: (ctx) => {
      const two = twoSeries(ctx);
      const out = [
        ...ctx.wasm.align_series(
          two.timestamps,
          two.values,
          two.lengths,
          two.grid,
          textParam(ctx, "missingPolicy"),
        ),
      ];
      const rows = out.length / 2;
      return {
        summary: `${rows} aligned row(s) on the explicit grid from ${two.description}`,
      };
    },
  },
  {
    name: "align_series_onto_inferred_grid",
    family: "Multi-series",
    blurb: "Alignment onto the pooled inferred lattice, missing policy and zone selectable.",
    params: [
      selectInput("missingPolicy", "Missing policy", "drop_row", ["error", "drop_row"]),
      textInput("zone", "Zone (empty = auto-trial)", ""),
    ],
    run: (ctx) => {
      const two = twoSeries(ctx);
      const { value, zone } = inZone(ctx, (z) =>
        ctx.wasm.align_series_onto_inferred_grid(
          two.timestamps,
          two.values,
          two.lengths,
          z,
          textParam(ctx, "missingPolicy"),
        ),
      );
      return {
        summary: `${value.length / 2} aligned row(s) (zone ${zone}) from ${two.description}`,
      };
    },
  },
];

function fmtRowsCount(n: number): string {
  return n.toLocaleString("en-GB");
}

/**
 * Per-function reuse across showcase re-runs: entry name -> the input
 * values it last ran with and its result. Scoped by the caller (the
 * page keeps one per loaded dataset) so an unchanged function is not
 * re-executed on every keystroke in another card's input.
 */
export type ShowcaseRunCache = Map<
  string,
  { key: string; result: ShowcaseResult }
>;

/**
 * Optional hooks for running the showcase inside the worker runtime:
 * progress after every entry and a cooperative cancellation check
 * before each one (a synchronous WASM runner cannot be interrupted
 * mid-call; the pool terminates a stuck worker instead).
 */
export interface ShowcaseRunHooks {
  onProgress?: (progress: { completed: number; total: number; name: string }) => void;
  shouldCancel?: () => boolean;
}

/**
 * Run every showcase entry, converting throws into error results and
 * timing each runner (success or caught error) so the UI can show how
 * long each function took. `overrides` supplies per-function input
 * values; omitted inputs keep their declared defaults. `cache`, when
 * given, returns the previous result for an entry whose resolved input
 * values did not change (and records the new ones), so editing one
 * function's inputs re-runs only that function. `hooks` reports progress
 * and checks for cancellation between entries.
 */
export function runShowcase(
  ctx: ShowcaseContext,
  overrides: ShowcaseParamOverrides = {},
  cache?: ShowcaseRunCache,
  hooks: ShowcaseRunHooks = {},
): ShowcaseResult[] {
  const results: ShowcaseResult[] = [];
  for (const [index, entry] of SHOWCASE.entries()) {
    if (hooks.shouldCancel?.()) {
      throw new ComputeCancelledError();
    }
    hooks.onProgress?.({ completed: index, total: SHOWCASE.length, name: entry.name });
    const params = resolveShowcaseParams(entry, overrides[entry.name]);
    const paramStates = (entry.params ?? []).map((spec) => ({
      spec,
      value: params[spec.key] as ShowcaseParamValue,
    }));
    const cacheKey = JSON.stringify(
      (entry.params ?? []).map((spec) => params[spec.key]),
    );
    const cached = cache?.get(entry.name);
    if (cached && cached.key === cacheKey) {
      results.push(cached.result);
      hooks.onProgress?.({ completed: index + 1, total: SHOWCASE.length, name: entry.name });
      continue;
    }
    const started = nowMs();
    let result: ShowcaseResult;
    try {
      const output = entry.run({ ...ctx, params });
      result = {
        name: entry.name,
        family: entry.family,
        blurb: entry.blurb,
        status: "ok" as const,
        summary: output.summary,
        code: null,
        details: output.details,
        series: output.series,
        table: output.table,
        durationMs: nowMs() - started,
        params: paramStates,
      };
    } catch (error) {
      const message = errorMessage(error);
      result = {
        name: entry.name,
        family: entry.family,
        blurb: entry.blurb,
        status: "error" as const,
        summary: message,
        code: extractErrorCode(message),
        durationMs: nowMs() - started,
        params: paramStates,
      };
    }
    cache?.set(entry.name, { key: cacheKey, result });
    results.push(result);
    hooks.onProgress?.({ completed: index + 1, total: SHOWCASE.length, name: entry.name });
  }
  return results;
}

/** Build the context the showcase runners execute against. */
export function makeShowcaseContext(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
  units?: string,
): ShowcaseContext {
  const trainCount = forecastTrainCount(clean.values.length);
  return {
    wasm,
    timestamps: clean.timestamps,
    values: clean.values,
    clean,
    period: estimatePeriod(wasm, clean.timestamps, clean.values, trainCount),
    medianGap: medianGapMs([...clean.timestamps]),
    units,
    params: {},
  };
}
