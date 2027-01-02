// Real local executors for the Workflow tab.
//
// Curated semantic nodes run in plain TypeScript; Advanced raw WASM nodes
// call the loaded time-series WASM export by name, converting between the
// canvas' portable payloads and the concrete Rust parameter shapes recorded
// by the ffi catalogue (BigInt64Array for `&[i64]`, Float64Array for
// `&[f64]`, bigint for scalar `i64`, and so on).
//
// A node with no executor still reports a normal `error` state with a
// readable message instead of crashing the canvas.

import type { TimeSeriesWasm } from "../wasm";
import type { NodeExecutor, ExecutorContext } from "./runtime";
import { nodeError, NODE_ERROR, isNodeExecutionError } from "./types";
import type { GraphNode, JsonValue } from "./types";

export interface SampleSeries {
  label?: string;
  timestamps: BigInt64Array | readonly bigint[];
  values: Float64Array | readonly number[];
}

export interface LocalExecutorOptions {
  wasm?: TimeSeriesWasm | null;
  sampleSeries?: SampleSeries | null;
  rawInput?: unknown;
  rawInputs?: Record<string, unknown> | Map<string, unknown> | unknown[];
}

interface SeriesEntry {
  name?: string;
  timestamps_ms: (bigint | number)[];
  values: (number | null)[];
}

/**
 * Upper bounds for user-supplied integer parameters that drive loops.
 * Without a cap a stored value like 1e308 never terminates (`step += 1`
 * stops changing the number past 2^53) and freezes the tab.
 */
export const MAX_DIFFERENCE_ORDER = 100;
export const MAX_FORECAST_HORIZON = 10_000;
// The AR fit solves an `(order + 1)` normal-equation system (cubic in the
// order) and accumulates an order-squared design matrix, so an unbounded
// stored order can freeze or exhaust memory before it ever finishes.
export const MAX_AR_ORDER = 100;
// The order cap alone is not enough: the normal-equation accumulation is
// O(observations * order^2), so a multi-million-point series at order 100
// would still block the tab for minutes. Fit on at most this many of the
// most recent observations (AR coefficients are dominated by recent
// history); the returned model records whether it was truncated.
export const MAX_AR_OBSERVATIONS = 2_000;

function compactType(rustType: string): string {
  return rustType.replace(/\s+/g, "");
}

function numberValue(value: unknown): number {
  if (typeof value === "bigint") {
    return Number(value);
  }
  if (typeof value === "number") {
    return value;
  }
  if (typeof value === "boolean") {
    return value ? 1 : 0;
  }
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) {
    throw new Error(`expected a finite number, got ${String(value)}`);
  }
  return parsed;
}

function paramNumber(
  params: Record<string, JsonValue>,
  name: string,
  fallback?: number,
): number {
  const value = params[name];
  if (value === undefined || value === null) {
    if (fallback !== undefined) {
      return fallback;
    }
    throw new Error(`parameter ${name} is required`);
  }
  return numberValue(value);
}

function seriesEntries(value: unknown): SeriesEntry[] {
  if (value === null || typeof value !== "object") {
    throw new Error("expected a TimeSeriesSet or Dataset payload");
  }
  const record = value as { series?: unknown };
  if (!Array.isArray(record.series)) {
    throw new Error("expected a series array");
  }
  return record.series.map((raw) => {
    const entry = raw as Partial<SeriesEntry>;
    if (!Array.isArray(entry.timestamps_ms) || !Array.isArray(entry.values)) {
      throw new Error("series needs timestamps_ms and values arrays");
    }
    if (entry.timestamps_ms.length !== entry.values.length) {
      throw new Error(
        `series${entry.name ? ` "${entry.name}"` : ""} has ${entry.timestamps_ms.length} timestamps but ${entry.values.length} values; timestamps and values must have equal length`,
      );
    }
    return {
      ...(entry.name !== undefined ? { name: entry.name } : {}),
      timestamps_ms: entry.timestamps_ms,
      values: entry.values,
    };
  });
}

function seriesSet(entries: SeriesEntry[]): unknown {
  return { kind: "TimeSeriesSet", series: entries };
}

function finiteValues(entry: SeriesEntry): number[] {
  return entry.values.map((value) => (value === null ? Number.NaN : value));
}

function differenceSeries(entries: SeriesEntry[], order: number): SeriesEntry[] {
  const boundedOrder = Math.min(
    MAX_DIFFERENCE_ORDER,
    Math.max(0, Math.trunc(order)),
  );
  return entries.map((entry) => {
    let points = entry.timestamps_ms.map((time, index) => ({
      time,
      value: entry.values[index] === null ? null : Number(entry.values[index]),
    }));
    for (let step = 0; step < boundedOrder && points.length > 0; step += 1) {
      points = points.slice(1).map((point, index) => ({
        time: point.time,
        value:
          point.value === null || points[index].value === null
            ? null
            : point.value - (points[index].value as number),
      }));
    }
    return {
      ...(entry.name !== undefined ? { name: entry.name } : {}),
      timestamps_ms: points.map((point) => point.time),
      values: points.map((point) => point.value),
    };
  });
}

function rollingMeanSeries(
  entries: SeriesEntry[],
  windowMs: number,
  minPeriods: number,
): SeriesEntry[] {
  return entries.map((entry) => {
    const timestamps: (bigint | number)[] = [];
    const values: number[] = [];
    let start = 0;
    let sum = 0;
    let count = 0;
    for (let end = 0; end < entry.timestamps_ms.length; end += 1) {
      const time = Number(entry.timestamps_ms[end]);
      const value = entry.values[end];
      if (value !== null && Number.isFinite(value)) {
        sum += value;
        count += 1;
      }
      while (
        start <= end &&
        Number(entry.timestamps_ms[start]) <= time - windowMs
      ) {
        const dropped = entry.values[start];
        if (dropped !== null && Number.isFinite(dropped)) {
          sum -= dropped;
          count -= 1;
        }
        start += 1;
      }
      if (count >= minPeriods) {
        timestamps.push(entry.timestamps_ms[end]);
        values.push(sum / count);
      }
    }
    return {
      ...(entry.name !== undefined ? { name: entry.name } : {}),
      timestamps_ms: timestamps,
      values,
    };
  });
}

function tsNum(t: bigint | number): number {
  return typeof t === "bigint" ? Number(t) : Number(t);
}
function tsKey(t: bigint | number): string {
  return typeof t === "bigint" ? `bi:${t.toString()}` : `n:${String(t)}`;
}
function cmpTs(a: bigint | number, b: bigint | number): number {
  if (typeof a === "bigint" && typeof b === "bigint") return a < b ? -1 : a > b ? 1 : 0;
  const na = tsNum(a); const nb = tsNum(b);
  return na < nb ? -1 : na > nb ? 1 : 0;
}
function mergeMeta(entry: SeriesEntry): Record<string, unknown> {
  const m = (entry as any).metadata;
  return m && typeof m === "object" ? (m as Record<string, unknown>) : {};
}
function normalizeFreq(v: unknown): string | null {
  if (v === null || v === undefined) return null;
  return String(v);
}
function validateMergeCompatibility(entries: SeriesEntry[], params: Record<string, JsonValue>): void {
  const freqs = new Set<string>();
  const units = new Set<string>();
  const tzs = new Set<string>();
  for (const e of entries) {
    const meta = mergeMeta(e);
    const f = normalizeFreq((meta as any).frequency ?? (meta as any).freq ?? null);
    const u = (meta as any).unit ?? null;
    const tz = (meta as any).timezone ?? null;
    if (f !== null) freqs.add(f);
    if (u !== null) units.add(String(u));
    if (tz !== null) tzs.add(String(tz));
  }
  const fill = String(params.fill ?? "none");
  const explicitResample = fill === "resample" || (params.resampleFrequency !== null && params.resampleFrequency !== undefined);
  const unitMismatch = String(params.unitMismatch ?? "error");
  const timezoneMismatch = String(params.timezoneMismatch ?? "error");
  if (freqs.size > 1 && !explicitResample) {
    throw nodeError("FREQUENCY_MISMATCH" as any, `FREQUENCY_MISMATCH: mismatched frequencies: ${[...freqs].join(", ")}`);
  }
  if (units.size > 1 && unitMismatch === "error") {
    throw nodeError("UNIT_MISMATCH" as any, `UNIT_MISMATCH: mismatched units: ${[...units].join(", ")}`);
  }
  if (tzs.size > 1 && timezoneMismatch === "error") {
    throw nodeError("TIMEZONE_MISMATCH" as any, `TIMEZONE_MISMATCH: mismatched timezones: ${[...tzs].join(", ")}`);
  }
}
function fillAligned(values: (number | null)[], fill: string): (number | null)[] {
  const out = values.slice();
  const n = out.length;
  const isMissing = (v: number | null | undefined) => v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v));
  if (fill === "none" || !fill) return out;
  if (fill === "ffill") {
    let last: number | null = null;
    for (let i = 0; i < n; i++) {
      if (!isMissing(out[i])) { last = out[i] as number; }
      else if (last !== null) out[i] = last;
    }
    return out;
  }
  if (fill === "bfill") {
    let next: number | null = null;
    for (let i = n - 1; i >= 0; i--) {
      if (!isMissing(out[i])) { next = out[i] as number; }
      else if (next !== null) out[i] = next;
    }
    return out;
  }
  if (fill === "linear") {
    let i = 0;
    while (i < n) {
      if (!isMissing(out[i])) { i++; continue; }
      let j = i; while (j < n && isMissing(out[j])) j++;
      const prev = i - 1;
      const next = j;
      if (prev >= 0 && next < n) {
        const v0 = out[prev] as number; const v1 = out[next] as number;
        const span = next - prev;
        for (let k = i; k < next; k++) {
          const t = (k - prev) / span;
          out[k] = v0 + (v1 - v0) * t;
        }
      }
      i = j;
    }
    return out;
  }
  if (fill === "nearest") {
    const idxs: number[] = [];
    for (let i = 0; i < n; i++) if (!isMissing(out[i])) idxs.push(i);
    if (idxs.length === 0) return out;
    let p = 0;
    for (let i = 0; i < n; i++) {
      if (!isMissing(out[i])) continue;
      while (p + 1 < idxs.length && Math.abs(idxs[p + 1] - i) <= Math.abs(i - idxs[p])) p++;
      out[i] = out[idxs[p]] as number;
    }
    return out;
  }
  // asof/extrapolate/resample: best-effort passthrough in local executor.
  return out;
}

function sortSeries(entries: SeriesEntry[], descending: boolean): SeriesEntry[] {
  const order = descending ? -1 : 1;
  return entries.map((entry) => {
    const pairs = entry.timestamps_ms.map((time, index) => [
      time,
      entry.values[index],
    ] as const);
    const sorted = [...pairs].sort((left, right) => {
      const a = Number(left[0]);
      const b = Number(right[0]);
      return order * (a < b ? -1 : a > b ? 1 : 0);
    });
    return {
      ...(entry.name !== undefined ? { name: entry.name } : {}),
      timestamps_ms: sorted.map((pair) => pair[0]),
      values: sorted.map((pair) => pair[1]),
    };
  });
}

/** Small dense linear solve (partial pivoting) for the AR normal equations. */
function solve(matrix: number[][], vector: number[]): number[] {
  const size = vector.length;
  const a = matrix.map((row) => [...row]);
  const b = [...vector];
  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(a[row][column]) > Math.abs(a[pivot][column])) {
        pivot = row;
      }
    }
    if (Math.abs(a[pivot][column]) < 1e-12) {
      throw new Error("AR design matrix is singular");
    }
    [a[column], a[pivot]] = [a[pivot], a[column]];
    [b[column], b[pivot]] = [b[pivot], b[column]];
    for (let row = column + 1; row < size; row += 1) {
      const factor = a[row][column] / a[column][column];
      for (let k = column; k < size; k += 1) {
        a[row][k] -= factor * a[column][k];
      }
      b[row] -= factor * b[column];
    }
  }
  const solution = new Array<number>(size).fill(0);
  for (let row = size - 1; row >= 0; row -= 1) {
    let sum = b[row];
    for (let column = row + 1; column < size; column += 1) {
      sum -= a[row][column] * solution[column];
    }
    solution[row] = sum / a[row][row];
  }
  return solution;
}

interface ArModel {
  kind: "ARModel";
  order: number;
  intercept: number;
  coefficients: number[];
  sigma2: number;
  fitted: number[];
  actual: number[];
  /** Observations actually used by the normal equations. */
  observations: number;
  /** True when older observations were dropped to keep the fit bounded. */
  truncated: boolean;
}

function fitAr(values: number[], order: number): ArModel {
  if (order < 1) {
    throw new Error("AR order must be >= 1");
  }
  if (order > MAX_AR_ORDER) {
    throw new Error(`AR order must be <= ${MAX_AR_ORDER}`);
  }
  if (values.length <= order) {
    throw new Error(
      `need more than ${order} observations to fit an AR(${order}) model`,
    );
  }
  const truncated = values.length > MAX_AR_OBSERVATIONS;
  const training = truncated ? values.slice(-MAX_AR_OBSERVATIONS) : values;
  const rows: number[][] = [];
  const targets: number[] = [];
  for (let index = order; index < training.length; index += 1) {
    rows.push([1, ...training.slice(index - order, index)]);
    targets.push(training[index]);
  }
  const width = order + 1;
  const xtx = Array.from({ length: width }, () =>
    new Array<number>(width).fill(0),
  );
  const xty = new Array<number>(width).fill(0);
  rows.forEach((row, rowIndex) => {
    for (let i = 0; i < width; i += 1) {
      xty[i] += row[i] * targets[rowIndex];
      for (let j = 0; j < width; j += 1) {
        xtx[i][j] += row[i] * row[j];
      }
    }
  });
  const coefficients = solve(xtx, xty);
  const intercept = coefficients[0];
  const ar = coefficients.slice(1);
  const fitted = rows.map(
    (row) => row[0] * intercept + row.slice(1).reduce((sum, value, i) => sum + value * ar[i], 0),
  );
  const residuals = fitted.map((value, index) => targets[index] - value);
  const sigma2 =
    residuals.reduce((sum, value) => sum + value * value, 0) /
    Math.max(1, residuals.length - width);
  return {
    kind: "ARModel",
    order,
    intercept,
    coefficients: ar,
    sigma2,
    fitted,
    actual: targets,
    observations: training.length,
    truncated,
  };
}

function asArModel(value: unknown, order: number, values: number[]): ArModel {
  if (value && typeof value === "object" && (value as ArModel).kind === "ARModel") {
    return value as ArModel;
  }
  return fitAr(values, order);
}

function errorMetrics(actual: number[], predicted: number[]) {
  const pairs = actual
    .map((value, index) => [value, predicted[index]] as const)
    .filter(([a, p]) => Number.isFinite(a) && Number.isFinite(p));
  if (pairs.length === 0) {
    return { mae: 0, rmse: 0, mape: 0 };
  }
  const mae =
    pairs.reduce((sum, [a, p]) => sum + Math.abs(a - p), 0) / pairs.length;
  const rmse = Math.sqrt(
    pairs.reduce((sum, [a, p]) => sum + (a - p) ** 2, 0) / pairs.length,
  );
  const mape =
    (100 *
      pairs.reduce(
        (sum, [a, p]) => sum + (a === 0 ? 0 : Math.abs((a - p) / a)),
        0,
      )) /
    pairs.length;
  return { mae, rmse, mape };
}

function longTable(entries: SeriesEntry[]): unknown {
  const timestamps: unknown[] = [];
  const seriesIds: unknown[] = [];
  const values: unknown[] = [];
  entries.forEach((entry, seriesIndex) => {
    const sid = entry.name ?? `series-${seriesIndex}`;
    entry.timestamps_ms.forEach((time, index) => {
      timestamps.push(typeof time === "bigint" ? Number(time) : time);
      seriesIds.push(sid);
      values.push(entry.values[index] ?? null);
    });
  });
  return {
    kind: "Table",
    row_count: values.length,
    columns: [
      { name: "timestamp", type: "Int64", values: timestamps },
      { name: "series_id", type: "Utf8", values: seriesIds },
      { name: "value", type: "Float64", values },
    ],
    metadata: {},
  };
}

function tableRows(value: unknown): Record<string, unknown>[] {
  if (!value || typeof value !== "object") {
    throw new Error("expected a Table payload");
  }
  const record = value as {
    columns?: unknown;
    rows?: unknown;
    series?: unknown;
  };
  if (Array.isArray(record.rows)) {
    return record.rows as Record<string, unknown>[];
  }
  if (Array.isArray(record.columns)) {
    // Raw WASM Table outputs are column-oriented: `{ columns: [{ name, values }] }`.
    // Transpose them into row objects instead of rejecting a valid Table.
    const columns = record.columns as { name?: string; values?: unknown[] }[];
    const length = columns.reduce(
      (longest, column) => Math.max(longest, column.values?.length ?? 0),
      0,
    );
    return Array.from({ length }, (_, index) => {
      const row: Record<string, unknown> = {};
      columns.forEach((column, columnIndex) => {
        row[column.name ?? `column_${columnIndex}`] = column.values?.[index] ?? null;
      });
      return row;
    });
  }
  if (Array.isArray(record.series)) {
    return seriesEntries(value).flatMap((entry, seriesIndex) =>
      entry.timestamps_ms.map((time, index) => ({
        timestamp: Number(time),
        series_id: entry.name ?? `series-${seriesIndex}`,
        value: entry.values[index],
      })),
    );
  }
  throw new Error("expected a Table payload");
}

function metricsValues(value: unknown): Record<string, number> {
  if (value && typeof value === "object" && "values" in value) {
    return (value as { values: Record<string, number> }).values;
  }
  if (value && typeof value === "object") {
    return value as Record<string, number>;
  }
  return {};
}

function sampleEntry(sample: SampleSeries): SeriesEntry {
  return {
    ...(sample.label !== undefined ? { name: sample.label } : {}),
    timestamps_ms: [...sample.timestamps],
    values: [...sample.values],
  };
}

// ---------------------------------------------------------------------------
// Raw WASM argument conversion
// ---------------------------------------------------------------------------

function extractTimestamps(value: unknown): BigInt64Array {
  if (value instanceof BigInt64Array) {
    return value;
  }
  if (Array.isArray(value)) {
    return BigInt64Array.from(value.map((entry) => coerceI64Value(entry)));
  }
  if (value && typeof value === "object" && Array.isArray((value as { series?: unknown }).series)) {
    const entries = seriesEntries(value);
    const timestamps = entries[0]?.timestamps_ms ?? [];
    return BigInt64Array.from(timestamps.map((time) => coerceI64Value(time)));
  }
  if (typeof value === "bigint") {
    return BigInt64Array.from([value]);
  }
  if (typeof value === "number") {
    return BigInt64Array.from([BigInt(Math.trunc(value))]);
  }
  throw nodeError("NODE_FAILED", "expected an i64/timestamp array or time-series payload");
}

function extractValues(value: unknown): Float64Array {
  if (value instanceof Float64Array) {
    return value;
  }
  if (Array.isArray(value) && value.every((entry) => typeof entry === "number")) {
    return Float64Array.from(value as number[]);
  }
  if (value && typeof value === "object" && Array.isArray((value as { series?: unknown }).series)) {
    const entries = seriesEntries(value);
    return Float64Array.from(
      finiteValues(entries[0] ?? { timestamps_ms: [], values: [] }),
    );
  }
  if (typeof value === "number") {
    return Float64Array.from([value]);
  }
  throw new Error("expected a time-series values payload");
}

/**
 * Flatten any payload that is representational-widening compatible with a
 * Table input. TimeSeriesSet/Dataset payloads carry their rows as `series`,
 * not `columns`/`rows`; treating them as an empty table would silently call
 * the WASM export with no data.
 */
function tableValues(value: unknown): unknown[] {
  if (!value || typeof value !== "object") {
    throw new Error("expected a Table-compatible payload");
  }
  const record = value as {
    columns?: unknown;
    rows?: unknown;
    series?: unknown;
  };
  if (Array.isArray(record.columns)) {
    return (record.columns as { values?: unknown[] }[]).flatMap(
      (column) => column.values ?? [],
    );
  }
  if (Array.isArray(record.rows)) {
    return (record.rows as Record<string, unknown>[]).flatMap((row) =>
      Object.values(row),
    );
  }
  if (Array.isArray(record.series)) {
    return seriesEntries(value).flatMap((entry) => entry.values);
  }
  throw new Error(
    "expected a Table, TimeSeriesSet or Dataset payload with columns, rows or series",
  );
}

function extractU32(value: unknown): Uint32Array {
  if (value instanceof Uint32Array) {
    return value;
  }
  if (Array.isArray(value)) {
    return Uint32Array.from(value.map((entry) => coerceU32Value(entry)));
  }
  if (value && typeof value === "object") {
    return Uint32Array.from(
      tableValues(value).map((entry) => coerceU32Value(entry)),
    );
  }
  throw new Error("expected a Table payload of u32 values");
}

function extractBooleans(value: unknown): boolean[] {
  if (Array.isArray(value)) {
    return value.map((entry) => Boolean(entry));
  }
  if (value && typeof value === "object") {
    return tableValues(value).map((entry) => Boolean(entry));
  }
  throw new Error("expected a Table payload of booleans");
}

function coerceF64Value(v: unknown): number {
  if (v === null || v === undefined) return Number.NaN;
  if (typeof v === "bigint") return Number(v);
  if (typeof v === "number") return v; // preserve NaN/Infinity to avoid alignment loss
  if (typeof v === "boolean") return v ? 1 : 0;
  const n = Number(v);
  return Number.isFinite(n) ? n : Number.NaN;
}

function coerceI64Value(v: unknown): bigint {
  if (v === null || v === undefined) {
    throw new Error(`expected an integer value, got ${String(v)}`);
  }
  if (typeof v === "bigint") return v;
  if (typeof v === "number" && Number.isFinite(v)) return BigInt(Math.trunc(v));
  if (typeof v === "string" && /^-?\d+$/.test(v.trim())) return BigInt(v.trim());
  if (typeof v === "boolean") return BigInt(v ? 1 : 0);
  const n = Number(v);
  if (Number.isFinite(n)) return BigInt(Math.trunc(n));
  throw new Error(`expected an integer value, got ${String(v)}`);
}

function coerceU32Value(v: unknown): number {
  if (v === null || v === undefined) {
    throw new Error(`expected an unsigned integer value, got ${String(v)}`);
  }
  const n = numberValue(v);
  const t = Math.trunc(n);
  if (!Number.isFinite(t) || t < 0 || t > 0xffffffff) {
    throw new Error(`expected an unsigned integer value, got ${String(v)}`);
  }
  return t;
}

function selectArrayColumn(value: unknown, column: string, rustTypeCompact: string, explicit = false): unknown {
  if (value === null || value === undefined) return value;
  if (Array.isArray(value) || value instanceof Float64Array || value instanceof BigInt64Array || value instanceof Uint32Array || value instanceof Int32Array || value instanceof Uint8Array) return value;
  if (!column || typeof value !== "object") return value;
  const rec = value as Record<string, unknown>;
  const colLower = String(column ?? "").toLowerCase();
  const isTimeCol = colLower === "time" || colLower === "timestamp" || colLower === "timestamps_ms" || colLower === "timestamp_ms" || colLower === "ts" || colLower === "date";
  // Table payload
  if (Array.isArray(rec.columns)) {
    const cols = rec.columns as { name?: string; values?: unknown[] }[];
    const exact = cols.find((c) => c.name === column);
    const caseMatch = !exact ? cols.find((c) => String(c.name ?? "").toLowerCase() === colLower) : undefined;
    const timeCol = cols.find((c) => ["time","timestamp","timestamps_ms","timestamp_ms","ts","date"].includes(String(c.name ?? "").toLowerCase()));
    const valueCol = cols.find((c) => String(c.name ?? "").toLowerCase() === "value");
    const firstNonTime = cols.find((c) => !["time","timestamp","timestamps_ms","timestamp_ms","ts","date"].includes(String(c.name ?? "").toLowerCase()));
    if (!exact && !caseMatch && column && explicit) {
      const isSemantic = isTimeCol || colLower === 'value' || colLower === 'values';
      if (!isSemantic) {
        const available = cols.map((c) => String(c?.name ?? "")).filter(Boolean);
        throw nodeError("NODE_FAILED", `Column "${column}" not found in table payload (available: ${available.join(", ") || "<none>"})`);
      }
    }
    // Only fall back to a time column when the selector is explicitly a time selector.
    const col = exact ?? caseMatch ?? (isTimeCol ? (timeCol ?? cols[0]) : (valueCol ?? firstNonTime ?? cols[0]));
    if (col && Array.isArray(col.values)) {
      // Preserve element positions (no dropping) to avoid alignment loss.
      if (rustTypeCompact === "&[i64]" || rustTypeCompact === "Vec<i64]") return BigInt64Array.from(col.values.map((v) => coerceI64Value(v)));
      if (rustTypeCompact === "&[f64]" || rustTypeCompact === "Vec<f64]") return Float64Array.from(col.values.map((v) => coerceF64Value(v)));
      if (rustTypeCompact === "&[u32]" || rustTypeCompact === "Vec<u32]") return Uint32Array.from(col.values.map((v) => coerceU32Value(v)));
      if (rustTypeCompact === "&[bool]" || rustTypeCompact === "Vec<bool>") return col.values.map((v) => Boolean(v));
      return col.values;
    }
  }
  if (Array.isArray(rec.rows)) {
    const rows = rec.rows as Record<string, unknown>[];
    const vals = rows.map((r) => r?.[column]);
    if (vals.some((v) => v !== undefined)) {
      if (rustTypeCompact === "&[i64]" || rustTypeCompact === "Vec<i64]") return BigInt64Array.from(vals.map((v) => coerceI64Value(v)));
      if (rustTypeCompact === "&[f64]" || rustTypeCompact === "Vec<f64]") return Float64Array.from(vals.map((v) => coerceF64Value(v)));
      if (rustTypeCompact === "&[u32]" || rustTypeCompact === "Vec<u32]") return Uint32Array.from(vals.map((v) => coerceU32Value(v)));
      if (rustTypeCompact === "&[bool]" || rustTypeCompact === "Vec<bool]") return vals.map((v) => Boolean(v));
      return vals;
    }
    const caseKey = rows.length && rows[0] && typeof rows[0] === "object"
      ? Object.keys(rows[0] as Record<string, unknown>).find((k) => k.toLowerCase() === colLower)
      : undefined;
    if (caseKey) {
      const vals2 = rows.map((r) => (r as Record<string, unknown> | undefined)?.[caseKey]);
      if (vals2.some((v) => v !== undefined)) {
        if (rustTypeCompact === "&[i64]" || rustTypeCompact === "Vec<i64]") return BigInt64Array.from(vals2.map((v) => coerceI64Value(v)));
        if (rustTypeCompact === "&[f64]" || rustTypeCompact === "Vec<f64]") return Float64Array.from(vals2.map((v) => coerceF64Value(v)));
        if (rustTypeCompact === "&[u32]" || rustTypeCompact === "Vec<u32]") return Uint32Array.from(vals2.map((v) => coerceU32Value(v)));
        if (rustTypeCompact === "&[bool]" || rustTypeCompact === "Vec<bool]") return vals2.map((v) => Boolean(v));
        return vals2;
      }
    }
    if (column && explicit) {
      const isSemantic = isTimeCol || colLower === 'value' || colLower === 'values';
      if (!isSemantic) {
        const available = rows.length && rows[0] && typeof rows[0] === "object" ? Object.keys(rows[0] as Record<string, unknown>) : [];
        throw nodeError("NODE_FAILED", `Column "${column}" not found in table rows (available: ${available.join(", ") || "<none>"})`);
      }
    }
  }
  // TimeSeriesSet / Dataset
  if (Array.isArray(rec.series)) {
    const entries = seriesEntries(value);
    if (isTimeCol) {
      const ts = entries[0]?.timestamps_ms ?? [];
      if (rustTypeCompact === "&[i64]" || rustTypeCompact === "Vec<i64]") return BigInt64Array.from(ts.map((t) => BigInt(t as any)));
      // sometimes timestamps requested as f64
      return Float64Array.from(ts.map((t) => Number(t)));
    }
    // named series / source column
    const match = entries.find((e) => e.name === column || (e as any)?.metadata?.source_column === column);
    if (column && explicit && !match) {
      const anyMatch = entries.some((e) => {
        const df = (e as any)?.date_features;
        if (df && Object.prototype.hasOwnProperty.call(df, column)) return true;
        if (df && Object.keys(df).some((k) => k.toLowerCase() === colLower)) return true;
        return false;
      });
      if (!anyMatch) {
        const isSemanticValue = (colLower === 'value' || colLower === 'values');
        if (!isSemanticValue) {
          const available = entries.map((e) => e.name).filter((v): v is string => typeof v === "string");
          throw nodeError("NODE_FAILED", `Column/series "${column}" not found in TimeSeriesSet payload (available series: ${available.join(", ") || "<none>"})`);
        }
      }
    }
    const target = match ?? (column && explicit && !match
      ? entries.find((e) => {
          const df = (e as any)?.date_features;
          if (!df) return false;
          return Object.prototype.hasOwnProperty.call(df, column) || Object.keys(df).some((k) => k.toLowerCase() === colLower);
        }) ?? entries[0]
      : entries[0]);
    if (target) {
      // if asking for a date_feature column
      const df = (target as any).date_features;
      if (df && Object.prototype.hasOwnProperty.call(df, column)) {
        const arr = df[column] as unknown[];
        if (rustTypeCompact === "&[f64]" || rustTypeCompact === "Vec<f64]") return Float64Array.from(arr.map((v) => coerceF64Value(v)));
        if (rustTypeCompact === "&[i64]" || rustTypeCompact === "Vec<i64]") return BigInt64Array.from(arr.map((v) => coerceI64Value(v)));
        if (rustTypeCompact === "&[u32]" || rustTypeCompact === "Vec<u32]") return Uint32Array.from(arr.map((v) => coerceU32Value(v)));
        if (rustTypeCompact === "&[bool]" || rustTypeCompact === "Vec<bool]") return arr.map((v) => Boolean(v));
        return arr;
      }
      if (df) {
        const dfKey = Object.keys(df).find((k) => k.toLowerCase() === colLower);
        if (dfKey) {
          const arr = df[dfKey] as unknown[];
          if (rustTypeCompact === "&[f64]" || rustTypeCompact === "Vec<f64]") return Float64Array.from(arr.map((v) => coerceF64Value(v)));
          if (rustTypeCompact === "&[i64]" || rustTypeCompact === "Vec<i64]") return BigInt64Array.from(arr.map((v) => coerceI64Value(v)));
          if (rustTypeCompact === "&[u32]" || rustTypeCompact === "Vec<u32]") return Uint32Array.from(arr.map((v) => coerceU32Value(v)));
          if (rustTypeCompact === "&[bool]" || rustTypeCompact === "Vec<bool]") return arr.map((v) => Boolean(v));
          return arr;
        }
      }
      // default: use values (not timestamps) for non-time selectors to avoid misrouting i64 exports.
      if (rustTypeCompact === "&[f64]" || rustTypeCompact === "Vec<f64]") return Float64Array.from(finiteValues(target));
      if (rustTypeCompact === "&[i64]" || rustTypeCompact === "Vec<i64]") return BigInt64Array.from((target.values ?? []).map((v) => coerceI64Value(v)));
      if (rustTypeCompact === "&[u32]" || rustTypeCompact === "Vec<u32]") return Uint32Array.from((target.values ?? []).map((v) => coerceU32Value(v)));
      if (rustTypeCompact === "&[bool]" || rustTypeCompact === "Vec<bool]") return (target.values ?? []).map((v) => Boolean(v));
    }
  }
  return value;
}

function formatRawValue(value: unknown): unknown {
  if (value === null || value === undefined) {
    return value;
  }
  if (typeof value === "object" && !(value instanceof Uint8Array)) {
    return JSON.stringify(value);
  }
  return value;
}

function isNumericArrayLike(value: unknown): value is ArrayLike<unknown> {
  return (
    value instanceof BigInt64Array ||
    value instanceof Float64Array ||
    value instanceof Uint32Array ||
    value instanceof Int32Array ||
    value instanceof Uint8Array ||
    (Array.isArray(value) && !value.some((v) => v !== null && typeof v === "object" && !Array.isArray(v)))
  );
}

function extractI64Values(value: unknown): BigInt64Array {
  if (value instanceof BigInt64Array) return value;
  if (Array.isArray(value)) return BigInt64Array.from(value.map((entry) => coerceI64Value(entry)));
  if (value && typeof value === "object" && Array.isArray((value as { series?: unknown }).series)) {
    const entries = seriesEntries(value);
    const vals = entries[0]?.values ?? [];
    return BigInt64Array.from(vals.map((entry) => coerceI64Value(entry)));
  }
  throw nodeError("NODE_FAILED", "expected an i64 array or time-series payload");
}

export function rawArgument(
  rustType: string,
  value: unknown,
  portName: string,
  optional: boolean,
): unknown {
  if (value === undefined || value === null) {
    if (optional) {
      return undefined;
    }
    throw nodeError("NODE_FAILED", `missing required raw WASM argument "${portName}"`);
  }
  const isTimeName = /^(time|timestamp|timestamps_ms|timestamp_ms|ts|date)$/i.test(String(portName ?? ""));
  switch (compactType(rustType)) {
    case "&[i64]":
    case "Vec<i64>":
      // If selection already produced an array/typed array, coerce elements directly.
      // Avoid re-interpreting as "timestamps" (non-time i64 args exist).
      if (value instanceof BigInt64Array) return value;
      if (isNumericArrayLike(value)) return BigInt64Array.from(Array.from(value as ArrayLike<unknown>).map((entry) => coerceI64Value(entry)));
      if (isTimeName) return extractTimestamps(value);
      // Non-time i64 with unselected TimeSeriesSet payload: prefer values.
      return extractI64Values(value);
    case "&[f64]":
    case "Vec<f64>":
      if (value instanceof Float64Array) return value;
      if (isNumericArrayLike(value)) return Float64Array.from(Array.from(value as ArrayLike<unknown>).map((entry) => coerceF64Value(entry)));
      return extractValues(value);
    case "&[u32]":
    case "Vec<u32>":
      if (value instanceof Uint32Array) return value;
      if (isNumericArrayLike(value)) return Uint32Array.from(Array.from(value as ArrayLike<unknown>).map((entry) => coerceU32Value(entry)));
      return extractU32(value);
    case "&[bool]":
    case "Vec<bool>":
      if (Array.isArray(value)) return value.map((entry) => Boolean(entry));
      if (isNumericArrayLike(value)) return Array.from(value as ArrayLike<unknown>).map((entry) => Boolean(entry));
      return extractBooleans(value);
    case "&str":
    case "String":
      return String(formatRawValue(value));
    case "bool":
      return Boolean(value);
    case "i32":
    case "u32":
    case "usize": {
      const n = numberValue(value);
      if (!Number.isFinite(n)) throw nodeError("NODE_FAILED", `${portName} must be a number`);
      const t = Math.trunc(n);
      if (rustType === "u32" || rustType === "usize") {
        if (t < 0 || t > 0xffffffff) throw nodeError("NODE_FAILED", `${portName} must be an unsigned 32-bit integer`);
      }
      return t;
    }
    case "i64":
    case "u64":
      if (typeof value === "bigint") return value;
      {
        const n = numberValue(value);
        if (!Number.isFinite(n)) throw nodeError("NODE_FAILED", `${portName} must be a number`);
        return BigInt(Math.trunc(n));
      }
    case "f64":
      return numberValue(value);
    case "JsValue":
      return value;
    default:
      return value;
  }
}

function jsonSafe(value: unknown, seen: WeakSet<object> = new WeakSet()): unknown {
  if (typeof value === "bigint") {
    const n = Number(value);
    return Number.isSafeInteger(n) ? n : value.toString();
  }
  if (value instanceof BigInt64Array) {
    return Array.from(value, (v) => {
      const n = Number(v);
      return Number.isSafeInteger(n) ? n : v.toString();
    });
  }
  if (value instanceof Float64Array) return Array.from(value, (v) => (Number.isFinite(v) ? v : null));
  if (value instanceof Uint32Array) return Array.from(value);
  if (value instanceof Int32Array) return Array.from(value);
  if (value instanceof Uint8Array) return Array.from(value);
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (value === null || typeof value !== "object") return value;
  if (seen.has(value as object)) return "[Circular]";
  seen.add(value as object);
  try {
    if (Array.isArray(value)) return value.map((entry) => jsonSafe(entry, seen));
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) out[k] = jsonSafe(v, seen);
    return out;
  } finally {
    seen.delete(value as object);
  }
}

/** Wrap a raw WASM return value into the declared output port payload. */
export function rawOutput(
  portType: string,
  returnType: string | null,
  result: unknown,
): Record<string, unknown> {
  if (returnType === null) {
    return {};
  }
  if (result instanceof Float64Array || result instanceof BigInt64Array) {
    const numbers: unknown[] = Array.from({ length: result.length }, (_, i) => jsonSafe(result[i]));
    if (portType === "TimeSeriesSet") {
      // A TimeSeriesSet needs one timestamp per value. A Vec<i64> return is
      // the timestamp vector; a value-only Vec<f64> return has no times of
      // its own, so synthesize an index per sample instead of emitting a
      // mismatched (empty timestamps, N values) series.
      // Never duplicate the same i64 payload as both timestamps and values.
      const timestamps =
        result instanceof BigInt64Array
          ? numbers.slice()
          : Array.from({ length: result.length }, (_value, index) => index);
      const values =
        result instanceof BigInt64Array
          ? Array.from({ length: result.length }, (_value, index) => index)
          : numbers;
      return {
        output: {
          kind: "TimeSeriesSet",
          series: [{ timestamps_ms: timestamps, values }],
        },
      };
    }
    if (portType === "Table") {
      return {
        output: {
          kind: "Table",
          row_count: numbers.length,
          columns: [
            {
              name: "value",
              type: result instanceof BigInt64Array ? "Int64" : "Float64",
              values: numbers,
            },
          ],
          metadata: {},
        },
      };
    }
    return { output: numbers };
  }
  if (Array.isArray(result)) {
    const values = (result as unknown[]).map((v) => jsonSafe(v));
    if (portType === "TimeSeriesSet") {
      return {
        output: {
          kind: "TimeSeriesSet",
          series: [
            {
              timestamps_ms: values.map((_value, index) => index),
              values,
            },
          ],
        },
      };
    }
    if (portType === "Table") {
      return {
        output: {
          kind: "Table",
          row_count: values.length,
          columns: [{ name: "value", type: "Any", values }],
          metadata: {},
        },
      };
    }
    return { output: values };
  }
  if (portType === "TimeSeriesSet" && result && typeof result === "object") {
    return { output: jsonSafe(result) as Record<string, unknown> };
  }
  return { output: jsonSafe(result) };
}


function asNumberArray(values: unknown[]): number[] {
  return values.map((v) => (v === null || v === undefined ? Number.NaN : Number(v)));
}


function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return Number.NaN;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  const next = sorted[base + 1];
  return next === undefined ? sorted[base] : sorted[base] + rest * (next - sorted[base]);
}

function computeStat(values: number[], stat: string, quantiles: number[]): { stat: string; value: number | null }[] {
  const finite = values.filter((v) => Number.isFinite(v));
  const missing = values.length - finite.length;
  const sorted = [...finite].sort((a, b) => a - b);
  const sum = finite.reduce((a, b) => a + b, 0);
  const mean = finite.length ? sum / finite.length : Number.NaN;
  const variance = finite.length ? finite.reduce((a, b) => a + (b - mean) ** 2, 0) / finite.length : Number.NaN;
  const std = Math.sqrt(variance);
  switch (stat) {
    case "mean": return [{ stat: "mean", value: finite.length ? mean : null }];
    case "median": return [{ stat: "median", value: finite.length ? quantile(sorted, 0.5) : null }];
    case "std": return [{ stat: "std", value: finite.length ? std : null }];
    case "min": return [{ stat: "min", value: finite.length ? sorted[0] : null }];
    case "max": return [{ stat: "max", value: finite.length ? sorted[sorted.length - 1] : null }];
    // sum is 0 for empty (pandas-compatible); count is non-missing (finite) count.
    case "sum": return [{ stat: "sum", value: sum }];
    case "count": return [{ stat: "count", value: finite.length }];
    case "missing": return [{ stat: "missing", value: missing }];
    case "quantiles":
      return (quantiles.length ? quantiles : [0.25, 0.5, 0.75]).map((q) => ({
        stat: `q${q}`,
        value: finite.length ? quantile(sorted, q) : null,
      }));
    default:
      throw nodeError(NODE_ERROR.STATS_UNSUPPORTED, `Unsupported statistic: ${stat}`);
  }
}

// Linear trend slope over original index basis; missing/non-finite values are skipped but positions preserved.
function linearTrendSlope(values: number[]): number | null {
  const pts: { x: number; y: number }[] = [];
  values.forEach((y, x) => { if (Number.isFinite(y)) pts.push({ x, y }); });
  if (pts.length < 2) return null;
  const n = pts.length;
  const meanX = pts.reduce((a, p) => a + p.x, 0) / n;
  const meanY = pts.reduce((a, p) => a + p.y, 0) / n;
  let num = 0;
  let den = 0;
  for (const p of pts) { num += (p.x - meanX) * (p.y - meanY); den += (p.x - meanX) ** 2; }
  if (den === 0) return 0;
  return num / den;
}

function normalizeMetricName(name: string): string {
  return name.trim().toLowerCase();
}

function computeBacktestMetrics(actual: number[], predicted: number[], requested: string[]): { values: Record<string, number | null>; warnings: string[] } {
  const n = Math.min(actual.length, predicted.length);
  if (actual.length !== predicted.length) {
    throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Actual/predicted length mismatch (${actual.length} vs ${predicted.length})`);
  }
  const warnings: string[] = [];
  const pairs: { a: number; p: number }[] = [];
  for (let i = 0; i < n; i++) {
    const a = actual[i];
    const p = predicted[i];
    if (Number.isFinite(a) && Number.isFinite(p)) pairs.push({ a, p });
  }
  const m = pairs.length;
  const err = pairs.map((x) => x.a - x.p);
  const abs = err.map((e) => Math.abs(e));
  const mae = m ? abs.reduce((s, v) => s + v, 0) / m : null;
  const rmse = m ? Math.sqrt(err.reduce((s, e) => s + e * e, 0) / m) : null;
  const bias = m ? err.reduce((s, e) => s + e, 0) / m : null;
  // MAPE / sMAPE: zero actual => null + warning
  let mape: number | null = null;
  let smape: number | null = null;
  if (m) {
    const mapePairs = pairs.filter((x) => x.a !== 0);
    if (mapePairs.length !== pairs.length) {
      mape = null;
      warnings.push("MAPE undefined for zero actual values; returned null");
    } else {
      mape = (mapePairs.reduce((s, x) => s + Math.abs((x.a - x.p) / x.a), 0) / mapePairs.length) * 100;
    }
    const smapeDenZero = pairs.some((x) => (Math.abs(x.a) + Math.abs(x.p)) === 0);
    if (smapeDenZero) {
      smape = null;
      warnings.push("sMAPE undefined when |actual|+|predicted| is zero; returned null");
    } else {
      smape = (pairs.reduce((s, x) => s + (Math.abs(x.a - x.p) / ((Math.abs(x.a) + Math.abs(x.p)) / 2)), 0) / pairs.length) * 100;
    }
  }
  // r2
  let r2: number | null = null;
  if (m) {
    const meanA = pairs.reduce((s, x) => s + x.a, 0) / m;
    const sst = pairs.reduce((s, x) => s + (x.a - meanA) ** 2, 0);
    const sse = err.reduce((s, e) => s + e * e, 0);
    r2 = sst === 0 ? (sse === 0 ? 1 : 0) : 1 - sse / sst;
  }
  const all: Record<string, number | null> = { mae, rmse, mape, smape, bias, r2 };
  const out: Record<string, number | null> = {};
  for (const mName of requested.map(normalizeMetricName)) {
    if (!(mName in all)) {
      // Ignore unknown metric names? better be strict-ish but safe; treat as unsupported.
      throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Unsupported metric: ${mName}`);
    }
    out[mName] = all[mName] ?? null;
  }
  return { values: out, warnings };
}

function pickColumnFromSeriesEntries(entries: SeriesEntry[], column: string | null | undefined, fallbackNames: string[] = []): number[] {
  // Single-value series representation: accept "value" or the series name; default to value.
  if (column) {
    if (column === "value") {
      if (entries.length === 1) return asNumberArray((entries[0]?.values ?? []) as unknown[]);
      // if multiple series, prefer a series literally named "value"
      const named = entries.find((e) => e.name === column);
      if (named) return asNumberArray(named.values as unknown[]);
      const byMeta = entries.find((e) => ((e as any).metadata?.source_column === column));
      if (byMeta) return asNumberArray(byMeta.values as unknown[]);
      throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Column "${column}" not found in dataset`);
    }
    const match = entries.find((e) => e.name === column);
    if (match) return asNumberArray(match.values as unknown[]);
    const byMeta = entries.find((e) => ((e as any).metadata?.source_column === column));
    if (byMeta) return asNumberArray(byMeta.values as unknown[]);
    // Single-series datasets may expose the lone column as "value" (or by
    // series name/source_column, matched above). An explicit but unknown name
    // is a mismatch so misspelled column params fail loudly.
    throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Column "${column}" not found in dataset`);
  }
  for (const name of fallbackNames) {
    const found = entries.find((e) => e.name === name);
    if (found) return asNumberArray(found.values as unknown[]);
  }
  return asNumberArray((entries[0]?.values ?? []) as unknown[]);
}

function parseAssertions(value: unknown): { column: string; operator: string; value?: unknown }[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) {
    throw nodeError(NODE_ERROR.ASSERTION_FAILED, "assertions must be an array");
  }
  return value.map((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) {
      throw nodeError(NODE_ERROR.ASSERTION_FAILED, "each assertion must be an object");
    }
    const rec = item as Record<string, unknown>;
    return {
      column: String(rec.column ?? ""),
      operator: String(rec.operator ?? ""),
      value: rec.value,
    };
  });
}

function percentEncodeSeriesKeyText(text: string): string {
  let output = '';
  for (const byte of new TextEncoder().encode(String(text))) {
    const char = String.fromCharCode(byte);
    if (/[A-Za-z0-9_.~-]/.test(char)) output += char;
    else output += `%${byte.toString(16).toUpperCase().padStart(2, '0')}`;
  }
  return output;
}

function canonicalSeriesKeyOf(s: any): string {
  const pairs = s?.metadata?.key;
  if (!Array.isArray(pairs)) return '';
  return pairs
    .map((p: any) => Array.isArray(p)
      ? `${percentEncodeSeriesKeyText(String(p[0]))}=${percentEncodeSeriesKeyText(String(p[1]))}`
      : String(p))
    .join('|');
}

function seriesKeyOfEntry(s: any): string | null {
  if (!s || typeof s !== "object") return null;
  const meta = s.metadata && typeof s.metadata === "object" ? (s.metadata as Record<string, unknown>) : undefined;
  const key = meta?.key;
  if (typeof key === "string") return key;
  if (Array.isArray(key)) {
    return key
      .map((p: any) => (Array.isArray(p) ? `${String(p[0])}=${String(p[1])}` : String(p)))
      .join("|");
  }
  if (typeof s.name === "string" && s.name) return s.name;
  if (typeof meta?.source_column === "string" && meta.source_column) return meta.source_column;
  return null;
}

function getColumnValuesForAssert(payload: unknown, column: string): unknown[] {
  if (!column) return [];
  // Table rows
  if (payload && typeof payload === "object") {
    const rec = payload as Record<string, unknown>;
    if (Array.isArray(rec.rows)) {
      return (rec.rows as Record<string, unknown>[]).map((r) => r?.[column]);
    }
    if (Array.isArray(rec.columns)) {
      const col = (rec.columns as { name?: string; values?: unknown[] }[]).find((c) => c.name === column);
      return col?.values ?? [];
    }
    if (Array.isArray(rec.series)) {
      // Series set: resolve columns explicitly (no silent fallback to first series).
      // Supports value/values aliases, source column names, series names/keys, and date_features.
      const vals: unknown[] = [];
      for (const s of rec.series as any[]) {
        if (!s || typeof s !== "object") continue;
        const meta = (s.metadata && typeof s.metadata === "object") ? (s.metadata as Record<string, unknown>) : undefined;
        const sourceCol = typeof meta?.source_column === "string" ? meta.source_column : undefined;
        const name = typeof s.name === "string" ? s.name : undefined;
        const key = seriesKeyOfEntry(s);
        const valueMatched =
          column === "value" ||
          column === "values" ||
          (sourceCol !== undefined && sourceCol === column) ||
          (name !== undefined && name === column) ||
          (key !== undefined && key === column);
        if (valueMatched && Array.isArray(s.values)) {
          vals.push(...(s.values as unknown[]));
        } else {
          const df = (s as any).date_features;
          if (df && typeof df === "object" && !Array.isArray(df) && Array.isArray((df as any)[column])) {
            vals.push(...(((df as any)[column]) as unknown[]));
          }
        }
      }
      return vals;
    }
    // plain object: treat as single row
    if (column in rec) {
      const v = rec[column];
      return Array.isArray(v) ? v : [v];
    }
  }
  return [];
}

function runAssertions(payload: unknown, assertions: { column: string; operator: string; value?: unknown }[]): { passed: boolean; failures: string[] } {
  const failures: string[] = [];
  for (const a of assertions) {
    const values = getColumnValuesForAssert(payload, a.column);
    const op = a.operator;
    const target = a.value;
    const checkOne = (v: unknown): boolean => {
      switch (op) {
        case "notNull": return v !== null && v !== undefined && !(typeof v === "number" && Number.isNaN(v));
        case "min": return typeof v === "number" && Number.isFinite(v) && Number.isFinite(Number(target)) && v >= Number(target);
        case "max": return typeof v === "number" && Number.isFinite(v) && Number.isFinite(Number(target)) && v <= Number(target);
        case "equals": return v === target || String(v) === String(target);
        default:
          throw nodeError(NODE_ERROR.ASSERTION_FAILED, `Unsupported assertion operator: ${op}`);
      }
    };
    if (values.length === 0) {
      // if column missing, fail unless operator is notNull? be explicit.
      failures.push(`Assertion failed: column "${a.column}" not found or empty for operator ${op}`);
      continue;
    }
    for (let i = 0; i < values.length; i++) {
      if (!checkOne(values[i])) {
        failures.push(`Assertion failed: ${a.column}[${i}] ${op} ${target !== undefined ? String(target) : ""} (got ${String(values[i])})`);
        break;
      }
    }
  }
  return { passed: failures.length === 0, failures };
}
// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

function curatedExecutor(
  node: GraphNode,
  inputs: Record<string, unknown>,
  options: LocalExecutorOptions,
): Record<string, unknown> {
  const params = node.params;
  switch (node.kind) {
    case "input.timeseries": {
      if (!options.sampleSeries) {
        throw new Error(
          "No dataset loaded: choose or drop a CSV in Analyse & Predict first",
        );
      }
      return { series: seriesSet([sampleEntry(options.sampleSeries)]) };
    }
    case "input.dataset": {
      if (!options.sampleSeries) {
        throw new Error(
          "No dataset loaded: choose or drop a CSV in Analyse & Predict first",
        );
      }
      return {
        dataset: {
          kind: "Dataset",
          series: [sampleEntry(options.sampleSeries)],
          metadata: {},
        },
      };
    }
    case "input.raw": {
      const reference = String((node.params as Record<string, unknown>)?.reference ?? "");
      const rawInputs = options.rawInputs;
      let resolved: unknown = undefined;
      if (rawInputs instanceof Map) {
        if (reference && rawInputs.has(reference)) resolved = rawInputs.get(reference);
        else if (rawInputs.size > 0 && !reference) resolved = rawInputs.values().next().value;
      } else if (Array.isArray(rawInputs)) {
        const match = reference ? rawInputs.find((item) => item && typeof item === "object" && (item as Record<string, unknown>).inputId === reference) : undefined;
        resolved = match ?? (rawInputs.length ? rawInputs[0] : undefined);
        if (resolved && typeof resolved === "object" && "bytes" in (resolved as Record<string, unknown>)) {
          // unwrap stored input record bytes lazily below
        }
      } else if (rawInputs && typeof rawInputs === "object") {
        const map = rawInputs as Record<string, unknown>;
        if (reference && reference in map) resolved = map[reference];
        else if (Object.keys(map).length > 0 && !reference) resolved = Object.values(map)[0];
      }
      if (resolved === undefined) resolved = options.rawInput;
      // If a stored input record (with bytes) was resolved, decode it to a
      // JSON document when possible so input.raw nodes receive data.
      if (resolved && typeof resolved === "object" && "bytes" in (resolved as Record<string, unknown>)) {
        const rec = resolved as { bytes?: unknown };
        const bytes = rec.bytes;
        if (bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes)) {
          const ab = bytes instanceof ArrayBuffer ? bytes : (bytes as ArrayBufferView).buffer.slice((bytes as ArrayBufferView).byteOffset, (bytes as ArrayBufferView).byteOffset + (bytes as ArrayBufferView).byteLength);
          try {
            const text = new TextDecoder().decode(new Uint8Array(ab));
            try { resolved = JSON.parse(text); } catch { resolved = text; }
          } catch {
            resolved = bytes;
          }
        }
      }
      return { raw: resolved ?? {} };
    }
    case "clean.remove_nans": {
      const entries = seriesEntries(inputs.series);
      return {
        series: seriesSet(
          entries.map((entry) => {
            const timestamps_ms: (bigint | number)[] = [];
            const values: (number | null)[] = [];
            for (let i = 0; i < entry.values.length; i += 1) {
              const v = entry.values[i];
              if (v === null || (typeof v === "number" && !Number.isFinite(v))) continue;
              timestamps_ms.push(entry.timestamps_ms[i]);
              values.push(v);
            }
            return { ...(entry.name !== undefined ? { name: entry.name } : {}), timestamps_ms, values };
          }),
        ),
      };
    }
    case "transform.temporal_split": {
      const entries = seriesEntries(inputs.series ?? inputs.data);
      const mode = String(params.mode ?? "fraction");
      const trainFraction = typeof params.trainFraction === "number" ? params.trainFraction : 0.8;
      const splitOne = (entry: SeriesEntry) => {
        const n = entry.values.length;
        let cut = Math.max(1, Math.min(n - 1, Math.floor(n * trainFraction)));
        if (mode === "cutoff" && params.cutoffTime !== undefined && params.cutoffTime !== null) {
          const ct = Number(params.cutoffTime);
          const idx = entry.timestamps_ms.findIndex((t) => Number(t) >= ct);
          if (idx > 0) cut = idx;
        }
        const make = (start: number, end: number): SeriesEntry => ({
          ...(entry.name !== undefined ? { name: entry.name } : {}),
          timestamps_ms: entry.timestamps_ms.slice(start, end),
          values: entry.values.slice(start, end),
        });
        return { train: make(0, cut), test: make(cut, n) };
      };
      const trains: SeriesEntry[] = [];
      const tests: SeriesEntry[] = [];
      for (const entry of entries) {
        const s = splitOne(entry);
        trains.push(s.train);
        tests.push(s.test);
      }
      return { train: seriesSet(trains), test: seriesSet(tests) };
    }
    case "transform.merge": {
      // Collect dynamic in_* inputs plus named left/right.
      const collectedEntries: { index: number; entry: SeriesEntry }[] = [];
      const pushEntry = (v: unknown, index: number) => {
        if (v == null) return;
        try {
          for (const e of seriesEntries(v)) collectedEntries.push({ index, entry: e });
        } catch { /* ignore non-series inputs */ }
      };
      pushEntry(inputs.in_0, 0);
      pushEntry(inputs.in_1, 1);
      pushEntry(inputs.left, 0);
      pushEntry(inputs.right, 1);
      for (const [k, v] of Object.entries(inputs)) {
        if (/^in_\d+$/.test(k) && k !== "in_0" && k !== "in_1") {
          const idx = Number(k.slice(3));
          pushEntry(v, Number.isFinite(idx) ? idx : 999);
        }
      }
      if (collectedEntries.length === 0) {
        let i = 0;
        for (const v of Object.values(inputs)) { pushEntry(v, i++); }
      }
      const collected = collectedEntries.map((e) => e.entry);
      const mode = String(params.mode ?? "join");
      const joinType = String(params.joinType ?? "outer");
      const joinKeysRaw = params.joinKeys;
      const joinKeys: string[] = Array.isArray(joinKeysRaw) ? joinKeysRaw.map(String) : ["time"];
      const fill = String(params.fill ?? "none");
      const fillAllowed = new Set(["none","ffill","bfill","linear","nearest","asof","extrapolate","resample"]);
      if (!fillAllowed.has(fill)) {
        throw nodeError("INPUT_PARSE_ERROR" as any, `INPUT_PARSE_ERROR: unsupported fill "${fill}"`);
      }
      if (!["outer","inner","left","right"].includes(joinType)) {
        throw nodeError("INPUT_PARSE_ERROR" as any, `INPUT_PARSE_ERROR: unsupported joinType "${joinType}"`);
      }
      // Frequency/unit/timezone validation (frequencyValidation / mismatch checks).
      validateMergeCompatibility(collected, params);

      if (mode === "concat") {
        return { data: seriesSet(collected), merged: seriesSet(collected) };
      }

      // JOIN mode: requires time key.
      if (!joinKeys.includes("time")) {
        throw nodeError("MERGE_SCHEMA_MISMATCH" as any, 'MERGE_SCHEMA_MISMATCH: join mode currently requires "time" in joinKeys');
      }

      // Group by series name (simple local-executor identity). Unnamed series grouped by "__unnamed__<n>".
      const byKey = new Map<string, { index: number; entry: SeriesEntry }[]>();
      const keyOrder: string[] = [];
      let unnamedN = 0;
      for (const item of collectedEntries) {
        const name = item.entry.name;
        const k = name ? `name:${name}` : `__unnamed__${unnamedN++}`;
        if (!byKey.has(k)) { byKey.set(k, []); keyOrder.push(k); }
        byKey.get(k)!.push(item);
      }

      // Determine global left/right input indices for join semantics.
      const inputIndices = [...new Set(collectedEntries.map((e) => e.index))].sort((a,b)=>a-b);
      const leftIndex = inputIndices.length ? inputIndices[0] : 0;
      const rightIndex = inputIndices.length ? inputIndices[inputIndices.length - 1] : 0;

      const merged: SeriesEntry[] = [];
      for (const k of keyOrder) {
        const members = byKey.get(k)!;
        const memberInputIndices = new Set(members.map((m) => m.index));
        // Key-level participation (matches node semantics).
        if (joinType === "inner" && !inputIndices.every((idx) => memberInputIndices.has(idx))) continue;
        if (joinType === "left" && !memberInputIndices.has(leftIndex)) continue;
        if (joinType === "right" && !memberInputIndices.has(rightIndex)) continue;

        // Collect timestamp universe.
        const tsSet = new Map<string, bigint | number>();
        const presentByInput = new Map<number, Set<string>>();
        for (const m of members) {
          const set = presentByInput.get(m.index) ?? new Set<string>();
          for (const t of m.entry.timestamps_ms) {
            const kk = tsKey(t);
            if (!tsSet.has(kk)) tsSet.set(kk, t);
            set.add(kk);
          }
          presentByInput.set(m.index, set);
        }
        let allTs = [...tsSet.values()];
        allTs.sort(cmpTs);
        const keepTs = allTs.filter((t) => {
          const kk = tsKey(t);
          if (joinType === "outer") return true;
          if (joinType === "left") return presentByInput.has(leftIndex) ? presentByInput.get(leftIndex)!.has(kk) : false;
          if (joinType === "right") return presentByInput.has(rightIndex) ? presentByInput.get(rightIndex)!.has(kk) : false;
          if (joinType === "inner") return inputIndices.every((idx) => presentByInput.has(idx) && presentByInput.get(idx)!.has(kk));
          return true;
        });

        // Align values per member in input order; coalesce (left wins, fill nulls from right).
        const alignedCols: (number | null)[][] = [];
        for (const m of members.slice().sort((a,b)=>a.index-b.index)) {
          const map = new Map<string, number | null>();
          const ts = m.entry.timestamps_ms;
          const vs = m.entry.values;
          for (let i = 0; i < ts.length; i++) {
            const kk = tsKey(ts[i]);
            const v = vs[i];
            map.set(kk, v === null || v === undefined ? null : (Number.isFinite(Number(v)) ? Number(v) : null));
          }
          alignedCols.push(keepTs.map((t) => (map.has(tsKey(t)) ? (map.get(tsKey(t)) as number | null) : null)));
        }
        // Coalesce: first non-null per timestamp.
        let mergedValues: (number | null)[] = keepTs.map(() => null);
        for (const col of alignedCols) {
          for (let i = 0; i < mergedValues.length; i++) {
            const cur = mergedValues[i];
            if ((cur === null || cur === undefined) && !(col[i] === null || col[i] === undefined)) {
              mergedValues[i] = col[i];
            }
          }
        }
        // Apply fill option.
        mergedValues = fillAligned(mergedValues, fill);

        const baseName = members.find((m) => m.entry.name)?.entry.name;
        const out: SeriesEntry = {
          ...(baseName ? { name: baseName } : {}),
          timestamps_ms: keepTs.slice(),
          values: mergedValues,
        };
        // Preserve metadata from first member when present (helps freq/unit validation context downstream).
        const baseMeta = (members[0].entry as any).metadata;
        if (baseMeta && typeof baseMeta === "object") (out as any).metadata = { ...baseMeta };
        merged.push(out);
      }

      return { data: seriesSet(merged), merged: seriesSet(merged) };
    }
    case "transform.difference":
      return {
        series: seriesSet(
          differenceSeries(
            seriesEntries(inputs.series),
            Math.max(1, Math.trunc(paramNumber(params, "order", 1))),
          ),
        ),
      };
    case "transform.rolling_mean":
      return {
        series: seriesSet(
          rollingMeanSeries(
            seriesEntries(inputs.series),
            Math.max(1, paramNumber(params, "window_ms")),
            Math.max(1, Math.trunc(paramNumber(params, "min_periods", 1))),
          ),
        ),
      };
    case "transform.split_columns": {
      const entries = seriesEntries(inputs.data ?? inputs.series);
      const requested = Array.isArray(params.valueColumns) ? params.valueColumns.map(String) : [];
      const shared = Array.isArray(params.sharedColumns) ? params.sharedColumns.map(String) : null;
      // For the simple local executor, treat each series entry as a "column" source when names match.
      // Also support a single multi-column table-like payload encoded as series metadata.
      const names = requested.length > 0 ? requested : entries.map((e) => e.name ?? "value");
      const out: Record<string, unknown> = {};
      for (const name of names) {
        const match = entries.find((e) => e.name === name) ?? entries[0];
        const series = match
          ? [{ ...(match.name !== undefined ? { name } : { name }), timestamps_ms: [...match.timestamps_ms], values: [...match.values] }]
          : [];
        // attach shared columns metadata for inspection
        const payload: any = seriesSet(series);
        if (shared) payload.sharedColumns = shared;
        if (params.includeSeriesMetadata === false) {
          for (const s of payload.series ?? []) delete s.metadata;
        }
        out[`out:col:${encodeURIComponent(name)}`] = payload;
        // also expose plain name for convenience
        out[name] = payload;
      }
      // fallback: if no names, emit first series as out:col:value
      if (names.length === 0 && entries[0]) {
        out["out:col:value"] = seriesSet([entries[0]]);
      }
      return out;
    }
    case "transform.sort":
      return {
        series: seriesSet(
          sortSeries(
            seriesEntries(inputs.series),
            params.direction === "descending",
          ),
        ),
      };
    case "model.ar": {
      const entries = seriesEntries(inputs.series);
      const values = finiteValues(entries[0] ?? { timestamps_ms: [], values: [] }).filter(
        Number.isFinite,
      );
      const order = Math.min(
        MAX_AR_ORDER,
        Math.max(1, Math.trunc(paramNumber(params, "order"))),
      );
      const model = fitAr(values, order);
      return { model };
    }
    case "forecast.ar": {
      const entries = seriesEntries(inputs.series);
      const values = finiteValues(entries[0] ?? { timestamps_ms: [], values: [] }).filter(
        Number.isFinite,
      );
      // Frequency mismatch: detect inconsistent timestamp spacing when >2 points.
      if (entries[0] && entries[0].timestamps_ms.length > 3) {
        const ts = entries[0].timestamps_ms.map(Number);
        const diffs = ts.slice(1).map((t, i) => t - ts[i]).filter((d) => d > 0);
        if (diffs.length > 2) {
          const minD = Math.min(...diffs);
          const maxD = Math.max(...diffs);
          if (maxD > minD * 2) {
            throw nodeError("FREQUENCY_MISMATCH" as any, `FREQUENCY_MISMATCH: inconsistent timestamp spacing (min=${minD}, max=${maxD})`);
          }
        }
      }
      // Input too large guard (deterministic limit for local executor).
      const maxPoints = Number((params as any).maxInputPoints ?? 200000);
      if (values.length > maxPoints) {
        throw nodeError("INPUT_TOO_LARGE" as any, `INPUT_TOO_LARGE: ${values.length} points exceeds limit ${maxPoints}`);
      }
      // Exog present but future exog missing.
      if (inputs.exog !== undefined && inputs.exog !== null && (inputs.future_exog === undefined || inputs.future_exog === null)) {
        // Only enforce when exog has actual series data and strict mode is requested (used by E2E/validation).
        const strictExog = (params as any).strictExog === true || (params as any).requireFutureExog === true;
        try {
          const exogEntries = seriesEntries(inputs.exog);
          if (strictExog && exogEntries.some((e) => e.values.length > 0)) {
            throw nodeError("MISSING_FUTURE_EXOG" as any, "MISSING_FUTURE_EXOG: forecast horizon requires future exogenous values");
          }
        } catch (e) {
          if (e && typeof e === "object" && "code" in (e as any) && (e as any).code === "MISSING_FUTURE_EXOG") throw e;
          // not a series payload; ignore
        }
      }
      const horizon = Math.min(
        MAX_FORECAST_HORIZON,
        Math.max(1, Math.trunc(paramNumber(params, "horizon"))),
      );
      const model = asArModel(inputs.model, 1, values);
      const history = [...values];
      const mean: number[] = [];
      for (let step = 0; step < horizon; step += 1) {
        const window = history.slice(-model.order);
        const next =
          model.intercept +
          window.reduce((sum, value, index) => sum + value * model.coefficients[index], 0);
        mean.push(next);
        history.push(next);
      }
      const metrics = errorMetrics(model.actual, model.fitted);
      const lastTime = Number(
        entries[0]?.timestamps_ms[entries[0].timestamps_ms.length - 1] ?? 0,
      );
      const stepMs =
        entries[0] && entries[0].timestamps_ms.length > 1
          ? lastTime - Number(entries[0].timestamps_ms[entries[0].timestamps_ms.length - 2])
          : 1;
      return {
        forecast: {
          kind: "Forecast",
          mean,
          timestamps: mean.map((_, index) => lastTime + stepMs * (index + 1)),
          fitted: model.fitted,
          actual: model.actual,
        },
        metrics: { kind: "Metrics", values: metrics },
      };
    }
    case "evaluate.mae": {
      const forecast = inputs.forecast as
        | { actual?: number[]; fitted?: number[]; mean?: number[] }
        | undefined;
      const actual = forecast?.actual ?? [];
      const predicted = forecast?.fitted ?? forecast?.mean ?? [];
      const metrics = errorMetrics(actual, predicted);
      return { metrics: { kind: "Metrics", values: metrics } };
    }
    case "metrics.summary":
      return { summary: metricsValues(inputs.metrics) };
    case "convert.dataset_to_table":
    case "convert.timeseries_to_table": {
      const value = node.kind === "convert.dataset_to_table" ? inputs.dataset : inputs.series;
      return { table: longTable(seriesEntries(value)) };
    }
    case "convert.table_to_json":
      return { json: tableRows(inputs.table) };
    case "output.table":
    case "output.dataset":
      return { preview: Object.values(inputs)[0] };
    case "meta.constant":
      return { value: params.value ?? null };
    case "meta.series_key": {
      const labels = params.labels;
      if (!labels || typeof labels !== "object" || Array.isArray(labels)) {
        throw new Error("labels must be an object of label -> value strings");
      }
      const key = Object.entries(labels as Record<string, unknown>)
        .map(([name, value]) => [name, String(value)] as const)
        .sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0))
        .map(([name, value]) => `${name}=${value}`)
        .join("|");
      return { key };
    }
    case "analyze.stats":
    case "analyze":
    case "stats":
    case "analysis": {
      const entries = seriesEntries(inputs.data);
      const paramsRec = node.params as Record<string, unknown>;
      const columnsParam = paramsRec.columns ?? "all-numeric";
      const statsListRaw = paramsRec.stats;
      const statsList = Array.isArray(statsListRaw) ? statsListRaw.map(String) : ["mean","median","std","min","max","sum","count","missing","quantiles"];
      const quantilesRaw = paramsRec.quantiles;
      const quantiles = Array.isArray(quantilesRaw)
        ? quantilesRaw.map((q) => {
            const n = typeof q === "number" ? q : (typeof q === "string" && q.trim() !== "" ? Number(q) : NaN);
            if (!Number.isFinite(n) || n < 0 || n > 1) {
              throw nodeError(NODE_ERROR.STATS_UNSUPPORTED, `Invalid quantile: ${String(q)}`);
            }
            return n;
          })
        : [0.25, 0.5, 0.75];
      const perSeries = paramsRec.perSeries !== false;
      const groupBySeries = paramsRec.groupBySeries !== false;

      const supportedStats = new Set(["mean","median","std","min","max","sum","count","missing","quantiles"]);
      for (const st of statsList) {
        if (!supportedStats.has(String(st))) {
          throw nodeError(NODE_ERROR.STATS_UNSUPPORTED, `Unsupported statistic: ${String(st)}`);
        }
      }

      const rows: Record<string, unknown>[] = [];
      const perSeriesOut: Record<string, unknown>[] = [];

      const resolveColumnsForSeries = (entry: (typeof entries)[number]) => {
        const meta = (entry as any).metadata as Record<string, unknown> | undefined;
        const colName = (typeof meta?.source_column === "string" && meta.source_column) ? meta.source_column : "value";
        const dateFeatures = ((entry as any).date_features && typeof (entry as any).date_features === "object")
          ? ((entry as any).date_features as Record<string, unknown>)
          : null;

        const isValidColumn = (c: string): boolean => {
          if (c === colName || c === "value") return true;
          if (dateFeatures && Array.isArray(dateFeatures[c])) return true;
          return false;
        };
        const getColumnValues = (c: string): unknown[] => {
          if (c === colName || c === "value") return (entry.values ?? []) as unknown[];
          if (dateFeatures && Array.isArray(dateFeatures[c])) return dateFeatures[c] as unknown[];
          return (entry.values ?? []) as unknown[];
        };

        let colsToAnalyze: string[];
        if (columnsParam === "all-numeric" || columnsParam === "all" || columnsParam === undefined || columnsParam === null) {
          colsToAnalyze = [colName];
          if (dateFeatures) {
            for (const [fname, arr] of Object.entries(dateFeatures)) {
              if (Array.isArray(arr)) colsToAnalyze.push(fname);
            }
          }
        } else if (Array.isArray(columnsParam)) {
          colsToAnalyze = columnsParam.map(String);
          for (const c of colsToAnalyze) {
            if (!isValidColumn(c)) {
              throw nodeError(NODE_ERROR.STATS_UNSUPPORTED, `Unsupported/non-numeric column selection: ${c}`);
            }
          }
          if (colsToAnalyze.length === 0) colsToAnalyze = [colName];
        } else if (typeof columnsParam === "string") {
          if (!isValidColumn(columnsParam)) {
            throw nodeError(NODE_ERROR.STATS_UNSUPPORTED, `Unsupported/non-numeric column selection: ${columnsParam}`);
          }
          colsToAnalyze = [columnsParam];
        } else {
          throw nodeError(NODE_ERROR.STATS_UNSUPPORTED, "columns must be \"all-numeric\" or an array of column names");
        }
        return { colName, colsToAnalyze, getColumnValues };
      };

      const pushStatsRows = (seriesKey: string, col: string, rawValues: unknown[]) => {
        const values = asNumberArray(rawValues);
        for (const stat of statsList) {
          const items = computeStat(values, stat, quantiles);
          for (const item of items) {
            rows.push({
              seriesKey,
              column: col,
              stat: item.stat,
              value: item.value,
            });
          }
        }
      };

      if (groupBySeries) {
        entries.forEach((entry) => {
          const seriesKey = canonicalSeriesKeyOf(entry);
          const { colsToAnalyze, getColumnValues } = resolveColumnsForSeries(entry);
          for (const col of colsToAnalyze) {
            pushStatsRows(seriesKey, col, getColumnValues(col));
          }
        });
      } else {
        // Aggregate across all series: one row set per column labeled "all" (no per-series duplication).
        const aggregated = new Map<string, unknown[]>();
        entries.forEach((entry) => {
          const { colsToAnalyze, getColumnValues } = resolveColumnsForSeries(entry);
          for (const col of colsToAnalyze) {
            if (!aggregated.has(col)) aggregated.set(col, []);
            aggregated.get(col)!.push(...getColumnValues(col));
          }
        });
        for (const [col, vals] of aggregated.entries()) {
          pushStatsRows("all", col, vals);
        }
      }

      entries.forEach((entry) => {
        const seriesKey = canonicalSeriesKeyOf(entry);
        const meta = (entry as any).metadata as Record<string, unknown> | undefined;
        const colName = (typeof meta?.source_column === "string" && meta.source_column) ? meta.source_column : "value";
        if (perSeries) {
          const values = asNumberArray((entry.values ?? []) as unknown[]);
          const finite = values.filter((v) => Number.isFinite(v));
          const mean = finite.length ? finite.reduce((a, b) => a + b, 0) / finite.length : null;
          const std = finite.length ? Math.sqrt(finite.reduce((a, b) => a + (b - (mean as number)) ** 2, 0) / finite.length) : null;
          let lastValue: number | null = null;
          for (let i = values.length - 1; i >= 0; i--) {
            const v = values[i];
            if (Number.isFinite(v)) { lastValue = v; break; }
          }
          perSeriesOut.push({
            seriesKey,
            column: colName,
            history: {
              mean,
              std,
              lastValue,
            },
            forecast: { mean: null },
            trend: { slope: linearTrendSlope(values) },
            model: null,
            params: {},
          });
        }
      });

      const summaryColumns = [
        { name: "seriesKey", type: "Utf8", values: rows.map((r) => r.seriesKey) },
        { name: "column", type: "Utf8", values: rows.map((r) => r.column) },
        { name: "stat", type: "Utf8", values: rows.map((r) => r.stat) },
        { name: "value", type: "Float64", values: rows.map((r) => (r.value === null || r.value === undefined ? null : Number(r.value))) },
      ];
      return {
        summary: { kind: "Table", row_count: rows.length, columns: summaryColumns, metadata: {} },
        analysis: { kind: "Analysis", perSeries: perSeriesOut, groupBySeries },
      };
    }
    case "evaluate.backtest":
    case "backtest":
    case "evaluate": {
      const paramsRec = node.params as Record<string, unknown>;
      const actualCol = (paramsRec.actualColumn as string | null | undefined) ?? null;
      const predictedCol = (paramsRec.predictedColumn as string | null | undefined) ?? null;
      if (actualCol && predictedCol && String(actualCol) === String(predictedCol)) {
        throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Actual and predicted columns must be different");
      }
      const metricNames = Array.isArray(paramsRec.metrics) ? (paramsRec.metrics as unknown[]).map(String) : ["mae","rmse","mape","smape","bias","r2"];
      const evaluationRaw = paramsRec.evaluation ?? "in_sample";
      const evaluation = String(evaluationRaw);
      if (evaluation !== "holdout" && evaluation !== "in_sample") {
        throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Unsupported evaluation mode: ${evaluation}`);
      }

      let actualValues: number[] = [];
      let predictedValues: number[] = [];

      const actualInput = inputs.actual ?? inputs.data ?? inputs.series;
      const predictedInput = inputs.predicted;
      if (actualInput === undefined || actualInput === null) {
        throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Backtest requires an actual input dataset/series");
      }

      const resolveRef = (entries: any[], col: string | null, fallbackNames: string[]) => {
        if (col) {
          const m = entries.find((e) => e.name === col || ((e as any).metadata?.source_column === col));
          if (m) return { values: asNumberArray(m.values as unknown[]), ref: { series: m, column: (((m as any).metadata?.source_column) as string) || m.name || "value" } };
          if (col === "value") {
            if (entries.length === 1) return { values: asNumberArray(entries[0].values as unknown[]), ref: { series: entries[0], column: "value" } };
            const namedValue = entries.find((e) => e.name === "value" || ((e as any).metadata?.source_column === "value"));
            if (namedValue) return { values: asNumberArray(namedValue.values as unknown[]), ref: { series: namedValue, column: "value" } };
          }
          // Date-feature columns: support when unambiguous (single series or unique match).
          const dfMatches = entries.filter((e) => {
            const df = (e as any).date_features;
            return df && typeof df === "object" && !Array.isArray(df) && Object.prototype.hasOwnProperty.call(df, col);
          });
          if (dfMatches.length === 1) {
            const e = dfMatches[0];
            const df = (e as any).date_features as Record<string, unknown>;
            return { values: asNumberArray((df[col] as unknown[]) ?? []), ref: { series: e, column: col, kind: "date_feature" } };
          }
          throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Column "${col}" not found`);
        }
        for (const name of fallbackNames) {
          const found = entries.find((e) => e.name === name);
          if (found) return { values: asNumberArray(found.values as unknown[]), ref: { series: found, column: (((found as any).metadata?.source_column) as string) || found.name || name } };
        }
        return null;
      };
      const sameRef = (a: any, b: any) => {
        if (!a || !b) return false;
        if (String(a.column) !== String(b.column)) return false;
        if ((a.kind ?? "series") !== (b.kind ?? "series")) return false;
        if (a.series === b.series) return true;
        // seriesEntries() wraps series into new objects; detect same underlying source.
        const as = a.series as any;
        const bs = b.series as any;
        return !!as && !!bs && as.timestamps_ms === bs.timestamps_ms && as.values === bs.values;
      };

      if (predictedInput !== undefined && predictedInput !== null) {
        // Two-input case
        const actualEntries = seriesEntries(actualInput);
        const predictedEntries = seriesEntries(predictedInput);
        const a = resolveRef(actualEntries, actualCol, ["actual","y","target","truth"]) ?? (actualEntries[0] ? { values: asNumberArray(actualEntries[0].values as unknown[]), ref: { series: actualEntries[0], column: (((actualEntries[0] as any).metadata?.source_column) as string) || actualEntries[0].name || "value" } } : null);
        const p = resolveRef(predictedEntries, predictedCol, ["predicted","forecast","yhat","pred"]) ?? (predictedEntries[0] ? { values: asNumberArray(predictedEntries[0].values as unknown[]), ref: { series: predictedEntries[0], column: (((predictedEntries[0] as any).metadata?.source_column) as string) || predictedEntries[0].name || "value" } } : null);
        if (!a || !p) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Backtest requires actual and predicted series");
        if (sameRef(a.ref, p.ref)) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Actual and predicted columns must resolve to different series/columns");
        actualValues = a.values;
        predictedValues = p.values;
      } else {
        // Single-dataset case: both columns live in the same payload.
        const entries = seriesEntries(actualInput);
        const a = resolveRef(entries, actualCol, ["actual", "y", "target", "truth"]);
        const p = resolveRef(entries, predictedCol, ["predicted", "forecast", "yhat", "pred"]);
        if (a && p) {
          if (sameRef(a.ref, p.ref)) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Actual and predicted columns must resolve to different series/columns");
          actualValues = a.values;
          predictedValues = p.values;
        } else if (entries.length === 2) {
          if (actualCol && !predictedCol) {
            const ar = resolveRef(entries, actualCol, []);
            if (!ar) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Column "${actualCol}" not found`);
            actualValues = ar.values;
            const predEntry = entries.find((e) => e !== ar.ref.series) ?? entries[1];
            predictedValues = asNumberArray(predEntry.values as unknown[]);
          } else if (!actualCol && predictedCol) {
            const pr = resolveRef(entries, predictedCol, []);
            if (!pr) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Column "${predictedCol}" not found`);
            predictedValues = pr.values;
            const actEntry = entries.find((e) => e !== pr.ref.series) ?? entries[0];
            actualValues = asNumberArray(actEntry.values as unknown[]);
          } else {
            if (actualCol && predictedCol) {
              const ar = resolveRef(entries, actualCol, []);
              const pr = resolveRef(entries, predictedCol, []);
              if (!ar || !pr) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Backtest requires actual and predicted columns that exist in the dataset");
              if (sameRef(ar.ref, pr.ref)) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Actual and predicted columns must resolve to different series/columns");
              actualValues = ar.values;
              predictedValues = pr.values;
            } else {
              actualValues = actualCol ? pickColumnFromSeriesEntries(entries, actualCol) : asNumberArray(entries[0].values as unknown[]);
              predictedValues = predictedCol ? pickColumnFromSeriesEntries(entries, predictedCol) : asNumberArray(entries[1].values as unknown[]);
            }
          }
        } else if (entries.length === 1 && actualCol && predictedCol) {
          const ar = resolveRef(entries, actualCol, []);
          const pr = resolveRef(entries, predictedCol, []);
          if (!ar || !pr) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Backtest requires actual and predicted columns that exist in the dataset");
          if (sameRef(ar.ref, pr.ref)) throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Actual and predicted columns must resolve to different series/columns");
          actualValues = ar.values;
          predictedValues = pr.values;
        } else {
          throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, "Backtest requires predicted input or a dataset containing both actual and predicted columns/series");
        }
      }

      if (actualValues.length !== predictedValues.length) {
        throw nodeError(NODE_ERROR.BACKTEST_MISMATCH, `Actual/predicted length mismatch (${actualValues.length} vs ${predictedValues.length})`);
      }

      const { values, warnings } = computeBacktestMetrics(actualValues, predictedValues, metricNames);
      const residuals = actualValues.map((a, i) => {
        const p = predictedValues[i];
        return (Number.isFinite(a) && Number.isFinite(p)) ? (a - p) : null;
      });
      return {
        metrics: { kind: "Metrics", values, warnings, evaluation, actualColumn: actualCol, predictedColumn: predictedCol },
        residuals: { kind: "Residuals", values: residuals, actual: actualValues, predicted: predictedValues },
      };
    }
    case "transform.decompose":
    case "decompose": {
      const input = seriesEntries(inputs.data);
      const paramsRec = node.params as Record<string, unknown>;
      const explicitTarget = paramsRec.targetColumn == null || paramsRec.targetColumn === "" ? null : String(paramsRec.targetColumn);
      const method = String(paramsRec.method ?? "additive");
      const periodNum = Number(paramsRec.period);
      const period = Math.trunc(periodNum);
      const model = String(paramsRec.model ?? "classical");
      if (!Number.isFinite(periodNum) || !Number.isInteger(periodNum) || periodNum < 2) {
        throw nodeError(NODE_ERROR.DECOMPOSE_INVALID_PERIOD, `Decomposition period must be an integer >= 2 (got ${String(paramsRec.period)})`);
      }
      if (method !== "additive" && method !== "multiplicative") {
        throw nodeError(NODE_ERROR.DECOMPOSE_INVALID_PERIOD, `Unsupported decomposition method: ${method}`);
      }
      if (model !== "classical" && model !== "stl") {
        throw nodeError(NODE_ERROR.DECOMPOSE_INVALID_PERIOD, `Unsupported decomposition model: ${model}`);
      }
      const out = input.map((entry) => {
        const e: any = { ...entry, timestamps_ms: [...entry.timestamps_ms], values: [...(entry.values as unknown[])] };
        const colName = (e.metadata?.source_column as string) || "value";
        const targetColumn = explicitTarget ?? colName ?? "value";
        const hasTarget = !!(e.date_features && Object.prototype.hasOwnProperty.call(e.date_features, targetColumn));
        const matchesSource = colName === targetColumn;
        const matchesValueAlias = targetColumn === "value" && Array.isArray(e.values);
        if (!matchesSource && !hasTarget && !matchesValueAlias) {
          const available = [colName, ...Object.keys((e.date_features && typeof e.date_features === "object") ? e.date_features : {})];
          throw nodeError("COLUMN_MISSING", `Target column "${targetColumn}" not found in series (available: ${available.join(", ")})`);
        }
        const arr = (matchesSource || matchesValueAlias) ? (e.values ?? []) : (e.date_features?.[targetColumn] ?? []);
        const vals = (arr as unknown[]).map((v) => (v === null || v === undefined ? null : Number(v)));
        const n = vals.length;
        if (period > Math.floor(n / 2)) {
          throw nodeError(NODE_ERROR.DECOMPOSE_INVALID_PERIOD, `period too large for series length (period=${period}, n=${n})`);
        }
        const trend: Array<number | null> = new Array(n).fill(null);
        const seasonal: Array<number | null> = new Array(n).fill(null);
        const residual: Array<number | null> = new Array(n).fill(null);

        if (model === "stl") {
          const wasmMod = options.wasm as unknown as Record<string, unknown> | null | undefined;
          const stlFn = wasmMod?.stl_decompose_series;
          if (typeof stlFn !== "function") {
            throw nodeError(NODE_ERROR.WASM_EXPORT_NOT_FOUND, "STL decomposition requires the WASM export stl_decompose_series to be available");
          }
          const rawTs = Array.isArray(e.timestamps_ms) ? e.timestamps_ms : (Array.isArray(e.timestamps) ? e.timestamps : []);
          const sanitizedTs = Array.from({ length: n }, (_, i) => {
            const t = rawTs[i];
            if (t === null || t === undefined) return BigInt(i + 1);
            if (typeof t === "bigint") return t;
            const num = Number(t);
            if (!Number.isFinite(num)) return BigInt(i + 1);
            try { return BigInt(Math.trunc(num)); } catch { return BigInt(i + 1); }
          });
          let tsArr = sanitizedTs;
          for (let i = 1; i < tsArr.length; i++) {
            if (!(tsArr[i] > tsArr[i - 1])) { tsArr = Array.from({ length: n }, (_, j) => BigInt(j + 1)); break; }
          }
          const ts = BigInt64Array.from(tsArr);
          const vs = Float64Array.from(vals.map((v) => (v === null || !Number.isFinite(v) ? Number.NaN : (v as number))));
          // stl_decompose_series(timestamps, values, period, seasonal, trend, low_pass, robust, inner_iter, outer_iter)
          // returns flat [seasonal(n), trend(n), resid(n)] (additive decomposition).
          const flat = (stlFn as Function)(ts, vs, period, 0, 0, 0, false, 2, 0) as ArrayLike<number>;
          const flatArr = Array.from(flat as ArrayLike<number>, (x) => Number(x));
          const sea = flatArr.slice(0, n);
          const tr = flatArr.slice(n, 2 * n);
          const res = flatArr.slice(2 * n, 3 * n);
          if (method === "multiplicative") {
            // WASM STL is additive; convert to multiplicative components.
            for (let i = 0; i < n; i++) {
              trend[i] = Number.isFinite(tr[i]) ? tr[i] : null;
              const sAdd = Number.isFinite(sea[i]) ? sea[i] : null;
              const tv = trend[i];
              const vv = vals[i];
              if (tv === null || sAdd === null || !Number.isFinite(tv) || tv === 0) {
                seasonal[i] = null;
                residual[i] = null;
              } else {
                const sMul = 1 + (sAdd as number) / (tv as number);
                seasonal[i] = sMul;
                residual[i] = (vv !== null && Number.isFinite(vv) && (tv as number) * sMul !== 0)
                  ? (vv as number) / ((tv as number) * sMul)
                  : null;
              }
            }
          } else {
            for (let i = 0; i < n; i++) {
              trend[i] = Number.isFinite(tr[i]) ? tr[i] : null;
              seasonal[i] = Number.isFinite(sea[i]) ? sea[i] : null;
              residual[i] = Number.isFinite(res[i]) ? res[i] : null;
            }
          }
        } else {
          // classical decomposition: centered moving average trend (2xP for even period, P for odd period)
          if (period % 2 === 1) {
            const half = Math.floor(period / 2);
            for (let i = 0; i < n; i++) {
              const s0 = i - half;
              const e0 = i + half;
              if (s0 < 0 || e0 >= n) continue;
              let sum = 0, ok = true;
              for (let j = s0; j <= e0; j++) {
                const v = vals[j];
                if (v === null || !Number.isFinite(v)) { ok = false; break; }
                sum += v;
              }
              if (ok) trend[i] = sum / period;
            }
          } else {
            const half = period / 2;
            for (let i = 0; i < n; i++) {
              const s1 = i - half;
              const e1 = s1 + period - 1;
              const s2 = s1 + 1;
              const e2 = s2 + period - 1;
              if (s1 < 0 || e2 >= n) continue;
              let sum1 = 0, ok1 = true;
              for (let j = s1; j <= e1; j++) {
                const v = vals[j];
                if (v === null || !Number.isFinite(v)) { ok1 = false; break; }
                sum1 += v;
              }
              let sum2 = 0, ok2 = true;
              for (let j = s2; j <= e2; j++) {
                const v = vals[j];
                if (v === null || !Number.isFinite(v)) { ok2 = false; break; }
                sum2 += v;
              }
              if (ok1 && ok2) trend[i] = (sum1 / period + sum2 / period) / 2;
            }
          }
          const seasonAvg = new Array(period).fill(0);
          const seasonCount = new Array(period).fill(0);
          for (let i = 0; i < n; i++) {
            if (trend[i] === null) continue;
            const idx = i % period;
            const v = vals[i];
            if (v === null || !Number.isFinite(v)) continue;
            const t = trend[i] as number;
            const detrended = method === "multiplicative" ? (t !== 0 ? (v as number) / t : null) : ((v as number) - t);
            if (detrended === null || !Number.isFinite(detrended)) continue;
            seasonAvg[idx] += detrended;
            seasonCount[idx]++;
          }
          for (let k = 0; k < period; k++) {
            if (seasonCount[k] > 0) seasonAvg[k] /= seasonCount[k];
          }
          if (method === "additive") {
            const m = seasonAvg.reduce((a, b) => a + b, 0) / period;
            for (let k = 0; k < period; k++) seasonAvg[k] -= m;
          } else {
            const m = seasonAvg.reduce((a, b) => a + b, 0) / period;
            if (m !== 0) for (let k = 0; k < period; k++) seasonAvg[k] /= m;
          }
          for (let i = 0; i < n; i++) {
            seasonal[i] = seasonAvg[i % period];
            const t = trend[i];
            const se = seasonal[i];
            const v = vals[i];
            if (t === null || se === null || v === null || !Number.isFinite(v)) { residual[i] = null; continue; }
            if (method === "multiplicative") {
              residual[i] = (t * se !== 0) ? (v as number) / (t * se) : null;
            } else {
              residual[i] = (v as number) - t - se;
            }
          }
        }

        const dateFeatures = { ...(e.date_features ?? {}) } as Record<string, unknown>;
        const toJson = (v: number | null) => (v === null || v === undefined ? null : (Number.isNaN(v) ? "NaN" : v));
        dateFeatures[`${targetColumn}_trend`] = trend.map(toJson);
        dateFeatures[`${targetColumn}_seasonal`] = seasonal.map(toJson);
        dateFeatures[`${targetColumn}_residual`] = residual.map(toJson);
        e.date_features = dateFeatures;
        return e;
      });
      return { data: { kind: "TimeSeriesSet", series: out } };
    }
    case "transform.anomaly":
    case "anomaly":
    case "anomaly.detect": {
      const input = seriesEntries(inputs.data);
      const paramsRec = node.params as Record<string, unknown>;
      const explicitTarget = paramsRec.targetColumn == null || paramsRec.targetColumn === "" ? null : String(paramsRec.targetColumn);
      const method = String(paramsRec.method ?? "zscore");
      const threshold = Number(paramsRec.threshold ?? 3);
      if (!Number.isFinite(threshold) || threshold <= 0) {
        throw nodeError(NODE_ERROR.ANOMALY_THRESHOLD_INVALID, `Anomaly threshold must be a positive number (got ${String(paramsRec.threshold)})`);
      }
      const windowRaw = paramsRec.window;
      const window = windowRaw === null || windowRaw === undefined || windowRaw === "" ? null : Number(windowRaw);
      if (window !== null && (!Number.isFinite(window) || !Number.isInteger(window) || window <= 0)) {
        throw nodeError(NODE_ERROR.ANOMALY_THRESHOLD_INVALID, `Anomaly rolling window must be a positive integer when provided (got ${String(windowRaw)})`);
      }
      if (method !== "zscore" && method !== "iqr" && method !== "rolling") {
        throw nodeError("PARAMS_INVALID", `Unsupported anomaly method: ${method}`);
      }
      const out = input.map((entry) => {
        const e: any = { ...entry, timestamps_ms: [...entry.timestamps_ms], values: [...(entry.values as unknown[])] };
        const colName = (e.metadata?.source_column as string) || "value";
        const targetColumn = explicitTarget ?? colName ?? "value";
        const hasTarget = !!(e.date_features && Object.prototype.hasOwnProperty.call(e.date_features, targetColumn));
        const matchesSource = colName === targetColumn;
        const matchesValueAlias = targetColumn === "value" && Array.isArray(e.values);
        if (!matchesSource && !hasTarget && !matchesValueAlias) {
          const available = [colName, ...Object.keys((e.date_features && typeof e.date_features === "object") ? e.date_features : {})];
          throw nodeError("COLUMN_MISSING", `Target column "${targetColumn}" not found in series (available: ${available.join(", ")})`);
        }
        const arr = (matchesSource || matchesValueAlias) ? (e.values ?? []) : (e.date_features?.[targetColumn] ?? []);
        const vals = (arr as unknown[]).map((v) => (v === null || v === undefined ? null : Number(v)));
        const n = vals.length;
        const score: Array<number | null> = new Array(n).fill(null);
        const flag: Array<boolean> = new Array(n).fill(false);
        if (method === "zscore") {
          const nums = vals.filter((v): v is number => v !== null && Number.isFinite(v));
          const mean = nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : 0;
          const std = nums.length ? Math.sqrt(nums.reduce((a, b) => a + (b - mean) ** 2, 0) / nums.length) : 0;
          for (let i = 0; i < n; i++) {
            const v = vals[i];
            if (v === null || !Number.isFinite(v)) { score[i] = null; flag[i] = false; continue; }
            const z = std === 0 ? 0 : ((v as number) - mean) / std;
            score[i] = z;
            flag[i] = Math.abs(z) > threshold;
          }
        } else if (method === "iqr") {
          const nums = vals.filter((v): v is number => v !== null && Number.isFinite(v)).slice().sort((a, b) => a - b);
          const q = (p: number) => {
            if (!nums.length) return 0;
            const idx = (nums.length - 1) * p;
            const lo = Math.floor(idx); const hi = Math.ceil(idx);
            return nums[lo] + (nums[hi] - nums[lo]) * (idx - lo);
          };
          const q1 = q(0.25), q3 = q(0.75), iqr = q3 - q1;
          const lower = q1 - threshold * iqr;
          const upper = q3 + threshold * iqr;
          for (let i = 0; i < n; i++) {
            const v = vals[i];
            if (v === null || !Number.isFinite(v)) { score[i] = null; flag[i] = false; continue; }
            score[i] = (v as number) < lower ? (lower - (v as number)) : ((v as number) > upper ? ((v as number) - upper) : 0);
            flag[i] = (v as number) < lower || (v as number) > upper;
          }
        } else {
          // rolling
          const w = window ?? 5;
          for (let i = 0; i < n; i++) {
            const start = Math.max(0, i - w + 1);
            const windowVals: number[] = [];
            for (let j = start; j <= i; j++) {
              const v = vals[j];
              if (v !== null && Number.isFinite(v)) windowVals.push(v as number);
            }
            const mean = windowVals.length ? windowVals.reduce((a, b) => a + b, 0) / windowVals.length : 0;
            const std = windowVals.length ? Math.sqrt(windowVals.reduce((a, b) => a + (b - mean) ** 2, 0) / windowVals.length) : 0;
            const v = vals[i];
            if (v === null || !Number.isFinite(v)) { score[i] = null; flag[i] = false; continue; }
            const z = std === 0 ? 0 : ((v as number) - mean) / std;
            score[i] = z;
            flag[i] = Math.abs(z) > threshold;
          }
        }
        const dateFeatures = { ...(e.date_features ?? {}) } as Record<string, unknown>;
        const toJson = (v: number | null) => (v === null || v === undefined ? null : (Number.isNaN(v) ? "NaN" : v));
        dateFeatures[`${targetColumn}_anomaly`] = flag.map((b) => (b ? 1 : 0));
        dateFeatures[`${targetColumn}_anomaly_score`] = score.map(toJson);
        e.date_features = dateFeatures;
        return e;
      });
      return { data: { kind: "TimeSeriesSet", series: out } };
    }
    case "output.chart":
    case "chart": {
      const data = inputs.data;
      const paramsRec = node.params as Record<string, unknown>;
      const chartType = String(paramsRec.chartType ?? "line");
      const xColumn = String(paramsRec.xColumn ?? "time");
      const yColumnsRaw = paramsRec.yColumns;
      const yColumns = Array.isArray(yColumnsRaw) ? yColumnsRaw.map(String) : [];
      const lowerColumn = paramsRec.lowerColumn == null ? null : String(paramsRec.lowerColumn);
      const upperColumn = paramsRec.upperColumn == null ? null : String(paramsRec.upperColumn);
      const yScale = String(paramsRec.yScale ?? "linear");
      const legend = paramsRec.legend !== false;

      // Build a simple chart spec. Validate requested columns exist in the payload.
      const rec = (data && typeof data === "object") ? (data as Record<string, unknown>) : null;
      let available: string[] = [];
      let rows: Record<string, unknown>[] = [];
      if (rec && Array.isArray(rec.series)) {
        const rawSeries = rec.series as any[];
        available = ["time", "timestamp", "value", "series"];
        rawSeries.forEach((s: any, si: number) => {
          const meta = (s?.metadata && typeof s.metadata === "object") ? (s.metadata as Record<string, unknown>) : {};
          const name = (typeof s?.name === "string" && s.name)
            || (typeof meta.source_column === "string" && meta.source_column)
            || (typeof meta.name === "string" && meta.name)
            || "value";
          const sk = String(name || `series-${si}`);
          available.push(name, sk);
          const ts = Array.isArray(s?.timestamps_ms) ? s.timestamps_ms : (Array.isArray(s?.timestamps) ? s.timestamps : []);
          const vals = Array.isArray(s?.values) ? s.values : (Array.isArray(s?.mean) ? s.mean : []);
          const n = Math.max(ts.length, vals.length);
          for (const k of ["lower", "upper", "fitted", "actual"] as const) {
            if (Array.isArray(s?.[k])) available.push(k);
          }
          // Also expose date_features keys as available chart columns.
          const df = s?.date_features;
          if (df && typeof df === "object" && !Array.isArray(df)) {
            for (const k of Object.keys(df)) available.push(k);
          }
          for (let i = 0; i < n; i++) {
            const row: Record<string, unknown> = {
              time: ts[i],
              timestamp: ts[i],
              series: sk,
              value: vals[i],
            };
            row[name] = vals[i];
            row[sk] = vals[i];
            if (Array.isArray(s?.lower)) row.lower = s.lower[i];
            if (Array.isArray(s?.upper)) row.upper = s.upper[i];
            if (Array.isArray(s?.fitted)) row.fitted = s.fitted[i];
            if (Array.isArray(s?.actual)) row.actual = s.actual[i];
            if (df && typeof df === "object" && !Array.isArray(df)) {
              for (const [k, arr] of Object.entries(df as Record<string, unknown>)) {
                if (Array.isArray(arr)) row[k] = (arr as unknown[])[i];
              }
            }
            rows.push(row);
          }
        });
        available = Array.from(new Set(available));
      } else if (rec && Array.isArray(rec.rows)) {
        rows = rec.rows as Record<string, unknown>[];
        available = rows.length ? Object.keys(rows[0] as object) : [];
      } else if (rec && Array.isArray(rec.columns)) {
        const cols = rec.columns as { name?: string; values?: unknown[] }[];
        available = cols.map((c) => String(c.name ?? ""));
        const len = cols.reduce((m,c)=>Math.max(m, c.values?.length ?? 0), 0);
        rows = Array.from({length: len}, (_, i) => {
          const r: Record<string, unknown> = {};
          cols.forEach((c) => { r[String(c.name ?? "")] = c.values?.[i]; });
          return r;
        });
      } else if (rec && Array.isArray((rec as any).values) && Array.isArray((rec as any).actual) && Array.isArray((rec as any).predicted)) {
        // Residuals-like payload (check before Metrics: residuals also have a `values` array)
        const rvals = (rec as any).values as unknown[];
        const avals = (rec as any).actual as unknown[];
        const pvals = (rec as any).predicted as unknown[];
        available = ["index", "residual", "actual", "predicted"];
        const n = Math.max(rvals.length, avals.length, pvals.length);
        rows = Array.from({ length: n }, (_, i) => ({ index: i, residual: rvals[i], actual: avals[i], predicted: pvals[i] }));
      } else if (rec && (rec.kind === "Metrics" || (rec.values && typeof rec.values === "object" && !Array.isArray(rec.values)))) {
        const valuesObj = (rec.values && typeof rec.values === "object" && !Array.isArray(rec.values)) ? (rec.values as Record<string, unknown>) : null;
        if (valuesObj) {
          // Rows are normalized to {name,value}; expose that schema for validation.
          available = ["name", "value"];
          rows = Object.entries(valuesObj).map(([k, v]) => ({ name: k, value: v }));
          // metrics source; xColumn/yColumns resolved by common path below
        } else if (Array.isArray((rec as any).series)) {
          // Predict-style Metrics (per-series rows, no values map)
          rows = ((rec as any).series as any[]).map((m: any) => {
            if (!m || typeof m !== "object" || Array.isArray(m)) return { value: m } as Record<string, unknown>;
            const r: Record<string, unknown> = {};
            for (const [k, v] of Object.entries(m as Record<string, unknown>)) {
              r[k] = (v && typeof v === "object" && !Array.isArray(v)) ? JSON.stringify(jsonSafe(v)) : v;
            }
            return r;
          });
          available = rows.length ? Object.keys(rows[0] as object) : [];
        } else {
          // Fallback: scalar fields only
          const scalarEntries = Object.entries(rec as Record<string, unknown>).filter(([k, v]) => k !== "kind" && k !== "series" && k !== "warnings" && (v === null || v === undefined || typeof v !== "object"));
          available = ["name", "value"];
          rows = scalarEntries.map(([k, v]) => ({ name: k, value: v }));
        }

      } else if (rec && Array.isArray(rec.mean)) {
        // Forecast-like
        const mean = rec.mean as unknown[];
        const ts = Array.isArray(rec.timestamps) ? (rec.timestamps as unknown[]) : mean.map((_,i)=>i);
        available = ["time", "mean"];
        if (Array.isArray(rec.fitted)) available.push("fitted");
        if (Array.isArray(rec.actual)) available.push("actual");
        if (Array.isArray((rec as any).lower)) available.push("lower");
        if (Array.isArray((rec as any).upper)) available.push("upper");
        rows = mean.map((v, i) => ({
          time: ts[i],
          mean: v,
          ...(Array.isArray(rec.fitted) ? { fitted: rec.fitted[i] } : {}),
          ...(Array.isArray(rec.actual) ? { actual: rec.actual[i] } : {}),
          ...(Array.isArray((rec as any).lower) ? { lower: (rec as any).lower[i] } : {}),
          ...(Array.isArray((rec as any).upper) ? { upper: (rec as any).upper[i] } : {}),
        }));
      } else {
        // generic JSON
        if (Array.isArray(data)) {
          rows = data as Record<string, unknown>[];
          available = rows.length && typeof rows[0] === "object" ? Object.keys(rows[0] as object) : [];
        } else if (rec) {
          available = Object.keys(rec);
          rows = [rec];
        }
      }

      const requestedCols = [...yColumns, ...(lowerColumn ? [lowerColumn] : []), ...(upperColumn ? [upperColumn] : [])];
      for (const col of requestedCols) {
        // allow "value" as a generic alias when series rows exist
        if (col === "value" && available.includes("value")) continue;
        if (available.length > 0 && !available.includes(col)) {
          throw nodeError(NODE_ERROR.CHART_COLUMN_MISSING, `Chart column not found: ${col}`);
        }
      }
      // xColumn validation: allow "time"/"timestamp" aliases
      let resolvedXColumn = xColumn;
      if (available.length > 0 && !available.includes(resolvedXColumn)) {
        const timeAlias = (resolvedXColumn === "time" && available.includes("timestamp")) || (resolvedXColumn === "timestamp" && available.includes("time"));
        if (timeAlias) {
          // keep alias as requested
        } else if ((resolvedXColumn === "time" || resolvedXColumn === "timestamp") && available.includes("name") && available.includes("value")) {
          // Metrics rows are normalized to {name,value}; default x is not present.
          resolvedXColumn = "name";
        } else if ((resolvedXColumn === "time" || resolvedXColumn === "timestamp") && available.includes("key")) {
          // Predict-style metrics rows keyed by series key.
          resolvedXColumn = "key";
        } else {
          throw nodeError(NODE_ERROR.CHART_COLUMN_MISSING, `Chart x column not found: ${xColumn}`);
        }
      }

      const finalY = yColumns.length ? yColumns : (available.includes("value") ? ["value"] : available.filter((c) => c !== resolvedXColumn && c !== "time" && c !== "timestamp" && c !== "series" && c !== "name" && c !== "index").slice(0, 1));
      const sourceKind = (rec && ((rec as any).kind === "Metrics" || ((rec as any).values && typeof (rec as any).values === "object" && !Array.isArray((rec as any).values) && !Array.isArray((rec as any).series) && !Array.isArray((rec as any).rows) && !Array.isArray((rec as any).mean))))
        ? ((rec as any).kind ?? "Metrics")
        : undefined;
      return {
        chart: {
          kind: "Chart",
          chartType,
          xColumn: resolvedXColumn,
          yColumns: finalY,
          lowerColumn,
          upperColumn,
          yScale,
          legend,
          rows,
          data,
          ...(sourceKind ? { sourceKind } : {}),
        },
      };
    }
    case "download":
    case "output.download": {
      const data = inputs.data ?? inputs.json ?? Object.values(inputs)[0];
      const paramsRec = node.params as Record<string, unknown>;
      const format = String(paramsRec.format ?? "json").toLowerCase();
      if (!["csv", "tsv", "json"].includes(format)) {
        throw nodeError(NODE_ERROR.DOWNLOAD_FORMAT_INVALID, `Unsupported download format: ${format}`);
      }
      const explicitLegacyName = (typeof paramsRec.filename === 'string' && paramsRec.filename.trim() !== '') ? paramsRec.filename : null;
      const canonicalName = (typeof paramsRec.fileName === 'string' && paramsRec.fileName.trim() !== '') ? (paramsRec.fileName as string) : null;
      // Prefer canonical fileName when explicitly set to a non-default value; otherwise honor legacy filename.
      const fileName = String(
        (canonicalName && canonicalName !== 'download') ? canonicalName
          : (explicitLegacyName || canonicalName || 'download')
      );
      const includeMetadata = paramsRec.includeMetadata !== false;
      // Build a downloadable payload representation (no automatic download here; graph/CLI layer handles it).
      let content: string;
      let mime: string;
      const stripMetadataDeep = (value: unknown, seen: WeakSet<object> = new WeakSet()): unknown => {
        if (Array.isArray(value)) return value.map((v) => stripMetadataDeep(v, seen));
        if (!value || typeof value !== "object") return value;
        if (value instanceof BigInt64Array || value instanceof Float64Array || value instanceof Uint32Array || value instanceof Int32Array || value instanceof Uint8Array) return value;
        if (seen.has(value as object)) return "[Circular]";
        seen.add(value as object);
        const out: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
          if (k === "metadata" || k === "meta") continue;
          out[k] = stripMetadataDeep(v, seen);
        }
        seen.delete(value as object);
        return out;
      };

      if (format === "json") {
        let payload: unknown;
        if (includeMetadata) {
          payload = data;
        } else if (data && typeof data === "object" && "rows" in (data as any) && Array.isArray((data as any).rows)) {
          payload = ((data as any).rows as any[]).map((r) => {
            if (!r || typeof r !== "object" || Array.isArray(r)) return r;
            const out: Record<string, unknown> = {};
            for (const [k, v] of Object.entries(r as Record<string, unknown>)) {
              if (k === "metadata" || k === "meta") continue;
              out[k] = v;
            }
            return out;
          });
        } else {
          payload = stripMetadataDeep(data);
        }
        content = JSON.stringify(jsonSafe(payload ?? null), null, 2);
        mime = "application/json";
      } else {
        // CSV/TSV from table/series-like payloads
        const delim = format === "tsv" ? "\t" : ",";
        let rows: Record<string, unknown>[] = [];
        const rec = (data && typeof data === "object") ? (data as Record<string, unknown>) : null;
        const stripMeta = (r: Record<string, unknown>) => {
          if (includeMetadata) return r;
          const out: Record<string, unknown> = {};
          for (const [k, v] of Object.entries(r || {})) {
            if (k === "metadata" || k === "meta") continue;
            out[k] = v;
          }
          return out;
        };
        const isPlainObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
        const flattenSeriesList = (seriesList: any[]) => {
          const outRows: Record<string, unknown>[] = [];
          const dateFeatureKeys: string[] = [];
          const seen = new Set<string>();
          const pointKeys = ["value", "mean", "lower", "upper", "fitted", "actual", "residual", "forecast"];
          for (const s of seriesList) {
            const df = s?.date_features && typeof s.date_features === "object" && !Array.isArray(s.date_features) ? (s.date_features as Record<string, unknown>) : null;
            if (!df) continue;
            for (const k of Object.keys(df)) { if (!seen.has(k)) { seen.add(k); dateFeatureKeys.push(k); } }
          }
          for (let si = 0; si < seriesList.length; si++) {
            const s = (seriesList[si] ?? {}) as any;
            const ts = Array.isArray(s?.timestamps_ms) ? s.timestamps_ms : (Array.isArray(s?.timestamps) ? s.timestamps : []);
            const df = s?.date_features && typeof s.date_features === "object" && !Array.isArray(s.date_features) ? (s.date_features as Record<string, unknown>) : null;
            let n = Array.isArray(ts) ? ts.length : 0;
            for (const k of pointKeys) if (Array.isArray(s[k])) n = Math.max(n, s[k].length);
            for (const k of dateFeatureKeys) if (Array.isArray(df?.[k])) n = Math.max(n, (df![k] as unknown[]).length);
            const keyPairs = Array.isArray(s?.metadata?.key) ? (s.metadata.key as unknown[]) : null;
            const canonicalKey = keyPairs && keyPairs.length > 0
              ? keyPairs.map((p: any) => Array.isArray(p) ? `${String(p[0] ?? "")}=${String(p[1] ?? "")}` : String(p)).join("|")
              : "";
            const seriesKey =
              canonicalKey ||
              (typeof s?.name === "string" && s.name) ||
              (typeof s?.metadata?.series_key === "string" && s.metadata.series_key) ||
              (typeof s?.metadata?.source_column === "string" && s.metadata.source_column) ||
              (typeof s?.metadata?.id === "string" && s.metadata.id) ||
              `series-${si}`;
            for (let i = 0; i < n; i++) {
              const row: Record<string, unknown> = { timestamp: ts[i] };
              if (includeMetadata) row.series_id = seriesKey;
              for (const k of pointKeys) if (Array.isArray(s[k])) row[k] = s[k][i];
              if (!("value" in row) && Array.isArray(s.values)) row.value = s.values[i];
              for (const k of dateFeatureKeys) row[k] = Array.isArray(df?.[k]) ? (df![k] as unknown[])[i] : undefined;
              outRows.push(row);
            }
          }
          return outRows;
        };

        if (rec && Array.isArray(rec.rows)) rows = (rec.rows as Record<string, unknown>[]).map(stripMeta);
        else if (rec && Array.isArray(rec.columns) && ((rec as any).kind === "Table" || !Array.isArray((rec as any).series))) {
          rows = (tableRows(data) as Record<string, unknown>[]).map(stripMeta);
        } else if (isPlainObject(rec) && (rec as any).kind === "Metrics" && Array.isArray((rec as any).series)) {
          // Predict-style Metrics: one row per series.
          rows = ((rec as any).series as any[]).map((m: any) => {
            if (!m || typeof m !== "object" || Array.isArray(m)) return { value: m } as Record<string, unknown>;
            const r: Record<string, unknown> = {};
            for (const [k, v] of Object.entries(m as Record<string, unknown>)) {
              if (!includeMetadata && (k === "metadata" || k === "meta")) continue;
              r[k] = (v && typeof v === "object" && !Array.isArray(v) && !(v instanceof Date)) ? JSON.stringify(jsonSafe(v)) : (Array.isArray(v) ? JSON.stringify(jsonSafe(v)) : v);
            }
            return r;
          });
        } else if (rec && Array.isArray(rec.series)) {
          rows = flattenSeriesList(rec.series as any[]);
        } else if (isPlainObject(rec) && Array.isArray((rec as any).mean)) {
          const mean = (rec as any).mean as unknown[];
          const ts = Array.isArray((rec as any).timestamps) ? ((rec as any).timestamps as unknown[]) : mean.map((_, i) => i);
          const n = Math.max(mean.length, ts.length,
            Array.isArray((rec as any).lower) ? (rec as any).lower.length : 0,
            Array.isArray((rec as any).upper) ? (rec as any).upper.length : 0,
            Array.isArray((rec as any).fitted) ? (rec as any).fitted.length : 0,
            Array.isArray((rec as any).actual) ? (rec as any).actual.length : 0);
          for (let i = 0; i < n; i++) {
            const row: Record<string, unknown> = { time: ts[i], mean: mean[i] };
            if (Array.isArray((rec as any).lower)) row.lower = (rec as any).lower[i];
            if (Array.isArray((rec as any).upper)) row.upper = (rec as any).upper[i];
            if (Array.isArray((rec as any).fitted)) row.fitted = (rec as any).fitted[i];
            if (Array.isArray((rec as any).actual)) row.actual = (rec as any).actual[i];
            rows.push(row);
          }
        } else if (isPlainObject(rec) && Array.isArray((rec as any).values) && Array.isArray((rec as any).actual) && Array.isArray((rec as any).predicted)) {
          const vals = (rec as any).values as unknown[];
          const actual = (rec as any).actual as unknown[];
          const predicted = (rec as any).predicted as unknown[];
          const n = Math.max(vals.length, actual.length, predicted.length);
          for (let i = 0; i < n; i++) rows.push({ index: i, actual: actual[i], predicted: predicted[i], residual: vals[i] });
        } else if (isPlainObject(rec) && ((rec as any).kind === "Metrics" || (isPlainObject((rec as any).values) && !Array.isArray((rec as any).series) && !Array.isArray((rec as any).rows) && !Array.isArray((rec as any).mean) && !Array.isArray((rec as any).columns)))) {
          const values = isPlainObject((rec as any).values) ? ((rec as any).values as Record<string, unknown>) : Object.fromEntries(Object.entries(rec).filter(([k]) => k !== "kind"));
          for (const [name, value] of Object.entries(values)) rows.push({ name, value });
        } else if (isPlainObject(rec) && (rec as any).kind === "Analysis") {
          const per = Array.isArray((rec as any).perSeries) ? ((rec as any).perSeries as any[]) : [];
          for (const item of per) {
            if (!isPlainObject(item)) continue;
            const base: Record<string, unknown> = { seriesKey: (item as any).seriesKey ?? null };
            const stats = isPlainObject((item as any).stats) ? ((item as any).stats as Record<string, unknown>) : null;
            if (stats) {
              for (const [k, v] of Object.entries(stats)) rows.push({ ...base, field: k, value: (v && typeof v === "object") ? JSON.stringify(jsonSafe(v)) : v });
            } else {
              rows.push({ ...base, ...stripMeta(item as Record<string, unknown>) });
            }
          }
          if (rows.length === 0) rows.push({ kind: "Analysis", groupBySeries: (rec as any).groupBySeries ?? null, seriesCount: per.length });
        } else if (isPlainObject(rec) && (rec as any).kind === "Chart" && Array.isArray((rec as any).rows)) {
          rows = ((rec as any).rows as Record<string, unknown>[]).map(stripMeta);
        } else if (Array.isArray(data)) {
          rows = (data as Record<string, unknown>[]).map((r) => (r && typeof r === "object" && !Array.isArray(r) ? stripMeta(r as Record<string, unknown>) : ({ value: r } as any)));
        } else if (rec && Array.isArray(rec.columns)) {
          rows = (tableRows(data) as Record<string, unknown>[]).map(stripMeta);
        } else if (rec) {
          const entries = Object.entries(includeMetadata ? rec : stripMeta(rec));
          const scalarOnly = entries.every(([, v]) => v === null || v === undefined || (typeof v !== "object"));
          if (scalarOnly) {
            rows = [Object.fromEntries(entries)];
          } else {
            rows = entries.map(([key, value]) => ({ key, value: (value && typeof value === "object") ? JSON.stringify(jsonSafe(value)) : value }));
          }
        } else {
          rows = [{ value: data as unknown }];
        }
        const headers = rows.length ? Array.from(rows.reduce((set, r) => { if (r && typeof r === "object" && !Array.isArray(r)) for (const k of Object.keys(r as object)) (set as Set<string>).add(k); return set; }, new Set<string>())) : [];
        const escape = (v: unknown) => {
          if (v && typeof v === "object" && !(v instanceof Date)) {
            const s = JSON.stringify(jsonSafe(v));
            return (s.includes(delim) || s.includes('"') || s.includes("\n")) ? `"${s.replace(/"/g, '""')}"` : s;
          }
          const s = v === null || v === undefined ? "" : String(v);
          return (s.includes(delim) || s.includes('"') || s.includes("\n")) ? `"${s.replace(/"/g, '""')}"` : s;
        };
        const lines = [headers.join(delim), ...rows.map((r) => headers.map((h) => escape((r as any)[h])).join(delim))];
        content = lines.join("\n");
        mime = format === "tsv" ? "text/tab-separated-values" : "text/csv";
      }
      return {
        download: {
          kind: "Download",
          format,
          fileName,
          mime,
          content,
          includeMetadata,
          // no auto-download side effect; UI/CLI performs explicit download/write
        },
      };
    }
    case "meta.assert":
    case "assert":
    case "validate":
    case "log": {
      const data = inputs.data;
      const paramsRec = node.params as Record<string, unknown>;
      const assertions = parseAssertions(paramsRec.assertions);
      const logLevel = String(paramsRec.logLevel ?? "info");
      const result = runAssertions(data, assertions);
      const status = {
        kind: "AssertStatus",
        passed: result.passed,
        ok: result.passed,
        failures: result.failures,
        assertionCount: assertions.length,
        logLevel,
      };
      if (!result.passed) {
        // Fail node on assertion failure.
        throw nodeError(NODE_ERROR.ASSERTION_FAILED, result.failures[0] ?? "Assertion failed");
      }
      return { status, data };
    }
    default:
      throw new Error(`No local executor for ${node.kind}`);
  }
}

/** Build the executor used by the Workflow tab in the app. */
export function createLocalExecutor(options: LocalExecutorOptions): NodeExecutor {
  return async (
    node: GraphNode,
    inputs: Record<string, unknown>,
    context: ExecutorContext,
  ): Promise<Record<string, unknown>> => {
    if (context.signal.aborted) {
      throw new Error("Cancelled by user");
    }
    const manifest = context.manifest;
    if (manifest.source.kind === "Curated") {
      return curatedExecutor(node, inputs, options);
    }
    const raw = manifest.raw;
    if (!raw) {
      throw nodeError(NODE_ERROR.RAW_NODE_GENERATION_FAILED, `Raw node ${manifest.name} has no signature metadata`);
    }
    const wasm = options.wasm;
    if (!wasm) {
      throw nodeError(
        NODE_ERROR.WASM_EXPORT_NOT_FOUND,
        "WASM module is not loaded yet: choose or drop a CSV in Analyse & Predict to retry",
      );
    }
    const fn = (
      wasm as unknown as Record<string, ((...args: unknown[]) => unknown) | undefined>
    )[manifest.name];
    if (typeof fn !== "function") {
      throw nodeError(NODE_ERROR.WASM_EXPORT_NOT_FOUND, `WASM export ${manifest.name} is not available in this build`);
    }
    context.log("debug", `calling wasm.${manifest.name}`);
    let args: unknown[];
    try {
      args = raw.params.map((spec) => {
      const compact = spec.rustType.replace(/\s+/g, "");
      const isArray =
        compact === "&[i64]" || compact === "Vec<i64>" || compact === "&[f64]" || compact === "Vec<f64>" ||
        compact === "&[u32]" || compact === "Vec<u32>" || compact === "&[bool]" || compact === "Vec<bool>";
      // Scalars map to node params; array args map to wired inputs (column/data source).
      const paramKey = `${spec.name}Column`;
      const explicitSelector = isArray
        && Object.prototype.hasOwnProperty.call((node.params as Record<string, unknown>), paramKey)
        && (node.params as Record<string, unknown>)[paramKey] !== undefined
        && (node.params as Record<string, unknown>)[paramKey] !== null
        && String((node.params as Record<string, unknown>)[paramKey]).trim() !== "";
      const columnSelector = isArray
        ? (((node.params as Record<string, unknown>)[paramKey] as string | undefined)
            ?? ((manifest.params.find((p) => p.name === paramKey)?.default as string | undefined))
            ?? (spec.name === "timestamps_ms" ? "time" : "value"))
        : undefined;
      const rawValue = isArray
        ? (inputs[spec.name] !== undefined ? inputs[spec.name] : (node.params as Record<string, unknown>)[spec.name])
        : ((node.params as Record<string, unknown>)[spec.name] !== undefined
            ? (node.params as Record<string, unknown>)[spec.name]
            : inputs[spec.name]);
      const selected = isArray
        ? selectArrayColumn(rawValue, columnSelector ?? (spec.name === "timestamps_ms" ? "time" : "value"), compact, explicitSelector)
        : rawValue;
      return rawArgument(spec.rustType, selected, spec.name, spec.optional);
    });
    } catch (error) {
      if (isNodeExecutionError(error)) throw error;
      const message = error instanceof Error ? error.message : String(error);
      throw nodeError("NODE_FAILED", `raw WASM ${manifest.name} argument error: ${message}`);
    }
    let result: unknown;
    try {
      result = fn.apply(wasm, args);
    } catch (error) {
      if (isNodeExecutionError(error)) throw error;
      const message = error instanceof Error ? error.message : String(error);
      throw nodeError("NODE_FAILED", `raw WASM ${manifest.name} failed: ${message}`);
    }
    const outputType = manifest.outputs[0]?.type ?? "JSON";
    return rawOutput(outputType, raw.returnType, result);
  };
}
