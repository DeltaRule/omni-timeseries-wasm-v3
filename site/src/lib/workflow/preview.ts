// Output preview/download helpers for workflow node outputs.
//
// Payloads are loosely typed (TimeSeriesSet, Dataset, Table, Forecast, ...);
// these helpers normalise them into rows + columns for CSV/TSV/JSON previews
// and into Recharts-friendly series for the Graph tab. Sampling is applied to
// previews only; downloads serialise the full payload.

export interface PreviewColumn {
  key: string;
  label: string;
}

export interface PreviewTable {
  columns: PreviewColumn[];
  rows: Array<Record<string, unknown>>;
}

export interface PreviewSeries {
  name: string;
  timestamps: Array<number | bigint>;
  values: Array<number | null>;
  lower?: Array<number | null>;
  upper?: Array<number | null>;
}

/** Coerce a timestamp to ISO-8601 UTC. */
function bigintToEpochMs(value: bigint): bigint {
  const abs = value < 0n ? -value : value;
  // Heuristic based on epoch magnitudes:
  // - ns epoch (2020s) is ~19 digits (>= 1e17)
  // - us epoch (2020s) is ~16 digits (>= 1e14)
  // - ms epoch (2020s) is ~13 digits
  // Values outside JS safe-integer range cannot be represented precisely as
  // millisecond Numbers, so scale ns/us down to ms with BigInt arithmetic.
  if (abs >= 100_000_000_000_000_000n) return value / 1_000_000n; // ns -> ms
  if (abs >= 100_000_000_000_000n) return value / 1_000n; // us -> ms
  return value; // ms
}

export function isoTimestamp(value: unknown): string {
  if (value === null || value === undefined) return "";
  try {
    if (typeof value === "bigint") {
      // Avoid Number(bigint) precision loss for large timestamps.
      const msBig = bigintToEpochMs(value);
      const maxSafe = BigInt(Number.MAX_SAFE_INTEGER);
      const minSafe = BigInt(Number.MIN_SAFE_INTEGER);
      if (msBig > maxSafe || msBig < minSafe) {
        // Still out of range after scaling; fall back to string.
        return String(value);
      }
      const ms = Number(msBig);
      if (Number.isFinite(ms)) {
        const date = new Date(ms);
        if (Number.isFinite(date.getTime())) return date.toISOString();
      }
      return String(value);
    }
    if (typeof value === "number") {
      if (Number.isFinite(value)) {
        const date = new Date(value);
        if (Number.isFinite(date.getTime())) return date.toISOString();
      }
      return String(value);
    }
    if (value instanceof Date) {
      if (Number.isFinite(value.getTime())) return value.toISOString();
      return String(value);
    }
    return String(value);
  } catch {
    return String(value);
  }
}

function asSeriesEntries(payload: unknown): Array<{ name: string; timestamps: Array<number | bigint>; values: Array<number | null> }> {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return [];
  const record = payload as { series?: unknown };
  if (!Array.isArray(record.series)) return [];
  return record.series.map((raw, index) => {
    try {
      const entry =
        raw && typeof raw === "object" && !Array.isArray(raw)
          ? (raw as { name?: unknown; timestamps_ms?: unknown; timestamps?: unknown; values?: unknown })
          : {};
      const timestamps = (Array.isArray((entry as any).timestamps_ms)
        ? (entry as any).timestamps_ms
        : Array.isArray((entry as any).timestamps)
          ? (entry as any).timestamps
          : []) as Array<number | bigint>;
      const values = (Array.isArray((entry as any).values) ? (entry as any).values : []) as Array<number | null>;
      return {
        name: typeof (entry as any).name === "string" ? (entry as any).name : `series-${index}`,
        timestamps: Array.isArray(timestamps) ? timestamps : [],
        values: Array.isArray(values) ? values : [],
      };
    } catch {
      return { name: `series-${index}`, timestamps: [], values: [] };
    }
  });
}

function isTimestampKey(key: string): boolean {
  const k = key.toLowerCase();
  return k === "timestamp" || k === "timestamp_ms" || k === "time" || k === "ts" || k === "datetime";
}

function normalizeTimestampValue(key: string, value: unknown): unknown {
  if (!isTimestampKey(key)) return value;
  if (value === null || value === undefined) return value;
  // Only normalize epoch-like timestamps (number/bigint/Date) or numeric strings.
  if (typeof value === "number" || typeof value === "bigint" || value instanceof Date) {
    return isoTimestamp(value);
  }
  if (typeof value === "string") {
    const trimmed = value.trim();
    if (trimmed !== "" && /^-?\d+$/.test(trimmed)) {
      // Preserve precision for bigint-like integer strings.
      try {
        const asBig = BigInt(trimmed);
        // Heuristic: treat as epoch ms when it looks like ms magnitude.
        // (>= 10 digits) or any integer string used as timestamp value.
        if (trimmed.replace('-', '').length >= 10) return isoTimestamp(asBig);
        // small integers: still treat as epoch ms for timestamp-named columns
        return isoTimestamp(Number(trimmed));
      } catch {
        return value;
      }
    }
    // Already ISO or other string - leave as-is.
    return value;
  }
  return value;
}

function normalizeRowTimestamps(row: Record<string, unknown>): Record<string, unknown> {
  let changed = false;
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(row)) {
    const nv = normalizeTimestampValue(k, v);
    if (nv !== v) changed = true;
    out[k] = nv;
  }
  return changed ? out : row;
}

function tableColumnsFromPayload(payload: unknown): PreviewTable | null {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return null;
  const record = payload as { columns?: unknown; rows?: unknown };
  try {
    if (Array.isArray(record.columns)) {
      const columns = record.columns as Array<{ name?: string; values?: unknown[] }>;
      const keys = columns.map((c, i) => (c && typeof c === "object" ? (c.name ?? `column_${i}`) : `column_${i}`));
      const length = columns.reduce((m, c) => Math.max(m, Array.isArray(c?.values) ? c.values.length : 0), 0);
      const rows = Array.from({ length }, (_, i) => {
        const row: Record<string, unknown> = {};
        columns.forEach((c, ci) => {
          const key = keys[ci];
          const raw = Array.isArray(c?.values) ? (c.values[i] ?? null) : null;
          row[key] = normalizeTimestampValue(String(key), raw);
        });
        return row;
      });
      return { columns: keys.map((k) => ({ key: String(k), label: String(k) })), rows };
    }
    if (Array.isArray(record.rows)) {
      const rows = record.rows
        .filter((r) => r && typeof r === "object" && !Array.isArray(r))
        .map((r) => normalizeRowTimestamps(r as Record<string, unknown>));
      const keys: string[] = [];
      const seen = new Set<string>();
      for (const row of rows) {
        for (const k of Object.keys(row)) {
          if (!seen.has(k)) {
            seen.add(k);
            keys.push(k);
          }
        }
      }
      return { columns: keys.map((k) => ({ key: k, label: k })), rows };
    }
  } catch {
    return null;
  }
  return null;
}

/** Normalise an arbitrary payload into a preview table. */
export function payloadToTable(payload: unknown, maxPoints?: number): PreviewTable {
  return payloadToTableImpl(payload, maxPoints);
}

function payloadToTableImpl(payload: unknown, maxPoints?: number): PreviewTable {
  // Table payload
  const table = tableColumnsFromPayload(payload);
  if (table) {
    const rows = typeof maxPoints === "number" ? table.rows.slice(0, maxPoints) : table.rows;
    return { columns: table.columns, rows };
  }

  // TimeSeriesSet / Dataset
  const series = asSeriesEntries(payload);
  if (series.length > 0) {
    const keys = ["timestamp", ...series.map((s) => s.name)];
    const keyOf = (ts: unknown) => {
      if (typeof ts === 'bigint') return `b:${ts.toString()}`;
      if (typeof ts === 'number') return `n:${String(ts)}`;
      return `s:${String(ts ?? '')}`;
    };
    // Align by timestamp so heterogeneous series don't misalign by index.
    const seen = new Map<string, { label: string; sortTs: unknown }>();
    for (const s of series) {
      const tsArr = Array.isArray(s.timestamps) ? s.timestamps : [];
      for (const ts of tsArr) {
        const k = keyOf(ts);
        if (!seen.has(k)) seen.set(k, { label: isoTimestamp(ts), sortTs: ts });
      }
    }
    const entries = Array.from(seen.entries()).map(([k, v]) => ({ k, ...v }));
    entries.sort((a, b) => {
      const av = a.sortTs;
      const bv = b.sortTs;
      if (typeof av === 'bigint' || typeof bv === 'bigint') {
        const aB = typeof av === 'bigint' ? bigintToEpochMs(av) : (typeof av === 'number' && Number.isFinite(av) ? BigInt(Math.trunc(av)) : null);
        const bB = typeof bv === 'bigint' ? bigintToEpochMs(bv) : (typeof bv === 'number' && Number.isFinite(bv) ? BigInt(Math.trunc(bv)) : null);
        if (aB !== null && bB !== null) {
          if (aB < bB) return -1;
          if (aB > bB) return 1;
          if (typeof av === 'number' && typeof bv === 'number') return av - bv;
          return 0;
        }
      }
      if (typeof av === 'number' && typeof bv === 'number') return av - bv;
      return a.label < b.label ? -1 : a.label > b.label ? 1 : 0;
    });
    const limited = typeof maxPoints === 'number' ? entries.slice(0, Math.max(0, maxPoints)) : entries;
    const indexByKey = new Map(limited.map((e, idx) => [e.k, idx]));
    const rows: Array<Record<string, unknown>> = limited.map((e) => {
      const row: Record<string, unknown> = { timestamp: e.label };
      for (const s of series) row[s.name] = null;
      return row;
    });
    for (const s of series) {
      const tsArr = Array.isArray(s.timestamps) ? s.timestamps : [];
      const vals = Array.isArray(s.values) ? s.values : [];
      const len = Math.min(tsArr.length, vals.length);
      for (let i = 0; i < len; i++) {
        const idx = indexByKey.get(keyOf(tsArr[i]));
        if (idx === undefined) continue;
        rows[idx][s.name] = vals[i] ?? null;
      }
    }
    return { columns: keys.map((k) => ({ key: k, label: k })), rows };
  }

  // Forecast
  const f = payload as { timestamps?: unknown[]; mean?: unknown[]; lower?: unknown[]; upper?: unknown[]; fitted?: unknown[]; actual?: unknown[] };
  if (Array.isArray(f?.mean) && Array.isArray(f?.timestamps)) {
    const rows = f.timestamps.map((ts, i) => ({
      timestamp: isoTimestamp(ts),
      mean: (f.mean as unknown[])?.[i] ?? null,
      lower: (f.lower as unknown[])?.[i] ?? null,
      upper: (f.upper as unknown[])?.[i] ?? null,
      fitted: (f.fitted as unknown[])?.[i] ?? null,
      actual: (f.actual as unknown[])?.[i] ?? null,
    }));
    // Compute columns from the full payload so preview and full download
    // agree on schema even when non-null values appear after the sample window.
    const keys = ["timestamp", "mean", "lower", "upper", "fitted", "actual"].filter((k) =>
      rows.some((r) => (r as Record<string, unknown>)[k] !== null && (r as Record<string, unknown>)[k] !== undefined),
    );
    // ensure timestamp+mean
    if (!keys.includes("timestamp")) keys.unshift("timestamp");
    if (!keys.includes("mean")) keys.push("mean");
    const sliced = typeof maxPoints === "number" ? rows.slice(0, maxPoints) : rows;
    return { columns: keys.map((k) => ({ key: k, label: k })), rows: sliced };
  }

  // Metrics
  const m = payload as { values?: Record<string, unknown> };
  if (m?.values && typeof m.values === "object" && !Array.isArray(m.values)) {
    const rows = Object.entries(m.values).map(([k, v]) => ({ metric: k, value: v }));
    const sliced = typeof maxPoints === "number" ? rows.slice(0, maxPoints) : rows;
    return { columns: [{ key: "metric", label: "metric" }, { key: "value", label: "value" }], rows: sliced };
  }

  // Array of records (or primitives)
  if (Array.isArray(payload)) {
    const recordRows = payload.filter(
      (r): r is Record<string, unknown> => r !== null && typeof r === "object" && !Array.isArray(r),
    );
    const isRecordArray = recordRows.length > 0 && recordRows.length === payload.length;
    if (isRecordArray) {
      const normalized = recordRows.map((r) => normalizeRowTimestamps(r));
      const keys: string[] = [];
      const seen = new Set<string>();
      for (const row of normalized) {
        for (const k of Object.keys(row)) {
          if (!seen.has(k)) {
            seen.add(k);
            keys.push(k);
          }
        }
      }
      const sliced = typeof maxPoints === "number" ? normalized.slice(0, maxPoints) : normalized;
      return { columns: keys.map((k) => ({ key: k, label: k })), rows: sliced };
    }
    const rows = payload.map((v) => ({ value: v }));
    const sliced = typeof maxPoints === "number" ? rows.slice(0, maxPoints) : rows;
    return { columns: [{ key: "value", label: "value" }], rows: sliced };
  }

  // Scalar / object
  if (payload !== null && typeof payload === "object" && !Array.isArray(payload)) {
    const entries = Object.entries(payload as Record<string, unknown>);
    const rows = entries.map(([k, v]) => {
      if (typeof v === "object" && v !== null) {
        try {
          return { key: k, value: JSON.stringify(v, (_kk, vv) => (typeof vv === "bigint" ? vv.toString() : vv)) };
        } catch {
          return { key: k, value: String(v) };
        }
      }
      return { key: k, value: v };
    });
    const sliced = typeof maxPoints === "number" ? rows.slice(0, maxPoints) : rows;
    return { columns: [{ key: "key", label: "key" }, { key: "value", label: "value" }], rows: sliced };
  }

  if (payload === undefined || payload === null) {
    return { columns: [], rows: [] };
  }
  return { columns: [{ key: "value", label: "value" }], rows: [{ value: payload }] };
}

export function previewRowCount(table: PreviewTable): number {
  return table.rows.length;
}

/** Count rows a payload would produce without materializing full row objects. */
export function payloadRowCount(payload: unknown): number {
  try {
    if (payload === undefined || payload === null) return 0;
    if (Array.isArray(payload)) return payload.length;
    if (typeof payload !== 'object') return 1;

    const record = payload as Record<string, unknown>;

    // Columnar table payload.
    if (Array.isArray(record.columns)) {
      const columns = record.columns as Array<{ values?: unknown[] }>;
      return columns.reduce((m, c) => Math.max(m, Array.isArray(c?.values) ? c.values.length : 0), 0);
    }

    // Row-based table payload.
    if (Array.isArray(record.rows)) return (record.rows as unknown[]).length;

    // TimeSeriesSet / Dataset.
    if (Array.isArray(record.series)) {
      const series = asSeriesEntries(payload);
      if (series.length === 0) return 0;
      if (series.length === 1) return series[0]?.timestamps.length ?? 0;
      const keyOf = (ts: unknown) => {
        if (typeof ts === 'bigint') return `b:${ts.toString()}`;
        if (typeof ts === 'number') return `n:${String(ts)}`;
        return `s:${String(ts ?? '')}`;
      };
      const seen = new Set<string>();
      for (const s of series) {
        const tsArr = Array.isArray(s.timestamps) ? s.timestamps : [];
        for (const ts of tsArr) seen.add(keyOf(ts));
      }
      return seen.size;
    }

    // Forecast.
    const f = record as { timestamps?: unknown[]; mean?: unknown[] };
    if (Array.isArray(f.mean) && Array.isArray(f.timestamps)) return f.timestamps.length;

    // Metrics.
    const m = record as { values?: unknown };
    if (m?.values && typeof m.values === 'object' && !Array.isArray(m.values)) {
      return Object.keys(m.values as Record<string, unknown>).length;
    }

    // Generic object.
    return Object.keys(record).length;
  } catch {
    return 0;
  }
}

function hasNumericValues(arr: unknown): boolean {
  return Array.isArray(arr) && arr.some((v) => typeof v === "number" && Number.isFinite(v));
}

export function isGraphablePayload(payload: unknown): boolean {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return false;
  const p = payload as { series?: unknown; mean?: unknown; timestamps?: unknown; lower?: unknown; upper?: unknown };
  if (Array.isArray(p.series)) {
    // TimeSeriesSet/Dataset: graphable only when at least one series has
    // timestamps and numeric values (not just structural shape).
    return p.series.some((s) => {
      if (!s || typeof s !== "object" || Array.isArray(s)) return false;
      const entry = s as { values?: unknown; timestamps?: unknown; timestamps_ms?: unknown };
      const hasTs = Array.isArray(entry.timestamps) || Array.isArray(entry.timestamps_ms);
      return hasTs && hasNumericValues(entry.values);
    });
  }
  if (Array.isArray(p.mean) && Array.isArray(p.timestamps)) {
    // Forecast: graphable only when numeric series data is present.
    return hasNumericValues(p.mean) || hasNumericValues(p.lower) || hasNumericValues(p.upper);
  }
  return false;
}

export function payloadToSeries(payload: unknown): PreviewSeries[] {
  try {
    const series = asSeriesEntries(payload);
    if (series.length > 0) {
      return series.map((s) => ({
        name: s.name,
        timestamps: Array.isArray(s.timestamps) ? s.timestamps : [],
        values: Array.isArray(s.values) ? s.values : [],
      }));
    }
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) return [];
    const f = payload as { timestamps?: unknown[]; mean?: unknown[]; lower?: unknown[]; upper?: unknown[] };
    if (Array.isArray(f.mean) && Array.isArray(f.timestamps)) {
      return [
        {
          name: "mean",
          timestamps: f.timestamps as Array<number | bigint>,
          values: f.mean as Array<number | null>,
          lower: Array.isArray(f.lower) ? (f.lower as Array<number | null>) : undefined,
          upper: Array.isArray(f.upper) ? (f.upper as Array<number | null>) : undefined,
        },
      ];
    }
    return [];
  } catch {
    return [];
  }
}

function sanitizeForJson(value: unknown, seen: WeakSet<object> = new WeakSet()): unknown {
  if (typeof value === "bigint") return value.toString();
  if (Array.isArray(value)) {
    if (seen.has(value)) throw new Error("Cyclic payload cannot be serialized");
    seen.add(value);
    return value.map((item) => sanitizeForJson(item, seen));
  }
  if (value && typeof value === "object") {
    if (seen.has(value as object)) throw new Error("Cyclic payload cannot be serialized");
    seen.add(value as object);
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      out[k] = sanitizeForJson(v, seen);
    }
    return out;
  }
  return value;
}

export function serializePayload(
  payload: unknown,
  format: "csv" | "tsv" | "json",
  maxPoints?: number | { maxPoints?: number; previewMaxPoints?: number },
): string {
  return serializePayloadImpl(payload, format, maxPoints);
}

function serializePayloadImpl(
  payload: unknown,
  format: "csv" | "tsv" | "json",
  maxPoints?: number | { maxPoints?: number; previewMaxPoints?: number },
): string {
  const resolvedMax =
    typeof maxPoints === "number"
      ? maxPoints
      : maxPoints !== undefined && typeof maxPoints === "object"
        ? maxPoints.maxPoints ?? maxPoints.previewMaxPoints
        : undefined;
  if (format === "json") {
    const table = payloadToTable(payload, resolvedMax);
    // JSON preview is pretty-printed record array
    return JSON.stringify(sanitizeForJson(table.rows), null, 2);
  }
  const delimiter = format === "tsv" ? "\t" : ",";
  const table = payloadToTable(payload, resolvedMax);
  const escape = (value: unknown) => {
    let text = value === null || value === undefined ? "" : String(value);
    // Formula-injection protection (hardened for leading whitespace).
    // Prefix dangerous spreadsheet formula leaders, including values that
    // start like numbers but contain formula operators (e.g. -1+2).
    const trimmed = text.trimStart();
    const isPlainNumber = /^-?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/.test(trimmed);
    if (/^[=+@\t\r\n]/.test(trimmed) || (trimmed.startsWith("-") && !isPlainNumber)) {
      text = `'${text}`;
    }
    if (text.includes(delimiter) || text.includes('"') || text.includes("\n")) {
      return `"${text.replace(/"/g, '""')}"`;
    }
    return text;
  };
  const lines = [table.columns.map((c) => escape(c.label)).join(delimiter)];
  for (const row of table.rows) {
    lines.push(table.columns.map((c) => escape(row[c.key])).join(delimiter));
  }
  return lines.join("\n");
}

export function samplePayload(payload: unknown, maxPoints: number): unknown {
  if (maxPoints < 0) maxPoints = 0;
  if (Array.isArray(payload)) {
    return payload.slice(0, maxPoints);
  }
  if (!payload || typeof payload !== "object") return payload;
  const p = payload as Record<string, unknown>;

  // Columnar table payload.
  if (Array.isArray(p.columns) && (p.columns as unknown[]).every((c) => c && typeof c === "object" && Array.isArray((c as { values?: unknown }).values))) {
    const columns = (p.columns as Array<{ name?: string; values?: unknown[] }>).map((c) => ({
      ...c,
      values: Array.isArray(c.values) ? c.values.slice(0, maxPoints) : c.values,
    }));
    return { ...p, columns };
  }

  // Row-based table payload.
  if (Array.isArray(p.rows)) {
    return { ...p, rows: (p.rows as unknown[]).slice(0, maxPoints) };
  }

  // TimeSeriesSet / Dataset.
  if (Array.isArray(p.series)) {
    const series = (p.series as Array<Record<string, unknown>>).map((s) => {
      const next: Record<string, unknown> = { ...s };
      if (Array.isArray(s.timestamps)) next.timestamps = (s.timestamps as unknown[]).slice(0, maxPoints);
      if (Array.isArray(s.timestamps_ms)) next.timestamps_ms = (s.timestamps_ms as unknown[]).slice(0, maxPoints);
      if (Array.isArray(s.values)) next.values = (s.values as unknown[]).slice(0, maxPoints);
      return next;
    });
    return { ...p, series };
  }

  // Forecast payload.
  if (Array.isArray(p.timestamps) && Array.isArray(p.mean)) {
    const slice = (v: unknown) => (Array.isArray(v) ? (v as unknown[]).slice(0, maxPoints) : v);
    return {
      ...p,
      timestamps: slice(p.timestamps),
      mean: slice(p.mean),
      lower: slice(p.lower),
      upper: slice(p.upper),
      fitted: slice(p.fitted),
      actual: slice(p.actual),
    };
  }

  return payload;
}

/**
 * Build merged chart rows for multi-series/forecast graph rendering.
 * Aligns series by timestamp (not by array index) so series with different
 * timestamp grids don't get misaligned. Returns rows shaped as:
 *   { t: <iso label>, [seriesName]: value, band?: [lower, upper] }
 */
export function buildGraphChartData(series: PreviewSeries[], limit?: number): Record<string, unknown>[] {
  if (!Array.isArray(series) || series.length === 0) return [];
  const keyOf = (ts: unknown) => {
    if (typeof ts === 'bigint') return `b:${ts.toString()}`;
    if (typeof ts === 'number') return `n:${String(ts)}`;
    return `s:${String(ts ?? '')}`;
  };
  const seen = new Map<string, { label: string; sortTs: unknown }>();
  for (const s of series) {
    const tsArr = Array.isArray(s?.timestamps) ? s.timestamps : [];
    for (let i = 0; i < tsArr.length; i++) {
      const ts = tsArr[i];
      const k = keyOf(ts);
      if (!seen.has(k)) {
        seen.set(k, { label: isoTimestamp(ts), sortTs: ts });
      }
    }
  }
  const entries = Array.from(seen.entries()).map(([k, v]) => ({ k, ...v }));
  entries.sort((a, b) => {
    const av = a.sortTs;
    const bv = b.sortTs;
    if (typeof av === 'bigint' || typeof bv === 'bigint') {
      // Compare in epoch-ms bigint space to avoid Number(bigint) precision loss.
      const aB =
        typeof av === 'bigint'
          ? bigintToEpochMs(av)
          : typeof av === 'number' && Number.isFinite(av)
            ? BigInt(Math.trunc(av))
            : null;
      const bB =
        typeof bv === 'bigint'
          ? bigintToEpochMs(bv)
          : typeof bv === 'number' && Number.isFinite(bv)
            ? BigInt(Math.trunc(bv))
            : null;
      if (aB !== null && bB !== null) {
        if (aB < bB) return -1;
        if (aB > bB) return 1;
        // Tie-break on fractional numeric component if both are finite numbers.
        if (typeof av === 'number' && typeof bv === 'number') return av - bv;
        return 0;
      }
    }
    if (typeof av === 'number' && typeof bv === 'number') return av - bv;
    return a.label < b.label ? -1 : a.label > b.label ? 1 : 0;
  });
  const selected = typeof limit === 'number' && limit >= 0 ? entries.slice(0, limit) : entries;
  const indexByKey = new Map(selected.map((e, idx) => [e.k, idx]));

  // Forecast band lives on series[0].
  const s0 = series[0];
  const hasBand = Array.isArray(s0?.lower) && Array.isArray(s0?.upper)
    && (s0.lower as unknown[]).some((v) => v !== null && v !== undefined)
    && (s0.upper as unknown[]).some((v) => v !== null && v !== undefined);

  const rows: Record<string, unknown>[] = selected.map((e) => {
    const row: Record<string, unknown> = { t: e.label };
    for (const s of series) row[s.name] = null;
    if (hasBand) row.band = null;
    return row;
  });

  for (const s of series) {
    const tsArr = Array.isArray(s?.timestamps) ? s.timestamps : [];
    const vals = Array.isArray(s?.values) ? s.values : [];
    const len = Math.min(tsArr.length, vals.length);
    for (let i = 0; i < len; i++) {
      const idx = indexByKey.get(keyOf(tsArr[i]));
      if (idx === undefined) continue;
      rows[idx][s.name] = vals[i] ?? null;
    }
  }
  if (hasBand && s0) {
    const tsArr = Array.isArray(s0.timestamps) ? s0.timestamps : [];
    const lowers = Array.isArray(s0.lower) ? s0.lower : [];
    const uppers = Array.isArray(s0.upper) ? s0.upper : [];
    const len = Math.min(tsArr.length, lowers.length, uppers.length);
    for (let i = 0; i < len; i++) {
      const idx = indexByKey.get(keyOf(tsArr[i]));
      if (idx === undefined) continue;
      rows[idx].band = [lowers[i] ?? null, uppers[i] ?? null];
    }
  }
  return rows;
}

export function sanitizeFilenameSegment(value: string, fallback = "unnamed"): string {
  // Remove control chars and path separators; keep readable chars.
  const cleaned = String(value ?? "")
    .replace(/[\u0000-\u001f\u007f]/g, "_")
    .replace(/[\\/<>:"|?*]/g, "_")
    .replace(/\.\./g, "_")
    .trim();
  // Avoid empty / dot-only segments.
  const dotted = cleaned.replace(/^\.+$/, "_");
  const safe = dotted.slice(0, 120) || fallback;
  return safe;
}

export function buildDownloadFilename(
  workflowName: string,
  nodeId: string,
  port: string,
  format: "csv" | "tsv" | "json",
): string {
  return `${sanitizeFilenameSegment(workflowName, "workflow")}__${sanitizeFilenameSegment(nodeId, "node")}__${sanitizeFilenameSegment(port, "output")}.${format}`;
}

export function downloadText(filename: string, text: string, mime = "text/plain"): void {
  if (typeof document === "undefined") return;
  let url: string | null = null;
  try {
    const blob = new Blob([text], { type: mime });
    url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    try {
      anchor.href = url;
      // Defense-in-depth: never allow path/control chars in download names.
      anchor.download = filename.replace(/[\u0000-\u001f\u007f]/g, "_").replace(/[\\/<>:"|?*]/g, "_");
      document.body.appendChild(anchor);
      anchor.click();
    } finally {
      if (anchor.parentNode) anchor.parentNode.removeChild(anchor);
    }
  } catch {
    throw new Error("DOWNLOAD_FAILED");
  } finally {
    if (url) {
      setTimeout(() => URL.revokeObjectURL(url as string), 0);
    }
  }
}

export function fileExtension(format: "csv" | "tsv" | "json"): string {
  return format;
}
