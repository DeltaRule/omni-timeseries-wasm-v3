// Small formatting helpers shared by the pipeline, the showcase and the UI.

/** Format a finite number compactly; pass non-finite text through. */
export function formatNumber(value: number, digits = 3): string {
  if (!Number.isFinite(value)) {
    return String(value);
  }
  if (Math.abs(value) >= 10000) {
    return value.toLocaleString("en-GB", {
      maximumFractionDigits: digits,
      minimumFractionDigits: 0,
    });
  }
  return value.toFixed(digits);
}

export function formatInt(value: number): string {
  return Math.round(value).toLocaleString("en-GB");
}

/**
 * Format epoch-ms (bigint or number) as a UTC date label.
 *
 * The label is date-only (`YYYY-MM-DD`) for midnight instants, and
 * includes the time of day at escalating precision otherwise: always
 * `HH:MM`, plus `:SS` when the seconds component is non-zero and `.sss`
 * when milliseconds are non-zero, so minute/hourly/secondly points stay
 * distinguishable instead of collapsing onto one repeated date. Pass
 * `includeTime` explicitly to override the per-instant default — the
 * chart builders do, using `timestampsNeedTimeLabels` so a
 * daily-or-coarser series keeps compact date-only labels even when its
 * samples sit at a fixed time of day.
 */
export function formatDateMs(
  timestampMs: bigint | number,
  includeTime?: boolean,
): string {
  const ms = typeof timestampMs === "bigint" ? Number(timestampMs) : timestampMs;
  if (!Number.isFinite(ms)) {
    return String(timestampMs);
  }
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) {
    return String(timestampMs);
  }
  const seconds = date.getUTCSeconds();
  const milliseconds = date.getUTCMilliseconds();
  const isMidnight =
    date.getUTCHours() === 0 &&
    date.getUTCMinutes() === 0 &&
    seconds === 0 &&
    milliseconds === 0;
  const showTime = includeTime ?? !isMidnight;
  if (!showTime) {
    return utcDateKeyOf(date);
  }
  const pad2 = (value: number): string => String(value).padStart(2, "0");
  let label = `${utcDateKeyOf(date)} ${pad2(date.getUTCHours())}:${pad2(date.getUTCMinutes())}`;
  if (seconds !== 0 || milliseconds !== 0) {
    label += `:${String(seconds).padStart(2, "0")}`;
  }
  if (milliseconds !== 0) {
    label += `.${String(milliseconds).padStart(3, "0")}`;
  }
  return label;
}

const DAY_MS = 86_400_000;

/**
 * `YYYY-MM-DD` built from the UTC components (never by slicing
 * `toISOString()`): expanded years (≥ 10000 or < 0) serialise with a
 * sign and six digits (`+010000-01-15`, `-000001-01-15`), so fixed
 * slices truncate the day and read garbage as the time. Years
 * 0–9999 are zero-padded to four digits; outside that range the
 * ISO expanded form is used (sign + at least six digits).
 */
export function utcDateKeyOf(date: Date): string {
  const year = date.getUTCFullYear();
  const yearText =
    year >= 0 && year <= 9999
      ? String(year).padStart(4, "0")
      : `${year < 0 ? "-" : "+"}${String(Math.abs(year)).padStart(6, "0")}`;
  const month = String(date.getUTCMonth() + 1).padStart(2, "0");
  const day = String(date.getUTCDate()).padStart(2, "0");
  return `${yearText}-${month}-${day}`;
}

/**
 * Whether chart labels for a chronological timestamp axis need the time of
 * day. True when the axis is sub-daily: two samples share a UTC date, or a
 * consecutive gap is shorter than a day (minute/hourly/secondly data). A
 * daily-or-coarser axis (including daily samples at a fixed time of day)
 * keeps compact date-only labels. A lone non-midnight sample still gets a
 * time label so its position is not silently truncated.
 */
export function timestampsNeedTimeLabels(
  timestamps: readonly (bigint | number)[],
): boolean {
  if (timestamps.length === 0) {
    return false;
  }
  const toMs = (value: bigint | number): number =>
    typeof value === "bigint" ? Number(value) : value;
  if (timestamps.length === 1) {
    const only = toMs(timestamps[0] as bigint | number);
    return Number.isFinite(only) && ((only % DAY_MS) + DAY_MS) % DAY_MS !== 0;
  }
  const utcDateKey = (ms: number): string | null => {
    if (!Number.isFinite(ms)) {
      return null;
    }
    const date = new Date(ms);
    // Finite-but-out-of-JS-range instants have no ISO date; formatDateMs
    // falls back to the raw value for those, so they never "share a date".
    // Component-built (not sliced) so expanded years compare correctly.
    return Number.isNaN(date.getTime()) ? null : utcDateKeyOf(date);
  };
  let previousMs = toMs(timestamps[0] as bigint | number);
  let previousDate = utcDateKey(previousMs);
  for (let i = 1; i < timestamps.length; i += 1) {
    const currentMs = toMs(timestamps[i] as bigint | number);
    if (!Number.isFinite(currentMs)) {
      continue;
    }
    const currentDate = utcDateKey(currentMs);
    if (currentDate !== null && currentDate === previousDate) {
      return true;
    }
    previousDate = currentDate;
    if (Number.isFinite(previousMs) && currentMs - previousMs > 0 && currentMs - previousMs < DAY_MS) {
      return true;
    }
    previousMs = currentMs;
  }
  return false;
}

/**
 * Indices to plot from a series of `length` points under a hard cap of
 * `maxPoints`: always the first point and always the final point, never
 * more than `maxPoints` points.
 *
 * The stride is `ceil((length - 1) / (maxPoints - 1))` — the smallest
 * stride whose strided walk can reach the last index within the cap.
 * (The naive `floor(length / maxPoints)` stride both exceeds the cap —
 * length 1000 with cap 240 strides by 4 and plots 250 points — and, not
 * landing on `length - 1`, drops the tail point entirely.) Appending
 * the final index when the walk misses it cannot break the cap here:
 * that happens only when `floor((length - 1) / stride) < maxPoints - 1`.
 */
export function stridedIndices(length: number, maxPoints: number): number[] {
  if (!Number.isFinite(length) || length <= 0) {
    return [];
  }
  const count = Math.floor(length);
  const cap = Math.floor(maxPoints);
  if (!Number.isFinite(cap) || cap <= 1) {
    return [0];
  }
  if (count <= cap) {
    return Array.from({ length: count }, (_, i) => i);
  }
  const stride = Math.max(1, Math.ceil((count - 1) / (cap - 1)));
  const indices: number[] = [];
  for (let i = 0; i < count; i += stride) {
    indices.push(i);
  }
  if (indices[indices.length - 1] !== count - 1) {
    indices.push(count - 1);
  }
  return indices;
}

/** Human label for a millisecond duration (gaps, windows, buckets). */
export function formatDurationMs(ms: bigint | number): string {
  const value = typeof ms === "bigint" ? Number(ms) : ms;
  if (!Number.isFinite(value)) {
    return String(ms);
  }
  const abs = Math.abs(value);
  if (abs >= 86_400_000 && Number.isInteger(value / 86_400_000)) {
    return `${value / 86_400_000}d`;
  }
  if (abs >= 3_600_000 && Number.isInteger(value / 3_600_000)) {
    return `${value / 3_600_000}h`;
  }
  if (abs >= 60_000 && Number.isInteger(value / 60_000)) {
    return `${value / 60_000}m`;
  }
  return `${formatInt(value)}ms`;
}

/**
 * Short label for a measured function runtime. Unlike `formatDurationMs`
 * (calendar gaps, whole milliseconds), this keeps sub-millisecond
 * resolution: WASM calls on the bundled fixtures often finish in
 * microseconds, and rounding those to "0ms" would hide the timing the
 * showcase displays.
 */
export function formatRunDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) {
    return String(ms);
  }
  if (ms < 0.001) {
    return "<0.001 ms";
  }
  // Pick each unit from the *rounded* value: 0.99996 ms rounds to
  // "1000.0 µs" and 999.96 ms to "1000.0 ms", so a value that rounds up
  // to the next unit is promoted instead of printing 1000.0 of the
  // smaller one.
  const micros = ms * 1000;
  const microDigits = ms < 0.01 ? 2 : 1;
  if (ms < 1 && Number(micros.toFixed(microDigits)) < 1000) {
    return `${micros.toFixed(microDigits)} µs`;
  }
  const milliDigits = ms < 10 ? 2 : 1;
  if (ms < 1000 && Number(ms.toFixed(milliDigits)) < 1000) {
    return `${ms.toFixed(milliDigits)} ms`;
  }
  return `${(ms / 1000).toFixed(2)} s`;
}

/**
 * Extract the stable machine-readable code from a WASM boundary error of
 * the form `[CODE] message` (see docs/api-reference.md §1.1). Returns the
 * code or `null` when the message carries no such prefix.
 */
export function extractErrorCode(message: string): string | null {
  const match = String(message).match(/^\[([A-Z][A-Z_]*)\] /);
  return match ? match[1] : null;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
