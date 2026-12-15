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

/** Format epoch-ms (bigint or number) as a UTC `YYYY-MM-DD` label. */
export function formatDateMs(timestampMs: bigint | number): string {
  const ms = typeof timestampMs === "bigint" ? Number(timestampMs) : timestampMs;
  if (!Number.isFinite(ms)) {
    return String(timestampMs);
  }
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) {
    return String(timestampMs);
  }
  return date.toISOString().slice(0, 10);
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
