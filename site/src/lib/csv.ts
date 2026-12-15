// Drop-in CSV parsing for user-supplied files.
//
// Accepted shapes (the page must simply work when a CSV is dropped in):
//
//   * the repository's own bundled shape: header `timestamp_ms,value`
//     with decimal epoch-ms timestamps;
//   * any header row naming a timestamp column (`timestamp_ms`,
//     `timestamp`, `time`, `date`, `datetime`, `ts`, ...) plus one or
//     more numeric value columns — extra columns become extra series
//     for the multi-series exports;
//   * a headerless file whose first row already parses as data.
//
// Timestamp cells may be decimal epoch milliseconds (the crate's axis),
// decimal epoch seconds when the header says so (`timestamp_s`,
// `epoch_s`, ...), or ISO date/date-time text — parsed through the WASM
// `iso_timestamp_to_epoch_ms` export when the module is loaded (the
// caller injects it), falling back to `Date.parse`.
//
// Value cells may be plain decimal numbers or a missing marker (`""`,
// `NA`, `N/A`, `NaN`, `null`, `none`) which becomes `NaN`: the pipeline
// then fills missing samples explicitly through the WASM
// `impute_series` / `interpolate_series` exports instead of the parser
// silently inventing a 0. Hex/radix forms are rejected, mirroring the
// demo/ parser's hardening. Rows do NOT need to be sorted or unique:
// the cleaning pipeline sorts and de-duplicates them explicitly.

export interface ParsedCsv {
  /** Epoch-ms timestamps per row, in file order (may be unsorted). */
  timestamps: bigint[];
  /** Names of the value columns (at least one). */
  columnNames: string[];
  /** One Float64Array per value column, aligned with `timestamps`. */
  columns: Float64Array[];
  rowCount: number;
}

export type IsoParser = (text: string) => bigint;

const MAX_ROWS = 1_000_000;
const DECIMAL_INTEGER_RE = /^[+-]?\d+$/;
const DECIMAL_NUMBER_RE =
  /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const I64_MIN = -(2n ** 63n);
const I64_MAX = 2n ** 63n - 1n;
const MISSING_TOKENS = new Set(["", "na", "n/a", "nan", "null", "none"]);
const TIMESTAMP_HEADER_NAMES = new Set([
  "timestamp_ms",
  "timestamp",
  "time",
  "date",
  "datetime",
  "ts",
  "epoch_ms",
  "epoch",
  "timestamp_s",
  "epoch_s",
  "time_s",
]);

/** Split one CSV line, honouring double-quoted fields and `""` escapes. */
export function splitCsvLine(line: string): string[] {
  const fields: string[] = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i] as string;
    if (inQuotes) {
      if (ch === '"') {
        if (line[i + 1] === '"') {
          current += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        current += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ",") {
      fields.push(current);
      current = "";
    } else {
      current += ch;
    }
  }
  fields.push(current);
  return fields;
}

function parseValueCell(
  text: string,
  lineNumber: number,
): number {
  if (MISSING_TOKENS.has(text.toLowerCase())) {
    return Number.NaN;
  }
  if (!DECIMAL_NUMBER_RE.test(text)) {
    throw new Error(
      `CSV line ${lineNumber}: value "${text}" is not a plain decimal number ` +
        `(or a missing marker such as NA / an empty cell)`,
    );
  }
  const value = Number(text);
  if (!Number.isFinite(value)) {
    throw new Error(`CSV line ${lineNumber}: value "${text}" is not finite`);
  }
  return value;
}

function isIsoLikeDate(text: string): boolean {
  return /^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}.*)?$/.test(text) || /^\d{4}\/\d{2}\/\d{2}$/.test(text);
}

function parseTimestampCell(
  text: string,
  lineNumber: number,
  secondsScale: boolean,
  isoToEpochMs?: IsoParser,
): bigint {
  if (DECIMAL_INTEGER_RE.test(text)) {
    let value = BigInt(text);
    if (secondsScale) {
      value *= 1000n;
    }
    if (value < I64_MIN || value > I64_MAX) {
      throw new Error(
        `CSV line ${lineNumber}: timestamp "${text}" is outside the i64 epoch-ms range`,
      );
    }
    return value;
  }
  if (DECIMAL_NUMBER_RE.test(text)) {
    // A fractional/exponent numeric timestamp is only acceptable when it
    // is an exact integer (e.g. `1700000000000.0` from a spreadsheet).
    const numeric = Number(text);
    if (Number.isFinite(numeric) && Number.isInteger(numeric)) {
      let value = BigInt(Math.trunc(numeric));
      if (secondsScale) {
        value *= 1000n;
      }
      if (value < I64_MIN || value > I64_MAX) {
        throw new Error(
          `CSV line ${lineNumber}: timestamp "${text}" is outside the i64 epoch-ms range`,
        );
      }
      return value;
    }
    throw new Error(
      `CSV line ${lineNumber}: timestamp "${text}" is not an integer epoch-ms value`,
    );
  }
  if (isIsoLikeDate(text)) {
    if (isoToEpochMs) {
      // The WASM export is the calendar authority for ISO text (leap
      // seconds rejected, no host-engine drift); let its [CODE] error
      // propagate with the line number attached by the caller.
      return isoToEpochMs(text);
    }
    const parsed = Date.parse(text);
    if (!Number.isNaN(parsed)) {
      return BigInt(Math.trunc(parsed));
    }
  }
  throw new Error(
    `CSV line ${lineNumber}: timestamp "${text}" is neither a decimal ` +
      `epoch-ms integer nor an ISO date/date-time`,
  );
}

function cellParsesAsData(
  timestampText: string,
  valueTexts: string[],
  isoToEpochMs?: IsoParser,
): boolean {
  try {
    parseTimestampCell(timestampText, 0, false, isoToEpochMs);
  } catch {
    return false;
  }
  return valueTexts.some(
    (valueText) =>
      MISSING_TOKENS.has(valueText.toLowerCase()) ||
      DECIMAL_NUMBER_RE.test(valueText),
  );
}

/**
 * Parse dropped/bundled CSV text into typed columns. Throws a plain
 * Error naming the offending line on malformed rows; the page catches
 * it and keeps running.
 */
export function parseDroppedCsv(
  text: string,
  options?: { isoToEpochMs?: IsoParser },
): ParsedCsv {
  const isoToEpochMs = options?.isoToEpochMs;
  const lines: { lineNumber: number; text: string }[] = [];
  text.split(/\r?\n/).forEach((line, index) => {
    if (line.trim().length > 0) {
      lines.push({ lineNumber: index + 1, text: line });
    }
  });
  if (lines.length === 0) {
    throw new Error("CSV is empty: no header or rows found");
  }

  const firstCells = splitCsvLine((lines[0] as { text: string }).text).map((c) =>
    c.trim(),
  );
  const firstLineNumber = (lines[0] as { lineNumber: number }).lineNumber;
  const headerless = cellParsesAsData(firstCells[0] ?? "", firstCells.slice(1), isoToEpochMs);

  let timestampIndex = 0;
  let columnNames: string[] = [];
  let secondsScale = false;
  let dataStart = 0;

  if (!headerless) {
    const normalized = firstCells.map((name) => name.toLowerCase());
    const found = normalized.findIndex((name) =>
      TIMESTAMP_HEADER_NAMES.has(name),
    );
    timestampIndex = found >= 0 ? found : 0;
    const timestampHeader =
      normalized[timestampIndex] ?? "timestamp_ms";
    secondsScale =
      timestampHeader.endsWith("_s") &&
      timestampHeader !== "timestamp_ms";
    columnNames = firstCells
      .map((name, index) => (index === timestampIndex ? null : name || `value${index}`))
      .filter((name): name is string => name !== null);
    dataStart = 1;
  }

  const timestamps: bigint[] = [];
  const columnValues: number[][] = [];
  for (let i = dataStart; i < lines.length; i += 1) {
    const { lineNumber, text: line } = lines[i] as {
      lineNumber: number;
      text: string;
    };
    if (timestamps.length >= MAX_ROWS) {
      throw new Error(
        `CSV has more than ${MAX_ROWS} data rows; split or downsample the file first`,
      );
    }
    const cells = splitCsvLine(line).map((c) => c.trim());
    const expected = headerless
      ? firstCells.length
      : timestampIndex >= 0
        ? columnNames.length + 1
        : 0;
    if (cells.length !== expected || cells.length < 2) {
      throw new Error(
        `CSV line ${lineNumber}: expected ${headerless ? expected : "the header's column count"} comma-separated fields, got ${cells.length}: "${line}"`,
      );
    }
    const timestampText = cells[timestampIndex] ?? "";
    let timestamp: bigint;
    try {
      timestamp = parseTimestampCell(
        timestampText,
        lineNumber,
        secondsScale,
        isoToEpochMs,
      );
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      // The WASM ISO parser can only fail on ISO-shaped text; rethrow
      // its message with line context instead of a generic one.
      if (isIsoLikeDate(timestampText) && detail.startsWith("[")) {
        throw new Error(`CSV line ${lineNumber}: ${detail}`);
      }
      throw error;
    }
    const values: number[] = [];
    for (let c = 0; c < cells.length; c += 1) {
      if (c === timestampIndex) {
        continue;
      }
      values.push(parseValueCell(cells[c] ?? "", lineNumber));
    }
    if (columnValues.length === 0) {
      for (let c = 0; c < values.length; c += 1) {
        columnValues.push([]);
        if (headerless) {
          columnNames.push(`value${c + 1}`);
        }
      }
    }
    timestamps.push(timestamp);
    values.forEach((value, c) => {
      (columnValues[c] as number[]).push(value);
    });
  }

  if (timestamps.length === 0) {
    throw new Error(
      headerless
        ? "CSV has no data rows"
        : `CSV starting at line ${firstLineNumber} has a header but no data rows`,
    );
  }
  if (columnNames.length === 0) {
    throw new Error("CSV has a timestamp column but no value column");
  }

  return {
    timestamps,
    columnNames,
    columns: columnValues.map((values) => Float64Array.from(values)),
    rowCount: timestamps.length,
  };
}
