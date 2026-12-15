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
// decimal epoch seconds when the header says so (fractional seconds
// such as `1700000000.5` convert to the nearest millisecond), or ISO
// date/date-time text — parsed through the WASM
// `iso_timestamp_to_epoch_ms` export when the caller injects it (the
// page always does: it awaits the module before parsing a dropped
// file). When no parser is injected (unit tests, direct API use) the
// fallback below is a deterministic UTC parser mirroring the WASM
// subset exactly — never the host `Date.parse`, whose reading of
// naive date-times depends on the host timezone, so an ISO result can
// never depend on load timing or machine locale. Slash-form dates
// (`2024/01/01`) are rejected in both paths: the WASM parser requires
// hyphenated `YYYY-MM-DD`. Seconds headers are recognised explicitly: a known
// timestamp stem (`timestamp`, `epoch`, `time`, `unix_timestamp`, ...)
// with a `_s`/`_second(s)`/`_sec(s)` suffix (`timestamp_s`,
// `epoch_seconds`, `unix_seconds`, ...). An arbitrary first-column header
// that merely ends in `_s` (e.g. `foo_s`) is NOT scaled — it is parsed as
// epoch-ms like any other unrecognised header instead of being silently
// multiplied by 1000.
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

/**
 * Known timestamp-column stems. A header is a timestamp column when it is
 * exactly one of these stems, or a stem plus an explicit unit suffix
 * below. Stems are whitelisted so an unrelated header that merely ends in
 * `_s` never triggers epoch-seconds scaling.
 */
const TIMESTAMP_STEMS = new Set([
  "timestamp",
  "epoch",
  "epoch_time",
  "epoch_timestamp",
  "time",
  "date",
  "datetime",
  "ts",
  "unix",
  "unix_epoch",
  "unix_timestamp",
  "unix_time",
]);

/**
 * Normalise a header cell for classification: split camelCase
 * boundaries (`timestampSeconds` -> `timestamp_seconds`,
 * `epochTimeSeconds` -> `epoch_time_seconds`), collapse every run
 * of separators (underscores, hyphens, spaces) to one `_`, trim
 * edge underscores, lower-case. So spellings a dropped instrument
 * CSV commonly uses — `timestamp-seconds`, `timestamp seconds`,
 * `Timestamp_Seconds` — classify exactly like `timestamp_seconds`,
 * while a bare trailing `s` with no separator (`timestamps`,
 * `times`) still does not pose as a seconds suffix.
 */
function normalizeHeaderName(name: string): string {
  return name
    .trim()
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1_$2")
    .replace(/[^A-Za-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .toLowerCase();
}

const SECONDS_SUFFIXES = ["_seconds", "_second", "_secs", "_sec", "_s"] as const;
const MILLIS_SUFFIXES = ["_milliseconds", "_millisecond", "_ms"] as const;

type TimestampHeaderScale = "seconds" | "milliseconds";

/**
 * Classify a normalised (lower-cased, trimmed) header cell. Returns the
 * numeric scale for recognised timestamp headers — bare stems and
 * millisecond suffixes are epoch-ms, seconds suffixes are epoch-seconds —
 * or `null` when the header does not name a timestamp column.
 */
function classifyTimestampHeader(
  normalizedName: string,
): TimestampHeaderScale | null {
  if (TIMESTAMP_STEMS.has(normalizedName)) {
    return "milliseconds";
  }
  for (const suffix of SECONDS_SUFFIXES) {
    if (
      normalizedName.endsWith(suffix) &&
      TIMESTAMP_STEMS.has(
        normalizedName.slice(0, normalizedName.length - suffix.length),
      )
    ) {
      return "seconds";
    }
  }
  for (const suffix of MILLIS_SUFFIXES) {
    if (
      normalizedName.endsWith(suffix) &&
      TIMESTAMP_STEMS.has(
        normalizedName.slice(0, normalizedName.length - suffix.length),
      )
    ) {
      return "milliseconds";
    }
  }
  return null;
}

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

const DECIMAL_PARTS_RE =
  /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/;

/**
 * Convert a non-integer decimal/exponent timestamp cell to epoch-ms
 * with exact BigInt arithmetic (no double rounding of the mantissa).
 *
 * Epoch-seconds cells may be fractional (`1700000000.5`,
 * `1700000000.123`, `1.7000000005e9`): they are scaled by 1000 and
 * rounded to the nearest millisecond, ties away from zero — the
 * previous implementation rejected every fractional-seconds cell.
 * Epoch-ms cells must still be exact integers (`1700000000000.0` and
 * `1.7e12` are accepted; a sub-millisecond fraction such as
 * `1700000000000.5` ms is rejected, since the axis is integer ms).
 */
function parseDecimalTimestampToMs(
  text: string,
  lineNumber: number,
  secondsScale: boolean,
): bigint {
  const match = DECIMAL_PARTS_RE.exec(text);
  if (!match) {
    throw new Error(
      `CSV line ${lineNumber}: timestamp "${text}" is not a plain decimal number ` +
        `or an ISO date/date-time`,
    );
  }
  const negative = match[1] === "-";
  const intPart = match[2] ?? "";
  const fracPart = match[3] ?? match[4] ?? "";
  const significantDigits = `${intPart}${fracPart}`.replace(/^0+/, "");
  if (significantDigits.length === 0) {
    return 0n;
  }
  const mantissa = BigInt(significantDigits);
  const exponent = match[5] !== undefined ? Number(match[5]) : 0;
  if (!Number.isSafeInteger(exponent)) {
    throw new Error(
      `CSV line ${lineNumber}: timestamp "${text}" is outside the i64 epoch-ms range`,
    );
  }
  // value_in_ms = mantissa * 10^decimalExponent (sign applied later).
  const decimalExponent = exponent - fracPart.length + (secondsScale ? 3 : 0);

  const checkRange = (magnitude: bigint): bigint => {
    const value = negative ? -magnitude : magnitude;
    if (value < I64_MIN || value > I64_MAX) {
      throw new Error(
        `CSV line ${lineNumber}: timestamp "${text}" is outside the i64 epoch-ms range`,
      );
    }
    return value;
  };

  if (decimalExponent >= 0) {
    // mantissa >= 1, so an exponent of 19+ already exceeds i64 max
    // (9.22e18 < 1e19); guard before computing a huge power of ten.
    if (decimalExponent > 18) {
      throw new Error(
        `CSV line ${lineNumber}: timestamp "${text}" is outside the i64 epoch-ms range`,
      );
    }
    return checkRange(mantissa * 10n ** BigInt(decimalExponent));
  }

  const divisorDigits = -decimalExponent;
  if (!secondsScale) {
    // Epoch-ms must be an exact integer: a fractional remainder is a
    // sub-millisecond timestamp this integer-ms axis cannot hold.
    if (divisorDigits > significantDigits.length + 1) {
      throw new Error(
        `CSV line ${lineNumber}: timestamp "${text}" is not an integer epoch-ms value`,
      );
    }
    const divisor = 10n ** BigInt(divisorDigits);
    if (mantissa % divisor !== 0n) {
      throw new Error(
        `CSV line ${lineNumber}: timestamp "${text}" is not an integer epoch-ms value`,
      );
    }
    return checkRange(mantissa / divisor);
  }

  // Fractional epoch-seconds: round to the nearest millisecond, ties
  // away from zero (0.0005s = 0.5ms rounds up in magnitude).
  if (divisorDigits > significantDigits.length + 1) {
    // Magnitude below 0.05ms: rounds to 0ms. (This also avoids
    // computing 10**huge for absurd exponents like 1e-999999999.)
    return 0n;
  }
  const divisor = 10n ** BigInt(divisorDigits);
  let quotient = mantissa / divisor;
  const remainder = mantissa % divisor;
  if (remainder * 2n >= divisor) {
    quotient += 1n;
  }
  return checkRange(quotient);
}

function isIsoLikeDate(text: string): boolean {
  return /^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}.*)?$/.test(text);
}

const ISO_FALLBACK_RE =
  /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,3}))?)?(Z|[+-]\d{2}:\d{2}|[+-]\d{4})?)?$/;

function isLeapYear(year: number): boolean {
  return (year % 4 === 0 && year % 100 !== 0) || year % 400 === 0;
}

function daysInMonth(year: number, month: number): number {
  if (month === 2) {
    return isLeapYear(year) ? 29 : 28;
  }
  return month === 4 || month === 6 || month === 9 || month === 11 ? 30 : 31;
}

/** Days from civil date to epoch day (1970-01-01 = 0), Howard Hinnant's algorithm. */
function daysFromCivil(year: number, month: number, day: number): number {
  const shiftedYear = month <= 2 ? year - 1 : year;
  const era = Math.floor(shiftedYear / 400);
  const yearOfEra = shiftedYear - era * 400;
  const monthPrime = month > 2 ? month - 3 : month + 9;
  const dayOfYear = Math.floor((153 * monthPrime + 2) / 5) + day - 1;
  const dayOfEra =
    yearOfEra * 365 +
    Math.floor(yearOfEra / 4) -
    Math.floor(yearOfEra / 100) +
    dayOfYear;
  return era * 146097 + dayOfEra - 719468;
}

/**
 * Deterministic UTC fallback for ISO text when no WASM parser is
 * injected: the same documented subset the WASM export accepts
 * (`YYYY-MM-DD` optionally followed by `[T ]HH:MM[:SS[.fff]]` and an
 * optional `Z` or `±HH:MM`/`±HHMM` offset; a text without an offset is
 * read as UTC; leap second 60 and fractional seconds beyond
 * millisecond precision are rejected). Returns `null` for anything
 * outside that subset or with out-of-range components. Hand-rolled
 * epoch-day arithmetic (no `Date.parse`/`Date.UTC`) so the result is
 * identical on every host and at every load moment.
 */
function parseIsoTimestampUtcFallback(text: string): bigint | null {
  const match = ISO_FALLBACK_RE.exec(text.trim());
  if (!match) {
    return null;
  }
  const year = Number(match[1] as string);
  const month = Number(match[2] as string);
  const day = Number(match[3] as string);
  if (month < 1 || month > 12 || day < 1 || day > daysInMonth(year, month)) {
    return null;
  }
  const hour = match[4] !== undefined ? Number(match[4]) : 0;
  const minute = match[5] !== undefined ? Number(match[5]) : 0;
  const second = match[6] !== undefined ? Number(match[6]) : 0;
  if (hour > 23 || minute > 59 || second > 59) {
    return null;
  }
  const millisecond =
    match[7] !== undefined ? Number((match[7] as string).padEnd(3, "0")) : 0;
  let offsetMs = 0n;
  const offsetText = match[8];
  if (offsetText !== undefined && offsetText !== "Z") {
    const sign = offsetText.startsWith("-") ? -1n : 1n;
    const digits = offsetText.slice(1).replace(":", "");
    const offsetHour = Number(digits.slice(0, 2));
    const offsetMinute = Number(digits.slice(2, 4));
    if (offsetHour > 23 || offsetMinute > 59) {
      return null;
    }
    offsetMs =
      sign * BigInt(offsetHour * 60 + offsetMinute) * 60_000n;
  }
  const msOfDay = BigInt(((hour * 60 + minute) * 60 + second) * 1000 + millisecond);
  return BigInt(daysFromCivil(year, month, day)) * 86_400_000n + msOfDay - offsetMs;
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
    // Decimal/exponent forms: epoch-seconds cells may be fractional
    // (converted to the nearest ms); epoch-ms cells must still be
    // exact integers (`1700000000000.0` from a spreadsheet is fine).
    return parseDecimalTimestampToMs(text, lineNumber, secondsScale);
  }
  if (isIsoLikeDate(text)) {
    if (isoToEpochMs) {
      // The WASM export is the calendar authority for ISO text (leap
      // seconds rejected, no host-engine drift); let its [CODE] error
      // propagate with the line number attached by the caller.
      return isoToEpochMs(text);
    }
    // No injected parser: deterministic UTC fallback mirroring the
    // WASM subset (never host `Date.parse`, whose naive-datetime
    // reading depends on the host timezone and would make the result
    // depend on whether the WASM module had loaded yet).
    const parsed = parseIsoTimestampUtcFallback(text);
    if (parsed !== null) {
      return parsed;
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
    const normalized = firstCells.map((name) => normalizeHeaderName(name));
    const scales = normalized.map(classifyTimestampHeader);
    const found = scales.findIndex((scale) => scale !== null);
    timestampIndex = found >= 0 ? found : 0;
    // Only an explicitly recognised seconds header scales by 1000. An
    // unrecognised fallback header (timestampIndex 0 by position) never
    // scales, whatever suffix it happens to end with.
    secondsScale = found >= 0 && scales[found] === "seconds";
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
