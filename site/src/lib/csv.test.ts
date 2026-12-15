import { describe, expect, it } from "vitest";

import { detectCsvDelimiter, parseDroppedCsv, splitCsvLine } from "./csv";

describe("parseDroppedCsv", () => {
  it("parses the bundled timestamp_ms,value shape", () => {
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n0,10\n2678400000,20.5\n5097600000,1e2\n",
    );
    expect(parsed.columnNames).toEqual(["value"]);
    expect(parsed.timestamps).toEqual([0n, 2678400000n, 5097600000n]);
    expect([...(parsed.columns[0] as Float64Array)]).toEqual([10, 20.5, 100]);
  });

  it("accepts a renamed timestamp header anywhere and extra value columns", () => {
    const parsed = parseDroppedCsv("temp,date,pressure\n1.5,2024-01-01,100\n2.5,2024-02-01,101\n");
    expect(parsed.columnNames).toEqual(["temp", "pressure"]);
    expect(parsed.timestamps).toEqual([
      BigInt(Date.UTC(2024, 0, 1)),
      BigInt(Date.UTC(2024, 1, 1)),
    ]);
    expect([...(parsed.columns[1] as Float64Array)]).toEqual([100, 101]);
  });

  it("uses the injected ISO parser (the WASM export) for ISO timestamps", () => {
    const seen: string[] = [];
    const parsed = parseDroppedCsv("date,value\n2024-01-01,7\n2024-01-02,8\n", {
      isoToEpochMs: (text) => {
        seen.push(text);
        return BigInt(Date.parse(text));
      },
    });
    expect(seen).toEqual(["2024-01-01", "2024-01-02"]);
    expect(parsed.timestamps[0]).toBe(BigInt(Date.UTC(2024, 0, 1)));
  });

  it("parses ISO timestamps deterministically as UTC without an injected parser", () => {
    // Regression (load-timing): the fallback used to be host
    // `Date.parse`, which reads a naive date-time in the *local*
    // timezone — the same CSV parsed before the WASM module loaded
    // gave different timestamps than after. The fallback now mirrors
    // the WASM subset in UTC, on every host.
    const cases: [string, bigint][] = [
      ["2024-01-01", BigInt(Date.UTC(2024, 0, 1))],
      ["2024-01-01T12:30:45", BigInt(Date.UTC(2024, 0, 1, 12, 30, 45))],
      ["2024-01-01 12:30", BigInt(Date.UTC(2024, 0, 1, 12, 30))],
      ["2024-01-01T12:30:45.25Z", BigInt(Date.UTC(2024, 0, 1, 12, 30, 45, 250))],
      ["2024-01-01T12:00:00+02:00", BigInt(Date.UTC(2024, 0, 1, 10))],
      ["2024-01-01T12:00:00-0530", BigInt(Date.UTC(2024, 0, 1, 17, 30))],
      ["2024-02-29", BigInt(Date.UTC(2024, 1, 29))], // leap day
      ["0001-01-01", -62135596800000n],
    ];
    for (const [cell, expected] of cases) {
      const parsed = parseDroppedCsv(`date,value\n${cell},1\n`);
      expect(parsed.timestamps, cell).toEqual([expected]);
    }
    // The injected-parser path must agree for the same texts.
    for (const [cell, expected] of cases) {
      const parsed = parseDroppedCsv(`date,value\n${cell},1\n`, {
        isoToEpochMs: () => expected,
      });
      expect(parsed.timestamps, cell).toEqual([expected]);
    }
  });

  it("rejects ISO texts the WASM parser rejects, even without an injected parser", () => {
    for (const cell of [
      "2023-02-29", // not a leap year
      "2024-02-30",
      "2024-13-01",
      "2024-01-01T24:00:00",
      "2016-12-31T23:59:60Z", // leap second: no epoch-ms value
      "2024-01-01T12:00:00.1234Z", // sub-millisecond fraction
      "2024/01/01", // slash form: WASM requires hyphens
    ]) {
      expect(() => parseDroppedCsv(`date,value\n${cell},1\n`), cell).toThrow(
        /CSV line 2/,
      );
    }
  });

  it("scales epoch-seconds headers by 1000 but leaves epoch-ms alone", () => {
    const seconds = parseDroppedCsv("timestamp_s,value\n1700000000,1\n");
    expect(seconds.timestamps).toEqual([1700000000000n]);
    const millis = parseDroppedCsv("timestamp_ms,value\n1700000000,1\n");
    expect(millis.timestamps).toEqual([1700000000n]);
  });

  it("recognises the common *_seconds/*_second and unix epoch-seconds headers", () => {
    for (const header of [
      "timestamp_seconds",
      "timestamp_second",
      "epoch_seconds",
      "epoch_second",
      "unix_seconds",
      "unix_second",
      "unix_timestamp_s",
      "unix_timestamp_seconds",
      "unix_time_s",
      "time_seconds",
      "ts_s",
    ]) {
      const parsed = parseDroppedCsv(`${header},value\n1700000000,1\n`);
      expect(parsed.timestamps, header).toEqual([1700000000000n]);
    }
    // Millisecond spellings of the same stems stay unscaled.
    for (const header of ["epoch_ms", "unix_ms", "unix_timestamp_ms", "time_ms"]) {
      const parsed = parseDroppedCsv(`${header},value\n1700000000,1\n`);
      expect(parsed.timestamps, header).toEqual([1700000000n]);
    }
  });

  it("recognises camelCase, hyphenated, spaced and epoch_time/unix_epoch seconds headers", () => {
    // Regression (real-WASM probe): fractional-second cells under
    // `timestampSeconds`, `timestamp-seconds` or `epoch_time_s` were
    // rejected as fractional epoch-ms because only underscore-split
    // spellings of a fixed stem list classified as seconds.
    for (const header of [
      "timestampSeconds",
      "timestamp-seconds",
      "timestamp seconds",
      "Timestamp_Seconds",
      "epoch_time_s",
      "epochTimeSeconds",
      "unix_epoch_s",
      "unix-epoch-seconds",
      "EpochTimestampS",
    ]) {
      const parsed = parseDroppedCsv(`${header},value\n1700000000.5,1\n`);
      expect(parsed.timestamps, header).toEqual([1700000000500n]);
    }
    // CamelCase millisecond spellings stay unscaled.
    for (const header of ["timestampMs", "epochTimeMs", "unixEpochMs"]) {
      const parsed = parseDroppedCsv(`${header},value\n1700000000,1\n`);
      expect(parsed.timestamps, header).toEqual([1700000000n]);
    }
    // A bare plural is not a seconds suffix: no separator, no scaling.
    for (const header of ["timestamps", "times"]) {
      const parsed = parseDroppedCsv(`${header},value\n1700000000,1\n`);
      expect(parsed.timestamps, header).toEqual([1700000000n]);
    }
  });

  it("does not scale arbitrary first-column headers that merely end in _s", () => {
    for (const header of ["foo_s", "elapsed_s", "units_s"]) {
      const parsed = parseDroppedCsv(`${header},value\n1700000000,1\n`);
      expect(parsed.timestamps, header).toEqual([1700000000n]);
      expect(parsed.columnNames).toEqual(["value"]);
    }
  });

  it("converts fractional epoch-seconds to the nearest millisecond", () => {
    // Regression: fractional-seconds cells were rejected outright
    // ("not an integer epoch-ms value") even under an explicit
    // seconds header, so ordinary instrument CSVs could not be dropped in.
    const cases: [string, string][] = [
      ["1700000000.5", "1700000000500"],
      ["1700000000.123", "1700000000123"],
      ["1700000000.000", "1700000000000"],
      ["1700000000.1234", "1700000000123"], // 0.4ms below .1235: rounds down
      ["1700000000.1235", "1700000000124"], // exact .5ms tie: away from zero
      ["1700000000.9999", "1700000001000"], // rounding carries into the second
      ["-0.5", "-500"],
      ["-1.2345", "-1235"], // pre-1970: tie rounds away from zero
      ["1.7000000005e9", "1700000000500"],
      ["1700000000.5e0", "1700000000500"],
      [".5", "500"],
      ["1700000000.", "1700000000000"],
    ];
    for (const [cell, expected] of cases) {
      for (const header of ["timestamp_s", "timestamp_seconds", "unix_seconds"]) {
        const parsed = parseDroppedCsv(`${header},value\n${cell},1\n`);
        expect(parsed.timestamps, `${header} ${cell}`).toEqual([BigInt(expected)]);
      }
    }
  });

  it("still rejects fractional epoch-ms but accepts integer-valued decimal ms", () => {
    for (const cell of ["1700000000000.5", "1700000000000.25", "1000.5"]) {
      expect(
        () => parseDroppedCsv(`timestamp_ms,value\n${cell},1\n`),
        cell,
      ).toThrow(/not an integer epoch-ms value/);
      // An arbitrary *_s header is not a seconds header: no scaling,
      // so a fractional cell is a fractional-ms error there too.
      expect(() => parseDroppedCsv(`foo_s,value\n${cell},1\n`)).toThrow(
        /not an integer epoch-ms value/,
      );
    }
    // Spreadsheet-style integer-valued forms stay accepted (exact
    // BigInt conversion, no double rounding of the mantissa).
    expect(parseDroppedCsv("timestamp_ms,value\n1700000000000.0,1\n").timestamps).toEqual([
      1700000000000n,
    ]);
    expect(parseDroppedCsv("timestamp_ms,value\n1.7e12,1\n").timestamps).toEqual([
      1700000000000n,
    ]);
    expect(parseDroppedCsv("timestamp_s,value\n1700000000.0,1\n").timestamps).toEqual([
      1700000000000n,
    ]);
    // Out-of-i64-range decimal timestamps are range errors, not crashes.
    expect(() => parseDroppedCsv("timestamp_s,value\n9999999999999999.5,1\n")).toThrow(
      /outside the i64 epoch-ms range/,
    );
    expect(() => parseDroppedCsv("timestamp_ms,value\n1e30,1\n")).toThrow(
      /outside the i64 epoch-ms range/,
    );
  });

  it("turns missing markers into NaN instead of inventing zeroes", () => {
    const parsed = parseDroppedCsv(
      "timestamp_ms,value\n0,1\n1000,\n2000,NA\n3000,NaN\n4000,3\n",
    );
    const values = parsed.columns[0] as Float64Array;
    expect(values[0]).toBe(1);
    expect(Number.isNaN(values[1])).toBe(true);
    expect(Number.isNaN(values[2])).toBe(true);
    expect(Number.isNaN(values[3])).toBe(true);
    expect(values[4]).toBe(3);
  });

  it("allows unsorted and duplicated rows (the pipeline cleans them explicitly)", () => {
    const parsed = parseDroppedCsv("timestamp_ms,value\n2000,2\n1000,1\n1000,9\n");
    expect(parsed.timestamps).toEqual([2000n, 1000n, 1000n]);
    expect(parsed.rowCount).toBe(3);
  });

  it("supports headerless files whose first row is already data", () => {
    const parsed = parseDroppedCsv("1000,5\n2000,6\n");
    expect(parsed.columnNames).toEqual(["value1"]);
    expect(parsed.timestamps).toEqual([1000n, 2000n]);
  });

  it("rejects hex values, empty files, header-only files and ragged rows by line", () => {
    expect(() => parseDroppedCsv("timestamp_ms,value\n0,0x10\n")).toThrow(
      /CSV line 2/,
    );
    expect(() => parseDroppedCsv("")).toThrow(/CSV is empty/);
    expect(() => parseDroppedCsv("timestamp_ms,value\n")).toThrow(/no data rows/);
    expect(() => parseDroppedCsv("timestamp_ms,value\n0,1,2\n")).toThrow(
      /CSV line 2/,
    );
    expect(() => parseDroppedCsv("timestamp_ms,value\nsoon,1\n")).toThrow(
      /CSV line 2/,
    );
  });

  it("honours quoted fields in splitCsvLine", () => {
    expect(splitCsvLine('a,"b,c","d""e"')).toEqual(["a", "b,c", 'd"e']);
  });

  it("parses semicolon-delimited files (incl. decimal commas)", () => {
    // Regression: only comma was recognised, so `;`-delimited exports
    // (common in European locales) were rejected outright.
    const parsed = parseDroppedCsv("timestamp_ms;value\n0;1,5\n1000;2,25\n");
    expect(parsed.columnNames).toEqual(["value"]);
    expect(parsed.timestamps).toEqual([0n, 1000n]);
    expect([...(parsed.columns[0] as Float64Array)]).toEqual([1.5, 2.25]);
    expect(parsed.ignoredColumns).toEqual([]);
  });

  it("parses decimal-comma fractional epoch-seconds timestamps under semicolon and tab delimiters", () => {
    // Regression (real-WASM probe): a semicolon `timestamp_seconds`
    // file with `1700000000,5` threw at line 2 because
    // parseTimestampCell never applied normalizeDecimalComma (unlike
    // parseValueCell), despite semicolon sniffing plus fractional-
    // seconds support both being advertised.
    const semicolon = parseDroppedCsv(
      "timestamp_seconds;value\n1700000000,5;1,5\n1700000001,25;2\n",
    );
    expect(semicolon.timestamps).toEqual([1700000000500n, 1700000001250n]);
    expect([...(semicolon.columns[0] as Float64Array)]).toEqual([1.5, 2]);

    const tab = parseDroppedCsv(
      "timestamp_seconds\tvalue\n1700000000,5\t1\n1700000000,001\t2\n",
    );
    expect(tab.timestamps).toEqual([1700000000500n, 1700000000001n]);

    // Integer-valued decimal-comma epoch-ms is accepted too, and a
    // headerless decimal-comma row still parses as data (not a header)
    // because cellParsesAsData threads the delimiter through.
    const millis = parseDroppedCsv("timestamp_ms;value\n1700000000000,0;7\n");
    expect(millis.timestamps).toEqual([1700000000000n]);
    const headerless = parseDroppedCsv(
      "1700000000000,0;5;6\n1700000001000,0;7;8\n",
    );
    expect(headerless.columnNames).toEqual(["value1", "value2"]);
    expect(headerless.timestamps).toEqual([1700000000000n, 1700000001000n]);

    // A fractional decimal-comma epoch-ms cell is still rejected as
    // sub-millisecond, not silently rounded or mis-scaled.
    expect(() =>
      parseDroppedCsv("timestamp_ms;value\n1700000000000,5;1\n"),
    ).toThrow(/not an integer epoch-ms value/);
  });

  it("parses tab-delimited files", () => {
    const parsed = parseDroppedCsv("date\tvalue\n2024-01-01\t7\n2024-01-02\t8\n");
    expect(parsed.columnNames).toEqual(["value"]);
    expect(parsed.timestamps).toEqual([
      BigInt(Date.UTC(2024, 0, 1)),
      BigInt(Date.UTC(2024, 0, 2)),
    ]);
    expect([...(parsed.columns[0] as Float64Array)]).toEqual([7, 8]);
  });

  it("parses quoted multiline fields in an extra text column", () => {
    // Regression: records were split per physical line, so a quoted
    // field containing a newline broke the row (and every line after).
    const text =
      'timestamp_ms,value,label\n0,10,"first line\nsecond, with comma"\n1000,20,plain\n2000,30,"also ""quoted"""\n';
    const parsed = parseDroppedCsv(text);
    expect(parsed.columnNames).toEqual(["value"]);
    expect(parsed.ignoredColumns).toEqual(["label"]);
    expect(parsed.timestamps).toEqual([0n, 1000n, 2000n]);
    expect([...(parsed.columns[0] as Float64Array)]).toEqual([10, 20, 30]);
  });

  it("reports the record-start line for errors after a multiline field", () => {
    // Record 2 spans physical lines 2-3 (quoted newline in the label),
    // so the ragged record after it starts on line 4 — and the width
    // error must name that line, not a line-shifted one.
    const text = 'timestamp_ms;value;label\n0;10;"a\nb"\n1000;20\n';
    expect(() => parseDroppedCsv(text)).toThrow(/CSV line 4/);
  });

  it("ignores an extra text column anywhere when a numeric column exists", () => {
    // Regression: every non-timestamp column was treated as numeric,
    // so a label/notes column rejected the whole file.
    const parsed = parseDroppedCsv(
      "id,timestamp_ms,label,value,source\nrow-a,1000,alpha,1.5,lab\nrow-b,2000,beta,2.5,lab\n",
    );
    expect(parsed.columnNames).toEqual(["value"]);
    expect(parsed.ignoredColumns).toEqual(["id", "label", "source"]);
    expect(parsed.timestamps).toEqual([1000n, 2000n]);
    expect([...(parsed.columns[0] as Float64Array)]).toEqual([1.5, 2.5]);
    // Headerless with a text column: first column is still the axis.
    const bare = parseDroppedCsv("1000,hello,5\n2000,world,6\n");
    expect(bare.columnNames).toEqual(["value1"]);
    expect(bare.ignoredColumns).toEqual(["column2"]);
    expect([...(bare.columns[0] as Float64Array)]).toEqual([5, 6]);
  });

  it("keeps strict per-cell errors when no numeric value column exists", () => {
    // With no numeric column to fall back on, a bad cell is a data
    // error by line — not a silently empty analysis.
    expect(() => parseDroppedCsv("timestamp_ms,value\n0,hello\n")).toThrow(
      /CSV line 2/,
    );
  });

  it("rejects an unterminated quoted field at EOF, naming the record start line", () => {
    // Regression: a stray quote swallowed every following row into
    // the open field and, that column being ignored text, the rest
    // of the file vanished with no error (a 2-row file analysed
    // as 1 row). The record starting on line 2 never closes.
    const text =
      'timestamp_ms,value,label\n0,10,"unterminated\n1000,20,plain\n';
    expect(() => parseDroppedCsv(text)).toThrow(
      /CSV line 2: unterminated quoted field/,
    );
    // An unterminated header quote names line 1.
    expect(() => parseDroppedCsv('timestamp_ms,"value\n0,10\n')).toThrow(
      /CSV line 1: unterminated quoted field/,
    );
    // The line splitter rejects the same shape instead of
    // returning the swallowed remainder as one field.
    expect(() => splitCsvLine('a,"b,c')).toThrow(/unterminated quoted field/);
    // A properly closed multiline quote still parses (above test).
    expect(splitCsvLine('a,"b,c"')).toEqual(["a", "b,c"]);
  });

  it("sniffs semicolon/tab delimiters in headerless decimal-comma files (commas are decimal points, not separators)", () => {
    // Regression: delimiter sniffing counted every comma, so a
    // headerless `1700000000,5;1,5` line (2 decimal commas, 1
    // semicolon) was read as comma-delimited, silently yielding
    // timestamp 1700000000 and a stray field instead of the
    // fractional-seconds timestamp 1700000000500 and value 1.5.
    const headerlessSemi =
      "1700000000,5;1,5\n1700000001,25;2,5\n1700000002;3\n";
    expect(detectCsvDelimiter(headerlessSemi)).toBe(";");
    const parsedSemi = parseDroppedCsv(headerlessSemi);
    expect(parsedSemi.columnNames).toEqual(["value1"]);
    // Fractional headerless timestamps read as fractional seconds;
    // the integer third row scales with the inferred file scale.
    expect(parsedSemi.timestamps).toEqual([
      1700000000500n,
      1700000001250n,
      1700000002000n,
    ]);
    expect([...(parsedSemi.columns[0] as Float64Array)]).toEqual([1.5, 2.5, 3]);

    // Headered semicolon shape (the advertised `timestamp_seconds`
    // export) parses the same way.
    const headeredSemi =
      "timestamp_seconds;value\n1700000000,5;1,5\n1700000001,25;2\n";
    expect(detectCsvDelimiter(headeredSemi)).toBe(";");
    const parsedHeadered = parseDroppedCsv(headeredSemi);
    expect(parsedHeadered.timestamps).toEqual([1700000000500n, 1700000001250n]);
    expect([...(parsedHeadered.columns[0] as Float64Array)]).toEqual([1.5, 2]);

    // Tab-delimited headerless decimal commas likewise.
    const headerlessTab = "1700000000,5\t1,5\n1700000001,5\t2\n";
    expect(detectCsvDelimiter(headerlessTab)).toBe("\t");
    expect(parseDroppedCsv(headerlessTab).timestamps).toEqual([
      1700000000500n,
      1700000001500n,
    ]);

    // Genuine comma files are untouched: headered comma sniff is
    // comma, and a headerless comma file whose separator commas
    // are digit-flanked still defaults to comma / epoch-ms.
    expect(detectCsvDelimiter("timestamp_ms,value\n0,10\n")).toBe(",");
    const commaHeaderless = "1700000000000,1.5\n1700000001000,2.5\n";
    expect(detectCsvDelimiter(commaHeaderless)).toBe(",");
    const parsedComma = parseDroppedCsv(commaHeaderless);
    expect(parsedComma.timestamps).toEqual([1700000000000n, 1700000001000n]);
    expect([...(parsedComma.columns[0] as Float64Array)]).toEqual([1.5, 2.5]);

    // Dot-fractional headerless timestamps infer seconds the same
    // way (a fractional integer-ms value cannot exist on the axis).
    const dotFractional = parseDroppedCsv("1700000000.5,1\n1700000001,2\n");
    expect(dotFractional.timestamps).toEqual([1700000000500n, 1700000001000n]);

    // The decimal-comma exclusion must not steal a genuine comma
    // file whose text field contains a semicolon: under `;` those
    // first fields are fractional-ms cells that parse as neither
    // epoch-ms nor (magnitude-guarded) seconds, so the sampled
    // parseability score keeps the comma reading — and the text
    // value then errors by line instead of being re-split.
    const commaLabel = "1700000000000,5;note\n1700000001000,6;note\n";
    expect(detectCsvDelimiter(commaLabel)).toBe(",");
    expect(() => parseDroppedCsv(commaLabel)).toThrow(/CSV line 1/);
    const commaLabelDot = "1700000000000,1.5;note\n1700000001000,2.5;note\n";
    expect(detectCsvDelimiter(commaLabelDot)).toBe(",");

    // A genuine semicolon file with an extra text column still
    // sniffs as `;` (its first fields parse as fractional seconds).
    const semiLabel = parseDroppedCsv(
      "1700000000,5;1,5;hello\n1700000001,5;2,5;world\n",
    );
    expect(semiLabel.timestamps).toEqual([1700000000500n, 1700000001500n]);
    expect(semiLabel.ignoredColumns).toEqual(["column3"]);
    expect([...(semiLabel.columns[0] as Float64Array)]).toEqual([1.5, 2.5]);
  });

  it("treats a headerless first row as data when only its timestamp cell parses (text placeholder value)", () => {
    // Regression: headerless detection required a numeric/missing
    // value cell in row 1, so `1700000000000,hello` ahead of
    // numeric rows was silently treated as the header and dropped
    // (the column was even named `hello`). The timestamp cell
    // alone now decides, and the text is dealt with explicitly.
    expect(() =>
      parseDroppedCsv("1700000000000,hello\n1700000001000,5\n1700000002000,6\n"),
    ).toThrow(/CSV line 1/);
    expect(() =>
      parseDroppedCsv("1700000000000,hello\n1700000001000,5\n1700000002000,6\n"),
    ).toThrow(/"hello"/);

    // Beside a numeric column the text column is ignored/reported
    // and no row is dropped.
    const parsed = parseDroppedCsv(
      "1700000000000,hello,10\n1700000001000,world,20\n",
    );
    expect(parsed.rowCount).toBe(2);
    expect(parsed.timestamps).toEqual([1700000000000n, 1700000001000n]);
    expect(parsed.ignoredColumns).toEqual(["column2"]);
    expect(parsed.columnNames).toEqual(["value1"]);
    expect([...(parsed.columns[0] as Float64Array)]).toEqual([10, 20]);

    // ISO first cells count as data on the same rule.
    expect(() => parseDroppedCsv("2024-01-01,hello\n2024-01-02,5\n")).toThrow(
      /CSV line 1/,
    );
  });
});
