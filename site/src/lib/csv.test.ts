import { describe, expect, it } from "vitest";

import { parseDroppedCsv, splitCsvLine } from "./csv";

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

  it("does not scale arbitrary first-column headers that merely end in _s", () => {
    for (const header of ["foo_s", "elapsed_s", "units_s"]) {
      const parsed = parseDroppedCsv(`${header},value\n1700000000,1\n`);
      expect(parsed.timestamps, header).toEqual([1700000000n]);
      expect(parsed.columnNames).toEqual(["value"]);
    }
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
});
