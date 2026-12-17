import { describe, expect, it } from "vitest";

import { formatDateMs, formatRunDuration, stridedIndices, timestampsNeedTimeLabels, utcDateKeyOf } from "./format";

/** A Date at an arbitrary (possibly expanded) UTC year. */
function dateAtYear(year: number, month = 0, day = 15, hour = 0, minute = 0): Date {
  const date = new Date(Date.UTC(2024, month, day, hour, minute));
  date.setUTCFullYear(year);
  return date;
}

const HOUR = 3_600_000;
const DAY = 86_400_000;

describe("formatDateMs", () => {
  it("keeps date-only labels for midnights and when time is opted out", () => {
    expect(formatDateMs(Date.UTC(2024, 0, 15))).toBe("2024-01-15");
    expect(formatDateMs(Date.UTC(2024, 0, 15, 9, 30), false)).toBe("2024-01-15");
    expect(formatDateMs(BigInt(Date.UTC(2024, 0, 15)))).toBe("2024-01-15");
    // By default a non-midnight instant keeps its time of day.
    expect(formatDateMs(Date.UTC(2024, 0, 15, 9, 30))).toBe("2024-01-15 09:30");
  });

  it("includes intraday time at escalating precision when asked", () => {
    expect(formatDateMs(Date.UTC(2024, 0, 15, 9, 30), true)).toBe(
      "2024-01-15 09:30",
    );
    expect(formatDateMs(Date.UTC(2024, 0, 15, 9, 30, 5), true)).toBe(
      "2024-01-15 09:30:05",
    );
    expect(formatDateMs(Date.UTC(2024, 0, 15, 9, 30, 5, 250), true)).toBe(
      "2024-01-15 09:30:05.250",
    );
    expect(formatDateMs(Date.UTC(2024, 0, 15, 0, 0, 0, 500), true)).toBe(
      "2024-01-15 00:00:00.500",
    );
    // Midnight with a time-aware axis stays consistently datetime-shaped.
    expect(formatDateMs(Date.UTC(2024, 0, 15), true)).toBe("2024-01-15 00:00");
  });

  it("builds labels from components for expanded years (>=10000, <0)", () => {
    // toISOString() gives "+010000-01-15T..." here: slicing 0..10 would
    // truncate the day and slicing 11..16 as the time reads "15T00".
    const farFuture = dateAtYear(10000);
    expect(farFuture.toISOString().startsWith("+010000-")).toBe(true);
    expect(utcDateKeyOf(farFuture)).toBe("+010000-01-15");
    expect(formatDateMs(farFuture.getTime())).toBe("+010000-01-15");
    expect(formatDateMs(dateAtYear(10000, 0, 15, 9, 30).getTime(), true)).toBe(
      "+010000-01-15 09:30",
    );
    expect(formatDateMs(dateAtYear(12345, 5, 2, 3, 4).getTime(), true)).toBe(
      "+012345-06-02 03:04",
    );
    // Negative and zero years use the same expanded/4-digit forms.
    expect(formatDateMs(dateAtYear(-1).getTime())).toBe("-000001-01-15");
    expect(formatDateMs(dateAtYear(-1, 0, 15, 9, 30).getTime(), true)).toBe(
      "-000001-01-15 09:30",
    );
    expect(formatDateMs(dateAtYear(0).getTime())).toBe("0000-01-15");
    expect(formatDateMs(dateAtYear(9999).getTime())).toBe("9999-01-15");
    // Intraday points in an expanded year stay distinguishable.
    const withTime = dateAtYear(10000, 0, 15, 9, 30);
    const axis = [withTime.getTime(), withTime.getTime() + HOUR];
    expect(timestampsNeedTimeLabels(axis)).toBe(true);
    const labels = axis.map((ts) => formatDateMs(ts, true));
    expect(labels).toEqual(["+010000-01-15 09:30", "+010000-01-15 10:30"]);
    expect(new Set(labels).size).toBe(2);
  });
});

describe("stridedIndices", () => {
  it("stays within the cap and always includes the final point (review regressions)", () => {
    // floor(len/cap) stride plotted 250 points for len=1000/cap=240 and
    // stopped at 996; len=2000/cap=900 plotted 1000 and missed 1999.
    const showcase = stridedIndices(1000, 240);
    expect(showcase.length).toBeLessThanOrEqual(240);
    expect(showcase[0]).toBe(0);
    expect(showcase[showcase.length - 1]).toBe(999);

    const app = stridedIndices(2000, 900);
    expect(app.length).toBeLessThanOrEqual(900);
    expect(app[app.length - 1]).toBe(1999);
  });

  it("holds the cap + tail guarantees for every length up to 5000", () => {
    for (let length = 0; length <= 5000; length += 1) {
      for (const cap of [240, 900]) {
        const indices = stridedIndices(length, cap);
        const label = `len=${length} cap=${cap}`;
        expect(indices.length, label).toBeLessThanOrEqual(Math.min(Math.max(length, 0), cap));
        if (length === 0) {
          expect(indices).toEqual([]);
        } else {
          expect(indices[0], label).toBe(0);
          expect(indices[indices.length - 1], label).toBe(length - 1);
        }
        // Monotonicity checked with a plain loop (an expect per index
        // over 5000 lengths is millions of assertions and times out).
        for (let i = 1; i < indices.length; i += 1) {
          if ((indices[i] as number) <= (indices[i - 1] as number)) {
            throw new Error(`indices not strictly increasing at ${label}: ${indices[i - 1]} -> ${indices[i]}`);
          }
        }
      }
    }
  });

  it("is the identity at or below the cap and handles degenerate caps", () => {
    expect(stridedIndices(5, 240)).toEqual([0, 1, 2, 3, 4]);
    expect(stridedIndices(240, 240)).toHaveLength(240);
    expect(stridedIndices(0, 240)).toEqual([]);
    expect(stridedIndices(3, 1)).toEqual([0]);
  });
});

describe("timestampsNeedTimeLabels", () => {
  it("is false for daily-or-coarser axes (date-only labels stay)", () => {
    const start = Date.UTC(2024, 0, 1);
    expect(timestampsNeedTimeLabels([start, start + DAY, start + 2 * DAY])).toBe(false);
    // Daily samples at a fixed time of day are still daily cadence.
    const noon = Date.UTC(2024, 0, 1, 12);
    expect(timestampsNeedTimeLabels([noon, noon + DAY, noon + 2 * DAY])).toBe(false);
    expect(timestampsNeedTimeLabels([start, start + 31 * DAY])).toBe(false);
    expect(timestampsNeedTimeLabels([start])).toBe(false);
    expect(timestampsNeedTimeLabels([])).toBe(false);
    // Instants outside the JS Date range must not throw (toISOString on an
    // invalid Date throws RangeError); they simply share no UTC date.
    expect(() =>
      timestampsNeedTimeLabels([9e15, 9e15 + 2 * DAY]),
    ).not.toThrow();
    expect(timestampsNeedTimeLabels([9e15, 9e15 + 2 * DAY])).toBe(false);
  });

  it("is true for sub-daily axes sharing a date (hourly/minute/secondly)", () => {
    const start = Date.UTC(2024, 0, 1);
    expect(timestampsNeedTimeLabels([start, start + HOUR, start + 2 * HOUR])).toBe(true);
    expect(timestampsNeedTimeLabels([start, start + 60_000])).toBe(true);
    expect(timestampsNeedTimeLabels([start, start + 1_000])).toBe(true);
    expect(timestampsNeedTimeLabels([start, start + 500])).toBe(true);
    // A lone non-midnight sample keeps its time of day.
    expect(timestampsNeedTimeLabels([start + 9 * HOUR])).toBe(true);
    // Bigint axes (the pipeline's shape) work too.
    expect(
      timestampsNeedTimeLabels([BigInt(start), BigInt(start + HOUR)]),
    ).toBe(true);
    expect(
      timestampsNeedTimeLabels([BigInt(start), BigInt(start + DAY)]),
    ).toBe(false);
  });

  it("gives distinguishable labels for intraday points on one date", () => {
    const axis = [
      Date.UTC(2024, 0, 1, 9),
      Date.UTC(2024, 0, 1, 10),
      Date.UTC(2024, 0, 1, 11),
    ];
    const includeTime = timestampsNeedTimeLabels(axis);
    const labels = axis.map((ts) => formatDateMs(ts, includeTime));
    expect(labels).toEqual([
      "2024-01-01 09:00",
      "2024-01-01 10:00",
      "2024-01-01 11:00",
    ]);
    expect(new Set(labels).size).toBe(labels.length);
  });
});

describe("formatRunDuration", () => {
  it("keeps sub-millisecond resolution instead of rounding to 0ms", () => {
    expect(formatRunDuration(0.0004)).toBe("<0.001 ms");
    expect(formatRunDuration(0.0042)).toBe("4.20 µs");
    expect(formatRunDuration(0.42)).toBe("420.0 µs");
  });

  it("switches to milliseconds and seconds at the usual boundaries", () => {
    expect(formatRunDuration(1)).toBe("1.00 ms");
    expect(formatRunDuration(12.345)).toBe("12.3 ms");
    expect(formatRunDuration(999.9)).toBe("999.9 ms");
    expect(formatRunDuration(1234)).toBe("1.23 s");
  });

  it("promotes values that round up to the next unit instead of printing 1000.0", () => {
    // 0.99996 ms formats as 999.96 µs, which toFixed(1) rounds to
    // "1000.0 µs" unless the unit is chosen after rounding.
    expect(formatRunDuration(0.99996)).toBe("1.00 ms");
    expect(formatRunDuration(999.96)).toBe("1.00 s");
    // Just below the rounding boundary the smaller unit is kept.
    expect(formatRunDuration(0.9994)).toBe("999.4 µs");
    expect(formatRunDuration(999.4)).toBe("999.4 ms");
  });

  it("passes non-finite and negative values through as text", () => {
    expect(formatRunDuration(Number.NaN)).toBe("NaN");
    expect(formatRunDuration(-1)).toBe("-1");
  });
});
