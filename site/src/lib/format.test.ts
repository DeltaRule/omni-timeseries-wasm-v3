import { describe, expect, it } from "vitest";

import { formatDateMs, timestampsNeedTimeLabels, utcDateKeyOf } from "./format";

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
