import { describe, expect, it } from "vitest";

import { formatDateMs, timestampsNeedTimeLabels } from "./format";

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
