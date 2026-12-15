import { describe, expect, it } from "vitest";

import {
  createLatestRequestTracker,
  dragLeaveClearsActive,
  firstDroppedFile,
  hasFileDrag,
  type ContainsLike,
} from "./dropzone";

function csvFile(name = "data.csv"): File {
  return new File(["timestamp_ms,value\n0,1\n"], name, { type: "text/csv" });
}

describe("hasFileDrag", () => {
  it("is true for a Files drag (the dragover signal)", () => {
    expect(hasFileDrag({ types: ["Files"] })).toBe(true);
    expect(hasFileDrag({ types: ["Files"], files: [csvFile()] })).toBe(true);
  });

  it("is false for non-file drags and missing data", () => {
    expect(hasFileDrag({ types: ["text/plain"] })).toBe(false);
    expect(hasFileDrag({ types: [] })).toBe(false);
    expect(hasFileDrag(null)).toBe(false);
    expect(hasFileDrag(undefined)).toBe(false);
  });

  it("falls back to files.length when types is absent", () => {
    expect(hasFileDrag({ files: [csvFile()] })).toBe(true);
    expect(hasFileDrag({ files: [] })).toBe(false);
    expect(hasFileDrag({ files: null })).toBe(false);
    expect(hasFileDrag({})).toBe(false);
  });
});

describe("firstDroppedFile", () => {
  it("returns the first dropped file", () => {
    const file = csvFile();
    expect(firstDroppedFile({ files: [file, csvFile("other.csv")] })).toBe(file);
  });

  it("is null when the drop carries no file", () => {
    expect(firstDroppedFile({ files: [] })).toBeNull();
    expect(firstDroppedFile({ files: null })).toBeNull();
    expect(firstDroppedFile(null)).toBeNull();
    expect(firstDroppedFile(undefined)).toBeNull();
  });
});

describe("createLatestRequestTracker", () => {
  it("supersedes earlier tokens when a newer request begins (stale-drop race)", async () => {
    // Mirrors handleFile: two overlapping async file loads, the later
    // one finishing first. The earlier completion must be ignored.
    const tracker = createLatestRequestTracker();
    const applied: string[] = [];
    const deferred = () => {
      let resolve!: (value: string) => void;
      const promise = new Promise<string>((res) => {
        resolve = res;
      });
      return { promise, resolve };
    };
    const slow = deferred();
    const fast = deferred();
    const run = async (token: number, pending: Promise<string>) => {
      const value = await pending;
      if (tracker.isCurrent(token)) {
        applied.push(value);
      }
    };
    const slowRun = run(tracker.begin(), slow.promise);
    const fastRun = run(tracker.begin(), fast.promise);
    fast.resolve("second.csv");
    await fastRun;
    slow.resolve("first.csv");
    await slowRun;
    expect(applied).toEqual(["second.csv"]);
  });

  it("tokens are monotonic, unique per tracker, and 0 is never current", () => {
    const tracker = createLatestRequestTracker();
    const first = tracker.begin();
    expect(tracker.isCurrent(first)).toBe(true);
    const second = tracker.begin();
    expect(second).toBe(first + 1);
    expect(tracker.isCurrent(first)).toBe(false);
    expect(tracker.isCurrent(second)).toBe(true);
    expect(tracker.isCurrent(0)).toBe(false);
    // Independent trackers do not supersede each other.
    const other = createLatestRequestTracker();
    expect(other.isCurrent(other.begin())).toBe(true);
    expect(tracker.isCurrent(second)).toBe(true);
  });
});

describe("dragLeaveClearsActive", () => {
  // Minimal DOM-shaped stand-in: a card containing two children.
  const card = { id: "card" };
  const childA = { id: "child-a" };
  const childB = { id: "child-b" };
  const outside = { id: "outside" };
  const inside = new Set<unknown>([card, childA, childB]);
  const currentTarget: ContainsLike = {
    contains: (other: unknown) => inside.has(other),
  };

  it("keeps the highlight when moving between child elements", () => {
    // Regression: dragleave used to clear unconditionally, so moving
    // from one child of the card to another flickered the highlight.
    expect(dragLeaveClearsActive(currentTarget, childB)).toBe(false);
    expect(dragLeaveClearsActive(currentTarget, card)).toBe(false);
  });

  it("clears the highlight when the pointer leaves the card", () => {
    expect(dragLeaveClearsActive(currentTarget, outside)).toBe(true);
  });

  it("clears on null relatedTarget (leaving the window)", () => {
    expect(dragLeaveClearsActive(currentTarget, null)).toBe(true);
    expect(dragLeaveClearsActive(currentTarget, undefined)).toBe(true);
  });
});
