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

  it("peek reports the latest token and finish releases only that token", () => {
    const tracker = createLatestRequestTracker();
    expect(tracker.peek()).toBe(0);
    const first = tracker.begin();
    expect(tracker.peek()).toBe(first);
    const second = tracker.begin();
    // Finishing a superseded token is a no-op: the newer request
    // is still current and still peekable.
    tracker.finish(first);
    expect(tracker.peek()).toBe(second);
    expect(tracker.isCurrent(second)).toBe(true);
    // Finishing the latest token returns the tracker to
    // "no request in flight".
    tracker.finish(second);
    expect(tracker.peek()).toBe(0);
    expect(tracker.isCurrent(second)).toBe(false);
    tracker.finish(0);
    expect(tracker.peek()).toBe(0);
    // Tokens stay monotonic/unique across finish(): a token begun
    // after a finish never collides with the finished one.
    const third = tracker.begin();
    expect(third).toBe(second + 1);
    expect(tracker.isCurrent(second)).toBe(false);
    expect(tracker.isCurrent(third)).toBe(true);
  });

  it("a bundled selection begun after a drop supersedes it, and vice versa", async () => {
    // Mirrors the App loaders sharing one tracker: handleFile
    // begins a token for a drop still awaiting WASM/file.text();
    // the dataset selector then begins (and stashes) its own
    // token. The drop's late completion must be ignored instead
    // of overwriting the bundled selection. The symmetric order
    // (drop after a bundled fetch began) must ignore the bundled
    // completion likewise.
    const deferred = () => {
      let resolve!: (value: string) => void;
      const promise = new Promise<string>((res) => {
        resolve = res;
      });
      return { promise, resolve };
    };
    const runner =
      (tracker: ReturnType<typeof createLatestRequestTracker>, applied: string[]) =>
      async (token: number, pending: Promise<string>) => {
        const value = await pending;
        if (tracker.isCurrent(token)) {
          applied.push(value);
          tracker.finish(token);
        }
      };

    // Drop starts first, user then picks a bundled dataset. The
    // bundled load finishes first; the slow drop finishes last
    // and must not overwrite it.
    const tracker = createLatestRequestTracker();
    const applied: string[] = [];
    const run = runner(tracker, applied);
    const dropSlow = deferred();
    const bundled = deferred();
    const dropToken = tracker.begin();
    const bundledToken = tracker.begin();
    expect(tracker.peek()).toBe(bundledToken);
    const dropRun = run(dropToken, dropSlow.promise);
    const bundledRun = run(bundledToken, bundled.promise);
    bundled.resolve("mauna_loa_co2.csv");
    await bundledRun;
    dropSlow.resolve("dropped.csv");
    await dropRun;
    expect(applied).toEqual(["mauna_loa_co2.csv"]);
    expect(tracker.peek()).toBe(0);

    // Reverse order on a fresh tracker: bundled fetch begins,
    // then a drop supersedes it; the bundled completion (which
    // resolves last) must not overwrite the dropped file.
    const tracker2 = createLatestRequestTracker();
    const applied2: string[] = [];
    const run2 = runner(tracker2, applied2);
    const bundled2 = deferred();
    const drop2 = deferred();
    const bundledToken2 = tracker2.begin();
    const dropToken2 = tracker2.begin();
    const bundledRun2 = run2(bundledToken2, bundled2.promise);
    const dropRun2 = run2(dropToken2, drop2.promise);
    drop2.resolve("dropped.csv");
    await dropRun2;
    bundled2.resolve("air_passengers.csv");
    await bundledRun2;
    expect(applied2).toEqual(["dropped.csv"]);
    expect(tracker2.peek()).toBe(0);

    // An automated bundled load begun while no user request is in
    // flight takes the tracker (peek 0 -> begin), and a drop begun
    // during WASM loading is not superseded by that automated
    // load: the loader sees peek() belonging to the drop and
    // starts no request of its own.
    const tracker3 = createLatestRequestTracker();
    const dropToken3 = tracker3.begin();
    const automatedBegins =
      tracker3.peek() === 0 ? tracker3.begin() : null;
    expect(automatedBegins).toBeNull();
    expect(tracker3.isCurrent(dropToken3)).toBe(true);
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
