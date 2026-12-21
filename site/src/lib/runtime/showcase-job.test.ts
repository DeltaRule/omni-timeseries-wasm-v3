import { describe, expect, it } from "vitest";

import { ComputeCancelledError, type ComputeProgress } from "../compute-progress";
import { parseDroppedCsv } from "../csv";
import { cleanSeries } from "../pipeline";
import type { OperationContext } from "./protocol";
import { runShowcaseJob, type ShowcaseJobPayload } from "./showcase-job";
import { createMinimalWasmStub } from "./test-wasm-stub";

const CSV = "timestamp_ms,value\n0,1\n1000,2\n2000,3\n3000,4\n4000,5\n5000,6\n";

function cleanFixture() {
  const wasm = createMinimalWasmStub();
  return cleanSeries(wasm, parseDroppedCsv(CSV));
}

function payload(overrides: Partial<ShowcaseJobPayload> = {}): ShowcaseJobPayload {
  return {
    clean: cleanFixture(),
    overrides: {},
    cache: [],
    ...overrides,
  };
}

function recordingContext(cancelAfterReports = Number.POSITIVE_INFINITY): {
  context: OperationContext;
  progress: ComputeProgress[];
} {
  const progress: ComputeProgress[] = [];
  return {
    progress,
    context: {
      report: (event) => progress.push(event),
      shouldCancel: () => progress.length >= cancelAfterReports,
    },
  };
}

describe("runShowcaseJob", () => {
  it("runs every function card with progress and a populated cache", () => {
    const { context, progress } = recordingContext();
    const result = runShowcaseJob(payload(), context, createMinimalWasmStub());
    expect(result.results).toHaveLength(91);
    expect(result.cache).toHaveLength(91);
    expect(progress.length).toBeGreaterThan(91);
    expect(progress.at(-1)?.fraction).toBe(1);
    for (let index = 1; index < progress.length; index += 1) {
      expect(progress[index]?.fraction).toBeGreaterThanOrEqual(
        progress[index - 1]?.fraction ?? 0,
      );
    }
  });

  it("returns cloneable results and reuses the cache on the next run", () => {
    const first = runShowcaseJob(payload(), recordingContext().context, createMinimalWasmStub());
    expect(structuredClone(first)).toEqual(first);
    const second = runShowcaseJob(
      payload({ cache: first.cache }),
      recordingContext().context,
      createMinimalWasmStub(),
    );
    // Every entry was served from the cache: identical results,
    // including their recorded durations.
    expect(second.results).toEqual(first.results);
  });

  it("merges an override into the cached showcase run", () => {
    const first = runShowcaseJob(payload(), recordingContext().context, createMinimalWasmStub());
    const changedName = first.results.find((entry) => entry.params.length > 0)?.name;
    expect(changedName).toBeDefined();
    const spec = first.results.find((entry) => entry.name === changedName)?.params[0];
    expect(spec).toBeDefined();
    const changedValue =
      spec?.spec.kind === "boolean"
        ? !(spec.value as boolean)
        : spec?.spec.kind === "number"
          ? Number(spec.value) + 1
          : String(spec?.value ?? "") + "x";
    const wasm = createMinimalWasmStub();
    const second = runShowcaseJob(
      payload({ cache: first.cache, overrides: { [changedName as string]: { [spec?.spec.key as string]: changedValue } } }),
      recordingContext().context,
      wasm,
    );
    expect(second.results.find((entry) => entry.name === changedName)?.params[0]?.value).toBe(
      changedValue,
    );
  });

  it("stops at a cancellation checkpoint", () => {
    const { context, progress } = recordingContext(5);
    expect(() =>
      runShowcaseJob(payload(), context, createMinimalWasmStub()),
    ).toThrow(ComputeCancelledError);
    expect(progress.length).toBe(5);
  });
});
