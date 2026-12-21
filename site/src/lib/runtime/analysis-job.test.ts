import { describe, expect, it } from "vitest";

import { ComputeCancelledError, type ComputeProgress } from "../compute-progress";
import { parseDroppedCsv } from "../csv";
import { runAnalysisJob, type AnalysisJobPayload } from "./analysis-job";
import type { OperationContext } from "./protocol";
import { createMinimalWasmStub } from "./test-wasm-stub";

const CSV = "timestamp_ms,value\n0,1\n1000,2\n2000,3\n3000,4\n4000,5\n5000,6\n";

function payload(overrides: Partial<AnalysisJobPayload> = {}): AnalysisJobPayload {
  return {
    parsed: parseDroppedCsv(CSV),
    columnIndex: 0,
    mode: "auto",
    method: "pearson",
    model: "holt-winters-additive",
    futureRows: null,
    includeCalendarSines: true,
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

function expectMonotonic(progress: ComputeProgress[]) {
  expect(progress.length).toBeGreaterThan(0);
  for (const event of progress) {
    expect(event.fraction).toBeGreaterThanOrEqual(0);
    expect(event.fraction).toBeLessThanOrEqual(1);
  }
  for (let index = 1; index < progress.length; index += 1) {
    expect(progress[index]?.fraction).toBeGreaterThanOrEqual(
      progress[index - 1]?.fraction ?? 0,
    );
  }
}

describe("runAnalysisJob", () => {
  it("runs clean -> auto -> bundle -> multi-selection with monotonic progress", () => {
    const { context, progress } = recordingContext();
    const result = runAnalysisJob(payload(), context, createMinimalWasmStub());
    expectMonotonic(progress);
    expect(progress.at(-1)).toMatchObject({ fraction: 1, phase: "done" });
    const phases = progress.map((event) => event.phase);
    for (const expected of ["clean", "auto-analyse", "auto-forecast", "bundle", "multi-selection"]) {
      expect(phases, expected).toContain(expected);
    }
    expect(result.autoResult).not.toBeNull();
    expect(result.bundle.descriptive.status).toBe("error");
    expect(result.multiSelection.status).toBe("error");
    expect(result.calendarZone).toBe("UTC");
  });

  it("produces structured-cloneable, deterministic results", () => {
    const first = runAnalysisJob(payload(), recordingContext().context, createMinimalWasmStub());
    const second = runAnalysisJob(payload(), recordingContext().context, createMinimalWasmStub());
    expect(second).toEqual(first);
    const cloned = structuredClone(first);
    expect(cloned).toEqual(first);
    // The bundle reuses the active series, and the clone keeps that sharing.
    expect(cloned.bundle.clean).toBe(cloned.activeClean);
  });

  it("runs the manual path without auto stages", () => {
    const { context, progress } = recordingContext();
    const result = runAnalysisJob(
      payload({ mode: "manual" }),
      context,
      createMinimalWasmStub(),
    );
    expect(result.autoResult).toBeNull();
    expect(progress.map((event) => event.phase)).not.toContain("auto-analyse");
  });

  it("stops at a cancellation checkpoint", () => {
    const { context, progress } = recordingContext(4);
    expect(() =>
      runAnalysisJob(payload(), context, createMinimalWasmStub()),
    ).toThrow(ComputeCancelledError);
    expect(progress).toHaveLength(4);
  });
});
