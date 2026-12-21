import { describe, expect, it } from "vitest";

import {
  IDLE_SHOWCASE_SESSION,
  applyShowcaseOverrides,
  startShowcaseRun,
  type ShowcaseSessionState,
} from "./showcase-session";
import type { ShowcaseResult } from "./showcase";

function result(overrides: Partial<ShowcaseResult> = {}): ShowcaseResult {
  return {
    name: "differenced_series",
    family: "Features",
    blurb: "Lag-k differences.",
    status: "ok",
    summary: "differences (lag 1): n=3",
    code: null,
    durationMs: 0.42,
    params: [
      {
        spec: {
          key: "lag",
          label: "Lag (observations)",
          kind: "number",
          defaultValue: 1,
          min: 1,
        },
        value: 1,
      },
    ],
    ...overrides,
  };
}

const done = (results: ShowcaseResult[]): ShowcaseSessionState => ({
  status: "done",
  progress: null,
  results,
  error: null,
});

describe("startShowcaseRun", () => {
  it("keeps the previous cards mounted when the same series re-runs", () => {
    // Regression: every keystroke in a showcase input cleared the results,
    // unmounting the card and losing focus after the first character.
    const previous = done([result()]);
    const next = startShowcaseRun(previous, { sameSeries: true });
    expect(next.status).toBe("running");
    expect(next.progress).toBeNull();
    expect(next.error).toBeNull();
    expect(next.results).toBe(previous.results);
  });

  it("clears stale cards when a different series is loaded", () => {
    const previous = done([result()]);
    const next = startShowcaseRun(previous, { sameSeries: false });
    expect(next.status).toBe("running");
    expect(next.results).toEqual([]);
  });

  it("drops a previous progress reading and error", () => {
    const previous: ShowcaseSessionState = {
      status: "error",
      progress: { fraction: 0.5, phase: "showcase", detail: "half" },
      results: [result()],
      error: "boom",
    };
    const next = startShowcaseRun(previous, { sameSeries: true });
    expect(next.progress).toBeNull();
    expect(next.error).toBeNull();
  });
});

describe("applyShowcaseOverrides", () => {
  it("shows the typed value on the old card before the worker answers", () => {
    const computed = [result()];
    const merged = applyShowcaseOverrides(computed, {
      differenced_series: { lag: "12" },
    });
    expect(merged[0].params[0].value).toBe("12");
    // The computed summary is still the last completed run.
    expect(merged[0].summary).toBe("differences (lag 1): n=3");
    // The computed result itself is not mutated.
    expect(computed[0].params[0].value).toBe(1);
  });

  it("merges several inputs and leaves other functions alone", () => {
    const computed = [
      result(),
      result({
        name: "rolling_mean_series",
        params: [
          {
            spec: { key: "window", label: "Window", kind: "number", defaultValue: 3 },
            value: 3,
          },
        ],
      }),
    ];
    const merged = applyShowcaseOverrides(computed, {
      differenced_series: { lag: "2" },
      rolling_mean_series: { window: "5" },
    });
    expect(merged[0].params[0].value).toBe("2");
    expect(merged[1].params[0].value).toBe("5");
  });

  it("returns the identical array when there is nothing pending", () => {
    const computed = [result()];
    expect(applyShowcaseOverrides(computed, {})).toBe(computed);
  });

  it("keeps the computed object when an override matches the current value", () => {
    const computed = [result()];
    const merged = applyShowcaseOverrides(computed, {
      differenced_series: { lag: 1 },
    });
    expect(merged[0]).toBe(computed[0]);
  });

  it("starts from an idle session with no results", () => {
    expect(IDLE_SHOWCASE_SESSION).toEqual({
      status: "idle",
      progress: null,
      results: [],
      error: null,
    });
  });
});
