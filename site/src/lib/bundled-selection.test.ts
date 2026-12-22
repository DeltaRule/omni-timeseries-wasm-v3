import { describe, expect, it } from "vitest";

import { planBundledSelection } from "./bundled-selection";
import { createLatestRequestTracker } from "./dropzone";

describe("planBundledSelection", () => {
  it("begins a superseding token for a different dataset", () => {
    const tracker = createLatestRequestTracker();
    const plan = planBundledSelection(tracker, "air_passengers", "mauna_loa_co2");
    expect(plan.datasetKey).toBe("mauna_loa_co2");
    expect(plan.reload).toBe(false);
    expect(tracker.isCurrent(plan.token)).toBe(true);
  });

  it("asks for an explicit reload when the dataset is already selected", () => {
    // Regression: setDatasetKey bails out for the same value, so without
    // `reload` the begun token would supersede an in-flight load and never
    // be consumed by the loader effect.
    const tracker = createLatestRequestTracker();
    const plan = planBundledSelection(tracker, "air_passengers", "air_passengers");
    expect(plan.reload).toBe(true);
    expect(tracker.isCurrent(plan.token)).toBe(true);
    const next = planBundledSelection(tracker, "air_passengers", "air_passengers");
    expect(next.reload).toBe(true);
    expect(next.token).toBeGreaterThan(plan.token);
    expect(tracker.isCurrent(plan.token)).toBe(false);
    expect(tracker.isCurrent(next.token)).toBe(true);
  });
});
