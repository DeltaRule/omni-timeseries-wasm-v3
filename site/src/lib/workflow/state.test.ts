import { describe, expect, it } from "vitest";

import { NODE_STATES } from "./types";
import {
  edgeColor,
  edgeColorLabel,
  edgeConditions,
  nodeStatusMeta,
} from "./state";

describe("edge colour truth table", () => {
  it("lets red win over every other condition", () => {
    expect(
      edgeColor(
        edgeConditions("error", "running", { sourceOutputStale: true }),
      ),
    ).toBe("red");
    expect(
      edgeColor(edgeConditions("success", "success", { typeCompatible: false })),
    ).toBe("red");
    expect(edgeColor(edgeConditions("success", "success", { cycle: true }))).toBe(
      "red",
    );
    expect(edgeColor(edgeConditions("blocked", "ready"))).toBe("red");
  });

  it("paints queued/running endpoints blue before amber/green", () => {
    expect(edgeColor(edgeConditions("running", "success"))).toBe("blue");
    expect(edgeColor(edgeConditions("success", "queued"))).toBe("blue");
    expect(
      edgeColor(edgeConditions("queued", "success", { sourceOutputStale: true })),
    ).toBe("blue");
  });

  it("uses amber for stale sources or a target waiting upstream", () => {
    expect(
      edgeColor(edgeConditions("success", "ready", { sourceOutputStale: true })),
    ).toBe("amber");
    expect(
      edgeColor(edgeConditions("success", "ready", { targetWaitingOnUpstream: true })),
    ).toBe("amber");
  });

  it("only paints green for fresh successful source output", () => {
    expect(edgeColor(edgeConditions("success", "ready"))).toBe("green");
    expect(edgeColor(edgeConditions("ready", "ready"))).toBe("grey");
    expect(edgeColor(edgeConditions("success", "unconfigured"))).toBe("grey");
    expect(
      edgeColor(edgeConditions("success", "ready", { connected: false })),
    ).toBe("grey");
    expect(
      edgeColor(edgeConditions("success", "ready", { endpointsConfigured: false })),
    ).toBe("grey");
    expect(edgeColor(edgeConditions("unconfigured", "ready"))).toBe("grey");
  });

  it("labels every colour in words", () => {
    for (const color of ["grey", "red", "blue", "amber", "green"] as const) {
      expect(edgeColorLabel(color)).not.toBe("");
    }
  });
});

describe("node status metadata", () => {
  it("gives every state an icon and a text label (never colour-only)", () => {
    for (const state of NODE_STATES) {
      const meta = nodeStatusMeta(state);
      expect(meta.label).not.toBe("");
      expect(meta.ariaLabel).toContain(meta.label.toLowerCase());
      expect(meta.icon).not.toBeUndefined();
      expect(meta.description).not.toBe("");
    }
    expect(nodeStatusMeta("running").label).toBe("Running");
    expect(nodeStatusMeta("error").tone).toBe("danger");
  });
});
