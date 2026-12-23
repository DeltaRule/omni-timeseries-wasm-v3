// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { NodeRuntimeState } from "@/lib/workflow/runtime";
import type { NodeManifest } from "@/lib/workflow/types";

vi.mock("@xyflow/react", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@xyflow/react")>();
  return {
    ...actual,
    Handle: (props: {
      id?: string;
      type?: string;
      title?: string;
      role?: string;
      tabIndex?: number;
      "aria-label"?: string;
      "aria-describedby"?: string;
    }) => (
      <span
        data-testid={`handle-${props.id}-${props.type}`}
        aria-label={props["aria-label"]}
        aria-describedby={props["aria-describedby"]}
        role={props.role}
        tabIndex={props.tabIndex}
        title={props.title}
      />
    ),
  };
});

import { NodeCardBody } from "./WorkflowNodeCard";

afterEach(cleanup);

const MANIFEST: NodeManifest = {
  name: "transform.difference",
  category: "Transform",
  description: "Difference a series.",
  inputs: [
    {
      name: "series",
      type: "TimeSeriesSet",
      optional: false,
      description: "Input series",
    },
  ],
  outputs: [
    {
      name: "series",
      type: "TimeSeriesSet",
      optional: false,
      description: "Differenced series",
    },
  ],
  params: [],
  source: { kind: "Curated" },
};

function runtime(overrides: Partial<NodeRuntimeState> = {}): NodeRuntimeState {
  return {
    state: "success",
    durationMs: 42,
    error: null,
    startedAt: 0,
    finishedAt: 42,
    runId: 1,
    ...overrides,
  };
}

function renderCard(
  overrides: Partial<NodeRuntimeState> = {},
  selected = false,
  reduceMotion = false,
) {
  const onRerun = vi.fn();
  const onCancel = vi.fn();
  const result = render(
    <NodeCardBody
      nodeId="node-1"
      manifest={MANIFEST}
      runtime={runtime(overrides)}
      onRerun={onRerun}
      onCancel={onCancel}
      reduceMotion={reduceMotion}
      selected={selected}
    />,
  );
  return { ...result, onRerun, onCancel };
}

describe("WorkflowNodeCard", () => {
  it("renders the title, status as icon + text, port types and duration", () => {
    renderCard();
    expect(screen.getByText("Difference")).toBeTruthy();
    expect(screen.getByText("transform.difference")).toBeTruthy();
    expect(screen.getByText("Success")).toBeTruthy();
    expect(screen.getByLabelText("Status: success")).toBeTruthy();
    expect(screen.getAllByText("TimeSeriesSet")).toHaveLength(2);
    expect(screen.getByLabelText(/series input port, type TimeSeriesSet/)).toBeTruthy();
    expect(screen.getByLabelText(/series output port, type TimeSeriesSet/)).toBeTruthy();
    expect(screen.getByText("42 ms")).toBeTruthy();
    expect(screen.getAllByRole("tooltip").length).toBeGreaterThan(0);
    expect(screen.getAllByRole("tooltip")[0].textContent).toContain(
      "Input series",
    );
    const inputPort = screen.getByLabelText(/series input port, type TimeSeriesSet/);
    expect(inputPort.getAttribute("tabindex")).toBe("0");
    expect(inputPort.getAttribute("role")).toBe("button");
    const describedBy = inputPort.getAttribute("aria-describedby");
    expect(describedBy).toBeTruthy();
    expect(document.getElementById(describedBy as string)).toBe(
      screen.getAllByRole("tooltip")[0],
    );
  });

  it("wires rerun and cancel to the node id", () => {
    const success = renderCard();
    fireEvent.click(screen.getByRole("button", { name: "Force rerun transform.difference" }));
    expect(success.onRerun).toHaveBeenCalledWith("node-1");
    success.unmount();
    const running = renderCard({ state: "running", durationMs: null });
    fireEvent.click(screen.getByRole("button", { name: "Cancel transform.difference" }));
    expect(running.onCancel).toHaveBeenCalledWith("node-1");
  });

  it("shows an error message and disables cancel for idle nodes", () => {
    renderCard({ state: "error", error: "boom" });
    expect(screen.getByRole("alert").textContent).toContain("boom");
    expect(screen.getByText("Error")).toBeTruthy();
    expect(
      (screen.getByRole("button", { name: "Cancel transform.difference" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  it("marks a selected card and animates running only without reduced motion", () => {
    const { container, unmount } = renderCard(
      { state: "running", durationMs: null },
      true,
    );
    expect(container.querySelector(".wf-node-selected")).toBeTruthy();
    expect(container.querySelector(".wf-spin")).toBeTruthy();
    unmount();
    const reduced = renderCard({ state: "running", durationMs: null }, false, true);
    expect(reduced.container.querySelector(".wf-spin")).toBeNull();
  });
});
