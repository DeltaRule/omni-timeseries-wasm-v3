// @vitest-environment jsdom
import { StrictMode } from "react";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it } from "vitest";

import type { TimeSeriesWasm } from "@/lib/wasm";

import { WorkflowTab } from "./WorkflowTab";

beforeAll(() => {
  if (typeof globalThis.ResizeObserver !== "function") {
    class ResizeObserverMock {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
    globalThis.ResizeObserver = ResizeObserverMock as unknown as typeof ResizeObserver;
  }
  class DOMMatrixReadOnlyMock {
    m22 = 1;
    constructor(_transform?: string) {}
  }
  (globalThis as { DOMMatrixReadOnly?: unknown }).DOMMatrixReadOnly =
    DOMMatrixReadOnlyMock;
  Object.defineProperty(HTMLElement.prototype, "offsetWidth", {
    configurable: true,
    get: () => 900,
  });
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
    configurable: true,
    get: () => 600,
  });
  HTMLElement.prototype.getBoundingClientRect = function getBoundingClientRect() {
    return {
      x: 0,
      y: 0,
      width: 900,
      height: 600,
      top: 0,
      left: 0,
      right: 900,
      bottom: 600,
      toJSON() {
        return {};
      },
    } as DOMRect;
  };
  window.matchMedia =
    window.matchMedia ??
    ((query: string) =>
      ({
        matches: false,
        media: query,
        onchange: null,
        addListener: () => {},
        removeListener: () => {},
        addEventListener: () => {},
        removeEventListener: () => {},
        dispatchEvent: () => false,
      }) as MediaQueryList);
});

afterEach(cleanup);

const SAMPLE = {
  label: "Test series",
  timestamps: [1n, 2n, 3n, 4n, 5n],
  values: [10, 12, 11, 13, 12],
};

describe("WorkflowTab", () => {
  it("mounts the canvas, palette, inspector and accessible fallback", () => {
    render(<WorkflowTab wasm={null} sampleSeries={SAMPLE} />);
    expect(screen.getByRole("toolbar", { name: "Workflow toolbar" })).toBeTruthy();
    expect(screen.getByLabelText("Search nodes")).toBeTruthy();
    expect(screen.getByLabelText("Node inspector")).toBeTruthy();
    expect(screen.getByText("Accessible graph list")).toBeTruthy();
    expect(screen.getByText(/Test series/)).toBeTruthy();
    expect(screen.getByText("Build a workflow")).toBeTruthy();
  });

  it("adds the starter graph and runs it to success", async () => {
    render(<WorkflowTab wasm={null} sampleSeries={SAMPLE} />);
    fireEvent.click(screen.getByRole("button", { name: "Add starter workflow example" }));
    expect(screen.getByText("Time series input")).toBeTruthy();
    const toolbar = screen.getByRole("toolbar", { name: "Workflow toolbar" });
    fireEvent.click(within(toolbar).getByRole("button", { name: "Run workflow once" }));
    const canvas = screen.getByTestId("workflow-canvas");
    await waitFor(() =>
      expect(within(canvas).getAllByLabelText("Status: success").length).toBeGreaterThan(0),
    );
    await waitFor(() =>
      expect(within(canvas).getAllByLabelText("Status: success")).toHaveLength(3),
    );
  });

  it("runs in StrictMode (effect replay does not dispose the runtime)", async () => {
    render(
      <StrictMode>
        <WorkflowTab wasm={null} sampleSeries={SAMPLE} />
      </StrictMode>,
    );
    fireEvent.click(screen.getByRole("button", { name: "Add starter workflow example" }));
    const toolbar = screen.getByRole("toolbar", { name: "Workflow toolbar" });
    fireEvent.click(within(toolbar).getByRole("button", { name: "Run workflow once" }));
    const canvas = screen.getByTestId("workflow-canvas");
    await waitFor(() =>
      expect(within(canvas).getAllByLabelText("Status: success")).toHaveLength(3),
    );
  });

  it("invalidates cached successes when the dataset changes", async () => {
    const { rerender } = render(<WorkflowTab wasm={null} sampleSeries={SAMPLE} />);
    fireEvent.click(screen.getByRole("button", { name: "Add starter workflow example" }));
    const toolbar = screen.getByRole("toolbar", { name: "Workflow toolbar" });
    fireEvent.click(within(toolbar).getByRole("button", { name: "Run workflow once" }));
    const canvas = screen.getByTestId("workflow-canvas");
    await waitFor(() =>
      expect(within(canvas).getAllByLabelText("Status: success")).toHaveLength(3),
    );
    rerender(
      <WorkflowTab
        wasm={null}
        sampleSeries={{ ...SAMPLE, label: "Different series" }}
      />,
    );
    await waitFor(() =>
      expect(within(canvas).queryAllByLabelText("Status: success")).toHaveLength(0),
    );
  });

  it("invalidates cached successes when the WASM module changes", async () => {
    const { rerender } = render(<WorkflowTab wasm={null} sampleSeries={SAMPLE} />);
    fireEvent.click(screen.getByRole("button", { name: "Add starter workflow example" }));
    const toolbar = screen.getByRole("toolbar", { name: "Workflow toolbar" });
    fireEvent.click(within(toolbar).getByRole("button", { name: "Run workflow once" }));
    const canvas = screen.getByTestId("workflow-canvas");
    await waitFor(() =>
      expect(within(canvas).getAllByLabelText("Status: success")).toHaveLength(3),
    );
    rerender(
      <WorkflowTab
        wasm={{} as TimeSeriesWasm}
        sampleSeries={SAMPLE}
      />,
    );
    await waitFor(() =>
      expect(within(canvas).queryAllByLabelText("Status: success")).toHaveLength(0),
    );
  });

  it("renders an error code once in a notice", () => {
    render(<WorkflowTab wasm={null} sampleSeries={SAMPLE} />);
    // Undo with an empty history produces `[UNDO_STACK_EMPTY] nothing to undo`.
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    const alert = screen.getByRole("alert");
    const occurrences = alert.textContent?.match(/UNDO_STACK_EMPTY/g) ?? [];
    expect(occurrences).toHaveLength(1);
    expect(alert.textContent).toContain("nothing to undo");
  });

  it("adds a node from the palette", async () => {
    render(<WorkflowTab wasm={null} sampleSeries={SAMPLE} />);
    fireEvent.change(screen.getByLabelText("Search nodes"), {
      target: { value: "transform.difference" },
    });
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Add transform.difference node" }),
      ).toBeTruthy(),
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Add transform.difference node" }),
    );
    expect(
      within(screen.getByTestId("workflow-canvas")).getByText("Difference"),
    ).toBeTruthy();
  });

  it("exposes logs and per-node timings after a run", async () => {
    render(<WorkflowTab wasm={null} sampleSeries={SAMPLE} />);
    fireEvent.click(screen.getByRole("button", { name: "Add starter workflow example" }));
    const toolbar = screen.getByRole("toolbar", { name: "Workflow toolbar" });
    fireEvent.click(within(toolbar).getByRole("button", { name: "Run workflow once" }));
    const canvas = screen.getByTestId("workflow-canvas");
    await waitFor(() =>
      expect(within(canvas).getAllByLabelText("Status: success")).toHaveLength(3),
    );
    // Logs panel is accessible and shows run entries/timings.
    expect(screen.getByText("Logs & timings")).toBeTruthy();
    const log = screen.getByRole("log", { name: "Workflow run log" });
    await waitFor(() => expect(log.textContent).toMatch(/\d+\s*ms|\d+(?:\.\d+)?\s*s/));
    expect(log.textContent).toMatch(/completed|Running|success/i);
  });
});
