// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { NodeManifest } from "@/lib/workflow/types";
import { useWorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { WorkflowTreeFallback } from "./WorkflowTreeFallback";

afterEach(cleanup);

const CATALOG: NodeManifest[] = [
  {
    name: "source",
    category: "Input",
    description: "Source",
    inputs: [],
    outputs: [
      { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
      { name: "count", type: "Number", optional: false, description: "" },
    ],
    params: [],
    source: { kind: "Curated" },
  },
  {
    name: "sink",
    category: "Output",
    description: "Sink",
    inputs: [
      { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    ],
    outputs: [],
    params: [],
    source: { kind: "Curated" },
  },
];

function Harness() {
  const editor = useWorkflowEditor({ catalog: CATALOG });
  return <WorkflowTreeFallback editor={editor} catalog={CATALOG} />;
}

function addNode(kind: string) {
  fireEvent.change(screen.getByLabelText("Add node"), {
    target: { value: kind },
  });
  fireEvent.click(screen.getByRole("button", { name: `Add ${kind} node` }));
}

describe("WorkflowTreeFallback", () => {
  it("adds nodes with keyboard-operable buttons", () => {
    render(<Harness />);
    addNode("source");
    addNode("sink");
    expect(screen.getByRole("button", { name: "Select node node-1 (source)" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Select node node-2 (sink)" })).toBeTruthy();
  });

  it("connects an output port to an input port and deletes the edge", () => {
    render(<Harness />);
    addNode("source");
    addNode("sink");
    fireEvent.click(
      screen.getByRole("button", {
        name: "Connect from output series of node node-1, type TimeSeriesSet",
      }),
    );
    expect(screen.getByText(/Connecting from node-1:series/)).toBeTruthy();
    fireEvent.click(
      screen.getByRole("button", {
        name: "Connect to input series of node node-2, type TimeSeriesSet",
      }),
    );
    expect(screen.getByRole("status").textContent).toContain("Connected");
    const edges = screen.getByLabelText("Workflow edges");
    expect(edges.textContent).toContain("node-1:series");
    expect(edges.textContent).toContain("node-2:series");
    fireEvent.click(
      screen.getByRole("button", {
        name: "Delete edge from node-1 series to node-2 series",
      }),
    );
    expect(screen.getByText("No edges yet.")).toBeTruthy();
  });

  it("reports a rejected connection instead of creating an edge", () => {
    render(<Harness />);
    addNode("source");
    addNode("sink");
    fireEvent.click(
      screen.getByRole("button", {
        name: "Connect from output count of node node-1, type Number",
      }),
    );
    fireEvent.click(
      screen.getByRole("button", {
        name: "Connect to input series of node node-2, type TimeSeriesSet",
      }),
    );
    expect(screen.getByRole("status").textContent).toContain(
      "Connection rejected",
    );
    expect(screen.getByText("No edges yet.")).toBeTruthy();
  });

  it("deletes a node and toggles live mode", () => {
    render(<Harness />);
    addNode("source");
    fireEvent.click(screen.getByRole("button", { name: "Delete node node-1" }));
    expect(screen.getByText(/The graph is empty/)).toBeTruthy();
    expect(document.activeElement).toBe(
      screen.getByTestId("workflow-tree").querySelector("summary"),
    );
    const live = screen.getByRole("button", { name: "Toggle live updates" });
    expect(live.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(live);
    expect(live.getAttribute("aria-pressed")).toBe("true");
    expect(live.textContent).toContain("Pause live");
  });

  it("moves focus to the next node after deleting one", () => {
    render(<Harness />);
    addNode("source");
    addNode("sink");
    fireEvent.click(screen.getByRole("button", { name: "Delete node node-1" }));
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Select node node-2 (sink)" }),
    );
  });

  it("requests a run", () => {
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "Run workflow once" }));
    expect(screen.getByRole("status").textContent).toContain("Run requested");
  });
});
