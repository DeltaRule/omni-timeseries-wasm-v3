// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { NodeManifest } from "@/lib/workflow/types";
import { useWorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { WorkflowInspector } from "./WorkflowInspector";

afterEach(cleanup);

const CATALOG: NodeManifest[] = [
  {
    name: "sorter",
    category: "Transform",
    description: "Sort a series",
    inputs: [],
    outputs: [],
    params: [
      {
        name: "order",
        type: "Enum(ascending|descending)",
        required: false,
        default: "ascending",
        description: "Sort direction",
      },
    ],
    source: { kind: "Curated" },
  },
  {
    name: "scaler",
    category: "Transform",
    description: "Scale a series",
    inputs: [],
    outputs: [],
    params: [
      {
        name: "factor",
        type: "Number",
        required: false,
        default: 1,
        description: "Scale factor",
      },
    ],
    source: { kind: "Curated" },
  },
];

function Harness() {
  const editor = useWorkflowEditor({ catalog: CATALOG });
  return (
    <>
      <button type="button" onClick={() => editor.addNode("sorter")}>
        add sorter
      </button>
      <button type="button" onClick={() => editor.addNode("scaler")}>
        add scaler
      </button>
      <output aria-label="params">
        {JSON.stringify(editor.graph.nodes[0]?.params ?? null)}
      </output>
      <WorkflowInspector editor={editor} />
    </>
  );
}

describe("WorkflowInspector", () => {
  it("removes an enum override when (default) is selected", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add sorter"));
    expect(screen.getByLabelText("params").textContent).toBe(
      '{"order":"ascending"}',
    );
    fireEvent.change(screen.getByLabelText(/order/), {
      target: { value: "" },
    });
    expect(screen.getByLabelText("params").textContent).toBe("{}");
  });

  it("commits a numeric parameter on blur, not on every keystroke", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add scaler"));
    const input = screen.getByLabelText(/factor/);
    // Intermediate text never reaches the graph (and never starts a rerun).
    fireEvent.change(input, { target: { value: "-" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":1}');
    fireEvent.change(input, { target: { value: "-5" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":1}');
    fireEvent.blur(input);
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":-5}');
    // Clearing while editing keeps the last valid value until blur.
    fireEvent.change(input, { target: { value: "" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":-5}');
    fireEvent.blur(input);
    expect(screen.getByLabelText("params").textContent).toBe("{}");
  });

  it("commits on Enter", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add scaler"));
    const input = screen.getByLabelText(/factor/);
    input.focus();
    fireEvent.change(input, { target: { value: "7" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":7}');
  });

  it("moves focus to the inspector heading after deleting the selected node", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add sorter"));
    const deleteButton = screen.getByRole("button", { name: "Delete node-1" });
    deleteButton.focus();
    fireEvent.click(deleteButton);
    expect(document.activeElement).toBe(
      screen.getByRole("heading", { name: "Inspector" }),
    );
  });
});
