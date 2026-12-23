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

  it("keeps a numeric parameter while typing intermediate text", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add scaler"));
    const input = screen.getByLabelText(/factor/);
    // A lone minus sign is not a number yet: the stored value must survive.
    fireEvent.change(input, { target: { value: "-" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":1}');
    fireEvent.change(input, { target: { value: "-5" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":-5}');
    // Clearing while editing keeps the last valid value until blur.
    fireEvent.change(input, { target: { value: "" } });
    expect(screen.getByLabelText("params").textContent).toBe('{"factor":-5}');
    fireEvent.blur(input);
    expect(screen.getByLabelText("params").textContent).toBe("{}");
  });
});
