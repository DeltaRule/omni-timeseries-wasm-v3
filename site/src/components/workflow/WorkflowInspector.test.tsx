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
];

function Harness() {
  const editor = useWorkflowEditor({ catalog: CATALOG });
  return (
    <>
      <button type="button" onClick={() => editor.addNode("sorter")}>
        add sorter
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
});
