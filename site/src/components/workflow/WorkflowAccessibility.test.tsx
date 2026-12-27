// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { NodeManifest } from "@/lib/workflow/types";
import { useWorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { WorkflowInspector } from "./WorkflowInspector";
import { WorkflowOutputPreview } from "./WorkflowOutputPreview";

afterEach(cleanup);

const CATALOG: NodeManifest[] = [
  {
    name: "producer",
    category: "Advanced",
    description: "Produces a number",
    inputs: [],
    outputs: [{ name: "output", type: "Number", optional: false, description: "" }],
    params: [],
    source: { kind: "Curated" },
  },
];

function InspectorHarness() {
  const editor = useWorkflowEditor({ catalog: CATALOG, executor: async () => ({ output: 42 }) });
  return (
    <>
      <button type="button" onClick={() => editor.addNode("producer")}>add producer</button>
      <WorkflowInspector editor={editor} />
    </>
  );
}

describe("Workflow accessibility (inspector + output preview)", () => {
  it("output preview exposes labeled controls and tab roles for keyboard/screen-reader use", () => {
    render(<WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} />);

    // Labeled port selector and download controls.
    expect(screen.getByRole("combobox", { name: "Output port" })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Download CSV/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Download TSV/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Download JSON/i })).toBeTruthy();

    // Tablist / tabs with selection state.
    const tablist = screen.getByRole("tablist", { name: "Preview format" });
    expect(tablist).toBeTruthy();
    const csv = screen.getByRole("tab", { name: "CSV" });
    const tsv = screen.getByRole("tab", { name: "TSV" });
    const json = screen.getByRole("tab", { name: "JSON" });
    expect(csv.getAttribute("aria-selected")).toBe("true");
    expect(tsv.getAttribute("aria-selected")).toBe("false");
    expect(json.getAttribute("aria-selected")).toBe("false");

    // Keyboard-like activation via click/focus interactions: tabs are focusable buttons.
    tsv.focus();
    expect(document.activeElement).toBe(tsv);
    fireEvent.click(tsv);
    expect(tsv.getAttribute("aria-selected")).toBe("true");
    expect(csv.getAttribute("aria-selected")).toBe("false");
    expect(screen.getByRole("tabpanel", { name: "TSV preview" })).toBeTruthy();
  });

  it("inspector exposes labeled output-visibility controls and manages focus on delete", () => {
    render(<InspectorHarness />);
    fireEvent.click(screen.getByText("add producer"));

    // Labeled visibility toggle is keyboard-operable (checkbox).
    const toggle = screen.getByRole("checkbox", { name: "output visibility output" });
    toggle.focus();
    expect(document.activeElement).toBe(toggle);
    fireEvent.click(toggle);
    expect((toggle as HTMLInputElement).checked).toBe(false);
    fireEvent.keyDown(toggle, { key: " ", code: "Space" });
    fireEvent.click(toggle); // ensure toggle back via input interaction
    expect((toggle as HTMLInputElement).checked).toBe(true);

    // Focus management: deleting selected node moves focus to inspector heading.
    const deleteButton = screen.getByRole("button", { name: "Delete node-1" });
    deleteButton.focus();
    fireEvent.click(deleteButton);
    expect(document.activeElement).toBe(
      screen.getByRole("heading", { name: "Inspector" }),
    );
  });
});
