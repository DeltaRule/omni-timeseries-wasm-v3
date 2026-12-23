// @vitest-environment jsdom
import { useRef } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { NodeManifest } from "@/lib/workflow/types";
import { useWorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { useWorkflowShortcuts } from "./useWorkflowShortcuts";

afterEach(cleanup);

const CATALOG: NodeManifest[] = [
  {
    name: "source",
    category: "Input",
    description: "Source",
    inputs: [],
    outputs: [
      { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    ],
    params: [],
    source: { kind: "Curated" },
  },
];

function Harness({ enabled = true }: { enabled?: boolean }) {
  const editor = useWorkflowEditor({ catalog: CATALOG });
  const scopeRef = useRef<HTMLDivElement>(null);
  useWorkflowShortcuts(editor, enabled, scopeRef);
  return (
    <>
      <div ref={scopeRef}>
        <button type="button" onClick={() => editor.addNode("source")}>
          add source
        </button>
        <input aria-label="text field" />
        <output aria-label="node count">{editor.graph.nodes.length}</output>
        <output aria-label="notice code">{editor.notice?.code ?? ""}</output>
      </div>
      <button type="button" aria-label="outside shortcut scope">
        outside
      </button>
    </>
  );
}

function nodeCount() {
  return screen.getByLabelText("node count").textContent;
}

describe("useWorkflowShortcuts", () => {
  it("deletes the selection with Delete or Backspace", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add source"));
    expect(nodeCount()).toBe("1");
    fireEvent.keyDown(window, { key: "Delete" });
    expect(nodeCount()).toBe("0");
    fireEvent.click(screen.getByText("add source"));
    fireEvent.keyDown(window, { key: "Backspace" });
    expect(nodeCount()).toBe("0");
  });

  it("undoes and redoes with the documented chords", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add source"));
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(nodeCount()).toBe("0");
    fireEvent.keyDown(window, { key: "z", ctrlKey: true, shiftKey: true });
    expect(nodeCount()).toBe("1");
    fireEvent.keyDown(window, { key: "y", ctrlKey: true });
    expect(nodeCount()).toBe("1");
    fireEvent.keyDown(window, { key: "z", metaKey: true });
    expect(nodeCount()).toBe("0");
  });

  it("copies, pastes and duplicates", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add source"));
    fireEvent.keyDown(window, { key: "c", ctrlKey: true });
    fireEvent.keyDown(window, { key: "v", ctrlKey: true });
    expect(nodeCount()).toBe("2");
    fireEvent.keyDown(window, { key: "d", ctrlKey: true });
    expect(nodeCount()).toBe("3");
  });

  it("ignores shortcuts while typing in a field", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add source"));
    const input = screen.getByLabelText("text field");
    input.focus();
    fireEvent.keyDown(input, { key: "Delete" });
    expect(nodeCount()).toBe("1");
  });

  it("reports an empty undo stack", () => {
    render(<Harness />);
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(screen.getByLabelText("notice code").textContent).toBe(
      "UNDO_STACK_EMPTY",
    );
  });

  it("detaches while disabled and reattaches when enabled changes", () => {
    const { rerender } = render(<Harness enabled={false} />);
    fireEvent.click(screen.getByText("add source"));
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(nodeCount()).toBe("1");
    fireEvent.keyDown(window, { key: "c", ctrlKey: true });
    fireEvent.keyDown(window, { key: "v", ctrlKey: true });
    expect(nodeCount()).toBe("1");
    fireEvent.keyDown(window, { key: "Delete" });
    expect(nodeCount()).toBe("1");

    rerender(<Harness enabled />);
    fireEvent.keyDown(window, { key: "z", ctrlKey: true });
    expect(nodeCount()).toBe("0");
  });

  it("keeps undo working after a keyboard delete drops focus to <body>", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add source"));
    expect(nodeCount()).toBe("1");
    // Deleting the focused node removes it from the DOM; focus falls back
    // to <body>, which must still count as inside the editor for undo.
    fireEvent.keyDown(document.body, { key: "Delete" });
    expect(nodeCount()).toBe("0");
    expect(document.activeElement).toBe(document.body);
    fireEvent.keyDown(document.body, { key: "z", ctrlKey: true });
    expect(nodeCount()).toBe("1");
  });

  it("ignores shortcuts aimed outside the workflow scope", () => {
    render(<Harness />);
    fireEvent.click(screen.getByText("add source"));
    const outside = screen.getByRole("button", {
      name: "outside shortcut scope",
    });
    fireEvent.keyDown(outside, { key: "c", ctrlKey: true });
    fireEvent.keyDown(outside, { key: "v", ctrlKey: true });
    expect(nodeCount()).toBe("1");

    const inside = screen.getByText("add source");
    fireEvent.keyDown(inside, { key: "c", ctrlKey: true });
    fireEvent.keyDown(inside, { key: "v", ctrlKey: true });
    expect(nodeCount()).toBe("2");
  });
});
