// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { ReactFlowProvider } from "@xyflow/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { NodeManifest } from "@/lib/workflow/types";
import { useWorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { WorkflowToolbar } from "./WorkflowToolbar";

const { fitView } = vi.hoisted(() => ({ fitView: vi.fn() }));

vi.mock("@xyflow/react", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@xyflow/react")>();
  return {
    ...actual,
    useReactFlow: () => ({
      fitView,
      zoomIn: vi.fn(),
      zoomOut: vi.fn(),
    }),
    useViewport: () => ({ zoom: 1 }),
  };
});

afterEach(() => {
  cleanup();
  fitView.mockClear();
});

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

function Harness({ reduceMotion = false }: { reduceMotion?: boolean }) {
  const editor = useWorkflowEditor({ catalog: CATALOG });
  return (
    <>
      <button type="button" onClick={() => editor.addNode("source")}>
        add source
      </button>
      <output aria-label="node count">{editor.graph.nodes.length}</output>
      <output aria-label="selected count">{editor.selectedNodeIds.length}</output>
      <output aria-label="notice code">{editor.notice?.code ?? ""}</output>
      <WorkflowToolbar editor={editor} reduceMotion={reduceMotion} />
    </>
  );
}

function renderToolbar(reduceMotion = false) {
  return render(
    <ReactFlowProvider>
      <Harness reduceMotion={reduceMotion} />
    </ReactFlowProvider>,
  );
}

describe("WorkflowToolbar", () => {
  it("exposes labelled controls and disabled history at the start", () => {
    renderToolbar();
    expect(screen.getByRole("toolbar", { name: "Workflow toolbar" })).toBeTruthy();
    for (const label of [
      "Start live updates",
      "Run workflow once",
      "Undo (Ctrl/Cmd+Z)",
      "Redo (Ctrl/Cmd+Shift+Z or Ctrl/Cmd+Y)",
      "Copy selection (Ctrl/Cmd+C)",
      "Paste (Ctrl/Cmd+V)",
      "Duplicate selection (Ctrl/Cmd+D)",
      "Delete selection (Delete or Backspace)",
      "Zoom out",
      "Zoom in",
      "Fit view",
    ]) {
      expect(screen.getByRole("button", { name: label })).toBeTruthy();
    }
    expect(
      (screen.getByRole("button", { name: "Undo (Ctrl/Cmd+Z)" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(
      (screen.getByRole("button", { name: "Redo (Ctrl/Cmd+Shift+Z or Ctrl/Cmd+Y)" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(
      (screen.getByRole("button", { name: "Copy selection (Ctrl/Cmd+C)" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(
      (screen.getByRole("button", { name: "Paste (Ctrl/Cmd+V)" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(
      (screen.getByRole("button", { name: "Duplicate selection (Ctrl/Cmd+D)" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(
      (screen.getByRole("button", { name: "Delete selection (Delete or Backspace)" }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
  });

  it("toggles live mode with aria-pressed", () => {
    renderToolbar();
    const live = screen.getByRole("button", { name: "Start live updates" });
    expect(live.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(live);
    const pause = screen.getByRole("button", { name: "Pause live updates" });
    expect(pause.getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(pause);
    expect(
      screen.getByRole("button", { name: "Start live updates" }).getAttribute("aria-pressed"),
    ).toBe("false");
  });

  it("drives undo/redo from the toolbar", () => {
    renderToolbar();
    fireEvent.click(screen.getByText("add source"));
    expect(screen.getByLabelText("node count").textContent).toBe("1");
    fireEvent.click(screen.getByRole("button", { name: "Undo (Ctrl/Cmd+Z)" }));
    expect(screen.getByLabelText("node count").textContent).toBe("0");
    fireEvent.click(
      screen.getByRole("button", { name: "Redo (Ctrl/Cmd+Shift+Z or Ctrl/Cmd+Y)" }),
    );
    expect(screen.getByLabelText("node count").textContent).toBe("1");
  });

  it("drives clipboard and delete from the toolbar", () => {
    renderToolbar();
    fireEvent.click(screen.getByText("add source"));
    fireEvent.click(screen.getByRole("button", { name: "Copy selection (Ctrl/Cmd+C)" }));
    fireEvent.click(screen.getByRole("button", { name: "Paste (Ctrl/Cmd+V)" }));
    expect(screen.getByLabelText("node count").textContent).toBe("2");
    fireEvent.click(screen.getByRole("button", { name: "Duplicate selection (Ctrl/Cmd+D)" }));
    expect(screen.getByLabelText("node count").textContent).toBe("3");
    fireEvent.click(
      screen.getByRole("button", { name: "Delete selection (Delete or Backspace)" }),
    );
    expect(screen.getByLabelText("node count").textContent).toBe("2");
  });

  it("renders the zoom percentage", () => {
    renderToolbar();
    expect(screen.getByLabelText("Zoom 100 percent")).toBeTruthy();
  });

  it("respects reduced motion for the fit-view animation", () => {
    const { unmount } = renderToolbar(false);
    fireEvent.click(screen.getByRole("button", { name: "Fit view" }));
    expect(fitView).toHaveBeenLastCalledWith(
      expect.objectContaining({ duration: 200 }),
    );
    unmount();
    renderToolbar(true);
    fireEvent.click(screen.getByRole("button", { name: "Fit view" }));
    expect(fitView).toHaveBeenLastCalledWith(
      expect.objectContaining({ duration: 0 }),
    );
  });
});
