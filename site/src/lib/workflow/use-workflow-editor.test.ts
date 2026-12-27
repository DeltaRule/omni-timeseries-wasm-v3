// @vitest-environment jsdom
import { StrictMode } from "react";
import { act, renderHook, waitFor } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { WORKFLOW_ERROR, type NodeManifest } from "./types";
import { useWorkflowEditor } from "./use-workflow-editor";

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
      { name: "number", type: "Number", optional: true, description: "" },
    ],
    outputs: [],
    params: [
      { name: "label", type: "String", required: false, default: "out", description: "" },
    ],
    source: { kind: "Curated" },
  },
];

function setup() {
  return renderHook(() => useWorkflowEditor({ catalog: CATALOG }));
}

describe("useWorkflowEditor", () => {
  it("adds, selects and connects nodes", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
    });
    act(() => {
      result.current.addNode("sink");
    });
    expect(result.current.graph.nodes).toHaveLength(2);
    expect(result.current.selectedNodeIds).toEqual(["node-2"]);
    let ok = false;
    act(() => {
      ok = result.current.connect(
        { node: "node-1", port: "series" },
        { node: "node-2", port: "series" },
      );
    });
    expect(ok).toBe(true);
    expect(result.current.graph.edges).toHaveLength(1);
    expect(result.current.graph.edges[0].id).toBe("edge-1");
  });

  it("places a new node in a free grid slot after a deletion", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
      result.current.addNode("source");
      result.current.addNode("source");
    });
    act(() => {
      result.current.deleteItems(["node-1"]);
    });
    act(() => {
      result.current.addNode("source");
    });
    const positions = result.current.graph.nodes.map(
      (node) => `${node.position.x}:${node.position.y}`,
    );
    expect(new Set(positions).size).toBe(positions.length);
  });

  it("rejects invalid connections with the exact code and no edge", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
      result.current.addNode("sink");
    });
    act(() => {
      const ok = result.current.connect(
        { node: "node-1", port: "count" },
        { node: "node-2", port: "series" },
      );
      expect(ok).toBe(false);
    });
    expect(result.current.graph.edges).toHaveLength(0);
    expect(result.current.notice?.code).toBe(WORKFLOW_ERROR.PORT_INCOMPATIBLE);
    expect(result.current.notice?.message).toContain("PORT_INCOMPATIBLE");
  });

  it("undoes and redoes graph edits (including edge creation)", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
      result.current.addNode("sink");
    });
    act(() => {
      result.current.connect(
        { node: "node-1", port: "series" },
        { node: "node-2", port: "series" },
      );
    });
    expect(result.current.graph.edges).toHaveLength(1);
    act(() => {
      result.current.undo();
    });
    expect(result.current.graph.edges).toHaveLength(0);
    act(() => {
      result.current.redo();
    });
    expect(result.current.graph.edges).toHaveLength(1);
  });

  it("reports UNDO_STACK_EMPTY when undoing with no history", () => {
    const { result } = setup();
    act(() => {
      result.current.undo();
    });
    expect(result.current.notice?.code).toBe(WORKFLOW_ERROR.UNDO_STACK_EMPTY);
  });

  it("reconciles restored edges after a manifest change", () => {
    const { result, rerender } = renderHook(
      ({ catalog }: { catalog: NodeManifest[] }) =>
        useWorkflowEditor({ catalog }),
      { initialProps: { catalog: CATALOG } },
    );
    act(() => {
      result.current.addNode("source");
      result.current.addNode("sink");
    });
    act(() => {
      result.current.connect(
        { node: "node-1", port: "series" },
        { node: "node-2", port: "series" },
      );
    });
    expect(result.current.graph.edges).toHaveLength(1);
    // Undo first: the edge now waits in the redo stack as a snapshot
    // recorded before the manifest change.
    act(() => {
      result.current.undo();
    });
    expect(result.current.graph.edges).toHaveLength(0);
    // The sink's series input now accepts only Number: the existing edge is
    // marked invalid rather than silently staying valid.
    rerender({
      catalog: CATALOG.map((manifest) =>
        manifest.name === "sink"
          ? {
              ...manifest,
              inputs: manifest.inputs.map((port) =>
                port.name === "series" ? { ...port, type: "Number" } : port,
              ),
            }
          : manifest,
      ),
    });
    act(() => {
      result.current.redo();
    });
    // Redo restores a snapshot recorded before the manifest change: without
    // reconciliation it would come back as a valid edge.
    expect(result.current.graph.edges).toHaveLength(1);
    expect(result.current.graph.edges[0]?.invalidReason).toContain(
      WORKFLOW_ERROR.PORT_INCOMPATIBLE,
    );
  });

  it("copies, pastes and duplicates the selection with remapped edges", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
      result.current.addNode("sink");
    });
    act(() => {
      result.current.connect(
        { node: "node-1", port: "series" },
        { node: "node-2", port: "series" },
      );
      result.current.select(["node-1", "node-2"]);
    });
    act(() => {
      result.current.copySelection();
    });
    act(() => {
      result.current.paste();
    });
    expect(result.current.graph.nodes).toHaveLength(4);
    expect(result.current.graph.edges).toHaveLength(2);
    const pastedEdge = result.current.graph.edges[1];
    expect(pastedEdge.from.node).toBe("node-3");
    expect(pastedEdge.to.node).toBe("node-4");

    act(() => {
      result.current.select(["node-1", "node-2"]);
      result.current.duplicate();
    });
    expect(result.current.graph.nodes).toHaveLength(6);
    expect(result.current.graph.edges).toHaveLength(3);
  });

  it("moves each repeated paste so copies never stack", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
      result.current.select(["node-1"]);
      result.current.copySelection();
    });
    act(() => {
      result.current.paste();
    });
    act(() => {
      result.current.paste();
    });
    const positions = result.current.graph.nodes
      .slice(1)
      .map((node) => `${node.position.x}:${node.position.y}`);
    expect(new Set(positions).size).toBe(positions.length);
  });

  it("reports CLIPBOARD_INVALID when pasting an empty clipboard", () => {
    const { result } = setup();
    act(() => {
      result.current.paste();
    });
    expect(result.current.notice?.code).toBe(WORKFLOW_ERROR.CLIPBOARD_INVALID);
  });

  it("deletes selected nodes together with incident edges", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
      result.current.addNode("sink");
    });
    act(() => {
      result.current.connect(
        { node: "node-1", port: "series" },
        { node: "node-2", port: "series" },
      );
    });
    act(() => {
      result.current.deleteItems(["node-1"]);
    });
    expect(result.current.graph.nodes.map((node) => node.id)).toEqual(["node-2"]);
    expect(result.current.graph.edges).toHaveLength(0);
  });

  it("updates node params and records the change in history", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("sink");
    });
    act(() => {
      result.current.updateParams("node-1", { label: "custom" });
    });
    expect(result.current.graph.nodes[0].params).toEqual({ label: "custom" });
    act(() => {
      result.current.undo();
    });
    expect(result.current.graph.nodes[0].params).toEqual({ label: "out" });
  });

  it("moves nodes during a drag with a single history entry on drop", () => {
    const { result } = setup();
    act(() => {
      result.current.addNode("source");
    });
    act(() => {
      result.current.beginNodeDrag();
      result.current.moveNodes({ "node-1": { x: 100, y: 120 } });
    });
    expect(result.current.graph.nodes[0].position).toEqual({ x: 100, y: 120 });
    act(() => {
      result.current.endNodeDrag();
    });
    act(() => {
      result.current.undo();
    });
    expect(result.current.graph.nodes[0].position).not.toEqual({ x: 100, y: 120 });
  });

  it("keeps running after StrictMode replays the effects", async () => {
    // StrictMode mounts, cleans up (disposing the runtime) and mounts again.
    // Without resume() the second cycle would leave Run/Live dead.
    const { result } = renderHook(
      () =>
        useWorkflowEditor({
          catalog: CATALOG,
          executor: async () => ({ series: 1, count: 1 }),
        }),
      { wrapper: StrictMode },
    );
    act(() => {
      result.current.addNode("source");
    });
    act(() => {
      result.current.runOnce();
    });
    await waitFor(() =>
      expect(result.current.nodeStates["node-1"]?.state).toBe("success"),
    );
  });

  it("toggles live mode through the runtime", () => {
    const { result } = setup();
    expect(result.current.live).toBe(false);
    act(() => {
      result.current.toggleLive();
    });
    expect(result.current.live).toBe(true);
    act(() => {
      result.current.setLive(false);
    });
    expect(result.current.live).toBe(false);
  });
});
