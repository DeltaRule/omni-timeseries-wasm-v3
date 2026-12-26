import { describe, expect, it } from "vitest";

import {
  copySelection,
  deserializeClipboard,
  duplicateSelection,
  parseClipboard,
  pasteClipboard,
  serializeClipboard,
} from "./clipboard";
import { manifestMap } from "./graph";
import { WORKFLOW_ERROR } from "./types";
import type { NodeManifest, WorkflowGraph } from "./types";

const MANIFESTS = manifestMap([
  {
    name: "source",
    category: "Input",
    description: "",
    inputs: [],
    outputs: [
      { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    ],
    params: [],
    source: { kind: "Curated" },
  } satisfies NodeManifest,
  {
    name: "sink",
    category: "Output",
    description: "",
    inputs: [
      { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    ],
    outputs: [],
    params: [],
    source: { kind: "Curated" },
  } satisfies NodeManifest,
]);

const GRAPH: WorkflowGraph = {
  nodes: [
    { id: "node-1", kind: "source", params: {}, position: { x: 10, y: 20 } },
    { id: "node-2", kind: "sink", params: {}, position: { x: 300, y: 20 } },
    { id: "node-3", kind: "source", params: {}, position: { x: 10, y: 200 } },
  ],
  edges: [
    {
      id: "edge-1",
      from: { node: "node-1", port: "series" },
      to: { node: "node-2", port: "series" },
    },
    {
      id: "edge-2",
      from: { node: "node-3", port: "series" },
      to: { node: "node-2", port: "series" },
    },
  ],
};

describe("workflow clipboard", () => {
  it("copies selected nodes and only internal edges", () => {
    const payload = copySelection(GRAPH, ["node-1", "node-2"]);
    expect(payload.nodes.map((node) => node.id)).toEqual(["node-1", "node-2"]);
    expect(payload.edges.map((edge) => edge.id)).toEqual(["edge-1"]);
  });

  it("brings an edge's endpoints along when only the edge is copied", () => {
    const payload = copySelection(GRAPH, [], ["edge-2"]);
    expect(payload.nodes.map((node) => node.id)).toEqual(["node-2", "node-3"]);
    expect(payload.edges.map((edge) => edge.id)).toEqual(["edge-2"]);
  });

  it("rejects an empty selection with CLIPBOARD_INVALID", () => {
    expect(() => copySelection(GRAPH, [])).toThrowError(
      new RegExp(WORKFLOW_ERROR.CLIPBOARD_INVALID),
    );
  });

  it("pastes with fresh ids, remapped edges and an offset", () => {
    const payload = copySelection(GRAPH, ["node-1", "node-2"]);
    const result = pasteClipboard(GRAPH, payload, MANIFESTS);
    expect(result.nodeIds).toHaveLength(2);
    expect(result.edgeIds).toHaveLength(1);
    expect(result.nodeIds).not.toContain("node-1");
    const pasted = result.graph.nodes.filter((node) =>
      result.nodeIds.includes(node.id),
    );
    expect(pasted[0].position).toEqual({ x: 42, y: 52 });
    const edge = result.graph.edges.find((entry) => entry.id === result.edgeIds[0]);
    expect(edge?.from.node).toBe(result.nodeIds[0]);
    expect(edge?.to.node).toBe(result.nodeIds[1]);
  });

  it("offsets repeated pastes instead of stacking them", () => {
    const payload = copySelection(GRAPH, ["node-1"]);
    const first = pasteClipboard(GRAPH, payload, MANIFESTS);
    const second = pasteClipboard(first.graph, payload, MANIFESTS);
    const firstNode = first.graph.nodes.find(
      (node) => node.id === first.nodeIds[0],
    );
    const secondNode = second.graph.nodes.find(
      (node) => node.id === second.nodeIds[0],
    );
    expect(firstNode?.position).toEqual({ x: 42, y: 52 });
    expect(secondNode?.position).toEqual({ x: 74, y: 84 });
  });

  it("duplicates a selection in one step", () => {
    const result = duplicateSelection(GRAPH, MANIFESTS, ["node-3"]);
    expect(result.nodeIds).toHaveLength(1);
    expect(result.graph.nodes).toHaveLength(GRAPH.nodes.length + 1);
    expect(result.graph.edges).toHaveLength(GRAPH.edges.length);
  });

  it("validates untrusted payloads strictly", () => {
    const payload = copySelection(GRAPH, ["node-1"]);
    const roundTrip = deserializeClipboard(serializeClipboard(payload));
    expect(roundTrip.nodes).toHaveLength(1);
    for (const [index, bad] of [
      null,
      { version: 2, nodes: [], edges: [] },
      { version: 1, nodes: "nope", edges: [] },
      { version: 1, nodes: [{ id: "a", kind: "source", params: {}, position: { x: 0, y: 0 } }, { id: "a", kind: "source", params: {}, position: { x: 1, y: 1 } }], edges: [] },
      { version: 1, nodes: [{ id: "a", kind: "source", params: { bad: Infinity }, position: { x: 0, y: 0 } }], edges: [] },
      { version: 1, nodes: [{ id: "a", kind: "source", params: {}, position: { x: 0 } }], edges: [] },
      { version: 1, nodes: [], edges: [{ id: "e", from: { node: "missing", port: "p" }, to: { node: "missing", port: "p" } }] },
    ].entries()) {
      expect(() => parseClipboard(bad), `payload ${index}`).toThrowError(
        new RegExp(WORKFLOW_ERROR.CLIPBOARD_INVALID),
      );
    }
    expect(() => deserializeClipboard("{not json")).toThrowError(
      new RegExp(WORKFLOW_ERROR.CLIPBOARD_INVALID),
    );
  });

  it("rejects pasting a node type the catalogue no longer knows", () => {
    const payload = copySelection(GRAPH, ["node-1"]);
    expect(() => pasteClipboard(GRAPH, payload, manifestMap([]))).toThrowError(
      new RegExp(WORKFLOW_ERROR.NODE_TYPE_UNKNOWN),
    );
  });
});
