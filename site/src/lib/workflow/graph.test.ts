import { describe, expect, it } from "vitest";

import {
  addEdge,
  cyclicNodeIds,
  downstreamOf,
  manifestMap,
  reconcileEdges,
  topologicalOrder,
  validateConnection,
  wouldCreateCycle,
} from "./graph";
import { WORKFLOW_ERROR, WorkflowEditorError } from "./types";
import type { NodeManifest, WorkflowGraph } from "./types";

function manifest(
  name: string,
  inputs: NodeManifest["inputs"] = [],
  outputs: NodeManifest["outputs"] = [],
): NodeManifest {
  return {
    name,
    category: "Transform",
    description: name,
    inputs,
    outputs,
    params: [],
    source: { kind: "Curated" },
  };
}

const MANIFESTS = [
  manifest("source", [], [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    { name: "count", type: "Number", optional: false, description: "" },
  ]),
  manifest("relay", [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
  ], [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    { name: "table", type: "Table", optional: false, description: "" },
  ]),
  manifest("sink", [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    { name: "table", type: "Table", optional: true, description: "" },
    { name: "number", type: "Number", optional: true, description: "" },
  ]),
];

const LOOKUP = manifestMap(MANIFESTS);

function node(id: string, kind: string) {
  return { id, kind, params: {}, position: { x: 0, y: 0 } };
}

function graph(nodes: ReturnType<typeof node>[], edges: WorkflowGraph["edges"] = []): WorkflowGraph {
  return { nodes, edges };
}

describe("connection validation", () => {
  it("accepts exact and representational widening connections", () => {
    const g = graph([node("a", "source"), node("b", "sink")]);
    const exact = validateConnection(g, LOOKUP, { node: "a", port: "series" }, { node: "b", port: "series" });
    expect(exact.ok).toBe(true);
    expect(exact.input?.type).toBe("TimeSeriesSet");
    // Table accepts TimeSeriesSet (representational widening).
    const widened = validateConnection(g, LOOKUP, { node: "a", port: "series" }, { node: "b", port: "table" });
    expect(widened.ok).toBe(true);
  });

  it("rejects incompatible port types with PORT_INCOMPATIBLE", () => {
    const g = graph([node("a", "source"), node("b", "sink")]);
    const check = validateConnection(g, LOOKUP, { node: "a", port: "series" }, { node: "b", port: "number" });
    expect(check.ok).toBe(false);
    expect(check.code).toBe(WORKFLOW_ERROR.PORT_INCOMPATIBLE);
    expect(check.reason).toContain("TimeSeriesSet");
  });

  it("rejects unknown node types and unknown ports", () => {
    const g = graph([node("a", "source"), node("b", "sink")]);
    expect(
      validateConnection(g, LOOKUP, { node: "a", port: "series" }, { node: "ghost", port: "series" }).code,
    ).toBe(WORKFLOW_ERROR.NODE_TYPE_UNKNOWN);
    const unknownKind = graph([node("a", "not-in-catalog"), node("b", "sink")]);
    expect(
      validateConnection(unknownKind, LOOKUP, { node: "a", port: "series" }, { node: "b", port: "series" }).code,
    ).toBe(WORKFLOW_ERROR.NODE_TYPE_UNKNOWN);
    expect(
      validateConnection(g, LOOKUP, { node: "a", port: "nope" }, { node: "b", port: "series" }).code,
    ).toBe(WORKFLOW_ERROR.PORT_INCOMPATIBLE);
  });

  it("rejects a second edge into the same input", () => {
    const g = graph(
      [node("a", "source"), node("a2", "source"), node("b", "sink")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
      ],
    );
    const check = validateConnection(g, LOOKUP, { node: "a2", port: "series" }, { node: "b", port: "series" });
    expect(check.ok).toBe(false);
    expect(check.occupiedEdgeId).toBe("edge-1");
    expect(check.code).toBe(WORKFLOW_ERROR.PORT_INCOMPATIBLE);
  });

  it("treats a preserved invalid edge as occupying its target input", () => {
    const g = graph(
      [node("a", "source"), node("a2", "source"), node("b", "sink")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
          invalidReason: `${WORKFLOW_ERROR.PORT_INCOMPATIBLE}: port no longer exists`,
        },
      ],
    );
    const check = validateConnection(g, LOOKUP, { node: "a2", port: "series" }, { node: "b", port: "series" });
    expect(check.ok).toBe(false);
    expect(check.occupiedEdgeId).toBe("edge-1");
    expect(check.code).toBe(WORKFLOW_ERROR.PORT_INCOMPATIBLE);
  });

  it("detects cycles including self-loops", () => {
    const g = graph(
      [node("a", "relay"), node("b", "relay")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
      ],
    );
    expect(wouldCreateCycle(g, { node: "b", port: "series" }, { node: "a", port: "series" })).toBe(true);
    expect(
      validateConnection(g, LOOKUP, { node: "b", port: "series" }, { node: "a", port: "series" }).code,
    ).toBe(WORKFLOW_ERROR.CYCLE_DETECTED);
    expect(wouldCreateCycle(g, { node: "a", port: "series" }, { node: "a", port: "series" })).toBe(true);
  });

  it("adds a validated edge with a fresh id and throws otherwise", () => {
    const g = graph([node("a", "source"), node("b", "sink")]);
    const next = addEdge(g, LOOKUP, { node: "a", port: "series" }, { node: "b", port: "series" });
    expect(next.edges).toHaveLength(1);
    expect(next.edges[0].id).toBe("edge-1");
    expect(() =>
      addEdge(g, LOOKUP, { node: "a", port: "series" }, { node: "b", port: "number" }),
    ).toThrowError(WorkflowEditorError);
  });
});

describe("graph reconciliation", () => {
  it("keeps edges whose port disappeared and marks them invalid", () => {
    const g = graph(
      [node("a", "source"), node("b", "sink")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
      ],
    );
    const shrunk = manifestMap([
      MANIFESTS[0],
      manifest("sink", [
        { name: "other", type: "String", optional: false, description: "" },
      ]),
    ]);
    const reconciled = reconcileEdges(g, shrunk);
    expect(reconciled.edges).toHaveLength(1);
    expect(reconciled.edges[0].invalidReason).toContain(
      WORKFLOW_ERROR.PORT_INCOMPATIBLE,
    );
    // Undo restores the port set and the same edge becomes valid again.
    expect(reconcileEdges(reconciled, LOOKUP).edges[0].invalidReason).toBeNull();
  });

  it("marks edges with unknown endpoint types invalid", () => {
    const g = graph(
      [node("a", "source"), node("b", "sink")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
      ],
    );
    const reconciled = reconcileEdges(g, manifestMap([MANIFESTS[0]]));
    expect(reconciled.edges[0].invalidReason).toContain(
      WORKFLOW_ERROR.NODE_TYPE_UNKNOWN,
    );
  });

  it("invalidates removed dynamic ports on selection change but preserves edges for undo", () => {
    const splitManifest: NodeManifest = {
      name: "transform.split_columns",
      category: "Transform",
      description: "split",
      inputs: [{ name: "data", type: "Table", optional: false, description: "" }],
      outputs: [],
      params: [],
      source: { kind: "Curated" },
      dynamicOutputs: [
        { prefix: "out:col:", type: "TimeSeriesSet", optional: false, description: "col" },
      ],
    };
    const sinkManifest = manifest("sink", [
      { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
    ]);
    const lookup = manifestMap([splitManifest, sinkManifest]);
    const g: WorkflowGraph = {
      nodes: [
        { id: "s", kind: "transform.split_columns", params: { valueColumns: ["temp", "humidity"] }, position: { x: 0, y: 0 } },
        { id: "t1", kind: "sink", params: {}, position: { x: 0, y: 0 } },
        { id: "t2", kind: "sink", params: {}, position: { x: 0, y: 0 } },
      ],
      edges: [
        { id: "e1", from: { node: "s", port: "out:col:temp" }, to: { node: "t1", port: "series" } },
        { id: "e2", from: { node: "s", port: "out:col:humidity" }, to: { node: "t2", port: "series" } },
      ],
    };

    // Selection changes: humidity removed, temp survives.
    const changed: WorkflowGraph = {
      ...g,
      nodes: g.nodes.map((n) => n.id === "s" ? { ...n, params: { valueColumns: ["temp"] } } : n),
    };
    const reconciled = reconcileEdges(changed, lookup);
    expect(reconciled.edges).toHaveLength(2); // preserved for undo
    const e1 = reconciled.edges.find((e) => e.id === "e1")!;
    const e2 = reconciled.edges.find((e) => e.id === "e2")!;
    expect(e1.invalidReason ?? null).toBeNull(); // surviving port keeps id/edge valid
    expect(e2.invalidReason).toContain(WORKFLOW_ERROR.PORT_INCOMPATIBLE); // removed port invalid

    // Undo (restore selection) restores validity without recreating edge.
    const restored = reconcileEdges(
      { ...changed, nodes: g.nodes },
      lookup,
    );
    expect(restored.edges.find((e) => e.id === "e2")!.invalidReason ?? null).toBeNull();
  });
});

describe("ordering and reachability", () => {
  it("returns a deterministic topological order", () => {
    const g = graph(
      [node("b", "sink"), node("a", "source")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
      ],
    );
    expect(topologicalOrder(g)).toEqual(["a", "b"]);
  });

  it("throws CYCLE_DETECTED instead of looping", () => {
    const g = graph(
      [node("a", "relay"), node("b", "relay")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
        {
          id: "edge-2",
          from: { node: "b", port: "series" },
          to: { node: "a", port: "series" },
        },
      ],
    );
    expect(() => topologicalOrder(g)).toThrowError(/CYCLE_DETECTED/);
  });

  it("reports exactly the nodes on a cycle, not their descendants", () => {
    const g = graph(
      [node("a", "relay"), node("b", "relay"), node("c", "relay"), node("d", "sink")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
        {
          id: "edge-2",
          from: { node: "b", port: "series" },
          to: { node: "a", port: "series" },
        },
        {
          id: "edge-3",
          from: { node: "b", port: "series" },
          to: { node: "c", port: "series" },
        },
        {
          id: "edge-4",
          from: { node: "c", port: "series" },
          to: { node: "d", port: "series" },
        },
      ],
    );
    expect([...cyclicNodeIds(g)].sort()).toEqual(["a", "b"]);
    expect([...cyclicNodeIds(graph([node("a", "source")], []))]).toEqual([]);
  });

  it("detects a self-loop as a cycle", () => {
    const g = graph(
      [node("a", "relay")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "a", port: "series" },
        },
      ],
    );
    expect([...cyclicNodeIds(g)]).toEqual(["a"]);
  });

  it("ignores preserved invalid edges in every graph walk", () => {
    const g = graph(
      [node("a", "relay"), node("b", "relay")],
      [
        {
          id: "edge-1",
          from: { node: "b", port: "series" },
          to: { node: "a", port: "series" },
          invalidReason: "PORT_INCOMPATIBLE: port no longer exists",
        },
      ],
    );
    // The red edge must not reject a valid connection as cyclic ...
    expect(
      wouldCreateCycle(g, { node: "a", port: "series" }, { node: "b", port: "series" }),
    ).toBe(false);
    // ... nor mark healthy nodes as cyclic or poison the topological order.
    expect([...cyclicNodeIds(g)]).toEqual([]);
    expect(topologicalOrder(g)).toEqual(["a", "b"]);
  });

  it("collects downstream nodes once", () => {
    const g = graph(
      [node("a", "source"), node("b", "relay"), node("c", "sink")],
      [
        {
          id: "edge-1",
          from: { node: "a", port: "series" },
          to: { node: "b", port: "series" },
        },
        {
          id: "edge-2",
          from: { node: "b", port: "series" },
          to: { node: "c", port: "series" },
        },
      ],
    );
    expect([...downstreamOf(g, ["a"])].sort()).toEqual(["a", "b", "c"]);
    expect([...downstreamOf(g, ["c"])]).toEqual(["c"]);
  });
});
