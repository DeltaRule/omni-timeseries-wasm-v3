import { describe, expect, it } from "vitest";

import { manifestMap, reconcileEdges, topologicalOrder, validateConnection } from "./graph";
import { HistoryStack } from "./history";
import { WorkflowRuntime } from "./runtime";
import { edgeColor, edgeConditions } from "./state";
import type { NodeManifest, WorkflowGraph } from "./types";

const COUNT = 160;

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

const MANIFESTS = manifestMap([
  manifest("source", [], [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
  ]),
  manifest("relay", [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
  ], [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
  ]),
  manifest("sink", [
    { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
  ]),
]);

const nodes = Array.from({ length: COUNT }, (_, index) => ({
  id: `node-${index + 1}`,
  kind: index === 0 ? "source" : index === COUNT - 1 ? "sink" : "relay",
  params: {},
  position: { x: index * 40, y: index * 20 },
}));

const GRAPH: WorkflowGraph = {
  nodes,
  edges: nodes.slice(1).map((node, index) => ({
    id: `edge-${index + 1}`,
    from: { node: nodes[index].id, port: "series" },
    to: { node: node.id, port: "series" },
  })),
};

describe("100+ node performance", () => {
  it("orders, validates, reconciles, colours and snapshots 160 nodes quickly", () => {
    const start = performance.now();
    expect(topologicalOrder(GRAPH)).toHaveLength(COUNT);

    const reconciled = reconcileEdges(GRAPH, MANIFESTS);
    expect(reconciled.edges).toHaveLength(COUNT - 1);
    expect(reconciled.edges.every((edge) => !edge.invalidReason)).toBe(true);

    for (const edge of GRAPH.edges) {
      const check = validateConnection(GRAPH, MANIFESTS, edge.from, edge.to);
      expect(check.occupiedEdgeId).toBe(edge.id);
    }

    for (let index = 0; index < 2000; index += 1) {
      expect(edgeColor(edgeConditions("success", "ready"))).toBe("green");
    }

    const history = new HistoryStack<WorkflowGraph>(100);
    for (let index = 0; index < 300; index += 1) {
      history.record(GRAPH);
    }
    let current = GRAPH;
    for (let index = 0; index < 100; index += 1) {
      current = history.undo(current);
    }
    expect(current).toBe(GRAPH);

    const runtime = new WorkflowRuntime({
      executor: async () => ({}),
      manifests: MANIFESTS,
    });
    runtime.setGraph(GRAPH);
    // Pre-run nodes are runnable but not scheduled; they must not be reported
    // as queued until execution is actually requested.
    expect(runtime.getSnapshot().nodeStates["node-1"].state).toBe("ready");
    expect(runtime.getSnapshot().nodeStates["node-160"].state).toBe("ready");
    runtime.dispose();

    const elapsed = performance.now() - start;
    expect(elapsed).toBeLessThan(3000);
  });
});
