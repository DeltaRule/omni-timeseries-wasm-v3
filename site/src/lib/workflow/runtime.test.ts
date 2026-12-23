import { describe, expect, it } from "vitest";

import { manifestMap } from "./graph";
import { WorkflowRuntime, type NodeExecutor } from "./runtime";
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

function graph(kinds: string[], chain = true): WorkflowGraph {
  const nodes = kinds.map((kind, index) => ({
    id: `node-${index + 1}`,
    kind,
    params: {},
    position: { x: index * 200, y: 0 },
  }));
  const edges = chain
    ? nodes.slice(1).map((node, index) => ({
        id: `edge-${index + 1}`,
        from: { node: nodes[index].id, port: "series" },
        to: { node: node.id, port: "series" },
      }))
    : [];
  return { nodes, edges };
}

async function eventually(
  check: () => boolean,
  message = "condition",
  timeoutMs = 3000,
): Promise<void> {
  const start = Date.now();
  while (!check()) {
    if (Date.now() - start > timeoutMs) {
      throw new Error(`timed out waiting for ${message}`);
    }
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

const sourceExecutor: NodeExecutor = async (node) =>
  node.kind === "source" || node.kind === "relay"
    ? { series: { kind: "TimeSeriesSet", series: [] } }
    : { done: true };

describe("WorkflowRuntime", () => {
  it("runs a DAG to success and paints fresh edges green", async () => {
    const runtime = new WorkflowRuntime({
      executor: sourceExecutor,
      manifests: MANIFESTS,
    });
    runtime.setGraph(graph(["source", "relay", "sink"]));
    runtime.runOnce();
    await eventually(
      () =>
        runtime.getNodeState("node-1").state === "success" &&
        runtime.getNodeState("node-2").state === "success" &&
        runtime.getNodeState("node-3").state === "success",
      "all nodes successful",
    );
    const snapshot = runtime.getSnapshot();
    expect(snapshot.edgeColors["edge-1"]).toBe("green");
    expect(snapshot.edgeColors["edge-2"]).toBe("green");
    expect(
      snapshot.logs.some((entry) => entry.event === "node_success"),
    ).toBe(true);
    expect(snapshot.logs.some((entry) => entry.event === "run_complete")).toBe(true);
    runtime.dispose();
  });

  it("reports an error, blocks downstream and paints the failing edge red", async () => {
    const executor: NodeExecutor = async (node) => {
      if (node.kind === "relay") {
        throw new Error("relay exploded");
      }
      return { series: { kind: "TimeSeriesSet", series: [] } };
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    runtime.setGraph(graph(["source", "relay", "sink"]));
    runtime.runOnce();
    await eventually(
      () =>
        runtime.getNodeState("node-2").state === "error" &&
        runtime.getNodeState("node-3").state === "blocked",
      "error and blocked downstream",
    );
    expect(runtime.getNodeState("node-2").error).toContain("relay exploded");
    expect(runtime.getSnapshot().edgeColors["edge-2"]).toBe("red");
    expect(runtime.getSnapshot().edgeColors["edge-1"]).toBe("green");
    runtime.dispose();
  });

  it("cancels one running node and marks it as cancelled", async () => {
    const executor: NodeExecutor = (_node, _inputs, context) =>
      new Promise((_resolve, reject) => {
        context.signal.addEventListener("abort", () =>
          reject(new Error("aborted")),
        );
      });
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    runtime.setGraph(graph(["source"]));
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "running",
      "node running",
    );
    runtime.cancelNode("node-1");
    await eventually(
      () => runtime.getNodeState("node-1").state === "error",
      "node cancelled",
    );
    expect(runtime.getNodeState("node-1").error).toBe("Cancelled by user");
    runtime.dispose();
  });

  it("force-reruns a finished node", async () => {
    let runs = 0;
    const executor: NodeExecutor = async () => {
      runs += 1;
      return { series: { kind: "TimeSeriesSet", series: [] } };
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    runtime.setGraph(graph(["source"]));
    runtime.runOnce();
    await eventually(() => runtime.getNodeState("node-1").state === "success");
    expect(runs).toBe(1);
    runtime.rerunNode("node-1");
    await eventually(() => runs === 2, "rerun");
    runtime.dispose();
  });

  it("pauses scheduling between nodes but lets running work finish", async () => {
    const gate = deferred<void>();
    const started: string[] = [];
    const executor: NodeExecutor = async (node) => {
      started.push(node.id);
      if (node.id === "node-1") {
        await gate.promise;
      }
      return { series: { kind: "TimeSeriesSet", series: [] } };
    };
    const runtime = new WorkflowRuntime({
      executor,
      manifests: MANIFESTS,
      maxConcurrent: 1,
    });
    runtime.setGraph(graph(["source", "sink"]));
    runtime.setLive(true);
    await eventually(() => started.includes("node-1"), "first node started");
    runtime.setLive(false);
    gate.resolve();
    await eventually(() => runtime.getNodeState("node-1").state === "success");
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(started).toEqual(["node-1"]);
    runtime.setLive(true);
    await eventually(() => started.includes("node-2"), "second node started");
    runtime.dispose();
  });

  it("auto-runs newly added nodes in live mode", async () => {
    const runtime = new WorkflowRuntime({
      executor: sourceExecutor,
      manifests: MANIFESTS,
    });
    runtime.setGraph(graph(["source"]));
    runtime.setLive(true);
    await eventually(() => runtime.getNodeState("node-1").state === "success");
    runtime.setGraph(graph(["source", "sink"]));
    await eventually(
      () => runtime.getNodeState("node-2").state === "success",
      "new downstream node runs live",
    );
    runtime.dispose();
  });

  it("keeps a successful node fresh until an upstream edit makes it stale", async () => {
    const runtime = new WorkflowRuntime({
      executor: sourceExecutor,
      manifests: MANIFESTS,
    });
    const initial = graph(["source", "sink"]);
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(
      () =>
        runtime.getNodeState("node-1").state === "success" &&
        runtime.getNodeState("node-2").state === "success",
    );
    runtime.setGraph({
      ...initial,
      nodes: initial.nodes.map((node) =>
        node.id === "node-1" ? { ...node, params: { changed: true } } : node,
      ),
    });
    expect(runtime.getNodeState("node-1").state).toBe("stale");
    expect(runtime.getNodeState("node-2").state).toBe("stale");
    runtime.dispose();
  });
});
