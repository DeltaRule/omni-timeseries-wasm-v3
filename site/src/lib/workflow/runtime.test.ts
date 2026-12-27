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

  it("passes literal values for unconnected scalar inputs and exposes outputs", async () => {
    const literalManifests = manifestMap([
      manifest(
        "counter",
        [{ name: "count", type: "Number", optional: false, description: "" }],
        [{ name: "output", type: "Number", optional: false, description: "" }],
      ),
    ]);
    const received: Record<string, unknown>[] = [];
    const runtime = new WorkflowRuntime({
      executor: async (_node, inputs) => {
        received.push(inputs);
        return { output: Number(inputs.count) * 2 };
      },
      manifests: literalManifests,
    });
    runtime.setGraph({
      nodes: [
        {
          id: "node-1",
          kind: "counter",
          params: { count: 21 },
          position: { x: 0, y: 0 },
        },
      ],
      edges: [],
    });
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "literal input ran",
    );
    expect(received).toEqual([{ count: 21 }]);
    expect(runtime.getSnapshot().outputs["node-1"]).toEqual({ output: 42 });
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

  it("cancels one running node without turning it into a fake error", async () => {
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
      () => runtime.getNodeState("node-1").state === "ready",
      "node cancelled",
    );
    expect(runtime.getNodeState("node-1").error).toBeNull();
    // Cancel suspends the node: a later pump must not restart it.
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(runtime.getNodeState("node-1").state).toBe("ready");
    runtime.dispose();
  });

  it("does not run a stale node whose required parameter was removed", async () => {
    let runs = 0;
    const executor: NodeExecutor = async () => {
      runs += 1;
      return { series: runs };
    };
    const paramManifests = manifestMap([
      {
        ...manifest("source"),
        params: [
          {
            name: "value",
            type: "Number",
            required: true,
            default: undefined,
            description: "",
          },
        ],
      },
    ]);
    const runtime = new WorkflowRuntime({
      executor,
      manifests: paramManifests,
    });
    const configured: WorkflowGraph = {
      nodes: [
        {
          id: "node-1",
          kind: "source",
          params: { value: 1 },
          position: { x: 0, y: 0 },
        },
      ],
      edges: [],
    };
    runtime.setGraph(configured);
    runtime.setLive(true);
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "configured node ran",
    );
    expect(runs).toBe(1);

    runtime.setGraph({
      ...configured,
      nodes: [{ ...configured.nodes[0], params: {} }],
    });
    expect(runtime.getNodeState("node-1").state).toBe("unconfigured");
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(runs).toBe(1);
    runtime.dispose();
  });

  it("does not run a cancelled queued node when its upstream finishes", async () => {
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
    await eventually(
      () => runtime.getNodeState("node-1").state === "running",
      "upstream running",
    );
    expect(runtime.getNodeState("node-2").state).toBe("queued");
    runtime.cancelNode("node-2");
    expect(runtime.getNodeState("node-2").state).toBe("ready");

    gate.resolve();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "upstream finished",
    );
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(started).toEqual(["node-1"]);

    runtime.rerunNode("node-2");
    await eventually(
      () => runtime.getNodeState("node-2").state === "success",
      "forced node ran",
    );
    expect(started).toEqual(["node-1", "node-2"]);
    runtime.dispose();
  });

  it("settles a one-shot run when its queued node is cancelled", async () => {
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
    const initial = graph(["source", "sink"]);
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "running",
      "upstream running",
    );
    expect(runtime.getNodeState("node-2").state).toBe("queued");
    runtime.cancelNode("node-2");

    gate.resolve();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "upstream finished",
    );
    // The cancelled node fulfilled the only remaining work of the one-shot
    // request, so the request must be reported complete...
    await eventually(
      () =>
        runtime
          .getSnapshot()
          .logs.some((entry) => entry.event === "run_complete"),
      "run request settled",
    );
    // ...and a later input change must not resurrect it and run the node
    // without a new Run/force request.
    runtime.invalidateAll();
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(started).toEqual(["node-1"]);
    runtime.dispose();
  });

  it("reuses a concurrency slot when a node bails synchronously", async () => {
    const executor: NodeExecutor = async (node) =>
      // The source never produces its declared output: the dependent node
      // bails in startNode (missing input) before any controller exists.
      node.kind === "source" ? {} : { series: { kind: "TimeSeriesSet", series: [] } };
    const runtime = new WorkflowRuntime({
      executor,
      manifests: MANIFESTS,
      maxConcurrent: 1,
    });
    const source: WorkflowGraph = {
      nodes: [
        { id: "node-1", kind: "source", params: {}, position: { x: 0, y: 0 } },
      ],
      edges: [],
    };
    runtime.setGraph(source);
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "source finished",
    );

    // node-2 sorts first and synchronously bails; node-9 must still get the
    // slot that node-2 never used.
    runtime.setGraph({
      nodes: [
        ...source.nodes,
        { id: "node-2", kind: "sink", params: {}, position: { x: 200, y: 0 } },
        { id: "node-9", kind: "source", params: {}, position: { x: 0, y: 200 } },
      ],
      edges: [
        {
          id: "edge-1",
          from: { node: "node-1", port: "series" },
          to: { node: "node-2", port: "series" },
        },
      ],
    });
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-2").state === "blocked",
      "dependent node blocked",
    );
    await eventually(
      () => runtime.getNodeState("node-9").state === "success",
      "independent node ran in the same pass",
    );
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

  it("does not livelock when a forced rerun finds a missing upstream output port", async () => {
    let sinkRuns = 0;
    const executor: NodeExecutor = async (node) => {
      if (node.kind === "source") {
        // Deliberately omit the expected "series" port.
        return { wrong_port: { kind: "TimeSeriesSet", series: [] } };
      }
      sinkRuns += 1;
      return { done: true };
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    // node-1 (source) -> node-2 (sink); sink requires "series" input.
    runtime.setGraph(graph(["source", "sink"]));
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "upstream finished",
    );
    // Give the runtime a chance to (incorrectly) reschedule.
    await new Promise((resolve) => setTimeout(resolve, 50));

    const runsBefore = sinkRuns;
    runtime.rerunNode("node-2");
    await eventually(
      () => runtime.getNodeState("node-2").state === "blocked",
      "missing-port block surfaced",
    );
    expect(runtime.getNodeState("node-2").error).toContain(
      "has no output yet",
    );
    // No livelock: the node must not be repeatedly re-executed.
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect(sinkRuns).toBe(runsBefore);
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

  it("invalidates a target when an upstream edge is rewired to another input port", async () => {
    const rewireManifests = manifestMap([
      manifest("source", [], [
        { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
      ]),
      manifest("rewire", [
        { name: "a", type: "TimeSeriesSet", optional: true, description: "" },
        { name: "b", type: "TimeSeriesSet", optional: true, description: "" },
      ], [
        { name: "series", type: "TimeSeriesSet", optional: false, description: "" },
      ]),
    ]);
    const runtime = new WorkflowRuntime({
      executor: async () => ({ series: { kind: "TimeSeriesSet", series: [] } }),
      manifests: rewireManifests,
    });
    const initial: WorkflowGraph = {
      nodes: [
        { id: "node-1", kind: "source", params: {}, position: { x: 0, y: 0 } },
        { id: "node-2", kind: "rewire", params: {}, position: { x: 200, y: 0 } },
      ],
      edges: [
        {
          id: "edge-1",
          from: { node: "node-1", port: "series" },
          to: { node: "node-2", port: "a" },
        },
      ],
    };
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-2").state === "success",
      "target ran",
    );
    runtime.setGraph({
      ...initial,
      edges: initial.edges.map((edge) => ({
        ...edge,
        to: { ...edge.to, port: "b" },
      })),
    });
    expect(runtime.getNodeState("node-2").state).toBe("stale");
    runtime.dispose();
  });

  it("derives blue, amber and invalid-edge red states", async () => {
    const gate = deferred<void>();
    const executor: NodeExecutor = async (node) => {
      if (node.kind === "source") {
        await gate.promise;
      }
      return { series: { kind: "TimeSeriesSet", series: [] } };
    };
    const runtime = new WorkflowRuntime({
      executor,
      manifests: MANIFESTS,
      maxConcurrent: 2,
    });
    const initial = graph(["source", "sink"]);
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "running",
      "source running",
    );
    expect(runtime.getSnapshot().edgeColors["edge-1"]).toBe("blue");
    gate.resolve();
    await eventually(
      () =>
        runtime.getNodeState("node-1").state === "success" &&
        runtime.getNodeState("node-2").state === "success",
      "chain complete",
    );

    // A changed source fingerprint makes source and descendant stale, so
    // the edge is amber (source output stale / target waiting upstream).
    runtime.setGraph({
      ...initial,
      nodes: initial.nodes.map((node) =>
        node.id === "node-1" ? { ...node, params: { changed: true } } : node,
      ),
    });
    expect(runtime.getNodeState("node-1").state).toBe("stale");
    expect(runtime.getSnapshot().edgeColors["edge-1"]).toBe("amber");

    runtime.setGraph({
      ...initial,
      edges: initial.edges.map((edge) => ({
        ...edge,
        invalidReason: "PORT_INCOMPATIBLE: port no longer exists",
      })),
    });
    expect(runtime.getSnapshot().edgeColors["edge-1"]).toBe("red");
    runtime.dispose();
  });

  it("waits for a stale upstream before scheduling its descendants", async () => {
    const gate = deferred<void>();
    let sourceRuns = 0;
    let relayRuns = 0;
    const relayInputs: unknown[] = [];
    const executor: NodeExecutor = async (node, inputs) => {
      if (node.kind === "source") {
        sourceRuns += 1;
        if (sourceRuns === 2) {
          await gate.promise;
        }
        return { series: sourceRuns };
      }
      if (node.kind === "relay") {
        relayRuns += 1;
        relayInputs.push(inputs.series);
        return { series: inputs.series };
      }
      return { done: true };
    };
    const runtime = new WorkflowRuntime({
      executor,
      manifests: MANIFESTS,
      maxConcurrent: 2,
    });
    const initial = graph(["source", "relay", "sink"]);
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-3").state === "success",
      "initial chain",
    );
    expect(relayRuns).toBe(1);

    runtime.setGraph({
      ...initial,
      nodes: initial.nodes.map((node) =>
        node.id === "node-1" ? { ...node, params: { changed: true } } : node,
      ),
    });
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "running",
      "upstream rerun started",
    );
    // The descendant must not start while the upstream is still running: it
    // would consume the previous output. Scheduling is synchronous inside a
    // pump pass, so no wait is needed to observe a wrongly started job.
    expect(relayRuns).toBe(1);

    gate.resolve();
    await eventually(
      () => runtime.getNodeState("node-3").state === "success",
      "chain reran",
    );
    expect(relayRuns).toBe(2);
    expect(relayInputs[1]).toBe(2);
    runtime.dispose();
  });

  it("force-rerun invalidates descendants so they rerun with fresh inputs", async () => {
    let sourceRuns = 0;
    let relayRuns = 0;
    const relayInputs: unknown[] = [];
    const executor: NodeExecutor = async (node, inputs) => {
      if (node.kind === "source") {
        sourceRuns += 1;
        return { series: sourceRuns };
      }
      relayRuns += 1;
      relayInputs.push(inputs.series);
      return { series: inputs.series };
    };
    const runtime = new WorkflowRuntime({
      executor,
      manifests: MANIFESTS,
      maxConcurrent: 2,
    });
    runtime.setGraph(graph(["source", "relay"]));
    runtime.setLive(true);
    await eventually(
      () =>
        runtime.getNodeState("node-1").state === "success" &&
        runtime.getNodeState("node-2").state === "success",
      "initial chain",
    );
    expect(relayInputs).toEqual([1]);

    runtime.rerunNode("node-1");
    await eventually(
      () => sourceRuns === 2 && relayRuns === 2,
      "descendant reran",
    );
    expect(relayInputs).toEqual([1, 2]);
    runtime.dispose();
  });

  it("does not record a run that finishes after a graph edit as fresh", async () => {
    const firstGate = deferred<void>();
    const secondGate = deferred<void>();
    let runs = 0;
    const executor: NodeExecutor = async () => {
      runs += 1;
      if (runs === 1) {
        await firstGate.promise;
      }
      if (runs === 2) {
        await secondGate.promise;
      }
      return { series: runs };
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    const initial = graph(["source"]);
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "running",
      "running",
    );
    runtime.setGraph({
      ...initial,
      nodes: initial.nodes.map((node) =>
        node.id === "node-1" ? { ...node, params: { changed: true } } : node,
      ),
    });
    firstGate.resolve();
    // The discarded attempt must not count as a success: the still-pending
    // run request starts a second, fresh run instead.
    await eventually(() => runs === 2, "fresh run started");
    expect(runtime.getNodeState("node-1").state).toBe("running");
    expect(runtime.getOutput("node-1")).toBeUndefined();
    secondGate.resolve();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "fresh rerun finished",
    );
    expect(runs).toBe(2);
    runtime.dispose();
  });

  it("invalidates cached successes when the dataset changes", async () => {
    let runs = 0;
    const executor: NodeExecutor = async () => {
      runs += 1;
      return { series: { kind: "TimeSeriesSet", series: [] } };
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    runtime.setGraph(graph(["source"]));
    runtime.runOnce();
    await eventually(() => runtime.getNodeState("node-1").state === "success");
    expect(runtime.getSnapshot().outputs["node-1"]).toBeDefined();
    runtime.invalidateAll();
    expect(runtime.getNodeState("node-1").state).not.toBe("success");
    expect(runtime.getSnapshot().outputs["node-1"]).toBeUndefined();
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success" && runs === 2,
      "reran after invalidation",
    );
    runtime.dispose();
  });

  it("ignores a superseded run that settles after a restarted run", async () => {
    const gates = [
      deferred<Record<string, unknown>>(),
      deferred<Record<string, unknown>>(),
    ];
    let runs = 0;
    const executor: NodeExecutor = async () => {
      const gate = gates[runs] ?? gates[gates.length - 1];
      runs += 1;
      return gate.promise;
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    const initial = graph(["source"]);
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(
      () => runs === 1 && runtime.getNodeState("node-1").state === "running",
      "first run started",
    );
    // Removing the node aborts the run and drops its controller; restoring
    // it and running again starts a second attempt for the same node id.
    runtime.setGraph({ nodes: [], edges: [] });
    runtime.setGraph(initial);
    runtime.runOnce();
    await eventually(() => runs === 2, "second run started");

    gates[0].resolve({ series: "old" });
    await new Promise((resolve) => setTimeout(resolve, 20));
    // The late first attempt must not overwrite the second run's state or
    // delete its controller: it stays running and Cancel still reaches it.
    expect(runtime.getNodeState("node-1").state).toBe("running");
    expect(runs).toBe(2);
    runtime.cancelNode("node-1");
    gates[1].resolve({ series: "new" });
    await eventually(
      () => runtime.getNodeState("node-1").state !== "running",
      "second run settled",
    );
    expect(runtime.getNodeState("node-1").error).toBeNull();
    runtime.dispose();
  });

  it("reruns a user-cancelled node after the dataset changes", async () => {
    const gate = deferred<void>();
    let runs = 0;
    const executor: NodeExecutor = async () => {
      runs += 1;
      if (runs === 1) {
        await gate.promise;
      }
      return { series: { kind: "TimeSeriesSet", series: [] } };
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    runtime.setGraph(graph(["source"]));
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "running",
      "node running",
    );
    runtime.cancelNode("node-1");
    gate.resolve();
    await eventually(
      () =>
        runs === 1 && runtime.getNodeState("node-1").state === "ready",
      "cancel settled",
    );
    // A dataset change is an input change: it must lift the cancel so the
    // node can run again on the new data.
    runtime.invalidateAll();
    runtime.runOnce();
    await eventually(
      () =>
        runs === 2 && runtime.getNodeState("node-1").state === "success",
      "reran after invalidation",
    );
    runtime.dispose();
  });

  it("surfaces a cycle as coded errors and red edges without scheduling", async () => {
    const started: string[] = [];
    const executor: NodeExecutor = async (node) => {
      started.push(node.id);
      return { series: { kind: "TimeSeriesSet", series: [] } };
    };
    const runtime = new WorkflowRuntime({ executor, manifests: MANIFESTS });
    runtime.setGraph({
      nodes: [
        { id: "node-1", kind: "relay", params: {}, position: { x: 0, y: 0 } },
        { id: "node-2", kind: "relay", params: {}, position: { x: 0, y: 0 } },
      ],
      edges: [
        {
          id: "edge-1",
          from: { node: "node-1", port: "series" },
          to: { node: "node-2", port: "series" },
        },
        {
          id: "edge-2",
          from: { node: "node-2", port: "series" },
          to: { node: "node-1", port: "series" },
        },
      ],
    });
    runtime.runOnce();
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(started).toEqual([]);
    expect(runtime.getNodeState("node-1").state).toBe("error");
    expect(runtime.getNodeState("node-2").state).toBe("error");
    expect(runtime.getNodeState("node-1").error).toContain("CYCLE_DETECTED");
    expect(runtime.getSnapshot().edgeColors).toEqual({
      "edge-1": "red",
      "edge-2": "red",
    });
    expect(
      runtime.getSnapshot().logs.some((entry) => entry.event === "cycle_detected"),
    ).toBe(true);
    runtime.dispose();
  });

  it("clears cycle errors once the cycle is removed", async () => {
    const runtime = new WorkflowRuntime({
      executor: sourceExecutor,
      manifests: MANIFESTS,
    });
    const acyclic = graph(["source", "relay"]);
    runtime.setGraph(acyclic);
    runtime.runOnce();
    await eventually(
      () =>
        runtime.getNodeState("node-1").state === "success" &&
        runtime.getNodeState("node-2").state === "success",
      "initial run",
    );
    // A self-loop makes node-2 cyclic without changing its upstream data.
    runtime.setGraph({
      ...acyclic,
      edges: [
        ...acyclic.edges,
        {
          id: "edge-loop",
          from: { node: "node-2", port: "series" },
          to: { node: "node-2", port: "series" },
        },
      ],
    });
    expect(runtime.getNodeState("node-2").error).toContain("CYCLE_DETECTED");
    // Removing it restores the exact previous fingerprint; the old cycle
    // error must not be mistaken for a settled run result.
    runtime.setGraph(acyclic);
    expect(runtime.getNodeState("node-2").error).toBeNull();
    expect(runtime.getNodeState("node-2").state).not.toBe("error");
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-2").state === "success",
      "runs again after cycle removal",
    );
    runtime.dispose();
  });

  it("does not treat preserved invalid edges as cycles", () => {
    const runtime = new WorkflowRuntime({
      executor: sourceExecutor,
      manifests: MANIFESTS,
    });
    runtime.setGraph({
      nodes: [
        { id: "node-1", kind: "source", params: {}, position: { x: 0, y: 0 } },
        { id: "node-2", kind: "relay", params: {}, position: { x: 0, y: 0 } },
      ],
      edges: [
        {
          id: "edge-1",
          from: { node: "node-1", port: "series" },
          to: { node: "node-2", port: "series" },
        },
        {
          id: "edge-2",
          from: { node: "node-2", port: "series" },
          to: { node: "node-1", port: "series" },
          invalidReason: "PORT_INCOMPATIBLE: port no longer exists",
        },
      ],
    });
    expect(runtime.getNodeState("node-1").state).not.toBe("error");
    expect(runtime.getNodeState("node-2").state).not.toBe("error");
    expect(
      runtime.getSnapshot().logs.some((entry) => entry.event === "cycle_detected"),
    ).toBe(false);
    runtime.dispose();
  });

  it("resumes after dispose (StrictMode effect replay)", async () => {
    const runtime = new WorkflowRuntime({
      executor: sourceExecutor,
      manifests: MANIFESTS,
    });
    runtime.setGraph(graph(["source"]));
    runtime.dispose();
    runtime.resume();
    runtime.runOnce();
    await eventually(
      () => runtime.getNodeState("node-1").state === "success",
      "run after resume",
    );
    runtime.dispose();
  });
});
