// Dev-only E2E harness for the Workflow tab (not part of the Vite build:
// only index.html is an input). Runs the real component against a
// synthetic series so Playwright can exercise the canvas without wasm.

import { StrictMode, useMemo } from "react";
import { createRoot } from "react-dom/client";

import { WorkflowTab } from "@/components/workflow/WorkflowTab";
import type { NodeExecutor } from "@/lib/workflow/runtime";
import type { WorkflowGraph } from "@/lib/workflow/types";
import "@/index.css";

const search = new URLSearchParams(window.location.search);
const irregular = search.get("irregular") === "1";

const COUNT = 48;
const START = Date.UTC(2024, 0, 1);
const DAY = 86_400_000;
const timestamps = Array.from({ length: COUNT }, (_, index) => {
  if (!irregular) return BigInt(START + index * DAY);
  // Irregular mode: introduce large gaps to trigger FREQUENCY_MISMATCH checks.
  const extra = index < 10 ? index * DAY : 10 * DAY + (index - 10) * (index % 3 === 0 ? DAY * 5 : DAY);
  return BigInt(START + extra);
});
const values = timestamps.map(
  (_, index) => Math.round(Math.sin(index / 3) * 1000) / 100 + 50,
);

// `?nodes=120` opens the tab with a large graph so the performance E2E can
// exercise real canvas rendering/interaction instead of timing 120 clicks.
const requestedNodes = Number(search.get("nodes") ?? "0");
const slowSource = search.get("slow") === "1";

function Harness() {
  // `?slow=1` keeps the source running long enough for the E2E suite to
  // observe the blue queued/running edge state deterministically.
  const executor = useMemo<NodeExecutor | undefined>(() => {
    if (!slowSource) {
      return undefined;
    }
    return async (node) => {
      if (node.kind === "input.timeseries") {
        await new Promise((resolve) => setTimeout(resolve, 2000));
      }
      return {
        series: { kind: "TimeSeriesSet", series: [] },
        table: { kind: "Table", rows: [] },
        preview: null,
      };
    };
  }, []);
  const initialGraph = useMemo<WorkflowGraph | undefined>(() => {
    if (!Number.isFinite(requestedNodes) || requestedNodes <= 0) {
      return undefined;
    }
    return {
      nodes: Array.from({ length: Math.floor(requestedNodes) }, (_, index) => ({
        id: `node-${index + 1}`,
        kind: "placeholder_mean",
        params: {},
        position: {
          x: 80 + (index % 5) * 260,
          y: 80 + Math.floor(index / 5) * 180,
        },
      })),
      edges: [],
    };
  }, []);
  return (
    <main className="mx-auto max-w-[1600px] p-4">
      <h1 className="mb-3 text-lg font-semibold">Workflow E2E harness</h1>
      <WorkflowTab
        wasm={null}
        sampleSeries={{ label: "Synthetic harness series", timestamps, values }}
        initialGraph={initialGraph}
        executor={executor}
      />
    </main>
  );
}

const root = document.getElementById("root");
if (!root) {
  throw new Error("missing #root");
}

createRoot(root).render(
  <StrictMode>
    <Harness />
  </StrictMode>,
);
