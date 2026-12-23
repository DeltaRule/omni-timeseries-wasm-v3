// Dev-only E2E harness for the Workflow tab (not part of the Vite build:
// only index.html is an input). Runs the real component against a
// synthetic series so Playwright can exercise the canvas without wasm.

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { WorkflowTab } from "@/components/workflow/WorkflowTab";
import "@/index.css";

const COUNT = 48;
const START = Date.UTC(2024, 0, 1);
const DAY = 86_400_000;
const timestamps = Array.from({ length: COUNT }, (_, index) =>
  BigInt(START + index * DAY),
);
const values = timestamps.map(
  (_, index) => Math.round(Math.sin(index / 3) * 1000) / 100 + 50,
);

const root = document.getElementById("root");
if (!root) {
  throw new Error("missing #root");
}

createRoot(root).render(
  <StrictMode>
    <main className="mx-auto max-w-[1600px] p-4">
      <h1 className="mb-3 text-lg font-semibold">Workflow E2E harness</h1>
      <WorkflowTab
        wasm={null}
        sampleSeries={{ label: "Synthetic harness series", timestamps, values }}
      />
    </main>
  </StrictMode>,
);
