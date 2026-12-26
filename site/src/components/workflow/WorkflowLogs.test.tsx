// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { WorkflowLogEntry } from "@/lib/workflow/runtime";

import { WorkflowLogs } from "./WorkflowLogs";

afterEach(cleanup);

const LOGS: WorkflowLogEntry[] = [
  {
    id: 1,
    timestamp: Date.UTC(2026, 0, 1, 12, 0, 0, 10),
    level: "info",
    event: "node_start",
    message: "Running transform.difference (node-1)",
    nodeId: "node-1",
    nodeType: "transform.difference",
  },
  {
    id: 2,
    timestamp: Date.UTC(2026, 0, 1, 12, 0, 0, 120),
    level: "error",
    event: "node_error",
    message: "transform.difference (node-1): boom",
    nodeId: "node-1",
    nodeType: "transform.difference",
    durationMs: 110,
  },
];

describe("WorkflowLogs", () => {
  it("renders entries as an accessible log with level text and timings", () => {
    render(<WorkflowLogs logs={LOGS} running={false} />);
    const log = screen.getByRole("log");
    expect(log.textContent).toContain("Running transform.difference");
    expect(log.textContent).toContain("error");
    expect(log.textContent).toContain("110 ms");
    expect(screen.getByText("idle")).toBeTruthy();
  });

  it("announces a running workflow", () => {
    render(<WorkflowLogs logs={[]} running />);
    expect(screen.getByText("running")).toBeTruthy();
    expect(screen.getByText(/No log entries yet/)).toBeTruthy();
  });

  it("filters by level", () => {
    render(<WorkflowLogs logs={LOGS} running={false} />);
    fireEvent.change(screen.getByLabelText("Filter log level"), {
      target: { value: "error" },
    });
    const log = screen.getByRole("log");
    expect(log.textContent).not.toContain("Running transform.difference");
    expect(log.textContent).toContain("boom");
  });
});
