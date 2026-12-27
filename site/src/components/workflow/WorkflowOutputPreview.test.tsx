// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { WorkflowOutputPreview } from "./WorkflowOutputPreview";

afterEach(cleanup);

describe("WorkflowOutputPreview", () => {
  it("renders CSV/TSV/JSON/Graph tabs and samples rows", () => {
    const rows = Array.from({ length: 10 }, (_, i) => ({ a: i, b: i * 2 }));
    render(
      <WorkflowOutputPreview
        outputs={{ out: rows }}
        ports={["out"]}
        previewMaxPoints={3}
      />,
    );
    expect(screen.getByRole("tab", { name: "CSV" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "TSV" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "JSON" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Graph" })).toBeTruthy();
    fireEvent.click(screen.getByRole("tab", { name: "JSON" }));
    const pre = screen.getByRole("tabpanel", { name: "JSON preview" });
    expect(pre.textContent).toContain('"a": 0');
    expect(pre.textContent).not.toContain('"a": 9');
    expect(screen.getByText(/PREVIEW_TOO_LARGE/)).toBeTruthy();
  });

  it("shows empty state", () => {
    render(<WorkflowOutputPreview outputs={{ out: [] }} ports={["out"]} />);
    expect(screen.getByText("No rows")).toBeTruthy();
  });

  it("shows error state with code", () => {
    render(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        state="error"
        error={{ code: "BOOM", message: "bad" }}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("BOOM");
  });

  it("downloads per format", () => {
    const onDownload = (format: string, port: string) => {
      (window as any).__last = `${format}:${port}`;
    };
    render(
      <WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} onDownload={onDownload} />,
    );
    fireEvent.click(screen.getByText(/Download CSV/));
    expect((window as any).__last).toBe("csv:out");
  });

  it("does not treat empty forecast bands as present", () => {
    const payload = {
      timestamps: [1, 2, 3],
      mean: [1, 2, 3],
      lower: [],
      upper: [],
    };
    render(<WorkflowOutputPreview outputs={{ out: payload }} ports={["out"]} />);
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText(/Zoom\/pan: not supported/)).toBeTruthy();
  });

  it("renders forecast band and legend toggle", () => {
    const payload = {
      timestamps: [1, 2, 3],
      mean: [1, 2, 3],
      lower: [0, 1, 2],
      upper: [2, 3, 4],
    };
    render(<WorkflowOutputPreview outputs={{ out: payload }} ports={["out"]} />);
    fireEvent.click(screen.getByRole("tab", { name: "Graph" }));
    expect(screen.getByText(/Zoom\/pan: not supported/)).toBeTruthy();
    expect(screen.getByRole("button", { name: /Hide legend/ })).toBeTruthy();
  });

  it("shows stale badge while running", () => {
    render(
      <WorkflowOutputPreview outputs={{ out: [{ a: 1 }] }} ports={["out"]} state="running" stale />,
    );
    expect(screen.getByLabelText("stale")).toBeTruthy();
    expect(screen.getByText(/Running/)).toBeTruthy();
  });

  it("shows PORT_NOT_FOUND for an invalid controlled selectedPort without coercion", () => {
    const { rerender } = render(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        selectedPort="missing"
        onPortChange={() => {}}
      />,
    );
    expect(screen.getByRole("alert").textContent).toContain("PORT_NOT_FOUND");
    expect(screen.getByRole("alert").textContent).toContain("missing");
    // The controlled value must not be coerced to the first available port.
    expect(
      (screen.getByRole("combobox", { name: "Output port" }) as HTMLSelectElement).value,
    ).toBe("missing");

    // Updating to a valid port clears the error.
    rerender(
      <WorkflowOutputPreview
        outputs={{ out: [{ a: 1 }] }}
        ports={["out"]}
        selectedPort="out"
        onPortChange={() => {}}
      />,
    );
    expect(screen.queryByText(/PORT_NOT_FOUND/)).toBeNull();
  });
});
