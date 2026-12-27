// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { WorkflowSettings, DEFAULT_WORKFLOW_SETTINGS, DEFAULT_ENGINE_SETTINGS } from "./WorkflowSettings";

afterEach(cleanup);
beforeEach(() => localStorage.clear());

describe("WorkflowSettings", () => {
  it("persists and reloads", () => {
    const { unmount } = render(<WorkflowSettings />);
    fireEvent.change(screen.getByLabelText("seed"), { target: { value: "7" } });
    fireEvent.blur(screen.getByLabelText("seed"));
    expect(JSON.parse(localStorage.getItem("omni:engineSettings")!).seed).toBe(7);
    unmount();
    render(<WorkflowSettings />);
    expect((screen.getByLabelText("seed") as HTMLInputElement).value).toBe("7");
  });

  it("validates settings", () => {
    render(<WorkflowSettings />);
    fireEvent.change(screen.getByLabelText("maxWorkers"), { target: { value: "0" } });
    fireEvent.blur(screen.getByLabelText("maxWorkers"));
    expect(screen.getByRole("alert").textContent).toContain("SETTINGS_INVALID");
  });

  it("clears local data", () => {
    localStorage.setItem("omni:engineSettings", JSON.stringify({ seed: 9 }));
    localStorage.setItem("other", "x");
    render(<WorkflowSettings />);
    fireEvent.click(screen.getByText(/Clear local data/));
    expect(localStorage.length).toBe(0);
    expect((screen.getByLabelText("seed") as HTMLInputElement).value).toBe(String(DEFAULT_WORKFLOW_SETTINGS.seed));
  });

  it("exports EngineSettings default", () => {
    expect(DEFAULT_ENGINE_SETTINGS.seed).toBe(42);
    expect(DEFAULT_WORKFLOW_SETTINGS.maxWorkers).toBe(2);
  });

  it("reports storage usage", () => {
    localStorage.clear();
    localStorage.setItem("foo", "bar");
    render(<WorkflowSettings />);
    expect(screen.getByText(/Storage usage:/).textContent).toContain("12");
  });

  it("keeps invalid numeric draft visible without corrupting stored settings", () => {
    render(<WorkflowSettings />);
    const seed = screen.getByLabelText("seed") as HTMLInputElement;
    fireEvent.change(seed, { target: { value: "not-a-number" } });
    fireEvent.blur(seed);
    expect(screen.getByRole("alert").textContent).toContain("SETTINGS_INVALID");
    // draft stays visible (not silently reverted to old value) while state is not corrupted
    expect(seed.value).toBe("not-a-number");
    const stored = localStorage.getItem("omni:engineSettings");
    const storedSeed = stored ? JSON.parse(stored).seed : DEFAULT_WORKFLOW_SETTINGS.seed;
    expect(storedSeed).toBe(DEFAULT_WORKFLOW_SETTINGS.seed);

    // fix it
    fireEvent.change(seed, { target: { value: "7" } });
    fireEvent.blur(seed);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(seed.value).toBe("7");
    expect(JSON.parse(localStorage.getItem("omni:engineSettings")!).seed).toBe(7);
  });
});
