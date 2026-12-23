// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { CURATED_MANIFESTS, NODE_CATALOG } from "@/lib/workflow/catalog";

import { WorkflowPalette } from "./WorkflowPalette";

afterEach(cleanup);

describe("WorkflowPalette", () => {
  it("filters by search and adds the matching node", async () => {
    const onAdd = vi.fn();
    render(<WorkflowPalette catalog={CURATED_MANIFESTS} onAdd={onAdd} />);
    const search = screen.getByLabelText("Search nodes");
    fireEvent.change(search, { target: { value: "rolling mean" } });
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Add transform.rolling_mean node" }),
      ).toBeTruthy(),
    );
    expect(
      screen.queryByRole("button", { name: "Add input.timeseries node" }),
    ).toBeNull();
    fireEvent.click(
      screen.getByRole("button", { name: "Add transform.rolling_mean node" }),
    );
    expect(onAdd).toHaveBeenCalledWith("transform.rolling_mean");
  });

  it("clears the search and shows an empty state for no matches", async () => {
    render(<WorkflowPalette catalog={CURATED_MANIFESTS} onAdd={() => {}} />);
    const search = screen.getByLabelText("Search nodes");
    fireEvent.change(search, { target: { value: "zzzz-no-match" } });
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toContain(
        "No node matches",
      ),
    );
    fireEvent.click(screen.getByRole("button", { name: "Clear node search" }));
    await waitFor(() =>
      expect(screen.getByText(/node types? available/)).toBeTruthy(),
    );
  });

  it("lists every Advanced raw WASM node under its own category", () => {
    render(<WorkshopWithFullCatalog />);
    expect(screen.getByText("Advanced (raw WASM)")).toBeTruthy();
    const advancedCount = NODE_CATALOG.filter(
      (manifest) => manifest.category === "Advanced",
    ).length;
    expect(screen.getByText(String(advancedCount))).toBeTruthy();
    expect(screen.getByText("var_fit_series")).toBeTruthy();
  });
});

function WorkshopWithFullCatalog() {
  return <WorkflowPalette catalog={NODE_CATALOG} onAdd={() => {}} />;
}
