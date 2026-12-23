// @vitest-environment jsdom
// Regression: the Workflow tab uses Radix forceMount so its canvas, history
// and in-flight runs survive switching tabs. forceMount alone keeps the
// inactive panel *visible* (Radix only sets `hidden` when it is not mounted),
// which made the workflow editor paint on top of every other tab.
import { useState } from "react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { Tabs, TabsContent, TabsList, TabsTrigger } from "./components/ui/tabs";
import { WorkflowTabPanel } from "./App";

afterEach(cleanup);

function Harness() {
  const [tab, setTab] = useState("analyse");
  return (
    <Tabs value={tab} onValueChange={setTab}>
      <TabsList>
        <TabsTrigger value="analyse">Analyse</TabsTrigger>
        <TabsTrigger value="workflow">Workflow</TabsTrigger>
      </TabsList>
      <TabsContent value="analyse">analyse panel</TabsContent>
      <WorkflowTabPanel active={tab === "workflow"}>
        <div>workflow panel</div>
      </WorkflowTabPanel>
    </Tabs>
  );
}

describe("WorkflowTabPanel", () => {
  it("keeps the workflow mounted but hidden while another tab is active", () => {
    render(<Harness />);
    const panel = screen.getByTestId("workflow-tab-panel");
    expect(screen.getByText("analyse panel")).toBeTruthy();
    // Mounted (state survives) but not visible.
    expect(screen.getByText("workflow panel")).toBeTruthy();
    expect(panel.hasAttribute("hidden")).toBe(true);

    fireEvent.mouseDown(screen.getByRole("tab", { name: "Workflow" }));
    expect(panel.hasAttribute("hidden")).toBe(false);

    fireEvent.mouseDown(screen.getByRole("tab", { name: "Analyse" }));
    expect(panel.hasAttribute("hidden")).toBe(true);
    expect(screen.getByText("workflow panel")).toBeTruthy();
  });
});
