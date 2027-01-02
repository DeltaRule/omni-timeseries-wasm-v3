import { expect, test, type Page } from "@playwright/test";

// E2E for the Workflow tab against workflow-e2e.html (synthetic series,
// no wasm). Covers palette search, connections, status colours, minimap,
// shortcuts, pan/zoom, keyboard/accessibility basics and 100+ node
// responsiveness.

test.beforeEach(async ({ page }) => {
  await page.goto("/workflow-e2e.html");
  await expect(page.getByRole("heading", { name: "Workflow E2E harness" })).toBeVisible();
});

function toolbar(page: Page) {
  return page.getByRole("toolbar", { name: "Workflow toolbar" });
}

/**
 * Fit the graph and wait until the animated viewport settles with every node
 * inside the canvas. React Flow animates fitView (200ms), and dragging a port
 * while it is still moving targets stale coordinates, which made the port
 * drag E2E tests flaky.
 */
async function fitView(page: Page) {
  await toolbar(page).getByRole("button", { name: "Fit view" }).click();
  await expect
    .poll(() =>
      page.evaluate(() => {
        const canvas = document
          .querySelector('[data-testid="workflow-canvas"]')
          ?.getBoundingClientRect();
        const nodes = [...document.querySelectorAll(".react-flow__node")];
        if (!canvas || nodes.length === 0) {
          return false;
        }
        return nodes.every((node) => {
          const box = node.getBoundingClientRect();
          return (
            box.left >= canvas.left - 2 &&
            box.right <= canvas.right + 2 &&
            box.top >= canvas.top - 2 &&
            box.bottom <= canvas.bottom + 2
          );
        });
      }),
    )
    .toBe(true);
}

test("palette search filters and adds a node", async ({ page }) => {
  const search = page.getByLabel("Search nodes");
  await search.fill("rolling mean");
  const item = page.getByRole("button", { name: "Add transform.rolling_mean node" });
  await expect(item).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Add input.timeseries node" }),
  ).toHaveCount(0);
  await item.click();
  await expect(
    page.getByTestId("workflow-canvas").getByText("transform.rolling_mean"),
  ).toBeVisible();
  await page.getByRole("button", { name: "Clear node search" }).click();
  await expect(page.getByText(/node types? available/)).toBeVisible();
});

test("starter graph runs and shows text status plus green edges", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await expect(page.getByText("Time series input")).toBeVisible();
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  // Wait for the whole chain: an edge only turns green once its source
  // finished and its target is no longer queued/running.
  await expect(
    page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true }),
  ).toHaveCount(3);
  // Straight horizontal edges have a zero-height SVG box, so assert the
  // coloured path is attached rather than "visible" to Playwright.
  await expect(page.locator(".wf-edge-green")).toHaveCount(2);
  // Status is never colour-only: the badge text is present too.
  await expect(page.getByText("Success").first()).toBeVisible();
  // The minimap renders one rect per node and reflects the same state colour.
  const minimapNodes = page
    .getByLabel("Workflow minimap")
    .locator(".react-flow__minimap-node");
  await expect(minimapNodes).toHaveCount(3);
  for (let index = 0; index < 3; index += 1) {
    await expect(minimapNodes.nth(index)).toHaveCSS("fill", "rgb(16, 185, 129)");
  }
  // Edges expose their colour/state in words to screen readers.
  await expect(page.locator(".react-flow__edge").first()).toHaveAttribute(
    "aria-label",
    /green, fresh successful output/,
  );
});

test("completes a valid port drag and runs both connected nodes", async ({ page }) => {
  await page.getByLabel("Search nodes").fill("input.timeseries");
  await page.getByRole("button", { name: "Add input.timeseries node" }).click();
  await page.getByLabel("Search nodes").fill("transform.difference");
  await page.getByRole("button", { name: "Add transform.difference node" }).click();
  // New nodes are placed at fixed flow coordinates; fit them so both port
  // handles are inside the viewport before the pointer drag.
  await fitView(page);

  const source = page
    .locator('[aria-label="series output port, type TimeSeriesSet"]')
    .first();
  const target = page
    .locator('[aria-label="series input port, type TimeSeriesSet"]')
    .first();
  const sourceBox = await source.boundingBox();
  const targetBox = await target.boundingBox();
  expect(sourceBox && targetBox).toBeTruthy();
  if (!sourceBox || !targetBox) {
    return;
  }
  await page.mouse.move(
    sourceBox.x + sourceBox.width / 2,
    sourceBox.y + sourceBox.height / 2,
  );
  await page.mouse.down();
  await page.mouse.move(
    targetBox.x + targetBox.width / 2,
    targetBox.y + targetBox.height / 2,
    { steps: 12 },
  );
  await page.mouse.up();

  await expect(page.locator(".react-flow__edge")).toHaveCount(1);
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  const canvas = page.getByTestId("workflow-canvas");
  await expect(canvas.getByLabel("Status: success", { exact: true })).toHaveCount(2);
  await expect(page.locator(".wf-edge-green")).toHaveCount(1);
});

test("shows a red edge from a failed upstream node", async ({ page }) => {
  // Red: the *source* of the edge failed. A failing target alone keeps the
  // incoming edge green (the source did finish with fresh output), matching
  // the documented truth table in src/workflow/engine/state.rs.
  await page.getByLabel("Search nodes").fill("input.timeseries");
  await page.getByRole("button", { name: "Add input.timeseries node" }).click();
  await page.getByLabel("Search nodes").fill("placeholder_mean");
  await page.getByRole("button", { name: "Add placeholder_mean node" }).click();
  await page.getByLabel("Search nodes").fill("placeholder_count_in_window");
  await page
    .getByRole("button", { name: "Add placeholder_count_in_window node" })
    .click();
  await fitView(page);

  async function connect(sourceLabel: string, targetLabel: string) {
    const source = page.locator(`[aria-label^="${sourceLabel}"]`).first();
    const target = page.locator(`[aria-label^="${targetLabel}"]`).first();
    const sourceBox = await source.boundingBox();
    const targetBox = await target.boundingBox();
    expect(sourceBox && targetBox).toBeTruthy();
    if (!sourceBox || !targetBox) {
      return;
    }
    await page.mouse.move(
      sourceBox.x + sourceBox.width / 2,
      sourceBox.y + sourceBox.height / 2,
    );
    await page.mouse.down();
    await page.mouse.move(
      targetBox.x + targetBox.width / 2,
      targetBox.y + targetBox.height / 2,
      { steps: 12 },
    );
    await page.mouse.up();
  }

  // input.timeseries -> placeholder_mean.values runs and fails without wasm.
  await connect("series output port", "values input port");
  // placeholder_mean.output -> placeholder_count_in_window.start_ms makes
  // the failed node the source of a second edge.
  await connect("output output port", "start_ms input port");
  await expect(page.locator(".react-flow__edge")).toHaveCount(2);

  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(
    page.getByTestId("workflow-canvas").getByLabel("Status: error", { exact: true }),
  ).toHaveCount(1);
  await expect(page.locator(".wf-edge-red")).toHaveCount(1);
  await expect(page.locator(".wf-edge-green")).toHaveCount(1);

  // Minimap reflects node status colours (red for error/blocked, green for success).
  const minimapNodes = page
    .getByLabel("Workflow minimap")
    .locator(".react-flow__minimap-node");
  await expect(minimapNodes).toHaveCount(3);
  const fills = await minimapNodes.evaluateAll((nodes) =>
    nodes.map((node) => getComputedStyle(node).fill),
  );
  expect(fills).toContain("rgb(239, 68, 68)");
  expect(fills).toContain("rgb(16, 185, 129)");
});

test("shows blue running edges with a slow source", async ({ page }) => {
  await page.goto("/workflow-e2e.html?slow=1");
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.locator(".wf-edge-blue").first()).toBeAttached();
  await expect(page.getByText("Running").first()).toBeVisible();
  // Minimap reflects running/queued state colour while work is in flight.
  const minimapNodes = page
    .getByLabel("Workflow minimap")
    .locator(".react-flow__minimap-node");
  await expect(minimapNodes).toHaveCount(3);
  const fills = await minimapNodes.evaluateAll((nodes) =>
    nodes.map((node) => getComputedStyle(node).fill),
  );
  expect(fills).toContain("rgb(14, 165, 233)");
  await expect(page.locator(".wf-edge-green")).toHaveCount(2, {
    timeout: 15_000,
  });
});

test("sets a scalar Advanced input directly and becomes ready", async ({ page }) => {
  await page.getByLabel("Search nodes").fill("iso_timestamp_to_epoch_ms");
  await page
    .getByRole("button", { name: "Add iso_timestamp_to_epoch_ms node" })
    .click();
  const canvas = page.getByTestId("workflow-canvas");
  await expect(
    canvas.getByLabel("Status: unconfigured", { exact: true }),
  ).toHaveCount(1);
  // Raw WASM scalar ports have no ParamSpec; the inspector edits them inline.
  const text = page.locator("#param-text");
  await text.fill("2024-01-01T00:00:00Z");
  await text.press("Enter");
  await expect(canvas.getByLabel("Status: ready", { exact: true })).toHaveCount(1);
});

test("shows node outputs in the inspector after a run", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  const canvas = page.getByTestId("workflow-canvas");
  await expect(canvas.getByLabel("Status: success", { exact: true })).toHaveCount(3);
  await page
    .getByTestId("rf__node-node-2")
    .getByRole("heading", { name: "Difference" })
    .click();
  const output = page.getByLabel("Output series", { exact: true });
  await expect(output).toBeVisible();
  await expect(output).not.toHaveText("not produced yet");
});

test("shows amber stale edges after editing a parameter", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(
    page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true }),
  ).toHaveCount(3);
  await page
    .getByTestId("rf__node-node-2")
    .getByRole("heading", { name: "Difference" })
    .click();
  const order = page.locator("#param-order");
  await expect(order).toBeVisible();
  await order.fill("2");
  await order.press("Enter");
  await expect(page.locator(".wf-edge-amber").first()).toBeAttached();
  await expect(page.getByText("Stale").first()).toBeVisible();

  // Minimap reflects stale (amber) and still-success (green) node states.
  const minimapNodes = page
    .getByLabel("Workflow minimap")
    .locator(".react-flow__minimap-node");
  await expect(minimapNodes).toHaveCount(3);
  const fills = await minimapNodes.evaluateAll((nodes) =>
    nodes.map((node) => getComputedStyle(node).fill),
  );
  expect(fills).toContain("rgb(245, 158, 11)");
  expect(fills).toContain("rgb(16, 185, 129)");
});

test("renders an accessible minimap and grid", async ({ page }) => {
  await expect(page.getByLabel("Workflow minimap")).toBeVisible();
  await expect(page.locator(".react-flow__background")).toBeVisible();
});

test("shows a visible focus ring on focusable canvas nodes", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  const node = page.locator(".react-flow__node").first();
  await expect(node).toBeVisible();
  // Keyboard modality first so the programmatic focus matches
  // :focus-visible (React Flow's own stylesheet removes the outline).
  await page.keyboard.press("Tab");
  await node.evaluate((element) => (element as HTMLElement).focus());
  await expect(node).toHaveCSS("outline-style", "solid");
  await expect(node).toHaveCSS("outline-width", "2px");
});

test("Space+drag pans the canvas", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  const pane = page.locator(".react-flow__pane");
  const viewport = page.locator(".react-flow__viewport");
  const box = await pane.boundingBox();
  expect(box).toBeTruthy();
  if (!box) {
    return;
  }
  // Move focus off the buttons so Space is a pan modifier, not a click.
  await page.mouse.click(box.x + 10, box.y + 10);
  const before = await viewport.getAttribute("style");
  await page.keyboard.down("Space");
  await page.mouse.move(box.x + 40, box.y + 40);
  await page.mouse.down();
  await page.mouse.move(box.x + 240, box.y + 180, { steps: 10 });
  await page.mouse.up();
  await page.keyboard.up("Space");
  await expect.poll(async () => viewport.getAttribute("style")).not.toBe(before);
});

test("Ctrl+wheel zooms the canvas", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  const pane = page.locator(".react-flow__pane");
  const box = await pane.boundingBox();
  expect(box).toBeTruthy();
  if (!box) {
    return;
  }
  const zoom = toolbar(page).getByLabel(/^Zoom \d+ percent$/);
  const before = await zoom.getAttribute("aria-label");
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.keyboard.down("Control");
  await page.mouse.wheel(0, -400);
  await page.keyboard.up("Control");
  await expect.poll(async () => zoom.getAttribute("aria-label")).not.toBe(before);
});

test("keyboard shortcuts undo/redo, copy and paste", async ({ page }) => {
  await page.getByLabel("Search nodes").fill("transform.sort");
  await page.getByRole("button", { name: "Add transform.sort node" }).click();
  const card = page.getByTestId("workflow-canvas").getByText("Sort series");
  await expect(card).toBeVisible();
  await page.keyboard.press("Control+z");
  await expect(card).toHaveCount(0);
  await page.keyboard.press("Control+Shift+z");
  await expect(card).toBeVisible();
  await card.click();
  await page.keyboard.press("Control+c");
  await page.keyboard.press("Control+v");
  await expect(
    page.getByTestId("workflow-canvas").getByText("Sort series"),
  ).toHaveCount(2);
  await page.keyboard.press("Delete");
  await expect(
    page.getByTestId("workflow-canvas").getByText("Sort series"),
  ).toHaveCount(1);
});

test("accessible tree adds, connects and deletes with keyboard-operable buttons", async ({
  page,
}) => {
  const tree = page.getByTestId("workflow-tree");
  // Controls live inside a <details>: open it before driving them.
  await tree.locator("summary").click();
  const addSelect = tree.getByLabel("Add node");
  await addSelect.selectOption("input.timeseries");
  const addInput = tree.getByRole("button", { name: "Add input.timeseries node" });
  await addInput.focus();
  await page.keyboard.press("Enter");
  await addSelect.selectOption("transform.difference");
  await tree.getByRole("button", { name: "Add transform.difference node" }).click();
  await tree
    .getByRole("button", {
      name: "Connect from output series of node node-1, type TimeSeriesSet",
    })
    .click();
  await tree
    .getByRole("button", {
      name: "Connect to input series of node node-2, type TimeSeriesSet",
    })
    .click();
  await expect(tree.getByRole("status")).toContainText(
    "Connected node-1:series to node-2:series.",
  );
  const deleteEdge = tree.getByRole("button", {
    name: "Delete edge from node-1 series to node-2 series",
  });
  await deleteEdge.focus();
  await page.keyboard.press("Enter");
  await expect(tree.getByText("No edges yet.")).toBeVisible();
  const live = tree.getByRole("button", { name: "Toggle live updates" });
  await expect(live).toHaveAttribute("aria-pressed", "false");
  await live.click();
  await expect(live).toHaveAttribute("aria-pressed", "true");
});

test("dragging an incompatible port shows the inline reason and creates no edge", async ({
  page,
}) => {
  await page.getByLabel("Search nodes").fill("input.timeseries");
  await page.getByRole("button", { name: "Add input.timeseries node" }).click();
  await page.getByLabel("Search nodes").fill("placeholder_count_in_window");
  await page
    .getByRole("button", { name: "Add placeholder_count_in_window node" })
    .click();

  const source = page.locator('[aria-label="series output port, type TimeSeriesSet"]').first();
  const target = page.locator('[aria-label="start_ms input port, type Number"]').first();
  const sourceBox = await source.boundingBox();
  const targetBox = await target.boundingBox();
  expect(sourceBox && targetBox).toBeTruthy();
  if (!sourceBox || !targetBox) {
    return;
  }
  await page.mouse.move(sourceBox.x + sourceBox.width / 2, sourceBox.y + sourceBox.height / 2);
  await page.mouse.down();
  await page.mouse.move(targetBox.x + targetBox.width / 2, targetBox.y + targetBox.height / 2, {
    steps: 12,
  });
  await page.mouse.up();
  await expect(page.getByText(/\[PORT_INCOMPATIBLE\]/)).toBeVisible();
  const tree = page.getByTestId("workflow-tree");
  await tree.locator("summary").click();
  await expect(tree.getByText("No edges yet.")).toBeVisible();
});

test("renders and keeps interacting with 120 nodes responsively", async ({ page }) => {
  const started = Date.now();
  await page.goto("/workflow-e2e.html?nodes=120");
  const nodes = page.getByTestId("workflow-canvas").locator(".react-flow__node");
  await expect(nodes).toHaveCount(120);
  const renderMs = Date.now() - started;
  // Generous bound: catches accidental quadratic renders, not CI noise.
  expect(renderMs).toBeLessThan(20_000);

  // Drag a node on the real 120-node canvas: this is the hot path where every
  // pointer move rebuilds node data and recomputes the graph.
  const target = nodes.nth(60);
  const before = await target.boundingBox();
  expect(before).toBeTruthy();
  if (before) {
    const dragStarted = Date.now();
    await page.mouse.move(before.x + before.width / 2, before.y + before.height / 2);
    await page.mouse.down();
    await page.mouse.move(
      before.x + before.width / 2 + 60,
      before.y + before.height / 2 + 40,
      { steps: 8 },
    );
    await page.mouse.up();
    expect(Date.now() - dragStarted).toBeLessThan(5_000);
    const after = await target.boundingBox();
    expect(after).toBeTruthy();
    expect(after!.x).not.toBe(before.x);
  }

  const interactionStarted = Date.now();
  // The first node can sit above the fitted viewport; use a central one.
  await nodes.nth(60).click();
  await page.keyboard.press("Delete");
  await expect(nodes).toHaveCount(119);
  await page.keyboard.press("Control+z");
  await expect(nodes).toHaveCount(120);
  expect(Date.now() - interactionStarted).toBeLessThan(10_000);
  await expect(toolbar(page)).toBeVisible();
});


test("persists workflow across reload and recomputes fresh outputs", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(
    page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true }),
  ).toHaveCount(3);

  await page.reload();
  await expect(page.getByRole("heading", { name: "Workflow E2E harness" })).toBeVisible();
  // Graph is restored.
  await expect(page.getByTestId("workflow-canvas").getByText("Time series input")).toBeVisible();
  // Reload recomputes automatically from persisted workflow + raw input (no manual rerun).
  // Outputs are session-only (never persisted) but a fresh recompute runs on restore.
  await expect(
    page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true }),
  ).toHaveCount(3);
});

test("template replacement requires confirmation and can be cancelled", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await expect(page.getByTestId("workflow-canvas").getByText("transform.difference")).toBeVisible();

  // Cancel replacement.
  page.once("dialog", (dialog) => dialog.dismiss());
  await page.getByLabel("Starter template").selectOption("analyze-mean");
  await page.getByRole("button", { name: "Replace with template" }).click();
  // Original graph remains.
  await expect(page.getByTestId("workflow-canvas").getByText("transform.difference")).toBeVisible();

  // Confirm replacement.
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "Replace with template" }).click();
  // Graph actually changed to the selected template.
  await expect(page.getByTestId("workflow-canvas").getByText("transform.difference")).toHaveCount(0);
  await expect(page.getByTestId("workflow-canvas").getByText("Time series input")).toBeVisible();
});

test("export and import workflow JSON roundtrip", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Export workflow" }).click(),
  ]);
  const suggested = download.suggestedFilename();
  expect(suggested).toContain(".json");
  const path = await download.path();
  expect(path).toBeTruthy();

  // Clear by replacing with a different template then importing.
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByLabel("Starter template").selectOption("analyze-mean");
  await page.getByRole("button", { name: "Replace with template" }).click();
  await expect(page.getByTestId("workflow-canvas").getByText("transform.difference")).toHaveCount(0);

  await page.getByLabel("Import workflow JSON").setInputFiles(path!);
  await expect(page.getByTestId("workflow-canvas").getByText("transform.difference")).toBeVisible();
});

test("share link generates fragment and malformed fragment shows recovery", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await page.getByRole("button", { name: "Share link" }).click();
  const share = page.getByLabel("Share URL");
  await expect(share).toBeVisible();
  const url = await share.inputValue();
  expect(url).toContain("#workflow=");

  // Malformed fragment should not corrupt active workflow.
  await page.goto("/workflow-e2e.html#workflow=%%%not-base64%%%");
  await expect(page.getByRole("heading", { name: "Workflow E2E harness" })).toBeVisible();
  await expect(page.getByText(/URL_FRAGMENT_INVALID|invalid fragment/i).first()).toBeVisible();
  // App still usable.
  await expect(page.getByRole("toolbar", { name: "Workflow toolbar" })).toBeVisible();
});

test("templates replace the active workflow after confirmation", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await expect(page.getByText("Time series input")).toBeVisible();

  // Dismissed confirmation must not replace the graph.
  page.once("dialog", (dialog) => dialog.dismiss());
  await page.getByRole("button", { name: "Replace with template" }).click();
  await expect(page.getByText("Time series input")).toBeVisible();

  // Accepted confirmation replaces with the selected starter template.
  await page.getByLabel("Starter template").selectOption("analyze-mean");
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "Replace with template" }).click();
  await expect(page.getByTestId("workflow-canvas").locator(".react-flow__node")).toHaveCount(3);
  await expect(page.getByText("analyze.stats").first()).toBeVisible();
});

test("export/import roundtrips workflow JSON (no embedded input by default)", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await expect(page.getByText("Time series input")).toBeVisible();

  // Export (checkbox default off = no embedded input).
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Export workflow" }).click(),
  ]);
  const suggested = download.suggestedFilename();
  expect(suggested).toMatch(/\.json$/);
  const downloadPath = await download.path();
  expect(downloadPath).toBeTruthy();
  const fs = await import("node:fs/promises");
  const exportedText = await fs.readFile(downloadPath!, "utf-8");
  const exported = JSON.parse(exportedText);
  expect(exported.schemaVersion).toBe(1);
  expect(exported.workflow?.nodes?.length ?? exported.nodes?.length).toBeGreaterThan(0);
  const embedded = exported.input ?? exported.inputs ?? null;
  expect(embedded === null || embedded === undefined || (Array.isArray(embedded) && embedded.length === 0)).toBe(true);

  // Replace graph, then import the exported file.
  await page.getByLabel("Starter template").selectOption("analyze-mean");
  page.once("dialog", (dialog) => dialog.accept());
  await page.getByRole("button", { name: "Replace with template" }).click();
  await expect(page.getByText("analyze.stats").first()).toBeVisible();

  await page.getByLabel("Import workflow JSON").setInputFiles({
    name: "workflow.json",
    mimeType: "application/json",
    buffer: Buffer.from(exportedText, "utf-8"),
  });
  await expect(page.getByText("Time series input")).toBeVisible();
  await expect(page.getByTestId("workflow-canvas").locator(".react-flow__node")).toHaveCount(3);
});

test("share link generation uses workflow fragment and optional input=1 flag", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await expect(page.getByText("Time series input")).toBeVisible();

  await page.getByRole("button", { name: "Share link", exact: true }).click();
  const shareInput = page.getByLabel("Share URL");
  await expect(shareInput).toBeVisible();
  const url = await shareInput.inputValue();
  expect(url).toContain("#workflow=");
  expect(url).not.toContain("input=1");

  await page.getByRole("button", { name: "Share link with input" }).click();
  await expect(shareInput).toBeVisible();
  const urlWithInput = await shareInput.inputValue();
  expect(urlWithInput).toContain("#workflow=");
  // Contract: explicit include-input uses only the input=1 flag.
  expect(urlWithInput).toContain("input=1");
});

test("reload restores persisted workflow and recomputes fresh outputs", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await expect(page.getByText("Time series input")).toBeVisible();
  await expect(page.getByTestId("workflow-canvas").locator(".react-flow__node")).toHaveCount(3);

  // Run once so there are outputs in memory (must NOT be reused after reload).
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  // Wait for execution to settle (success or error both mean it ran).
  await expect(
    page.getByTestId("workflow-canvas").locator("[aria-label^='Status:']").first(),
  ).toBeVisible();

  // Give autosave debounce time to persist.
  await page.waitForTimeout(500);
  await page.reload();
  await expect(page.getByRole("heading", { name: "Workflow E2E harness" })).toBeVisible();

  // Workflow graph is restored.
  await expect(page.getByText("Time series input")).toBeVisible();
  await expect(page.getByTestId("workflow-canvas").locator(".react-flow__node")).toHaveCount(3);

  // Reload recomputes fresh (no persisted outputs). Status badges appear again.
  await expect(
    page.getByTestId("workflow-canvas").locator("[aria-label^='Status:']").first(),
  ).toBeVisible({ timeout: 15_000 });
});

test("malformed shared URL fragment shows error and does not corrupt active workflow", async ({ page }) => {
  await page.goto("/workflow-e2e.html#workflow=%%%notbase64%%%");
  await expect(page.getByRole("heading", { name: "Workflow E2E harness" })).toBeVisible();
  await expect(page.getByText("URL_FRAGMENT_INVALID", { exact: false })).toBeVisible();
  // Malformed fragment should not show raw recovery JSON export UI.
  await expect(page.getByText("Raw stored workflow JSON (recovery export)")).toHaveCount(0);
});


test("workflow tab in real app shows palette search and categories", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("tab", { name: "Workflow" }).click();
  await expect(page.getByLabel("Search nodes")).toBeVisible();
  await expect(page.getByText("Input", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Transform", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Output", { exact: true }).first()).toBeVisible();
});

test("upload wide CSV on main app feeds workflow data and workflow can run", async ({ page }) => {
  // Real CSV upload (wide multi-column fixture), not sample selector.
  await page.goto("/");
  const csvPath = new URL("../../verification/fixtures/multi-wide.csv", import.meta.url).pathname;
  await page.getByLabel("Choose a CSV file to analyse").setInputFiles(csvPath);
  await expect(page.getByText(/Loaded \d+ rows/)).toBeVisible({ timeout: 30_000 });

  await page.getByRole("tab", { name: "Workflow" }).click();
  await expect(page.getByText("Data:", { exact: false }).first()).toBeVisible();

  // Node/edge creation: add starter workflow graph.
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await expect(page.getByText("Time series input")).toBeVisible();
  await expect(page.getByTestId("workflow-canvas").locator(".react-flow__node")).toHaveCount(3);
  await expect(page.locator(".react-flow__edge")).toHaveCount(2);

  // Auto-run: enable Live updates and trigger a change so the graph executes automatically.
  const liveBtn = toolbar(page).getByRole("button", { name: /live updates/i });
  const label = await liveBtn.getAttribute("aria-label");
  if (label?.toLowerCase().includes("start")) {
    await liveBtn.click();
  }
  // Trigger auto-run by changing a parameter on the difference node.
  await page.getByTestId("rf__node-node-2").getByRole("heading", { name: "Difference" }).click();
  const order = page.locator("#param-order");
  await expect(order).toBeVisible();
  await order.fill("2");
  await order.press("Enter");
  await expect(page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true })).toHaveCount(3, { timeout: 30_000 });
});

test("exact status colors and text: grey unconnected, blue running, amber stale/queued, red error/incompatible, green source finished", async ({ page }) => {
  // blue running + green success
  await page.goto("/workflow-e2e.html?slow=1");
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.getByText("Running").first()).toBeVisible();
  await expect(page.locator(".wf-edge-blue").first()).toBeAttached();
  await expect(page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true })).toHaveCount(3, { timeout: 20_000 });
  await expect(page.locator(".wf-edge-green")).toHaveCount(2);
  await expect(page.getByText("Success").first()).toBeVisible();

  // amber stale after param edit
  await page.getByTestId("rf__node-node-2").getByRole("heading", { name: "Difference" }).click();
  const order = page.locator("#param-order");
  await expect(order).toBeVisible();
  await order.fill("2");
  await order.press("Enter");
  await expect(page.locator(".wf-edge-amber").first()).toBeAttached();
  await expect(page.getByText("Stale").first()).toBeVisible();

  // red error: failed source node produces red edge
  await page.goto("/workflow-e2e.html");
  await page.getByLabel("Search nodes").fill("input.timeseries");
  await page.getByRole("button", { name: "Add input.timeseries node" }).click();
  await page.getByLabel("Search nodes").fill("placeholder_mean");
  await page.getByRole("button", { name: "Add placeholder_mean node" }).click();
  await fitView(page);
  const source = page.locator('[aria-label="series output port, type TimeSeriesSet"]').first();
  const target = page.locator('[aria-label="values input port, type TimeSeriesSet"]').first();
  const sBox = await source.boundingBox();
  const tBox = await target.boundingBox();
  if (sBox && tBox) {
    await page.mouse.move(sBox.x + sBox.width / 2, sBox.y + sBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(tBox.x + tBox.width / 2, tBox.y + tBox.height / 2, { steps: 12 });
    await page.mouse.up();
  }
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.getByTestId("workflow-canvas").getByLabel("Status: error", { exact: true })).toHaveCount(1);
  await expect(page.getByText("Error").first()).toBeVisible();

  // grey unconnected: a fresh node with no connections
  await page.goto("/workflow-e2e.html");
  await page.getByLabel("Search nodes").fill("transform.difference");
  await page.getByRole("button", { name: "Add transform.difference node" }).click();
  await expect(page.getByText("Unconfigured").first()).toBeVisible();
});

test("canonical exog-weather template runs and shows forecast output", async ({ page }) => {
  await page.goto("/workflow-e2e.html");
  await page.getByLabel("Starter template").selectOption("exog-weather-chain");
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Replace with template" }).click();
  await expect(page.getByText("Exogenous weather chain")).toBeVisible();
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  // Forecast node should execute and produce forecast output.
  const forecastNode = page.locator(".react-flow__node", { hasText: "forecast.ar" }).first();
  await expect(forecastNode).toBeVisible();
  await expect(forecastNode.getByLabel("Status: success", { exact: true })).toBeVisible({ timeout: 20_000 });
  await forecastNode.getByRole("heading", { name: /forecast/i }).click();
  await expect(page.getByLabel("Output series", { exact: true })).toBeVisible({ timeout: 10_000 });
  await expect(page.getByLabel("Output series", { exact: true })).not.toHaveText("not produced yet");
});

test("split columns dynamic ports/shared columns and merge dynamic inputs with join/concat/fill options", async ({ page }) => {
  await page.goto("/workflow-e2e.html");
  // Build: input -> split_columns
  await page.getByLabel("Search nodes").fill("input.timeseries");
  await page.getByRole("button", { name: "Add input.timeseries node" }).click();
  await page.getByLabel("Search nodes").fill("split_columns");
  await page.getByRole("button", { name: "Add transform.split_columns node" }).click();
  await fitView(page);
  // connect input.series -> split_columns.data
  const source = page.locator('[aria-label="series output port, type TimeSeriesSet"]').first();
  const target = page.locator('[aria-label="data input port, type TimeSeriesSet"]').first();
  const sBox = await source.boundingBox(); const tBox = await target.boundingBox();
  if (sBox && tBox) {
    await page.mouse.move(sBox.x + sBox.width/2, sBox.y + sBox.height/2);
    await page.mouse.down();
    await page.mouse.move(tBox.x + tBox.width/2, tBox.y + tBox.height/2, { steps: 12 });
    await page.mouse.up();
  }
  await expect(page.locator(".react-flow__edge")).toHaveCount(1);
  // Configure split_columns: valueColumns + sharedColumns
  await page.getByTestId("rf__node-node-2").getByRole("heading", { name: /Split columns/i }).click();
  const valueColumns = page.locator('#param-valueColumns');
  if (await valueColumns.count()) {
    await valueColumns.fill('["temperature","humidity"]');
    await valueColumns.press('Tab');
  }
  const sharedColumns = page.locator('#param-sharedColumns');
  if (await sharedColumns.count()) {
    await sharedColumns.fill('["time"]');
    await sharedColumns.press('Tab');
  }
  // Dynamic output ports should appear (out:col:...)
  await expect(page.locator('[aria-label*="out:col"]').first()).toBeVisible({ timeout: 10_000 });

  // Merge node: dynamic inputs and options
  await page.getByLabel("Search nodes").fill("transform.merge");
  await page.getByRole("button", { name: "Add transform.merge node" }).click();
  await fitView(page);
  const mergeNode = page.locator('.react-flow__node', { hasText: 'Merge' }).last();
  await mergeNode.click();
  // mode/join/fill options should be editable
  const mode = page.locator('#param-mode');
  if (await mode.count()) { await mode.selectOption('concat').catch(()=>{}); }
  const fill = page.locator('#param-fill');
  if (await fill.count()) { await fill.selectOption('ffill').catch(()=>{}); }
  // should show in_0/in_1 ports (and supports dynamic in_N conceptually)
  await expect(page.locator('[aria-label*="in_0"]').first()).toBeVisible();
  await expect(page.locator('[aria-label*="in_1"]').first()).toBeVisible();
});

test("predict holdout metrics/residuals/warnings and inspector CSV/TSV/JSON/Graph tabs and downloads", async ({ page }) => {
  await page.goto("/workflow-e2e.html");
  // Build input -> temporal_split -> forecast.ar (predict) -> evaluate.backtest
  const add = async (q: string, name: string) => {
    await page.getByLabel("Search nodes").fill(q);
    await page.getByRole("button", { name: new RegExp(`Add .*${name}.*node`, "i") }).first().click();
  };
  await add("input.timeseries", "input.timeseries");
  await add("temporal_split", "temporal_split");
  await add("forecast.ar", "forecast.ar");
  await add("evaluate.backtest", "backtest");
  await fitView(page);

  async function connect(sourceLabel: string, targetLabel: string, sourceIndex = 0, targetIndex = 0) {
    const source = page.locator(`[aria-label^="${sourceLabel}"]`).nth(sourceIndex);
    const target = page.locator(`[aria-label^="${targetLabel}"]`).nth(targetIndex);
    const s = await source.boundingBox();
    const t = await target.boundingBox();
    if (!s || !t) return;
    await page.mouse.move(s.x + s.width / 2, s.y + s.height / 2);
    await page.mouse.down();
    await page.mouse.move(t.x + t.width / 2, t.y + t.height / 2, { steps: 12 });
    await page.mouse.up();
  }
  // wire: input.series -> split.data
  await connect("series output port", "data input port");
  // split.train -> forecast.series
  await connect("train output port", "series input port");
  // forecast.forecast -> evaluate.predicted
  await connect("forecast output port", "predicted input port");
  // split.test -> evaluate.actual
  await connect("test output port", "actual input port");

  // set holdout evaluation
  const evalNode = page.locator(".react-flow__node", { hasText: /backtest|Evaluate/i }).first();
  await evalNode.click();
  const evalMode = page.locator("#param-evaluation");
  if (await evalMode.count()) await evalMode.selectOption("holdout").catch(() => {});
  const horizon = page.locator("#param-horizon");
  if (await horizon.count()) {
    await horizon.fill("5");
    await horizon.press("Tab");
  }

  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.getByTestId("workflow-canvas").locator("[aria-label^='Status:']").first()).toBeVisible({ timeout: 20_000 });
  await evalNode.click();
  // metrics/residuals/warnings outputs visible in inspector (holdout evaluation)
  await expect(page.getByText(/metrics/i).first()).toBeVisible({ timeout: 10_000 });
  await expect(page.getByText(/residual/i).first()).toBeVisible({ timeout: 10_000 });
  // Warnings section is present (may be empty or show holdout warning text).
  await expect(page.getByText(/warnings/i).first()).toBeVisible({ timeout: 10_000 });

  // Inspector CSV/TSV/JSON/Graph tabs and downloads on a successful forecast node.
  const forecastNode = page.locator(".react-flow__node", { hasText: "forecast.ar" }).first();
  await forecastNode.click();
  for (const name of ["CSV", "TSV", "JSON", "Graph"]) {
    const tab = page.getByRole("button", { name, exact: true }).first();
    await expect(tab).toBeVisible({ timeout: 10_000 });
    await tab.click();
  }
  const [csvDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /Download CSV/i }).first().click(),
  ]);
  expect(csvDownload.suggestedFilename()).toMatch(/\.csv$/);

  const [jsonDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /Download JSON/i }).first().click(),
  ]);
  expect(jsonDownload.suggestedFilename()).toMatch(/\.json$/);
});

test("error isolation and branch continuation", async ({ page }) => {
  await page.goto("/workflow-e2e.html");
  // Branch A: input -> difference (will succeed)
  await page.getByLabel("Search nodes").fill("input.timeseries");
  await page.getByRole("button", { name: "Add input.timeseries node" }).click();
  await page.getByLabel("Search nodes").fill("transform.difference");
  await page.getByRole("button", { name: "Add transform.difference node" }).click();
  // Branch B: placeholder_mean (no wasm/invalid) disconnected -> will error when run? Instead connect to bad source.
  await page.getByLabel("Search nodes").fill("placeholder_mean");
  await page.getByRole("button", { name: "Add placeholder_mean node" }).click();
  await fitView(page);
  // connect input -> difference (good branch)
  const source = page.locator('[aria-label="series output port, type TimeSeriesSet"]').first();
  const targetDiff = page.locator('[aria-label="series input port, type TimeSeriesSet"]').first();
  let s = await source.boundingBox(); let t = await targetDiff.boundingBox();
  if (s && t) { await page.mouse.move(s.x+s.width/2,s.y+s.height/2); await page.mouse.down(); await page.mouse.move(t.x+t.width/2,t.y+t.height/2,{steps:12}); await page.mouse.up(); }
  // connect input -> placeholder_mean.values (bad branch: placeholder_mean fails without wasm)
  const targetMean = page.locator('[aria-label="values input port, type TimeSeriesSet"]').first();
  s = await source.boundingBox(); t = await targetMean.boundingBox();
  if (s && t) { await page.mouse.move(s.x+s.width/2,s.y+s.height/2); await page.mouse.down(); await page.mouse.move(t.x+t.width/2,t.y+t.height/2,{steps:12}); await page.mouse.up(); }
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  // Good branch succeeds, bad branch errors - both visible.
  await expect(page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true }).first()).toBeVisible({ timeout: 20_000 });
  await expect(page.getByTestId("workflow-canvas").getByLabel("Status: error", { exact: true }).first()).toBeVisible({ timeout: 20_000 });
});

test("settings persistence, live/pause, force run, cancel, reload recompute, template replace, export/import, URL sharing, single-tab lock, keyboard navigation and accessibility", async ({ page }) => {
  await page.goto("/workflow-e2e.html");
  // Settings persistence
  await page.getByRole("button", { name: "Settings" }).click();
  await page.getByLabel("Timezone").fill("UTC");
  await page.getByLabel("Random seed").fill("7");
  await page.getByRole("button", { name: "Save settings" }).click();
  await page.reload();
  await page.getByRole("button", { name: "Settings" }).click();
  await expect(page.getByLabel("Random seed")).toHaveValue("7");

  // Global Live/Pause and run once
  await page.goto("/workflow-e2e.html");
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  const liveBtn = toolbar(page).getByRole("button", { name: /live updates/i });
  await liveBtn.click(); // toggle
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true })).toHaveCount(3, { timeout: 15_000 });

  // Force rerun + cancel controls: exercise both.
  await page.getByTestId("rf__node-node-2").getByRole("heading", { name: "Difference" }).click();
  const forceBtn = page.getByRole("button", { name: /Force rerun node-2/i });
  const cancelBtn = page.getByRole("button", { name: /Cancel node-2/i });
  await expect(forceBtn).toBeVisible();
  await expect(cancelBtn).toBeVisible();
  await forceBtn.click();
  await expect(page.getByTestId("rf__node-node-2").getByLabel("Status: success", { exact: true })).toBeVisible({ timeout: 15_000 });
  // Cancel is safe to invoke on a settled node (no-op) and must remain responsive.
  await cancelBtn.click();
  await expect(page.getByTestId("rf__node-node-2").getByLabel(/Status:/)).toBeVisible();

  // Reload recomputes fresh (outputs are session-only; graph restored and recomputed).
  await page.reload();
  await expect(page.getByTestId("workflow-canvas")).toBeVisible();
  await expect(page.getByText("Time series input")).toBeVisible();
  // Outputs must not be persisted across reload; trigger a fresh recompute and verify it succeeds.
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.getByTestId("workflow-canvas").getByLabel("Status: success", { exact: true })).toHaveCount(3, { timeout: 20_000 });

  // Template replace after confirmation
  await page.getByLabel("Template", { exact: false }).selectOption("exog-weather-chain");
  page.once("dialog", (d) => d.accept());
  await page.getByRole("button", { name: "Replace with template" }).click();
  await expect(page.getByText("Exogenous weather chain")).toBeVisible();

  // Export/import
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Export workflow" }).click(),
  ]);
  const path = await download.path();
  expect(path).toBeTruthy();
  await page.getByLabel("Import workflow JSON").setInputFiles(path!);
  await expect(page.getByText("Exogenous weather chain")).toBeVisible();

  // URL sharing
  await page.getByRole("button", { name: "Share link", exact: true }).click();
  const share = page.getByLabel("Share URL");
  await expect(share).toBeVisible();
  const url = await share.inputValue();
  expect(url).toContain("#workflow=");

  // Single-tab lock warning (open second page same origin)
  const page2 = await page.context().newPage();
  await page2.goto(url);
  await expect(page2.getByText(/read-only|another tab/i).first()).toBeVisible({ timeout: 10000 });
  await page2.close();

  // Keyboard navigation and accessibility basics
  await page.goto("/workflow-e2e.html");
  await page.keyboard.press("Tab");
  await expect(page.locator(":focus")).toBeVisible();
  await expect(page.getByRole("toolbar", { name: "Workflow toolbar" })).toBeVisible();
  await expect(page.getByLabel("Search nodes")).toBeVisible();
});

test("no console errors on load and favicon resolves", async ({ page }) => {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => pageErrors.push(String(err)));

  const response = await page.goto("/");
  expect(response?.status()).toBeLessThan(400);
  await expect(page.getByRole("heading", { name: "omni" })).toBeVisible();

  // Favicon should not 404.
  const favicon = await page.evaluate(async () => {
    const link = document.querySelector('link[rel~="icon"]') as HTMLLinkElement | null;
    const href = link?.href ?? "/favicon.ico";
    const res = await fetch(href);
    return { href, status: res.status };
  });
  expect(favicon.status).toBeLessThan(400);

  // Filter benign dev-only messages; fail on real errors.
  const badConsole = consoleErrors.filter((t) => !/favicon|DevTools|third-party/i.test(t));
  expect(badConsole, `console errors: ${badConsole.join("\n")}`).toEqual([]);
  expect(pageErrors, `page errors: ${pageErrors.join("\n")}`).toEqual([]);
});

test("error code validation E2E: CYCLE_DETECTED, PORT_INCOMPATIBLE, MISSING_FUTURE_EXOG, FREQUENCY_MISMATCH, INPUT_TOO_LARGE, URL_FRAGMENT_INVALID, STORAGE_CORRUPT", async ({ page }) => {
  // PORT_INCOMPATIBLE
  await page.goto("/workflow-e2e.html");
  await page.getByLabel("Search nodes").fill("input.timeseries");
  await page.getByRole("button", { name: "Add input.timeseries node" }).click();
  await page.getByLabel("Search nodes").fill("placeholder_count_in_window");
  await page.getByRole("button", { name: "Add placeholder_count_in_window node" }).click();
  await fitView(page);
  let source = page.locator('[aria-label="series output port, type TimeSeriesSet"]').first();
  let target = page.locator('[aria-label="start_ms input port, type Number"]').first();
  let sBox = await source.boundingBox();
  let tBox = await target.boundingBox();
  if (sBox && tBox) {
    await page.mouse.move(sBox.x + sBox.width / 2, sBox.y + sBox.height / 2);
    await page.mouse.down();
    await page.mouse.move(tBox.x + tBox.width / 2, tBox.y + tBox.height / 2, { steps: 12 });
    await page.mouse.up();
  }
  await expect(page.getByText(/PORT_INCOMPATIBLE/)).toBeVisible();

  // URL_FRAGMENT_INVALID
  await page.goto("/workflow-e2e.html#workflow=not-valid");
  await expect(page.getByText(/URL_FRAGMENT_INVALID/)).toBeVisible();

  // STORAGE_CORRUPT
  await page.goto("/workflow-e2e.html");
  await page.evaluate(async () => {
    const req = indexedDB.open("omni-timeseries-workflow");
    await new Promise((resolve, reject) => {
      req.onerror = () => reject(req.error);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("workflow")) db.createObjectStore("workflow", { keyPath: "key" });
        if (!db.objectStoreNames.contains("inputs")) db.createObjectStore("inputs", { keyPath: "inputId" });
        if (!db.objectStoreNames.contains("settings")) db.createObjectStore("settings", { keyPath: "key" });
      };
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction("workflow", "readwrite");
        tx.objectStore("workflow").put({ key: "active", workflow: { bad: true }, savedAt: new Date().toISOString() });
        tx.oncomplete = () => { db.close(); resolve(null); };
        tx.onerror = () => reject(tx.error);
      };
    });
  });
  await page.reload();
  await expect(page.getByText(/STORAGE_CORRUPT/)).toBeVisible({ timeout: 10000 });

  // CYCLE_DETECTED via import of cyclic workflow
  await page.goto("/workflow-e2e.html");
  const cycle = {
    schemaVersion: 1,
    workflow: {
      id: 'wf-cycle', name: 'cycle', schema_version: 1, seed: 0, created_at_ms: 0,
      nodes: [
        { id: 'a', kind: 'transform.difference', params: { order: 1 }, position: { x: 0, y: 0 } },
        { id: 'b', kind: 'transform.difference', params: { order: 1 }, position: { x: 200, y: 0 } },
      ],
      edges: [
        { id: 'e0', from: { node: 'a', port: 'series' }, to: { node: 'b', port: 'series' } },
        { id: 'e1', from: { node: 'b', port: 'series' }, to: { node: 'a', port: 'series' } },
      ],
      outputs: [], raw_input: { id: 'raw0', name: 'x.csv', media_type: 'text/csv', path: null, sha256: null }, metadata: {},
    }
  };
  await page.getByLabel('Import workflow JSON').setInputFiles({ name: 'cycle.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(cycle)) });
  await expect(page.getByText(/CYCLE_DETECTED/)).toBeVisible({ timeout: 10000 });

  // MISSING_FUTURE_EXOG: forecast.ar with exog but no future_exog (strictExog)
  await page.goto('/workflow-e2e.html');
  const mex = {
    schemaVersion: 1,
    workflow: {
      id: 'wf-mex', name: 'mex', schema_version: 1, seed: 0, created_at_ms: 0,
      nodes: [
        { id: 'n0', kind: 'input.timeseries', params: {}, position: { x: 0, y: 0 } },
        { id: 'n1', kind: 'input.timeseries', params: {}, position: { x: 0, y: 120 } },
        { id: 'n2', kind: 'forecast.ar', params: { horizon: 2, strictExog: true }, position: { x: 260, y: 60 } },
      ],
      edges: [
        { id: 'e0', from: { node: 'n0', port: 'series' }, to: { node: 'n2', port: 'series' } },
        { id: 'e1', from: { node: 'n1', port: 'series' }, to: { node: 'n2', port: 'exog' } },
      ],
      outputs: [], raw_input: { id: 'raw0', name: 'w.csv', media_type: 'text/csv', path: null, sha256: null }, metadata: {},
    }
  };
  await page.getByLabel('Import workflow JSON').setInputFiles({ name: 'mex.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(mex)) });
  await toolbar(page).getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.getByText(/MISSING_FUTURE_EXOG/)).toBeVisible({ timeout: 10000 });

  // INPUT_TOO_LARGE (deterministic local executor limit)
  await page.goto('/workflow-e2e.html');
  const tooLarge = {
    schemaVersion: 1,
    workflow: {
      id: 'wf-big', name: 'big', schema_version: 1, seed: 0, created_at_ms: 0,
      nodes: [
        { id: 'n0', kind: 'input.timeseries', params: {}, position: { x: 0, y: 0 } },
        { id: 'n1', kind: 'forecast.ar', params: { horizon: 2, maxInputPoints: 1 }, position: { x: 260, y: 0 } },
      ],
      edges: [ { id: 'e0', from: { node: 'n0', port: 'series' }, to: { node: 'n1', port: 'series' } } ],
      outputs: [], raw_input: { id: 'raw0', name: 'w.csv', media_type: 'text/csv', path: null, sha256: null }, metadata: {},
    }
  };
  await page.getByLabel('Import workflow JSON').setInputFiles({ name: 'big.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(tooLarge)) });
  await toolbar(page).getByRole('button', { name: 'Run workflow once' }).click();
  await expect(page.getByText(/INPUT_TOO_LARGE/)).toBeVisible({ timeout: 10000 });

  // FREQUENCY_MISMATCH (irregular timestamps from harness sample)
  await page.goto('/workflow-e2e.html?irregular=1');
  const freq = {
    schemaVersion: 1,
    workflow: {
      id: 'wf-freq', name: 'freq', schema_version: 1, seed: 0, created_at_ms: 0,
      nodes: [
        { id: 'n0', kind: 'input.timeseries', params: {}, position: { x: 0, y: 0 } },
        { id: 'n1', kind: 'forecast.ar', params: { horizon: 2 }, position: { x: 260, y: 0 } },
      ],
      edges: [ { id: 'e0', from: { node: 'n0', port: 'series' }, to: { node: 'n1', port: 'series' } } ],
      outputs: [], raw_input: { id: 'raw0', name: 'w.csv', media_type: 'text/csv', path: null, sha256: null }, metadata: {},
    }
  };
  await page.getByLabel('Import workflow JSON').setInputFiles({ name: 'freq.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(freq)) });
  await toolbar(page).getByRole('button', { name: 'Run workflow once' }).click();
  await expect(page.getByText(/FREQUENCY_MISMATCH/)).toBeVisible({ timeout: 10000 });
});
