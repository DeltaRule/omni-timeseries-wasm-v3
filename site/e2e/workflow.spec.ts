import { expect, test } from "@playwright/test";

// E2E for the Workflow tab against workflow-e2e.html (synthetic series,
// no wasm). Covers palette search, connections, status colours, minimap,
// shortcuts and keyboard/accessibility basics.

test.beforeEach(async ({ page }) => {
  await page.goto("/workflow-e2e.html");
  await expect(page.getByRole("heading", { name: "Workflow E2E harness" })).toBeVisible();
});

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
  await page.getByRole("button", { name: "Run workflow once" }).click();
  await expect(page.getByLabel("Status: success").first()).toBeVisible();
  await expect(page.locator(".wf-edge-green").first()).toBeVisible();
  // Status is never colour-only: the badge text is present too.
  await expect(page.getByText("Success").first()).toBeVisible();
});

test("renders an accessible minimap and grid", async ({ page }) => {
  await expect(page.getByLabel("Workflow minimap")).toBeVisible();
  await expect(page.locator(".react-flow__background")).toBeVisible();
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
  const addSelect = page.getByLabel("Add node");
  await addSelect.selectOption("input.timeseries");
  const addInput = page.getByRole("button", { name: "Add input.timeseries node" });
  await addInput.focus();
  await page.keyboard.press("Enter");
  await addSelect.selectOption("transform.difference");
  await page.getByRole("button", { name: "Add transform.difference node" }).click();
  await page
    .getByRole("button", {
      name: "Connect from output series of node node-1, type TimeSeriesSet",
    })
    .click();
  await page
    .getByRole("button", {
      name: "Connect to input series of node node-2, type TimeSeriesSet",
    })
    .click();
  await expect(page.getByText("Connected node-1:series to node-2:series.")).toBeVisible();
  const deleteEdge = page.getByRole("button", {
    name: "Delete edge from node-1 series to node-2 series",
  });
  await deleteEdge.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByText("No edges yet.")).toBeVisible();
  const live = page.getByRole("button", { name: "Toggle live updates" });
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
  await page.getByText("Accessible graph list").click();
  await expect(page.getByText("No edges yet.")).toBeVisible();
});

test("supports 100+ nodes without freezing the canvas", async ({ page }) => {
  await page.getByRole("button", { name: "Add starter workflow example" }).click();
  // The starter graph is small; add many more through the palette.
  await page.getByLabel("Search nodes").fill("placeholder_mean");
  const add = page.getByRole("button", { name: "Add placeholder_mean node" });
  for (let index = 0; index < 110; index += 1) {
    await add.click();
  }
  await expect(
    page.getByTestId("workflow-canvas").getByText("placeholder_mean").first(),
  ).toBeVisible();
  await expect(page.getByRole("toolbar", { name: "Workflow toolbar" })).toBeVisible();
});
