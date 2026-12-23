import { defineConfig, devices } from "@playwright/test";

// E2E runs against the dev-only harness page (workflow-e2e.html) so the
// Workflow tab can be exercised in a real browser without building wasm.
// Run with `npm run test:e2e` (browsers installed via
// `npx playwright install chromium`).
export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  expect: { timeout: 10_000 },
  fullyParallel: true,
  // Cap workers: parallel Chromium instances exhaust the worker container's
  // shared memory and hang the run. Two keeps the suite fast and reliable.
  workers: 2,
  reporter: [["list"]],
  use: {
    baseURL: "http://127.0.0.1:5199",
    trace: "on-first-retry",
  },
  webServer: {
    command: "npx vite --port 5199 --strictPort",
    url: "http://127.0.0.1:5199/workflow-e2e.html",
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});
