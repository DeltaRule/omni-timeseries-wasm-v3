// Offline harness that executes the *real* browser glue in demo.js
// (fetchChecked, initBrowser, wasm init from fetched bytes, SubtleCrypto
// SHA-256 with fallback, DOM rendering, submit/click handlers, error
// display) against the *real* wasm-pack --target web package, with no
// browser, no network, and no npm dependencies.
//
// Tooling is pinned explicitly: Node >= 20 standard library only
// (node:assert / node:crypto / node:fs), run against a web package built
// by the already-pinned wasm-pack 0.15.1 (see demo/build.sh). The harness
// installs a minimal DOM (elements parsed from the package's own
// index.html) and a fetch stub that serves only the two URLs demo.js
// requests, read from the package directory on disk. demo.js is imported
// from that package directory, so its dynamic
// import("./time_series_wasm_v3.js") and its
// wasm.default({ module_or_path: wasmBytes }) init take exactly the path
// they take in a browser, fed with the fetched .wasm bytes.
//
// This replaces the manual real-browser check for artefact loading and
// rendered-table/handler behaviour. It does not run a browser engine, so
// it proves nothing about layout or painting; that trade-off is the
// explicit tooling choice recorded in README.md ("Browser demo").
//
// Usage (usually via demo/demo.web.test.mjs, which spawns one fresh
// process per scenario so module/WASM state and globals never leak
// between scenarios):
//
//   node demo/web-glue-harness.mjs <pkg-dir> [scenario]
//
//   ready       full page load, rendered tables, submit/click handlers,
//               caught run failure and recovery
//   no-subtle   SubtleCrypto unavailable: SHA-256 falls back, rest works
//   fetch-404   the .wasm fetch fails: startup error is shown, page lives
//   short-dataset       served CSV is too short for the demo split:
//               startup error is shown, page lives (stub package)
//   loading-short-dataset  as short-dataset, but the document is still
//               loading and init waits for DOMContentLoaded (stub package)
//   stub-ready  stub WASM whose invalid calls unexpectedly succeed:
//               codeless unexpected-success rows render (stub package)
//   stub-init-throw  stub WASM init throws a plain string: the startup
//               error stringifies it (stub package)

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const READY_STATUS =
  "Ready — analysis, feature selection, and prediction computed in " +
  "this browser by Rust/WebAssembly.";
const SHA_FALLBACK = "unavailable on this origin (see README figure)";

// Every id demo.js looks up (kept in sync with demo/index.html; the
// harness fails loudly if the served page drops one).
const REQUIRED_IDS = [
  "demo-status",
  "dataset-summary",
  "chart",
  "chart-caption",
  "demo-controls",
  "feature-method",
  "prediction-model",
  "run-demo",
  "run-invalid",
  "run-error",
  "analysis-body",
  "adf-body",
  "feature-caption",
  "feature-body",
  "forecast-model-name",
  "forecast-body",
  "error-body",
  "crate-version",
  "artifact-size",
  "artifact-sha",
];

const REQUIRED_PACKAGE_FILES = [
  "index.html",
  "demo.js",
  "air_passengers.csv",
  "time_series_wasm_v3.js",
  "time_series_wasm_v3_bg.wasm",
];

// --- Minimal DOM -----------------------------------------------------------
// Only the surface demo.js's glue uses: getElementById, createElement,
// textContent, innerHTML (stored verbatim for the SVG chart), hidden,
// select .value, append/replaceChildren, addEventListener. One deliberate
// simplification: a select's .value accepts any string, so the harness can
// drive the submit handler's caught-error path with a method no <option>
// offers (a real select would coerce it to ""). The glue reads .value
// verbatim either way, which is the behaviour under test.

class MiniElement {
  constructor(tagName, id = "") {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.children = [];
    this.hidden = false;
    this.value = "";
    this.listeners = new Map();
    this._text = "";
    this._innerHTML = "";
  }

  get textContent() {
    return this.children.length > 0
      ? this.children.map((child) => child.textContent).join("")
      : this._text;
  }

  set textContent(value) {
    this._text = String(value);
    this.children = [];
  }

  get innerHTML() {
    return this._innerHTML;
  }

  set innerHTML(value) {
    this._innerHTML = String(value);
    this.children = [];
  }

  append(...nodes) {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes) {
    this.children = [...nodes];
    this._text = "";
  }

  addEventListener(type, handler) {
    const handlers = this.listeners.get(type) ?? [];
    handlers.push(handler);
    this.listeners.set(type, handlers);
  }

  // Test-only event dispatch (not a DOM API demo.js uses).
  dispatch(type) {
    const event = {
      defaultPrevented: false,
      preventDefault() {
        this.defaultPrevented = true;
      },
    };
    for (const handler of this.listeners.get(type) ?? []) {
      handler(event);
    }
    return event;
  }
}

function buildDomFromHtml(html, { readyState = "complete" } = {}) {
  const byId = new Map();
  for (const match of html.matchAll(/<(\w+)[^>]*\bid="([^"]+)"[^>]*>/g)) {
    const [tagText, tagName, id] = match;
    const element = new MiniElement(tagName, id);
    if (/\bhidden\b/.test(tagText)) {
      element.hidden = true;
    }
    byId.set(id, element);
  }
  for (const id of REQUIRED_IDS) {
    assert.ok(byId.has(id), `index.html in the package is missing #${id}`);
  }
  // Select defaults come from the served page's `selected` options.
  for (const match of html.matchAll(
    /<select[^>]*\bid="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g,
  )) {
    const [, id, inner] = match;
    const selected =
      inner.match(/<option value="([^"]+)"[^>]*\bselected\b/) ??
      inner.match(/<option value="([^"]+)"/);
    if (selected) {
      byId.get(id).value = selected[1];
    }
  }
  const documentListeners = new Map();
  return {
    readyState,
    getElementById: (id) => byId.get(id) ?? null,
    createElement: (tagName) => new MiniElement(tagName),
    addEventListener: (type, handler) => {
      const handlers = documentListeners.get(type) ?? [];
      handlers.push(handler);
      documentListeners.set(type, handlers);
    },
    // Test-only: fire a document-level event (e.g. DOMContentLoaded
    // for the still-loading scenario). A real document listener
    // registered by demo.js runs exactly as in a browser.
    dispatchDocumentEvent: (type) => {
      for (const handler of documentListeners.get(type) ?? []) {
        handler({ type });
      }
    },
  };
}

// --- Harness helpers -------------------------------------------------------

function tableRows(element) {
  return element.children.map((row) =>
    row.children.map((cell) => cell.textContent),
  );
}

async function waitForStatus(getById, predicate, description) {
  const status = getById("demo-status");
  for (let attempt = 0; attempt < 100_000; attempt += 1) {
    if (predicate(status.textContent)) {
      return status.textContent;
    }
    // Yield to the event loop only; completion is a state predicate,
    // never a fixed sleep. initBrowser's work is fetch/instantiate
    // awaits followed by synchronous rendering.
    await new Promise((resolve) => setImmediate(resolve));
  }
  assert.fail(
    `timed out waiting for ${description}; last status: ${JSON.stringify(status.textContent)}`,
  );
}

function assertNumericRows(rows, label) {
  for (const row of rows) {
    for (const cell of row.slice(1)) {
      assert.match(cell, /^-?\d+\.\d\d$/, `${label}: ${JSON.stringify(row)}`);
      assert.ok(
        Number.isFinite(Number(cell)),
        `${label}: non-numeric cell in ${JSON.stringify(row)}`,
      );
    }
  }
}

async function expectedCrateVersion() {
  // demo/web-glue-harness.mjs lives in demo/, so the repo root (and its
  // Cargo.toml) is one level up, wherever the package directory is.
  const repoRoot = path.dirname(
    path.dirname(fileURLToPath(import.meta.url)),
  );
  const cargoToml = await readFile(path.join(repoRoot, "Cargo.toml"), "utf8");
  const match = cargoToml.match(/^version = "([^"]+)"/m);
  assert.ok(match, "could not read the package version from Cargo.toml");
  return match[1];
}

// Assertions shared by the ready and no-subtle scenarios: everything
// initBrowser renders from the real WASM exports over AirPassengers.
// Exact table values are the golden-fixture anchors documented in
// README.md (count 144, mean 280.30, ADF statistic -0.986, Pearson
// lag 12 first at 0.991) as rendered by the deterministic pinned build.
function assertInitialRender(getById, { wasmBytes, expectShaFallback }) {
  assert.deepEqual(tableRows(getById("analysis-body")), [
    ["count", "144"],
    ["sum", "40363.00"],
    ["min", "104.00"],
    ["max", "622.00"],
    ["mean", "280.30"],
    ["std (population)", "119.55"],
    ["skewness", "0.58"],
    ["kurtosis (excess)", "-0.39"],
  ]);
  assert.deepEqual(tableRows(getById("adf-body")), [
    ["statistic", "-0.986"],
    ["p-value", "0.758"],
    ["critical value (1%)", "-3.478"],
    ["critical value (5%)", "-2.883"],
    ["critical value (10%)", "-2.578"],
    ["used lag", "4.000"],
  ]);
  assert.equal(
    getById("dataset-summary").textContent,
    "144 monthly observations, 1949-01 to 1960-12, in thousand " +
      "passengers per month. Loaded from the bundled air_passengers.csv.",
  );

  // Artefact identity, measured from the fetched bytes: size display
  // parses back to the file on disk, SHA is recomputed independently.
  const sizeText = getById("artifact-size").textContent;
  const sizeMatch = sizeText.match(/^([\d,]+) bytes \(([\d.]+) KiB\)$/);
  assert.ok(sizeMatch, `artifact-size ${JSON.stringify(sizeText)}`);
  assert.equal(
    Number(sizeMatch[1].replaceAll(",", "")),
    wasmBytes.byteLength,
    "displayed artefact size must be the fetched byte length",
  );
  assert.ok(
    Math.abs(Number(sizeMatch[2]) - wasmBytes.byteLength / 1024) < 0.05,
    `artifact-size KiB in ${JSON.stringify(sizeText)}`,
  );
  if (expectShaFallback) {
    assert.equal(getById("artifact-sha").textContent, SHA_FALLBACK);
  } else {
    assert.equal(
      getById("artifact-sha").textContent,
      createHash("sha256").update(wasmBytes).digest("hex"),
      "displayed SHA-256 must hash the fetched .wasm bytes",
    );
  }

  // Feature selection from the real lag matrix (Pearson by default).
  assert.equal(
    getById("feature-caption").textContent,
    "Lag features ranked by pearson",
  );
  const features = tableRows(getById("feature-body"));
  assert.equal(features.length, 12);
  assert.deepEqual(features[0], ["1", "lag 12 (x_t-12)", "0.991"]);
  assert.deepEqual(
    features.map((row) => row[0]),
    Array.from({ length: 12 }, (_, i) => String(i + 1)),
  );
  assert.deepEqual(
    features.map((row) => row[1]).toSorted(),
    features.map((_, i) => `lag ${i + 1} (x_t-${i + 1})`).toSorted(),
  );
  const scores = features.map((row) => Number(row[2]));
  for (let i = 1; i < scores.length; i += 1) {
    assert.ok(scores[i] <= scores[i - 1], `feature scores descend: ${scores}`);
  }

  // Prediction (Holt-Winters additive on the 120-month train slice).
  assert.match(
    getById("forecast-model-name").textContent,
    /^Holt-Winters, additive seasonal \(period 12\): flat \[forecasts, mae, rmse, mape\]/,
  );
  const forecasts = tableRows(getById("forecast-body"));
  assert.deepEqual(forecasts, [
    ["MAE", "8.14", "31.01"],
    ["RMSE", "11.19", "35.53"],
    ["MAPE (%)", "3.24", "6.73"],
  ]);
  assertNumericRows(forecasts, "forecast-body");

  const chart = getById("chart").innerHTML;
  assert.match(chart, /^<svg /);
  for (const marker of [
    'class="chart-actual"',
    'class="chart-forecast"',
    'class="chart-split"',
    "train / test split",
    "1949-01 to 1960-12",
    "held-out months from 1959",
  ]) {
    assert.ok(chart.includes(marker), `chart is missing ${marker}`);
  }

  // Deliberately invalid calls: every row caught from the real WASM
  // boundary (the stub-based Node tests cannot prove these messages),
  // each surfacing its stable `[CODE]` prefix parsed into column 2.
  const errors = tableRows(getById("error-body"));
  assert.equal(errors.length, 5);
  assert.ok(
    errors.every((row) => !row[2].startsWith("UNEXPECTED SUCCESS")),
    `an invalid call unexpectedly succeeded: ${JSON.stringify(errors)}`,
  );
  const expectedCodes = [
    "EMPTY_INPUT",
    "DUPLICATE_TIMESTAMP",
    "NON_FINITE_VALUE",
    "UNKNOWN_SELECTION_METHOD",
    "INVALID_HORIZON",
  ];
  const expectedMessages = [
    /empty input: at least one sample is required/,
    /duplicate timestamp 1000 at index 1/,
    /non-finite value at index 1/,
    /unknown selection method "kendall"/,
    /invalid horizon 0/,
  ];
  errors.forEach((row, i) => {
    assert.equal(row.length, 3, `error row ${i}: ${row[0]}`);
    assert.equal(row[1], expectedCodes[i], `error row ${i}: ${row[0]}`);
    assert.match(row[2], expectedMessages[i], `error row ${i}: ${row[0]}`);
    // The message cell itself still carries the `[CODE] ` prefix verbatim.
    assert.ok(
      row[2].startsWith(`[${expectedCodes[i]}] `),
      `error row ${i} message lacks its prefix: ${row[2]}`,
    );
  });

  assert.equal(getById("run-error").hidden, true);
  assert.equal(getById("run-error").textContent, "");
}

// Stub-package ready scenario: the stub WASM exports all succeed,
// so the invalid-input table renders the codeless
// unexpected-success fallback (code column "—") instead of the
// caught `[CODE]` rows the real package produces.
function assertStubReadyRender(getById) {
  assert.equal(tableRows(getById("analysis-body")).length, 8);
  assert.equal(tableRows(getById("adf-body")).length, 6);
  assert.equal(
    getById("feature-caption").textContent,
    "Lag features ranked by pearson",
  );
  assert.equal(tableRows(getById("feature-body")).length, 12);
  const forecasts = tableRows(getById("forecast-body"));
  assert.equal(forecasts.length, 3);
  assertNumericRows(forecasts, "forecast-body");
  assert.match(getById("chart").innerHTML, /^<svg /);
  const errors = tableRows(getById("error-body"));
  assert.equal(errors.length, 5);
  for (const row of errors) {
    assert.equal(row[1], "—", `unexpected-success row code: ${row[0]}`);
    assert.ok(
      row[2].startsWith(
        "UNEXPECTED SUCCESS: call unexpectedly succeeded (no error was thrown)",
      ),
      `unexpected-success row message: ${row[0]}`,
    );
  }
  assert.equal(getById("run-error").hidden, true);
}

function assertInteractionPaths(getById) {
  const status = getById("demo-status");
  const controls = getById("demo-controls");

  // Submit with a different method/model: handlers re-run both exports
  // and re-render caption, model name, tables, and chart.
  getById("feature-method").value = "f_regression";
  getById("prediction-model").value = "seasonal-naive";
  const submitEvent = controls.dispatch("submit");
  assert.equal(submitEvent.defaultPrevented, true, "submit must be prevented");
  assert.equal(status.textContent, READY_STATUS);
  assert.equal(
    getById("feature-caption").textContent,
    "Lag features ranked by f_regression",
  );
  assert.deepEqual(tableRows(getById("feature-body"))[0], [
    "1",
    "lag 12 (x_t-12)",
    "6764.5",
  ]);
  assert.match(
    getById("forecast-model-name").textContent,
    /^Seasonal naive \(period 12\):/,
  );
  assert.deepEqual(tableRows(getById("forecast-body")), [
    ["MAE", "28.57", "71.25"],
    ["RMSE", "32.51", "76.99"],
    ["MAPE (%)", "11.41", "15.52"],
  ]);

  // Run-invalid click re-renders the caught-error table.
  getById("run-invalid").dispatch("click");
  assert.equal(
    status.textContent,
    "Invalid-input checks re-run: every failure above was caught from WASM.",
  );
  assert.equal(tableRows(getById("error-body")).length, 5);

  // A failing run is caught and displayed (page stays alive), then a
  // valid submit recovers and clears the error.
  getById("feature-method").value = "kendall";
  controls.dispatch("submit");
  assert.equal(
    status.textContent,
    "The last run failed with a caught error; choose another method " +
      "or model and try again.",
  );
  assert.equal(getById("run-error").hidden, false);
  assert.match(
    getById("run-error").textContent,
    /^Run failed \(the page is still alive\): \[UNKNOWN_SELECTION_METHOD\] unknown selection method "kendall"/,
  );

  getById("feature-method").value = "pearson";
  getById("prediction-model").value = "holt-winters-additive";
  controls.dispatch("submit");
  assert.equal(status.textContent, READY_STATUS);
  assert.equal(getById("run-error").hidden, true);
  assert.equal(getById("run-error").textContent, "");
  assert.deepEqual(tableRows(getById("feature-body"))[0], [
    "1",
    "lag 12 (x_t-12)",
    "0.991",
  ]);
  assert.deepEqual(tableRows(getById("forecast-body")), [
    ["MAE", "8.14", "31.01"],
    ["RMSE", "11.19", "35.53"],
    ["MAPE (%)", "3.24", "6.73"],
  ]);

  // A failing run whose error is a plain JS Error (an unknown
  // forecast model rejected by the page itself, after feature
  // selection has succeeded) is likewise caught and displayed,
  // then a valid submit recovers.
  getById("prediction-model").value = "bogus-model";
  controls.dispatch("submit");
  assert.equal(
    status.textContent,
    "The last run failed with a caught error; choose another method " +
      "or model and try again.",
  );
  assert.equal(getById("run-error").hidden, false);
  assert.match(
    getById("run-error").textContent,
    /^Run failed \(the page is still alive\): unknown forecast model "bogus-model"/,
  );

  getById("prediction-model").value = "holt-winters-additive";
  controls.dispatch("submit");
  assert.equal(status.textContent, READY_STATUS);
  assert.equal(getById("run-error").hidden, true);

  // SES: the multi-step forecast is the constant final level, so the
  // chart must also draw the varying one-step fitted path, and the model
  // name + caption + aria-label must describe both lines.
  getById("prediction-model").value = "ses";
  controls.dispatch("submit");
  assert.equal(status.textContent, READY_STATUS);
  const sesName = getById("forecast-model-name").textContent;
  assert.match(sesName, /^Simple exponential smoothing:/);
  assert.match(sesName, /page-side re-fit of the one-step SES fitted path/);
  assert.match(sesName, /α ≈ /);
  assert.match(sesName, /not the WASM model's parameter/);
  const sesChart = getById("chart").innerHTML;
  assert.match(sesChart, /class="chart-fitted"/);
  assert.match(sesChart, /dash-dot page-side re-fit of the one-step SES fitted/);
  assert.match(
    getById("chart-caption").textContent,
    /^Solid line: observed values\. Dash-dot line \(training slice\): a page-side re-fit of the one-step SES fitted/,
  );
  getById("prediction-model").value = "holt-winters-additive";
  controls.dispatch("submit");
  assert.equal(status.textContent, READY_STATUS);
  assert.equal(getById("run-error").hidden, true);
}

const STUB_SCENARIOS = [
  "ready",
  "no-subtle",
  "fetch-404",
  "short-dataset",
  "loading-short-dataset",
  "stub-ready",
  "stub-init-throw",
];

// Two observations parse fine but cannot fill the 120+24 demo split.
const SHORT_CSV = "timestamp_ms,value\n0,10\n2678400000,20\n";

async function main() {
  const [pkgArg, scenario = "ready"] = process.argv.slice(2);
  assert.ok(
    STUB_SCENARIOS.includes(scenario),
    `unknown scenario ${JSON.stringify(scenario)} ` +
      `(expected one of ${STUB_SCENARIOS.join(", ")})`,
  );
  assert.ok(
    pkgArg,
    "usage: node demo/web-glue-harness.mjs <pkg-dir> [scenario]",
  );
  const major = Number(process.versions.node.split(".")[0]);
  assert.ok(
    major >= 20,
    `the web-glue harness needs Node >= 20 (stdlib only), found ${process.version}`,
  );

  const pkgDir = path.resolve(pkgArg);
  const packageFiles = new Map();
  for (const name of REQUIRED_PACKAGE_FILES) {
    try {
      packageFiles.set(name, await readFile(path.join(pkgDir, name)));
    } catch {
      assert.fail(
        `${path.join(pkgDir, name)} is missing; build the web demo ` +
          "package first with ./demo/build.sh (or let " +
          "verification/check_release_artefact.py build a scratch one)",
      );
    }
  }
  const wasmBytes = packageFiles.get("time_series_wasm_v3_bg.wasm");
  const csvText = packageFiles.get("air_passengers.csv").toString("utf8");
  const html = packageFiles.get("index.html").toString("utf8");

  const document = buildDomFromHtml(html, {
    readyState: scenario.startsWith("loading-") ? "loading" : "complete",
  });
  const byId = (id) => document.getElementById(id);
  globalThis.document = document;
  const servedCsv = scenario.includes("short-dataset") ? SHORT_CSV : csvText;

  if (scenario === "no-subtle") {
    // Force demo.js's SubtleCrypto fallback branch.
    Object.defineProperty(globalThis, "crypto", {
      value: {},
      configurable: true,
    });
  }

  const fetchedUrls = [];
  globalThis.fetch = async (url) => {
    fetchedUrls.push(String(url));
    if (url === "./air_passengers.csv") {
      return {
        ok: true,
        status: 200,
        text: async () => servedCsv,
        arrayBuffer: async () =>
          new TextEncoder().encode(csvText).buffer,
      };
    }
    if (url === "./time_series_wasm_v3_bg.wasm") {
      if (scenario === "fetch-404") {
        return {
          ok: false,
          status: 404,
          text: async () => "",
          arrayBuffer: async () => new ArrayBuffer(0),
        };
      }
      const copy = wasmBytes.buffer.slice(
        wasmBytes.byteOffset,
        wasmBytes.byteOffset + wasmBytes.byteLength,
      );
      return {
        ok: true,
        status: 200,
        text: async () => wasmBytes.toString("utf8"),
        arrayBuffer: async () => copy,
      };
    }
    // No other URL may be requested: offline by construction.
    return {
      ok: false,
      status: 404,
      text: async () => "",
      arrayBuffer: async () => new ArrayBuffer(0),
    };
  };

  // Importing the package's demo.js runs initBrowser() (readyState is
  // "complete"), which dynamically imports the real web package beside
  // it and initialises it from the fetched bytes above.
  await import(path.join(pkgDir, "demo.js"));

  if (scenario.startsWith("loading-")) {
    // demo.js deferred initBrowser() until this event; a real
    // browser fires it once parsing finishes.
    document.dispatchDocumentEvent("DOMContentLoaded");
  }

  const expectedFetches = [
    "./air_passengers.csv",
    "./time_series_wasm_v3_bg.wasm",
  ];

  if (scenario === "fetch-404") {
    const status = await waitForStatus(
      byId,
      (text) => text.startsWith("Demo failed to start:"),
      "the startup-failure status",
    );
    assert.deepEqual(fetchedUrls, expectedFetches);
    assert.match(
      status,
      /failed to load \.\/time_series_wasm_v3_bg\.wasm: HTTP 404/,
    );
    assert.equal(byId("run-error").hidden, false);
    assert.match(
      byId("run-error").textContent,
      /^The demo could not start \(.*\)\. Serve the built pkg\/ directory/,
    );
    console.log(`web-glue-harness ${scenario}: OK`);
    return;
  }

  if (scenario.includes("short-dataset") || scenario === "stub-init-throw") {
    const status = await waitForStatus(
      byId,
      (text) => text.startsWith("Demo failed to start:"),
      "the startup-failure status",
    );
    assert.deepEqual(fetchedUrls, expectedFetches);
    if (scenario.includes("short-dataset")) {
      assert.match(
        status,
        /dataset has 2 observations; the demo split needs at least 144/,
      );
    } else {
      assert.match(status, /Demo failed to start: stub init boom/);
    }
    assert.equal(byId("run-error").hidden, false);
    assert.match(
      byId("run-error").textContent,
      /^The demo could not start \(.*\)\. Serve the built pkg\/ directory/,
    );
    console.log(`web-glue-harness ${scenario}: OK`);
    return;
  }

  const status = await waitForStatus(
    byId,
    (text) => text === READY_STATUS || text.startsWith("Demo failed to start:"),
    "the ready status",
  );
  assert.equal(status, READY_STATUS);
  assert.deepEqual(fetchedUrls, expectedFetches);
  assert.equal(
    byId("crate-version").textContent,
    await expectedCrateVersion(),
    "crate_version() must cross the web boundary unchanged",
  );
  if (scenario === "stub-ready") {
    assertStubReadyRender(byId);
    console.log(`web-glue-harness ${scenario}: OK`);
    return;
  }
  assertInitialRender(byId, {
    wasmBytes,
    expectShaFallback: scenario === "no-subtle",
  });
  if (scenario === "ready") {
    assertInteractionPaths(byId);
  }
  console.log(`web-glue-harness ${scenario}: OK`);
}

main().catch((error) => {
  console.error(
    `web-glue-harness: FAILED: ${error instanceof Error ? error.message : String(error)}`,
  );
  console.error(error);
  process.exitCode = 1;
});
