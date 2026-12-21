// Offline tests for the browser demo's glue (the bottom of demo.js)
// against the real wasm-pack --target web package: fetchChecked,
// initBrowser, wasm init from fetched bytes, SubtleCrypto SHA-256 with
// fallback, DOM rendering, submit/click handlers, and error display.
//
//   ./demo/build.sh                       # web package + demo files in pkg/
//   node --test demo/demo.web.test.mjs    # this file (Node >= 20, stdlib only)
//
// Each scenario runs in a fresh Node process (demo/web-glue-harness.mjs)
// with a minimal DOM built from the package's index.html and a fetch
// stub serving only the bundled CSV and .wasm from disk: no browser, no
// network, no npm packages. Set DEMO_WEB_PKG_DIR to point at a web
// package built elsewhere (verification/check_release_artefact.py does
// exactly that with its scratch --target web build, in the pre-push
// release-artefact-check hook).
//
// This replaces the manual real-browser check for artefact loading and
// rendered-table/handler behaviour; it does not run a browser engine,
// so layout/painting are out of scope (see README.md "Browser demo").

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  copyFileSync,
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.dirname(HERE);
const HARNESS = path.join(HERE, "web-glue-harness.mjs");
const PKG_DIR = path.resolve(
  process.env.DEMO_WEB_PKG_DIR ?? path.join(REPO_ROOT, "pkg"),
);

const REQUIRED_PACKAGE_FILES = [
  "index.html",
  "demo.js",
  "air_passengers.csv",
  "time_series_wasm_v3.js",
  "time_series_wasm_v3_bg.wasm",
];

function runHarness(scenario, pkgDir = PKG_DIR) {
  const missing = REQUIRED_PACKAGE_FILES.filter(
    (name) => !existsSync(path.join(pkgDir, name)),
  );
  assert.deepEqual(
    missing,
    [],
    `web package in ${pkgDir} is missing: ${missing.join(", ")}; ` +
      "build it first with ./demo/build.sh (or run " +
      "python3 verification/check_release_artefact.py, which builds a " +
      "scratch web package and runs this test against it)",
  );
  const result = spawnSync(
    process.execPath,
    [HARNESS, pkgDir, scenario],
    { cwd: REPO_ROOT, encoding: "utf8", timeout: 120_000 },
  );
  assert.equal(
    result.status,
    0,
    `web-glue-harness ${scenario} failed (exit ${result.status}):\n` +
      `${result.stdout ?? ""}${result.stderr ?? ""}`,
  );
  assert.ok(
    (result.stdout ?? "").includes(`web-glue-harness ${scenario}: OK`),
    `web-glue-harness ${scenario} did not report OK:\n${result.stdout ?? ""}`,
  );
}

test("demo web glue loads the real web package and renders every table", () => {
  runHarness("ready");
});

test("demo web glue falls back when SubtleCrypto is unavailable", () => {
  runHarness("no-subtle");
});

test("demo web glue shows a startup error when the .wasm fetch fails", () => {
  runHarness("fetch-404");
});

// --- Stub-package scenarios -------------------------------------------------
// The scenarios below drive the same real demo.js glue against a
// synthetic web package built in a temporary directory: the real
// demo page/dataset/script copied verbatim, a stub
// time_series_wasm_v3.js module, and dummy .wasm bytes. They need
// no wasm-pack build, so they also run when pkg/ is absent; the
// real-package tests above remain the pre-push release gate. The
// stub's crate_version() reads the real Cargo.toml version, exactly
// as the harness recomputes it.

function stubWasmSource(lines) {
  return (crateVersion) =>
    [
      ...lines,
      `export function crate_version() { return ${JSON.stringify(crateVersion)}; }`,
      "",
    ].join("\n");
}

const STUB_MINIMAL = stubWasmSource([
  "export default async function init() {}",
]);

const STUB_INIT_THROW = stubWasmSource([
  'export default async function init() { throw "stub init boom"; }',
]);

// Every export succeeds with a valid flat layout, including the
// deliberately invalid calls runErrorChecks makes: the glue must
// render those as codeless unexpected-success rows.
const STUB_READY = stubWasmSource([
  "export default async function init() {}",
  "export function descriptive_stats_series() { return [144, 40363, 104, 622, 280.3, 119.55, 0.58, -0.39]; }",
  "export function augmented_dickey_fuller_series() { return [-0.986, 0.758, -3.478, -2.883, -2.578, 4]; }",
  "export function rolling_mean_series() { return [1, 2, 3]; }",
  "export function lag_features_series(timestamps, values, maxLag) { return new Array((timestamps.length - maxLag) * maxLag).fill(1); }",
  "export function feature_selection_series(features, target, nFeatures, method) {",
  "  const scores = new Array(nFeatures).fill(0.5);",
  "  const ranking = Array.from({ length: nFeatures }, (_, i) => i);",
  "  return [...scores, ...ranking];",
  "}",
  "function flat(horizon, value) { return [...new Array(horizon).fill(value), 1, 2, 3]; }",
  "export function seasonal_naive_forecast_series(t, v, period, horizon) { return flat(horizon, 42); }",
  "export function simple_exponential_smoothing_forecast_series(t, v, horizon) { return flat(horizon, 80); }",
  "export function holt_forecast_options_series(t, v, horizon, damped, transform, lambda, scale, detrend, deseasonalise, period) { return flat(horizon, 70); }",
  "export function holt_winters_forecast_series(t, v, period, horizon, model) { return flat(horizon, 100); }",
  "export function ar_forecast_series(t, v, order, horizon) { return flat(horizon, 90); }",
]);

function makeStubPkgDir(wasmSource) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "demo-web-stub-"));
  for (const name of ["index.html", "demo.js", "air_passengers.csv"]) {
    copyFileSync(path.join(HERE, name), path.join(dir, name));
  }
  const cargoToml = readFileSync(path.join(REPO_ROOT, "Cargo.toml"), "utf8");
  const version = cargoToml.match(/^version = "([^"]+)"/m)[1];
  writeFileSync(path.join(dir, "time_series_wasm_v3.js"), wasmSource(version));
  writeFileSync(
    path.join(dir, "time_series_wasm_v3_bg.wasm"),
    new Uint8Array([0, 1, 2, 3]),
  );
  return dir;
}

function runStubHarness(scenario, wasmSource) {
  const pkgDir = makeStubPkgDir(wasmSource);
  try {
    runHarness(scenario, pkgDir);
  } finally {
    rmSync(pkgDir, { recursive: true, force: true });
  }
}

test("demo web glue shows a startup error for a too-short dataset (stub package)", () => {
  runStubHarness("short-dataset", STUB_MINIMAL);
});

test("demo web glue starts on DOMContentLoaded when still loading (stub package)", () => {
  runStubHarness("loading-short-dataset", STUB_MINIMAL);
});

test("demo web glue renders codeless unexpected-success rows (stub package)", () => {
  runStubHarness("stub-ready", STUB_READY);
});

test("demo web glue stringifies a non-Error WASM init failure (stub package)", () => {
  runStubHarness("stub-init-throw", STUB_INIT_THROW);
});
