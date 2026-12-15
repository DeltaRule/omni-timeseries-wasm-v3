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
import { existsSync } from "node:fs";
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

function runHarness(scenario) {
  const missing = REQUIRED_PACKAGE_FILES.filter(
    (name) => !existsSync(path.join(PKG_DIR, name)),
  );
  assert.deepEqual(
    missing,
    [],
    `web package in ${PKG_DIR} is missing: ${missing.join(", ")}; ` +
      "build it first with ./demo/build.sh (or run " +
      "python3 verification/check_release_artefact.py, which builds a " +
      "scratch web package and runs this test against it)",
  );
  const result = spawnSync(
    process.execPath,
    [HARNESS, PKG_DIR, scenario],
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
