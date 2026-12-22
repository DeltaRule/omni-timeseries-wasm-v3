// Node-stdlib tests for the PWA service-worker template, its renderer and
// the offline harness (no browser, no npm install needed):
//   node --test site/scripts/pwa-sw.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";

import { createCacheStorage, createServiceWorkerHarness } from "./pwa-harness.mjs";
import {
  normalizePrecacheEntries,
  precacheVersion,
  renderServiceWorker,
  sha256Hex,
} from "./pwa-sw.mjs";

const SCOPE = "https://owner.github.io/repo/";

function entriesFor(files) {
  return Object.entries(files).map(([url, body]) => ({
    url,
    hash: sha256Hex(String(body)),
  }));
}

/** Render a worker for a virtual file set. */
function workerFor(files) {
  const entries = entriesFor(files);
  return renderServiceWorker({
    version: precacheVersion(entries),
    precache: normalizePrecacheEntries(entries),
  });
}

const BASE_FILES = {
  "index.html": "<html>v1</html>",
  "assets/app.js": "console.log('v1')",
  "wasm/mod.wasm": "wasm-bytes",
  "manifest.webmanifest": "{}",
};

test("normalizePrecacheEntries dedupes, sorts, drops sw.js and requires index.html", () => {
  assert.deepEqual(
    normalizePrecacheEntries([
      "./assets/b.js",
      "assets/a.js",
      "/assets/b.js",
      "sw.js",
      "index.html",
    ]),
    ["assets/a.js", "assets/b.js", "index.html"],
  );
  assert.throws(
    () => normalizePrecacheEntries(["assets/a.js"]),
    /must include index\.html/,
  );
});

test("precacheVersion is deterministic and changes with any file content", () => {
  const one = entriesFor(BASE_FILES);
  const two = entriesFor({ ...BASE_FILES });
  assert.equal(precacheVersion(one), precacheVersion(two));
  const changed = entriesFor({ ...BASE_FILES, "assets/app.js": "console.log('v2')" });
  assert.notEqual(precacheVersion(one), precacheVersion(changed));
  // A different ordering of the same entries is the same version.
  assert.equal(precacheVersion([...one].reverse()), precacheVersion(one));
});

test("renderServiceWorker fills both placeholders and rejects bad versions", () => {
  const source = workerFor(BASE_FILES);
  assert.ok(!source.includes("__PWA_"));
  assert.match(source, /const VERSION = "[0-9a-f]{16}"/);
  assert.match(source, /"index\.html"/);
  assert.throws(
    () => renderServiceWorker({ version: "not-a-hash", precache: ["index.html"] }),
    /invalid PWA version/,
  );
});

test("offline: precached assets and navigation fallback load with the network down", async () => {
  const harness = createServiceWorkerHarness({ source: workerFor(BASE_FILES), files: BASE_FILES });
  await harness.install();
  await harness.activate();
  assert.equal(harness.claimed, true);
  assert.equal(harness.caches.names().length, 1);

  harness.setOffline(true);
  const asset = await harness.fetch("assets/app.js");
  assert.equal(asset.ok, true);
  assert.equal(await asset.text(), "console.log('v1')");

  // Any in-scope route falls back to the cached index.html.
  const navigation = await harness.fetch("some/deep/route", { mode: "navigate" });
  assert.equal(navigation.ok, true);
  assert.equal(await navigation.text(), "<html>v1</html>");

  const missing = await harness.fetch("assets/missing.js");
  assert.equal(missing.type, "error");
});

test("offline: matching a cached asset twice returns fresh readable responses", async () => {
  const harness = createServiceWorkerHarness({ source: workerFor(BASE_FILES), files: BASE_FILES });
  await harness.install();
  await harness.activate();

  harness.setOffline(true);
  const first = await harness.fetch("assets/app.js");
  assert.equal(await first.text(), "console.log('v1')");
  // A real CacheStorage hands out a fresh Response per match; reading the
  // first body must not consume the stored entry ("body already used").
  const second = await harness.fetch("assets/app.js");
  assert.equal(await second.text(), "console.log('v1')");
});

test("offline: a runtime-cached asset survives after being fetched once", async () => {
  const files = { ...BASE_FILES, "runtime.json": '{"later":true}' };
  const precache = entriesFor(BASE_FILES);
  const harness = createServiceWorkerHarness({
    source: renderServiceWorker({
      version: precacheVersion(precache),
      precache: normalizePrecacheEntries(precache),
    }),
    files,
  });
  await harness.install();
  await harness.activate();
  const online = await harness.fetch("runtime.json");
  assert.equal(await online.text(), '{"later":true}');
  harness.setOffline(true);
  const offline = await harness.fetch("runtime.json");
  assert.equal(await offline.text(), '{"later":true}');
});

test("navigate: a precached non-shell asset is served offline and never replaces the app shell", async () => {
  const files = { ...BASE_FILES, "api-reference.md": "# API reference" };
  const harness = createServiceWorkerHarness({ source: workerFor(files), files });
  await harness.install();
  await harness.activate();

  // Online navigation to the bundled reference is served from the precache.
  const online = await harness.fetch("api-reference.md", { mode: "navigate" });
  assert.equal(await online.text(), "# API reference");

  harness.setOffline(true);
  // Offline the reference is still itself, not the app shell...
  const offline = await harness.fetch("api-reference.md", { mode: "navigate" });
  assert.equal(await offline.text(), "# API reference");
  // ...and opening it did not overwrite the cached shell: a route
  // navigation still renders the app.
  const app = await harness.fetch("some/deep/route", { mode: "navigate" });
  assert.equal(await app.text(), "<html>v1</html>");
});

test("navigate: an uncached page is stored under its own URL, not index.html", async () => {
  const files = { ...BASE_FILES, "guide.html": "<html>guide</html>" };
  // The worker precaches only BASE_FILES; guide.html is fetched at runtime.
  const harness = createServiceWorkerHarness({ source: workerFor(BASE_FILES), files });
  await harness.install();
  await harness.activate();

  const guide = await harness.fetch("guide.html", { mode: "navigate" });
  assert.equal(await guide.text(), "<html>guide</html>");

  harness.setOffline(true);
  // The app shell is intact...
  const app = await harness.fetch("some/deep/route", { mode: "navigate" });
  assert.equal(await app.text(), "<html>v1</html>");
  // ...and the visited page kept working under its own URL.
  const guideOffline = await harness.fetch("guide.html", { mode: "navigate" });
  assert.equal(await guideOffline.text(), "<html>guide</html>");
});

test("update: a new version installs beside the old cache and activate cleans it up", async () => {
  const caches = createCacheStorage(SCOPE);
  const v1Files = { ...BASE_FILES };
  const v1 = createServiceWorkerHarness({ source: workerFor(v1Files), files: v1Files, caches });
  await v1.install();
  await v1.activate();

  const v2Files = { ...BASE_FILES, "assets/app.js": "console.log('v2')" };
  const v2 = createServiceWorkerHarness({ source: workerFor(v2Files), files: v2Files, caches });
  await v2.install();
  // Both versioned caches exist until the new worker activates.
  assert.equal(caches.names().length, 2);

  v1.setOffline(true);
  assert.equal(await (await v1.fetch("assets/app.js")).text(), "console.log('v1')");

  await v2.activate();
  assert.equal(caches.names().length, 1);
  v2.setOffline(true);
  assert.equal(await (await v2.fetch("assets/app.js")).text(), "console.log('v2')");
});

test("message: SKIP_WAITING asks the waiting worker to activate immediately", () => {
  const harness = createServiceWorkerHarness({ source: workerFor(BASE_FILES), files: BASE_FILES });
  assert.equal(harness.skippedWaiting, false);
  harness.message({ type: "SKIP_WAITING" });
  assert.equal(harness.skippedWaiting, true);
  // Unrelated messages are ignored.
  harness.message({ type: "SOMETHING_ELSE" });
  assert.equal(harness.skippedWaiting, true);
});

test("fetch: cross-origin requests are left to the network stack", async () => {
  const harness = createServiceWorkerHarness({ source: workerFor(BASE_FILES), files: BASE_FILES });
  await harness.install();
  await harness.activate();
  assert.equal(await harness.fetch("https://cdn.example.com/lib.js"), null);
});
