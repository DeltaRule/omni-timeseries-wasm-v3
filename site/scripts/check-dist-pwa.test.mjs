// Node-stdlib tests for the post-build PWA/offline checker:
//   node --test site/scripts/check-dist-pwa.test.mjs
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import { checkDistPwa } from "./check-dist-pwa.mjs";
import { renderServiceWorker, sha256Hex } from "./pwa-sw.mjs";

function writeFile(root, relative, content) {
  const file = path.join(root, relative);
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, content);
}

/** Build a tiny but complete dist directory with a generated sw.js. */
function fakeDist(t) {
  const root = mkdtempSync(path.join(tmpdir(), "dist-pwa-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const files = {
    "index.html":
      '<html><head><link rel="manifest" href="./manifest.webmanifest"></head><body><script type="module" src="./assets/app-abc.js"></script></body></html>',
    "assets/app-abc.js": "console.log('app')",
    "manifest.webmanifest": JSON.stringify({
      name: "Test",
      start_url: "./",
      icons: [{ src: "./icons/icon-192.png", sizes: "192x192", type: "image/png" }],
    }),
    "icons/icon-192.png": "png-bytes",
    "wasm/mod.js": "export default 1",
    "wasm/mod_bg.wasm": "wasm-bytes",
    "data/datasets.json": "[]",
  };
  for (const [relative, content] of Object.entries(files)) {
    writeFile(root, relative, content);
  }
  const entries = Object.entries(files).map(([url, body]) => ({
    url,
    hash: sha256Hex(body),
  }));
  const version = sha256Hex(entries.map((entry) => entry.url).join("\n")).slice(0, 16);
  writeFile(
    root,
    "sw.js",
    renderServiceWorker({
      version,
      precache: entries.map((entry) => entry.url),
    }),
  );
  return root;
}

test("a complete dist passes the offline check", async (t) => {
  const root = fakeDist(t);
  const result = await checkDistPwa(root);
  assert.match(result.version, /^[0-9a-f]{16}$/);
  assert.ok(result.precacheCount >= 7);
  assert.ok(result.checks.includes("navigation"));
  assert.ok(result.checks.some((entry) => entry.endsWith("app-abc.js")));
  assert.ok(result.checks.includes("wasm/mod_bg.wasm"));
});

test("fails when a precached file is missing from dist", async (t) => {
  const root = fakeDist(t);
  rmSync(path.join(root, "wasm", "mod_bg.wasm"));
  await assert.rejects(checkDistPwa(root), /precaches files that dist does not contain: wasm\/mod_bg\.wasm/);
});

test("fails when index.html references an asset the worker does not precache", async (t) => {
  const root = fakeDist(t);
  writeFile(
    root,
    "index.html",
    '<html><head><link rel="manifest" href="./manifest.webmanifest"></head><body><script type="module" src="./assets/extra.js"></script></body></html>',
  );
  await assert.rejects(checkDistPwa(root), /index\.html references assets the service worker does not precache: assets\/extra\.js/);
});

test("fails when index.html loads an external runtime resource", async (t) => {
  const root = fakeDist(t);
  writeFile(
    root,
    "index.html",
    '<html><head><link rel="manifest" href="./manifest.webmanifest"></head><body><script src="https://cdn.example.com/x.js"></script></body></html>',
  );
  await assert.rejects(checkDistPwa(root), /loads external runtime resources/);
});

test("fails when a manifest icon is missing", async (t) => {
  const root = fakeDist(t);
  rmSync(path.join(root, "icons", "icon-192.png"));
  await assert.rejects(checkDistPwa(root), /icon-192\.png/);
});
