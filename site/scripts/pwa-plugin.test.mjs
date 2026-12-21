// Node-stdlib tests for the PWA Vite plugin helpers:
//   node --test site/scripts/pwa-plugin.test.mjs
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";

import {
  buildServiceWorker,
  collectDistPrecacheEntries,
  pwaPlugin,
} from "./pwa-plugin.mjs";
import { normalizePrecacheEntries, precacheVersion } from "./pwa-sw.mjs";

function fakeDist(t) {
  const root = mkdtempSync(path.join(tmpdir(), "pwa-dist-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const write = (relative, content) => {
    const file = path.join(root, relative);
    mkdirSync(path.dirname(file), { recursive: true });
    writeFileSync(file, content);
  };
  write("index.html", "<html>app</html>");
  write("assets/app-abc123.js", "console.log('app')");
  write("assets/app-abc123.css", "body{}");
  write("wasm/mod.wasm", "bytes");
  write("sw.js", "stale worker from a previous build");
  return { root, write };
}

test("collectDistPrecacheEntries covers the written output and skips sw.js", (t) => {
  const { root } = fakeDist(t);
  const urls = normalizePrecacheEntries(collectDistPrecacheEntries(root));
  assert.deepEqual(urls, [
    "assets/app-abc123.css",
    "assets/app-abc123.js",
    "index.html",
    "wasm/mod.wasm",
  ]);
});

test("buildServiceWorker is deterministic and changes with file content", () => {
  const first = buildServiceWorker([
    { url: "index.html", hash: "aaa" },
    { url: "assets/app.js", hash: "bbb" },
  ]);
  const second = buildServiceWorker([
    { url: "assets/app.js", hash: "bbb" },
    { url: "index.html", hash: "aaa" },
  ]);
  assert.equal(first.version, second.version);
  const changed = buildServiceWorker([
    { url: "index.html", hash: "aaa" },
    { url: "assets/app.js", hash: "ccc" },
  ]);
  assert.notEqual(first.version, changed.version);
  assert.equal(
    first.version,
    precacheVersion([
      { url: "index.html", hash: "aaa" },
      { url: "assets/app.js", hash: "bbb" },
    ]),
  );
  assert.match(first.source, /"index\.html"/);
});

test("pwaPlugin writes a versioned sw.js into the output directory", (t) => {
  const { root, write } = fakeDist(t);
  const plugin = pwaPlugin();
  plugin.configResolved({ root, build: { outDir: "." } });
  plugin.writeBundle();
  const source = readFileSync(path.join(root, "sw.js"), "utf8");
  assert.match(source, /const VERSION = "[0-9a-f]{16}"/);
  assert.match(source, /"index\.html"/);
  assert.match(source, /"wasm\/mod\.wasm"/);
  assert.doesNotMatch(source, /"sw\.js"/);

  // A changed file changes the version; an identical rebuild does not.
  write("wasm/mod.wasm", "other bytes");
  plugin.writeBundle();
  const changed = readFileSync(path.join(root, "sw.js"), "utf8");
  assert.notEqual(
    /const VERSION = "([0-9a-f]+)"/.exec(changed)?.[1],
    /const VERSION = "([0-9a-f]+)"/.exec(source)?.[1],
  );
});
