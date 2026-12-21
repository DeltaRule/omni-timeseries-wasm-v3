// Post-build PWA/offline E2E check for the hostable directory:
//   node site/scripts/check-dist-pwa.mjs [site/dist]
//
// It verifies the BUILT site, not just the source: the service worker
// exists and precaches every shipped asset (including the WASM glue +
// binary and the fixture data), index.html only references precached
// files, the web manifest's icons exist, and the rendered worker really
// serves the app offline (install -> activate -> network down ->
// navigation + asset fetches all resolve from the cache). Run by
// site/build.sh after `vite build`, so a PWA regression fails the build
// (and the GitHub Pages deploy) instead of shipping a site that looks
// installable but is blank offline.
//
// Node >= 20 standard library only.
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { createServiceWorkerHarness } from "./pwa-harness.mjs";
import {
  INDEX_FILE,
  SERVICE_WORKER_FILE,
  listFilesRecursively,
} from "./pwa-sw.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const DEFAULT_DIST = path.resolve(HERE, "..", "dist");
export const PAGES_SCOPE = "https://owner.github.io/repo/";

/** VERSION and PRECACHE_URLS as embedded in the generated worker. */
export function parseServiceWorkerMetadata(source) {
  const version = /const VERSION = "([0-9a-f]+)"/.exec(source)?.[1];
  const precache = /const PRECACHE_URLS = (\[[\s\S]*?\]);/.exec(source)?.[1];
  if (version === undefined || precache === undefined) {
    throw new Error(
      "generated sw.js does not expose a hex VERSION and a PRECACHE_URLS array",
    );
  }
  const urls = JSON.parse(precache);
  if (!Array.isArray(urls) || urls.some((url) => typeof url !== "string")) {
    throw new Error("generated sw.js PRECACHE_URLS is not an array of strings");
  }
  return { version, precache: urls };
}

/** Local (non-URL, non-data) src/href references in index.html, scope-relative. */
export function localAssetReferences(indexHtml) {
  const refs = new Set();
  for (const match of indexHtml.matchAll(/(?:src|href)="([^"]+)"/g)) {
    const value = match[1];
    if (
      value.startsWith("data:") ||
      value.startsWith("#") ||
      value.startsWith("http://") ||
      value.startsWith("https://") ||
      value.startsWith("mailto:") ||
      value.startsWith("javascript:")
    ) {
      continue;
    }
    refs.add(value.replace(/^\.\//, "").replace(/^\//, ""));
  }
  return [...refs].sort();
}

/** Read the whole dist directory as scope-relative path -> bytes. */
export function readDistFiles(distDir) {
  const files = {};
  for (const relative of listFilesRecursively(distDir)) {
    files[relative] = readFileSync(path.join(distDir, relative));
  }
  return files;
}

/**
 * Check the built directory and exercise it offline. Returns a summary;
 * throws with a specific message on the first failed requirement.
 */
export async function checkDistPwa(distDir = DEFAULT_DIST) {
  if (!existsSync(distDir)) {
    throw new Error(`dist directory not found: ${distDir} (run the site build first)`);
  }
  const files = readDistFiles(distDir);
  for (const required of [INDEX_FILE, SERVICE_WORKER_FILE, "manifest.webmanifest"]) {
    if (!(required in files)) {
      throw new Error(`dist is missing ${required}`);
    }
  }
  const source = files[SERVICE_WORKER_FILE].toString("utf8");
  const { version, precache } = parseServiceWorkerMetadata(source);

  const missing = precache.filter((url) => !(url in files));
  if (missing.length > 0) {
    throw new Error(`sw.js precaches files that dist does not contain: ${missing.join(", ")}`);
  }
  // The app is fully client-side: every precached URL must be a relative
  // same-origin path (never a CDN or backend origin).
  const absolute = precache.filter(
    (url) => /^[a-z][a-z0-9+.-]*:/i.test(url) || url.startsWith("//"),
  );
  if (absolute.length > 0) {
    throw new Error(
      `sw.js precaches non-relative (external) URLs: ${absolute.join(", ")}`,
    );
  }

  const indexHtml = files[INDEX_FILE].toString("utf8");
  if (!indexHtml.includes("manifest.webmanifest")) {
    throw new Error("index.html does not link the web manifest");
  }
  const external = [...indexHtml.matchAll(/(?:src|href)="(https?:\/\/[^"]+)"/g)].map(
    (match) => match[1],
  );
  if (external.length > 0) {
    throw new Error(
      `index.html loads external runtime resources: ${external.join(", ")}`,
    );
  }

  const refs = localAssetReferences(indexHtml);
  const notPrecached = refs.filter((url) => !precache.includes(url));
  if (notPrecached.length > 0) {
    throw new Error(
      `index.html references assets the service worker does not precache: ${notPrecached.join(", ")}`,
    );
  }

  const manifest = JSON.parse(files["manifest.webmanifest"].toString("utf8"));
  for (const icon of manifest.icons ?? []) {
    const src = String(icon.src ?? "").replace(/^\.\//, "");
    if (src !== "" && !(src in files)) {
      throw new Error(`manifest icon is missing from dist: ${src}`);
    }
    if (src !== "" && !precache.includes(src)) {
      throw new Error(`manifest icon is not precached by sw.js: ${src}`);
    }
  }

  const harness = createServiceWorkerHarness({
    source,
    files,
    scope: PAGES_SCOPE,
  });
  await harness.install();
  await harness.activate();
  harness.setOffline(true);

  const checks = [];
  const navigation = await harness.fetch("./", { mode: "navigate" });
  if (!navigation || !navigation.ok) {
    throw new Error("offline navigation did not resolve from the cached index.html");
  }
  checks.push("navigation");
  // Every precached file must actually come back from the cache with
  // the network down, with the same byte length as on disk. That covers
  // the hashed JS/CSS chunks, the WASM glue + binary, the datasets,
  // icons, manifest and licence files in one pass.
  for (const target of precache) {
    if (target === INDEX_FILE) {
      continue; // exercised through the navigation fallback above
    }
    const response = await harness.fetch(target);
    if (!response || !response.ok) {
      throw new Error(`offline fetch failed for ${target}`);
    }
    const bytes = await response.arrayBuffer();
    const expected = files[target].byteLength;
    if (bytes.byteLength !== expected) {
      throw new Error(
        `offline fetch returned ${bytes.byteLength} bytes for ${target}, expected ${expected}`,
      );
    }
    checks.push(target);
  }

  return { version, precacheCount: precache.length, checks };
}

const isEntryPoint =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (isEntryPoint) {
  const dist = process.argv[2] ?? DEFAULT_DIST;
  checkDistPwa(dist)
    .then(({ version, precacheCount, checks }) => {
      console.log(
        `PWA offline check OK: version ${version}, ${precacheCount} precached file(s), ` +
          `served offline: ${checks.join(", ")}`,
      );
    })
    .catch((error) => {
      console.error(`PWA offline check failed: ${error instanceof Error ? error.message : String(error)}`);
      process.exitCode = 1;
    });
}
