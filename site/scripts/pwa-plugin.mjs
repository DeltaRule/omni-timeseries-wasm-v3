// Vite plugin that emits the installable/offline PWA service worker.
//
// It runs at the end of the build (`writeBundle`, enforced post) and scans
// the FINAL output directory: every file the site ships is precached --
// the Vite bundle (hashed JS/CSS chunks, including the Web Worker chunks,
// plus index.html), the WASM glue + binary, fixture datasets, icons,
// manifest and licence files. Generating from the written directory
// (rather than the Rollup bundle in generateBundle, which does not yet
// contain index.html) keeps the precache list exactly equal to what is
// deployed.
//
// The cache version is a content hash of that whole set, so unchanged
// inputs keep the same cache name across builds (deterministic) and any
// changed byte produces a new one (clean update). URLs stay relative,
// which is what makes the worker correct on a GitHub Pages sub-path.
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

import {
  SERVICE_WORKER_FILE,
  listFilesRecursively,
  normalizePrecacheEntries,
  precacheVersion,
  renderServiceWorker,
  sha256Hex,
} from "./pwa-sw.mjs";

/** Precache entries `{url, hash}` for every file in a built directory. */
export function collectDistPrecacheEntries(outDir) {
  return listFilesRecursively(outDir)
    .filter((file) => file !== SERVICE_WORKER_FILE)
    .map((file) => ({
      url: file,
      hash: sha256Hex(readFileSync(path.join(outDir, file))),
    }));
}

/** Render the service worker for a precache set (URLs + content version). */
export function buildServiceWorker(entries) {
  const precache = normalizePrecacheEntries(entries);
  const version = precacheVersion(entries);
  return { version, precache, source: renderServiceWorker({ version, precache }) };
}

export function pwaPlugin() {
  let outDir;
  return {
    name: "site-pwa",
    apply: "build",
    enforce: "post",
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir);
    },
    writeBundle() {
      const { source } = buildServiceWorker(collectDistPrecacheEntries(outDir));
      writeFileSync(path.join(outDir, SERVICE_WORKER_FILE), source);
    },
  };
}

export default pwaPlugin;
