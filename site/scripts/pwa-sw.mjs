// Build-time PWA helpers shared by the Vite plugin
// (site/scripts/pwa-plugin.mjs), the offline harness
// (site/scripts/pwa-harness.mjs) and their Node-stdlib tests.
//
// The service worker is a real JS template (site/pwa/service-worker.js)
// whose two placeholders are filled here: the precache URL list and a
// version derived from the CONTENT of every precached file. Two builds
// with identical files get the identical version (deterministic cache
// names); any changed byte gets a new one, so an update installs a
// fresh cache and activate deletes the old.
import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const CACHE_PREFIX = "time-series-wasm-pwa-";
export const SERVICE_WORKER_FILE = "sw.js";
export const INDEX_FILE = "index.html";
export const VERSION_PLACEHOLDER = "__PWA_VERSION__";
export const PRECACHE_PLACEHOLDER = "__PWA_PRECACHE__";

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const SERVICE_WORKER_TEMPLATE = path.resolve(
  HERE,
  "..",
  "pwa",
  "service-worker.js",
);

/** SHA-256 hex of a string or byte array. */
export function sha256Hex(content) {
  return createHash("sha256").update(content).digest("hex");
}

/** Normalise one precache entry to a scope-relative URL (no leading "./"). */
export function normalizePrecacheUrl(url) {
  let value = String(url).replaceAll("\\", "/").trim();
  while (value.startsWith("./")) {
    value = value.slice(2);
  }
  while (value.startsWith("/")) {
    value = value.slice(1);
  }
  return value;
}

/**
 * Deduplicate, scope-relativise and sort precache entries.
 *
 * Accepts strings or `{url, hash}` objects. `sw.js` is dropped (a service
 * worker must not precache itself), and `index.html` is required because
 * it is the offline navigation fallback.
 */
export function normalizePrecacheEntries(entries) {
  const byUrl = new Map();
  for (const entry of entries) {
    const rawUrl = typeof entry === "string" ? entry : entry.url;
    const url = normalizePrecacheUrl(rawUrl);
    if (url === "" || url === "." || url === SERVICE_WORKER_FILE) {
      continue;
    }
    if (!byUrl.has(url)) {
      byUrl.set(url, typeof entry === "string" ? null : entry.hash ?? null);
    }
  }
  if (!byUrl.has(INDEX_FILE)) {
    throw new Error(
      `the PWA precache must include ${INDEX_FILE} (the offline navigation fallback)`,
    );
  }
  return [...byUrl.keys()].sort();
}

/**
 * Deterministic cache version for a precache set: a content hash over
 * each entry's URL and file hash. Entries without a hash fall back to
 * hashing the URL itself, so the function stays total (the plugin always
 * supplies real content hashes).
 */
export function precacheVersion(entries) {
  const normalized = entries
    .map((entry) => {
      const url = normalizePrecacheUrl(typeof entry === "string" ? entry : entry.url);
      const hash =
        typeof entry === "string" ? sha256Hex(entry) : entry.hash ?? sha256Hex(entry.url);
      return { url, hash };
    })
    .filter((entry) => entry.url !== SERVICE_WORKER_FILE)
    .sort((a, b) => a.url.localeCompare(b.url));
  return sha256Hex(normalized.map((entry) => `${entry.url}\0${entry.hash}`).join("\n")).slice(
    0,
    16,
  );
}

/**
 * Fill the service-worker template. Throws when a placeholder is missing
 * from the template (a silently un-replaced placeholder would ship a
 * worker that never caches anything) or when the precache list is not
 * valid.
 */
export function renderServiceWorker({ version, precache, templatePath = SERVICE_WORKER_TEMPLATE }) {
  if (typeof version !== "string" || !/^[0-9a-f]{8,64}$/.test(version)) {
    throw new Error(
      `invalid PWA version "${String(version)}": expected a lowercase hex content hash`,
    );
  }
  const urls = normalizePrecacheEntries(precache);
  const template = readFileSync(templatePath, "utf8");
  for (const placeholder of [VERSION_PLACEHOLDER, PRECACHE_PLACEHOLDER]) {
    if (!template.includes(placeholder)) {
      throw new Error(
        `service-worker template ${templatePath} does not contain ${placeholder}`,
      );
    }
  }
  const rendered = template
    .replaceAll(VERSION_PLACEHOLDER, version)
    .replaceAll(PRECACHE_PLACEHOLDER, JSON.stringify(urls, null, 2));
  if (rendered.includes(VERSION_PLACEHOLDER) || rendered.includes(PRECACHE_PLACEHOLDER)) {
    throw new Error("service-worker template still contains an unreplaced placeholder");
  }
  return rendered;
}

/** Every regular file under `dir`, as sorted forward-slash relative paths. */
export function listFilesRecursively(dir, skip = () => false) {
  const files = [];
  const walk = (current, prefix) => {
    const entries = readdirSync(current, { withFileTypes: true }).sort((a, b) =>
      a.name.localeCompare(b.name),
    );
    for (const entry of entries) {
      const relative = prefix === "" ? entry.name : `${prefix}/${entry.name}`;
      if (skip(relative, entry)) {
        continue;
      }
      if (entry.isDirectory()) {
        walk(path.join(current, entry.name), relative);
      } else if (entry.isFile()) {
        files.push(relative);
      }
    }
  };
  walk(dir, "");
  return files;
}
