// Offline-first service worker for the time-series WASM explorer.
//
// This file is a TEMPLATE, not shipped verbatim: site/scripts/pwa-plugin.mjs
// fills in the two placeholders below (a content-hash version and the
// relative precache URL list) at build time and emits the result as
// dist/sw.js. Keeping it a real JS file means `node --check` and the
// offline harness in site/scripts/pwa-harness.mjs exercise the exact
// logic that ships.
//
// Caching strategy:
//   * install: precache every build asset (hashed JS/CSS, index.html,
//     the WASM glue + binary, fixture datasets, icons, manifest) into a
//     cache named by the content-hash VERSION. A changed build therefore
//     gets a fresh cache instead of mixing old and new files.
//   * activate: delete every older cache of this app, then claim open
//     clients. The page asks the waiting worker to skipWaiting() after
//     the new version has installed, so an update never leaves a mix of
//     versions in one session.
//   * fetch: cache-first for the versioned assets (immutable by name),
//     network-first for navigations with the cached index.html as the
//     offline fallback. Non-precached same-origin GETs are cached at
//     runtime so a visited page keeps working offline too.
//
// All URLs are relative to the registration scope, which keeps the
// worker correct on a GitHub Pages project sub-path
// (https://owner.github.io/repo/) as well as at a domain root.
const CACHE_PREFIX = "time-series-wasm-pwa-";
const VERSION = "__PWA_VERSION__";
const CACHE_NAME = CACHE_PREFIX + VERSION;
const PRECACHE_URLS = __PWA_PRECACHE__;
const INDEX_URL = "./index.html";

const scope = self.registration.scope;
const scopePath = new URL(scope).pathname;
const resolve = (path) => new URL(path, scope).href;

self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      await cache.addAll(PRECACHE_URLS.map(resolve));
    })(),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((key) => key.startsWith(CACHE_PREFIX) && key !== CACHE_NAME)
          .map((key) => caches.delete(key)),
      );
      await self.clients.claim();
    })(),
  );
});

self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    self.skipWaiting();
  }
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") {
    return;
  }
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) {
    return;
  }
  if (request.mode === "navigate") {
    event.respondWith(
      (async () => {
        const cache = await caches.open(CACHE_NAME);
        // A navigation to an asset the build already precached (for example
        // the bundled api-reference.md) is served as itself, offline
        // included, and never replaces the app shell.
        const cached = await cache.match(request);
        if (cached) {
          return cached;
        }
        try {
          const response = await fetch(request);
          if (response.ok) {
            // Only the app shell may be stored under index.html: caching
            // every navigation response there would overwrite the shell with
            // whatever page was opened last and break the next offline load.
            const url = new URL(request.url);
            const isShell =
              url.pathname === scopePath ||
              url.pathname === `${scopePath}index.html`;
            await cache.put(
              isShell ? resolve(INDEX_URL) : request,
              response.clone(),
            );
          }
          return response;
        } catch {
          return (
            (await cache.match(resolve(INDEX_URL))) ||
            (await cache.match(resolve("./"))) ||
            Response.error()
          );
        }
      })(),
    );
    return;
  }
  event.respondWith(
    (async () => {
      // Look only in this version's cache: `caches.match` would also
      // search a newer, not-yet-activated version's cache.
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(request);
      if (cached) {
        return cached;
      }
      try {
        const response = await fetch(request);
        if (response.ok && response.type === "basic") {
          await cache.put(request, response.clone());
        }
        return response;
      } catch {
        return Response.error();
      }
    })(),
  );
});
