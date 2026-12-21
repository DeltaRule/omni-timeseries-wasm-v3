// Offline harness for the generated service worker (site/dist/sw.js and
// the rendered template in tests): executes the real worker source in a
// Node `vm` sandbox with a minimal CacheStorage/Response/fetch
// implementation, so install -> activate -> offline fetch and the
// versioned update path can be exercised without a browser.
//
// Node >= 20 standard library only.
import vm from "node:vm";

const toKey = (input, scope) => {
  if (typeof input === "string") {
    return new URL(input, scope).href;
  }
  if (input && typeof input.url === "string") {
    return new URL(input.url, scope).href;
  }
  throw new TypeError(`unsupported cache key: ${String(input)}`);
};

class MemoryCache {
  constructor(name, storage, scope) {
    this.name = name;
    this.storage = storage;
    this.scope = scope;
    this.entries = new Map();
  }

  async addAll(urls) {
    for (const url of urls) {
      const response = await this.storage.fetchImpl(url);
      if (!response.ok) {
        throw new TypeError(`Cache.addAll: request failed for ${String(url)}`);
      }
      this.entries.set(toKey(url, this.scope), response);
    }
  }

  async put(request, response) {
    this.entries.set(toKey(request, this.scope), response);
  }

  async match(request) {
    // Like CacheStorage, every match returns a fresh Response: callers
    // may read its body without consuming the stored entry.
    return this.entries.get(toKey(request, this.scope))?.clone();
  }
}

/** Minimal CacheStorage; shared between harnesses to model SW updates. */
export function createCacheStorage(scope) {
  const caches = new Map();
  const storage = {
    scope,
    // The harness dispatching a handler points this at its own fetch.
    fetchImpl: async () => {
      throw new TypeError("no fetch implementation installed");
    },
    async open(name) {
      if (!caches.has(name)) {
        caches.set(name, new MemoryCache(name, storage, scope));
      }
      return caches.get(name);
    },
    async keys() {
      return [...caches.keys()];
    },
    async delete(name) {
      return caches.delete(name);
    },
    async match(request) {
      for (const cache of [...caches.values()].reverse()) {
        const found = await cache.match(request);
        if (found) {
          return found.clone();
        }
      }
      return undefined;
    },
    names() {
      return [...caches.keys()];
    },
  };
  return storage;
}

function fileKeyForUrl(url, scope) {
  const scopePath = new URL(scope).pathname;
  if (!url.pathname.startsWith(scopePath)) {
    return null;
  }
  const relative = decodeURIComponent(url.pathname.slice(scopePath.length));
  return relative === "" ? "index.html" : relative;
}

/**
 * Run one rendered service worker.
 *
 * `files` maps scope-relative paths ("index.html", "assets/app.js") to
 * either a response body (string/Uint8Array) or `{body, headers}`.
 * `caches` can be a storage from another harness (update scenarios).
 */
export function createServiceWorkerHarness({
  source,
  files = {},
  scope = "https://example.github.io/repo/",
  caches = createCacheStorage(scope),
  location = new URL("sw.js", scope),
} = {}) {
  const state = {
    files: new Map(Object.entries(files)),
    offline: false,
  };
  const listeners = new Map();
  let skippedWaiting = false;
  let claimed = false;

  const fetchImpl = async (input) => {
    if (state.offline) {
      throw new TypeError("Failed to fetch (offline harness)");
    }
    const url = new URL(typeof input === "string" ? input : input.url, scope);
    const key = fileKeyForUrl(url, scope);
    const entry = key === null ? undefined : state.files.get(key);
    if (entry === undefined) {
      return new Response("not found", { status: 404 });
    }
    const body = typeof entry === "string" || entry instanceof Uint8Array ? entry : entry.body;
    const headers =
      typeof entry === "string" || entry instanceof Uint8Array ? {} : entry.headers ?? {};
    const response = new Response(body, { status: 200, headers });
    // A real same-origin network response has type "basic"; the worker
    // only runtime-caches those. Node's constructed Response is
    // "default", so label it like the network would.
    Object.defineProperty(response, "type", { value: "basic" });
    return response;
  };

  const self = {
    registration: { scope },
    location,
    clients: {
      claim: async () => {
        claimed = true;
      },
    },
    skipWaiting: () => {
      skippedWaiting = true;
    },
    addEventListener(type, listener) {
      const list = listeners.get(type) ?? [];
      list.push(listener);
      listeners.set(type, list);
    },
  };

  const sandbox = {
    self,
    caches,
    fetch: fetchImpl,
    Response,
    Request,
    URL,
    console,
  };
  vm.runInNewContext(source, sandbox, { filename: "sw.js" });

  const dispatch = (type, event) => {
    for (const listener of listeners.get(type) ?? []) {
      listener(event);
    }
  };

  const lifecycleEvent = () => {
    const pending = [];
    return {
      pending,
      waitUntil(promise) {
        pending.push(Promise.resolve(promise));
      },
    };
  };

  return {
    scope,
    caches,
    async install() {
      caches.fetchImpl = fetchImpl;
      const event = lifecycleEvent();
      dispatch("install", event);
      await Promise.all(event.pending);
    },
    async activate() {
      caches.fetchImpl = fetchImpl;
      const event = lifecycleEvent();
      dispatch("activate", event);
      await Promise.all(event.pending);
    },
    /** Dispatch a fetch event; returns null when the worker did not handle it. */
    async fetch(path, { mode = "cors" } = {}) {
      caches.fetchImpl = fetchImpl;
      const url = new URL(path, scope).href;
      const request =
        mode === "navigate" ? { url, method: "GET", mode: "navigate" } : new Request(url, { method: "GET" });
      let responsePromise = null;
      dispatch("fetch", {
        request,
        respondWith(promise) {
          responsePromise = Promise.resolve(promise);
        },
        waitUntil() {},
      });
      return responsePromise === null ? null : await responsePromise;
    },
    message(data) {
      dispatch("message", { data });
    },
    setOffline(offline) {
      state.offline = offline;
    },
    setFile(file, content) {
      state.files.set(file, content);
    },
    get skippedWaiting() {
      return skippedWaiting;
    },
    get claimed() {
      return claimed;
    },
  };
}
