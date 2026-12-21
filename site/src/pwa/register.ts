// Service-worker registration + update lifecycle for the offline PWA.
//
// The worker itself is generated at build time (site/scripts/pwa-plugin.mjs
// from site/pwa/service-worker.js); this module only registers it with
// sub-path-safe URLs and coordinates updates:
//   * first load: register, let the worker install/activate (activate
//     calls clients.claim()), no reload;
//   * later load with a new version: the installed worker waits, we post
//     SKIP_WAITING, and reload exactly once on controllerchange so the
//     page never runs half old / half new assets.
//
// Everything is injected (container, document URL, reload, status sink)
// so it is unit-testable without a browser; registerServiceWorker is a
// no-op that reports "unsupported" where service workers cannot exist.
export type PwaStatus =
  | "unsupported"
  | "registering"
  | "ready"
  | "update-ready"
  | "updated"
  | "error";

export interface PwaState {
  status: PwaStatus;
  detail?: string;
}

export interface PwaRegistrationOptions {
  /** Defaults to navigator.serviceWorker when present. */
  container?: ServiceWorkerContainer | null;
  /** Defaults to document.baseURI; the manifest/worker resolve against it. */
  documentUrl?: string;
  /** Injected in tests; defaults to location.reload(). */
  reload?: () => void;
  /** Receives every lifecycle transition. */
  onStatus?: (state: PwaState) => void;
}

/**
 * The service worker URL for a page URL. Resolving `./sw.js` against the
 * document base keeps GitHub Pages project sub-paths working
 * (https://owner.github.io/repo/ -> .../repo/sw.js).
 */
export function serviceWorkerUrl(documentUrl: string): string {
  return new URL("./sw.js", documentUrl).href;
}

/** The registration scope: the directory the worker sits in. */
export function serviceWorkerScope(documentUrl: string): string {
  return new URL("./", documentUrl).href;
}

/**
 * Register the service worker and wire its update lifecycle.
 * Returns a cleanup function that detaches listeners; it does not
 * unregister the worker.
 */
export function registerServiceWorker(options: PwaRegistrationOptions = {}): () => void {
  const container =
    options.container ??
    (typeof navigator !== "undefined" ? (navigator.serviceWorker ?? null) : null);
  const documentUrl =
    options.documentUrl ??
    (typeof document !== "undefined" ? document.baseURI : undefined);
  const emit = options.onStatus ?? (() => {});
  const reload =
    options.reload ??
    (() => {
      if (typeof location !== "undefined") {
        location.reload();
      }
    });

  if (!container || !documentUrl) {
    emit({ status: "unsupported" });
    return () => {};
  }

  let disposed = false;
  let reloading = false;
  let updatePending = false;
  // Every listener added below is tracked so the cleanup function can
  // detach it (the container, the registration and each discovered worker).
  const detachListeners: (() => void)[] = [];
  const listen = (target: EventTarget, type: string, listener: EventListener) => {
    target.addEventListener(type, listener);
    detachListeners.push(() => target.removeEventListener(type, listener));
  };
  const report = (state: PwaState) => {
    if (!disposed) {
      emit(state);
    }
  };

  const onControllerChange = () => {
    if (disposed || !updatePending || reloading) {
      return;
    }
    reloading = true;
    report({ status: "updated" });
    reload();
  };
  listen(container, "controllerchange", onControllerChange);

  // Ask a waiting update to activate now. The reload happens once on
  // controllerchange, so a page never runs a mix of old JS with new
  // cached assets.
  const requestSkipWaiting = (worker: ServiceWorker) => {
    updatePending = true;
    report({ status: "update-ready" });
    worker.postMessage({ type: "SKIP_WAITING" });
  };

  const trackedWorkers = new WeakSet<object>();
  const trackInstalling = (worker: ServiceWorker | null) => {
    if (!worker || trackedWorkers.has(worker)) {
      return;
    }
    trackedWorkers.add(worker);
    listen(worker, "statechange", () => {
      if (worker.state !== "installed") {
        return;
      }
      if (container.controller !== null) {
        requestSkipWaiting(worker);
      } else {
        report({ status: "ready" });
      }
    });
  };

  report({ status: "registering" });
  void container
    .register(serviceWorkerUrl(documentUrl), {
      scope: serviceWorkerScope(documentUrl),
      updateViaCache: "none",
    })
    .then((registration) => {
      if (disposed) {
        return;
      }
      report({ status: "ready", detail: registration.scope });
      if (registration.waiting && container.controller !== null) {
        requestSkipWaiting(registration.waiting);
      }
      trackInstalling(registration.installing);
      listen(registration, "updatefound", () => {
        trackInstalling(registration.installing);
      });
    })
    .catch((error: unknown) => {
      report({
        status: "error",
        detail: error instanceof Error ? error.message : String(error),
      });
    });

  return () => {
    disposed = true;
    for (const detach of detachListeners.splice(0)) {
      detach();
    }
  };
}
