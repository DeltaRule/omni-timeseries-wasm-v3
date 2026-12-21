import { describe, expect, it, vi } from "vitest";

import {
  registerServiceWorker,
  serviceWorkerScope,
  serviceWorkerUrl,
  type PwaState,
} from "./register";

type Listener = () => void;

class FakeWorker {
  state = "installing";
  messages: unknown[] = [];
  private listeners = new Map<string, Listener[]>();

  postMessage(message: unknown) {
    this.messages.push(message);
  }

  addEventListener(type: string, listener: Listener) {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, listener: Listener) {
    this.listeners.set(
      type,
      (this.listeners.get(type) ?? []).filter((entry) => entry !== listener),
    );
  }

  listenerCount(type: string) {
    return (this.listeners.get(type) ?? []).length;
  }

  setState(state: string) {
    this.state = state;
    for (const listener of this.listeners.get("statechange") ?? []) {
      listener();
    }
  }
}

class FakeRegistration {
  installing: FakeWorker | null = null;
  waiting: FakeWorker | null = null;
  active: FakeWorker | null = null;
  scope = "https://owner.github.io/repo/";
  private listeners = new Map<string, Listener[]>();

  addEventListener(type: string, listener: Listener) {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, listener: Listener) {
    this.listeners.set(
      type,
      (this.listeners.get(type) ?? []).filter((entry) => entry !== listener),
    );
  }

  listenerCount(type: string) {
    return (this.listeners.get(type) ?? []).length;
  }

  emit(type: string) {
    for (const listener of this.listeners.get(type) ?? []) {
      listener();
    }
  }
}

class FakeContainer {
  controller: FakeWorker | null = null;
  registration = new FakeRegistration();
  register = vi.fn(async (_url: string, _options: { scope: string; updateViaCache: string }) => {
    return this.registration;
  });
  private listeners = new Map<string, Listener[]>();

  addEventListener(type: string, listener: Listener) {
    const list = this.listeners.get(type) ?? [];
    list.push(listener);
    this.listeners.set(type, list);
  }

  removeEventListener(type: string, listener: Listener) {
    this.listeners.set(
      type,
      (this.listeners.get(type) ?? []).filter((entry) => entry !== listener),
    );
  }

  emit(type: string) {
    for (const listener of this.listeners.get(type) ?? []) {
      listener();
    }
  }
}

const asContainer = (container: FakeContainer) =>
  container as unknown as ServiceWorkerContainer;

async function flush() {
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
}

describe("service worker URLs", () => {
  it("resolve relative to the page so GitHub Pages sub-paths work", () => {
    expect(serviceWorkerUrl("https://owner.github.io/repo/index.html")).toBe(
      "https://owner.github.io/repo/sw.js",
    );
    expect(serviceWorkerScope("https://owner.github.io/repo/index.html")).toBe(
      "https://owner.github.io/repo/",
    );
    expect(serviceWorkerUrl("https://example.com/")).toBe("https://example.com/sw.js");
    expect(serviceWorkerScope("https://example.com/deep/page.html")).toBe(
      "https://example.com/deep/",
    );
  });
});

describe("registerServiceWorker", () => {
  it("reports unsupported when no service-worker container exists", () => {
    const states: PwaState[] = [];
    registerServiceWorker({ container: null, onStatus: (state) => states.push(state) });
    expect(states).toEqual([{ status: "unsupported" }]);
  });

  it("registers ./sw.js with the sub-path scope and updateViaCache none", async () => {
    const container = new FakeContainer();
    const states: PwaState[] = [];
    registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://owner.github.io/repo/index.html",
      onStatus: (state) => states.push(state),
    });
    expect(states[0]).toEqual({ status: "registering" });
    await flush();
    expect(container.register).toHaveBeenCalledWith(
      "https://owner.github.io/repo/sw.js",
      { scope: "https://owner.github.io/repo/", updateViaCache: "none" },
    );
    expect(states.at(-1)).toEqual({
      status: "ready",
      detail: "https://owner.github.io/repo/",
    });
  });

  it("first install: ready without skipping waiting or reloading", async () => {
    const container = new FakeContainer();
    const worker = new FakeWorker();
    container.registration.installing = worker;
    const reload = vi.fn();
    registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://example.com/",
      reload,
    });
    await flush();
    worker.setState("installed");
    expect(worker.messages).toEqual([]);
    container.emit("controllerchange");
    expect(reload).not.toHaveBeenCalled();
  });

  it("update: skips waiting, then reloads exactly once on controllerchange", async () => {
    const container = new FakeContainer();
    container.controller = new FakeWorker();
    const worker = new FakeWorker();
    container.registration.installing = worker;
    const reload = vi.fn();
    const states: PwaState[] = [];
    registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://example.com/",
      reload,
      onStatus: (state) => states.push(state),
    });
    await flush();
    worker.setState("installed");
    expect(worker.messages).toEqual([{ type: "SKIP_WAITING" }]);
    expect(states.at(-1)).toEqual({ status: "update-ready" });
    container.emit("controllerchange");
    container.emit("controllerchange");
    expect(reload).toHaveBeenCalledTimes(1);
    expect(states.at(-1)).toEqual({ status: "updated" });
  });

  it("a worker already waiting at registration is asked to activate", async () => {
    const container = new FakeContainer();
    container.controller = new FakeWorker();
    const waiting = new FakeWorker();
    container.registration.waiting = waiting;
    registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://example.com/",
      reload: vi.fn(),
    });
    await flush();
    expect(waiting.messages).toEqual([{ type: "SKIP_WAITING" }]);
  });

  it("tracks a worker discovered through updatefound", async () => {
    const container = new FakeContainer();
    container.controller = new FakeWorker();
    registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://example.com/",
      reload: vi.fn(),
    });
    await flush();
    const worker = new FakeWorker();
    container.registration.installing = worker;
    container.registration.emit("updatefound");
    worker.setState("installed");
    expect(worker.messages).toEqual([{ type: "SKIP_WAITING" }]);
  });

  it("reports a registration failure", async () => {
    const container = new FakeContainer();
    container.register.mockRejectedValueOnce(new Error("insecure context"));
    const states: PwaState[] = [];
    registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://example.com/",
      onStatus: (state) => states.push(state),
    });
    await flush();
    expect(states.at(-1)).toEqual({ status: "error", detail: "insecure context" });
  });

  it("cleanup detaches the controllerchange listener", async () => {
    const container = new FakeContainer();
    container.controller = new FakeWorker();
    const reload = vi.fn();
    const cleanup = registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://example.com/",
      reload,
    });
    await flush();
    cleanup();
    container.emit("controllerchange");
    expect(reload).not.toHaveBeenCalled();
  });

  it("cleanup detaches the registration and worker listeners too", async () => {
    const container = new FakeContainer();
    container.controller = new FakeWorker();
    const worker = new FakeWorker();
    container.registration.installing = worker;
    const cleanup = registerServiceWorker({
      container: asContainer(container),
      documentUrl: "https://example.com/",
      reload: vi.fn(),
    });
    await flush();
    expect(worker.listenerCount("statechange")).toBe(1);
    expect(container.registration.listenerCount("updatefound")).toBe(1);

    // A worker discovered through updatefound is tracked as well.
    const discovered = new FakeWorker();
    container.registration.installing = discovered;
    container.registration.emit("updatefound");
    expect(discovered.listenerCount("statechange")).toBe(1);

    cleanup();
    expect(worker.listenerCount("statechange")).toBe(0);
    expect(discovered.listenerCount("statechange")).toBe(0);
    expect(container.registration.listenerCount("updatefound")).toBe(0);

    // Detached listeners really are inert.
    worker.setState("installed");
    expect(worker.messages).toEqual([]);
  });
});
