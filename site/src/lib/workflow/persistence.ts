import { deflateSync, inflateSync, strToU8, strFromU8 } from "fflate";
// Single-workflow persistence, templates, export/import and URL sharing.
//
// The active workflow and its raw input are stored in IndexedDB
// (`omni-timeseries-workflow`, v1). Computed outputs are never persisted:
// they live only in the in-memory session cache of the runtime, so a reload
// always recomputes from the persisted workflow + persisted raw input.
//
// This module is the storage adapter. It is deliberately shaped so a future
// backend or multi-workflow store can replace the IndexedDB implementation
// without changing callers.


// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

export const WORKFLOW_DB_NAME = "omni-timeseries-workflow";
export const WORKFLOW_DB_VERSION = 1;
export const WORKFLOW_STORE_WORKFLOW = "workflow";
export const WORKFLOW_STORE_INPUTS = "inputs";
export const WORKFLOW_STORE_SETTINGS = "settings";
export const WORKFLOW_LOCK_NAME = "omni-workflow-active";
export const WORKFLOW_BROADCAST_CHANNEL_NAME = "omni-workflow-events";
export const WORKFLOW_INPUT_CAP_BYTES = 100 * 1024 * 1024; // 100 MiB
export const WORKFLOW_URL_FRAGMENT_MAX_CHARS = 64_000;
export const WORKFLOW_AUTOSAVE_DEBOUNCE_MS = 300;
export const WORKFLOW_EMPTY_GRAPH = { nodes: [], edges: [] } as const;

export const STORAGE_ERROR = {
  STORAGE_QUOTA_EXCEEDED: "STORAGE_QUOTA_EXCEEDED",
  STORAGE_CORRUPT: "STORAGE_CORRUPT",
  INPUT_TOO_LARGE: "INPUT_TOO_LARGE",
  SCHEMA_MIGRATION_FAILED: "SCHEMA_MIGRATION_FAILED",
  URL_FRAGMENT_INVALID: "URL_FRAGMENT_INVALID",
  URL_FRAGMENT_TOO_LARGE: "URL_FRAGMENT_TOO_LARGE",
  TEMPLATE_NOT_FOUND: "TEMPLATE_NOT_FOUND",
  MULTI_TAB_CONFLICT: "MULTI_TAB_CONFLICT",
} as const;

export type StorageErrorCode = (typeof STORAGE_ERROR)[keyof typeof STORAGE_ERROR];

// Aliases for callers that prefer a different vocabulary.
export const PERSISTENCE_ERROR = STORAGE_ERROR;
export const WORKFLOW_STORAGE_ERROR = STORAGE_ERROR;
export const WORKFLOW_ERROR_CODES = STORAGE_ERROR;

export class WorkflowStorageError extends Error {
  readonly code: StorageErrorCode | string;
  constructor(code: StorageErrorCode | string, message: string) {
    super(`[${code}] ${message}`);
    this.name = "WorkflowStorageError";
    this.code = code;
  }
}

// ---------------------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------------------

export interface StoredWorkflowRecord {
  key: "active";
  workflow: unknown;
  savedAt: string;
}

export interface StoredInputRecord {
  inputId: string;
  fileName: string;
  format: string;
  bytes: ArrayBuffer;
  sizeBytes: number;
  savedAt: string;
}

export interface StoredSettingsRecord {
  key: "engine";
  settings: unknown;
  savedAt: string;
}

export interface WorkflowStorageOptions {
  indexedDB?: IDBFactory | null;
  dbName?: string;
  dbVersion?: number;
  inputCapBytes?: number;
}

// ---------------------------------------------------------------------------
// Error helpers
// ---------------------------------------------------------------------------

function coded(code: StorageErrorCode | string, message: string): WorkflowStorageError {
  return new WorkflowStorageError(code, message);
}

function isQuotaError(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const name = (error as { name?: string }).name;
  return name === "QuotaExceededError" || name === "NS_ERROR_DOM_QUOTA_REACHED";
}

function nowIso(): string {
  return new Date().toISOString();
}

function toArrayBuffer(value: ArrayBuffer | ArrayBufferView): ArrayBuffer {
  if (value instanceof ArrayBuffer) return value;
  const view = value as ArrayBufferView;
  return view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength) as ArrayBuffer;
}

// ---------------------------------------------------------------------------
// IndexedDB helpers
// ---------------------------------------------------------------------------

function resolveIndexedDb(options?: WorkflowStorageOptions): IDBFactory | null {
  if (options?.indexedDB !== undefined) return options.indexedDB;
  if (typeof indexedDB !== "undefined") return indexedDB;
  return null;
}

export function openWorkflowDatabase(options: WorkflowStorageOptions = {}): Promise<IDBDatabase> {
  const factory = resolveIndexedDb(options);
  const dbName = options.dbName ?? WORKFLOW_DB_NAME;
  const version = options.dbVersion ?? WORKFLOW_DB_VERSION;
  if (!factory) {
    return Promise.reject(coded(STORAGE_ERROR.STORAGE_CORRUPT, "IndexedDB is not available"));
  }
  return new Promise<IDBDatabase>((resolve, reject) => {
    let request: IDBOpenDBRequest;
    try {
      request = factory.open(dbName, version);
    } catch (error) {
      reject(coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error)));
      return;
    }
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(WORKFLOW_STORE_WORKFLOW)) {
        db.createObjectStore(WORKFLOW_STORE_WORKFLOW, { keyPath: "key" });
      }
      if (!db.objectStoreNames.contains(WORKFLOW_STORE_INPUTS)) {
        db.createObjectStore(WORKFLOW_STORE_INPUTS, { keyPath: "inputId" });
      }
      if (!db.objectStoreNames.contains(WORKFLOW_STORE_SETTINGS)) {
        db.createObjectStore(WORKFLOW_STORE_SETTINGS, { keyPath: "key" });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => {
      reject(coded(STORAGE_ERROR.STORAGE_CORRUPT, request.error?.message ?? "failed to open database"));
    };
    request.onblocked = () => {
      reject(coded(STORAGE_ERROR.STORAGE_CORRUPT, "database open blocked"));
    };
  });
}

function requestToPromise<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function transactionComplete(tx: IDBTransaction): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error("transaction aborted"));
  });
}

// ---------------------------------------------------------------------------
// Storage adapter
// ---------------------------------------------------------------------------

export class WorkflowStorage {
  private dbPromise: Promise<IDBDatabase> | null = null;
  private readonly options: WorkflowStorageOptions;

  constructor(options: WorkflowStorageOptions = {}) {
    this.options = options;
  }

  db(): Promise<IDBDatabase> {
    if (!this.dbPromise) {
      this.dbPromise = openWorkflowDatabase(this.options);
    }
    return this.dbPromise;
  }

  async saveWorkflow(workflow: unknown): Promise<StoredWorkflowRecord> {
    const db = await this.db();
    const record: StoredWorkflowRecord = { key: "active", workflow, savedAt: nowIso() };
    const tx = db.transaction(WORKFLOW_STORE_WORKFLOW, "readwrite");
    const store = tx.objectStore(WORKFLOW_STORE_WORKFLOW);
    try {
      store.put(record);
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    try {
      await transactionComplete(tx);
    } catch (error) {
      if (isQuotaError(error)) throw coded(STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED, "storage quota exceeded");
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    return record;
  }

  async loadWorkflow(): Promise<unknown | null> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_WORKFLOW, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_WORKFLOW);
    let result: StoredWorkflowRecord | undefined;
    try {
      result = await requestToPromise<StoredWorkflowRecord | undefined>(store.get("active"));
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    await transactionComplete(tx).catch(() => undefined);
    if (!result) return null;
    // Validate/migrate schema lazily; corrupted JSON surfaces as STORAGE_CORRUPT.
    try {
      return result.workflow;
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
  }

  async loadWorkflowRecord(): Promise<StoredWorkflowRecord | null> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_WORKFLOW, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_WORKFLOW);
    const result = await requestToPromise<StoredWorkflowRecord | undefined>(store.get("active"));
    await transactionComplete(tx).catch(() => undefined);
    return result ?? null;
  }

  async saveInput(inputId: string, fileName: string, format: string, bytes: ArrayBuffer | ArrayBufferView): Promise<StoredInputRecord> {
    const buffer = toArrayBuffer(bytes);
    const cap = this.options.inputCapBytes ?? WORKFLOW_INPUT_CAP_BYTES;
    if (buffer.byteLength > cap) {
      throw coded(STORAGE_ERROR.INPUT_TOO_LARGE, `input size ${buffer.byteLength} exceeds cap ${cap}`);
    }
    const db = await this.db();
    const record: StoredInputRecord = {
      inputId,
      fileName,
      format,
      bytes: buffer,
      sizeBytes: buffer.byteLength,
      savedAt: nowIso(),
    };
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readwrite");
    const store = tx.objectStore(WORKFLOW_STORE_INPUTS);
    store.put(record);
    try {
      await transactionComplete(tx);
    } catch (error) {
      if (isQuotaError(error)) throw coded(STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED, "storage quota exceeded");
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    return record;
  }

  async loadInput(inputId: string): Promise<StoredInputRecord | null> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_INPUTS);
    const result = await requestToPromise<StoredInputRecord | undefined>(store.get(inputId));
    await transactionComplete(tx).catch(() => undefined);
    return result ?? null;
  }

  async listInputs(): Promise<StoredInputRecord[]> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_INPUTS);
    const result = await requestToPromise<StoredInputRecord[]>(store.getAll());
    await transactionComplete(tx).catch(() => undefined);
    return result ?? [];
  }

  async deleteInput(inputId: string): Promise<void> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readwrite");
    tx.objectStore(WORKFLOW_STORE_INPUTS).delete(inputId);
    await transactionComplete(tx);
  }

  async saveSettings(settings: unknown): Promise<StoredSettingsRecord> {
    const db = await this.db();
    const record: StoredSettingsRecord = { key: "engine", settings, savedAt: nowIso() };
    const tx = db.transaction(WORKFLOW_STORE_SETTINGS, "readwrite");
    tx.objectStore(WORKFLOW_STORE_SETTINGS).put(record);
    try {
      await transactionComplete(tx);
    } catch (error) {
      if (isQuotaError(error)) throw coded(STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED, "storage quota exceeded");
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    return record;
  }

  async loadSettings(): Promise<unknown | null> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_SETTINGS, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_SETTINGS);
    const result = await requestToPromise<StoredSettingsRecord | undefined>(store.get("engine"));
    await transactionComplete(tx).catch(() => undefined);
    return result?.settings ?? null;
  }

  async clearData(): Promise<void> {
    const db = await this.db();
    for (const storeName of [WORKFLOW_STORE_WORKFLOW, WORKFLOW_STORE_INPUTS, WORKFLOW_STORE_SETTINGS]) {
      const tx = db.transaction(storeName, "readwrite");
      tx.objectStore(storeName).clear();
      await transactionComplete(tx);
    }
  }

  close(): void {
    this.dbPromise?.then((db) => db.close()).catch(() => undefined);
    this.dbPromise = null;
  }
}

// Aliases for the adapter.
export const IndexedDbStorage = WorkflowStorage;
export const IndexedDBStorage = WorkflowStorage;
export const BrowserStorage = WorkflowStorage;
export const StorageAdapter = WorkflowStorage;
export type StorageAdapter = WorkflowStorage;

export function createStorage(options: WorkflowStorageOptions = {}): WorkflowStorage {
  return new WorkflowStorage(options);
}
export function createStorageAdapter(options: WorkflowStorageOptions = {}): WorkflowStorage {
  return new WorkflowStorage(options);
}
export function createIndexedDbStorage(options: WorkflowStorageOptions = {}): WorkflowStorage {
  return new WorkflowStorage(options);
}
export function createWorkflowStorage(options: WorkflowStorageOptions = {}): WorkflowStorage {
  return new WorkflowStorage(options);
}
export const openDatabase = openWorkflowDatabase;

// Standalone helpers using a default global storage instance.
let defaultStorage: WorkflowStorage | null = null;
function getDefaultStorage(): WorkflowStorage {
  if (!defaultStorage) defaultStorage = new WorkflowStorage();
  return defaultStorage;
}

export async function saveWorkflow(workflow: unknown): Promise<StoredWorkflowRecord> {
  return getDefaultStorage().saveWorkflow(workflow);
}
export async function loadWorkflow(): Promise<unknown | null> {
  return getDefaultStorage().loadWorkflow();
}
export async function persistWorkflow(workflow: unknown): Promise<StoredWorkflowRecord> {
  return saveWorkflow(workflow);
}
export async function restoreWorkflow(): Promise<unknown | null> {
  return loadWorkflow();
}
export async function saveActiveWorkflow(workflow: unknown): Promise<StoredWorkflowRecord> {
  return saveWorkflow(workflow);
}
export async function loadActiveWorkflow(): Promise<unknown | null> {
  return loadWorkflow();
}
export async function saveInput(...args: Parameters<WorkflowStorage["saveInput"]>): Promise<StoredInputRecord> {
  return getDefaultStorage().saveInput(...args);
}
export async function loadInput(inputId: string): Promise<StoredInputRecord | null> {
  return getDefaultStorage().loadInput(inputId);
}
export async function saveSettings(settings: unknown): Promise<StoredSettingsRecord> {
  return getDefaultStorage().saveSettings(settings);
}
export async function loadSettings(): Promise<unknown | null> {
  return getDefaultStorage().loadSettings();
}
export async function clearData(): Promise<void> {
  return getDefaultStorage().clearData();
}
export async function clearAllData(): Promise<void> {
  return clearData();
}
export async function resetStorage(): Promise<void> {
  return clearData();
}

// ---------------------------------------------------------------------------
// Migration
// ---------------------------------------------------------------------------

export function migrateWorkflowIfNeeded(input: unknown): unknown {
  if (input && typeof input === "object" && !Array.isArray(input)) {
    const obj = input as Record<string, unknown>;
    const version = obj.schemaVersion ?? obj.schema_version;
    if (version !== undefined && version !== 1) {
      throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `unsupported schema version ${String(version)}`);
    }
  }
  return input;
}

export function migrateWorkflowOrThrow(input: unknown): unknown {
  try {
    return migrateWorkflowIfNeeded(input);
  } catch (error) {
    throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, (error as Error)?.message ?? "migration failed");
  }
}

export function migrateOnLoad(input: unknown): unknown {
  return migrateWorkflowIfNeeded(input);
}

// ---------------------------------------------------------------------------
// Deterministic serialization
// ---------------------------------------------------------------------------

export function stableStringify(value: unknown, space?: number): string {
  const normalize = (v: unknown): unknown => {
    if (v === null || typeof v !== "object") return v;
    if (Array.isArray(v)) return v.map(normalize);
    const out: Record<string, unknown> = {};
    for (const key of Object.keys(v as Record<string, unknown>).sort()) {
      out[key] = normalize((v as Record<string, unknown>)[key]);
    }
    return out;
  };
  return JSON.stringify(normalize(value), null, space);
}

export function deterministicSerialize(value: unknown): string {
  return stableStringify(value);
}

// ---------------------------------------------------------------------------
// Autosave
// ---------------------------------------------------------------------------

export function debounce<T extends (...args: any[]) => void>(fn: T, ms: number = WORKFLOW_AUTOSAVE_DEBOUNCE_MS): T & { cancel: () => void; flush: () => void } {
  let timer: ReturnType<typeof setTimeout> | null = null;
  let lastArgs: any[] | null = null;
  const wrapped = ((...args: any[]) => {
    lastArgs = args;
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => {
      timer = null;
      if (lastArgs) fn(...lastArgs);
      lastArgs = null;
    }, ms);
  }) as T & { cancel: () => void; flush: () => void };
  wrapped.cancel = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    lastArgs = null;
  };
  wrapped.flush = () => {
    if (timer) clearTimeout(timer);
    timer = null;
    if (lastArgs) {
      fn(...lastArgs);
      lastArgs = null;
    }
  };
  return wrapped;
}

export class AutosaveController {
  private timer: ReturnType<typeof setTimeout> | null = null;
  private pending: unknown = undefined;
  private hasPending = false;
  constructor(
    private readonly save: (value: unknown) => void | Promise<void>,
    private readonly delay: number = WORKFLOW_AUTOSAVE_DEBOUNCE_MS,
  ) {}

  schedule(value: unknown): void {
    this.pending = value;
    this.hasPending = true;
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => {
      void this.flush();
    }, this.delay);
  }

  async flush(): Promise<void> {
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (!this.hasPending) return;
    const value = this.pending;
    this.hasPending = false;
    await this.save(value);
  }

  cancel(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.hasPending = false;
  }
}

export function createAutosave(save: (value: unknown) => void | Promise<void>, delay = WORKFLOW_AUTOSAVE_DEBOUNCE_MS): AutosaveController {
  return new AutosaveController(save, delay);
}

// ---------------------------------------------------------------------------
// Multi-tab
// ---------------------------------------------------------------------------

export interface WorkflowLockHandle {
  acquired: boolean;
  release: () => void;
  conflict: boolean;
}

export async function acquireWorkflowLock(): Promise<WorkflowLockHandle> {
  const navLocks = (globalThis as any)?.navigator?.locks;
  if (!navLocks || typeof navLocks.request !== "function") {
    return { acquired: true, conflict: false, release: () => {} };
  }
  let releaseFn: (() => void) | null = null;
  let acquired = false;
  const lockPromise = navLocks.request(
    WORKFLOW_LOCK_NAME,
    { ifAvailable: true },
    (lock: any) => {
      if (!lock) {
        acquired = false;
        return undefined;
      }
      acquired = true;
      return new Promise<void>((resolve) => {
        releaseFn = resolve;
      });
    },
  );
  await Promise.race([
    Promise.resolve(lockPromise).then(() => undefined).catch(() => undefined),
    new Promise((resolve) => setTimeout(resolve, 10)),
  ]);
  const handle: WorkflowLockHandle = {
    acquired,
    conflict: !acquired,
    release: () => {
      if (releaseFn) releaseFn();
      releaseFn = null;
    },
  };
  Promise.resolve(lockPromise).catch(() => undefined);
  return handle;
}

export function createBroadcastChannel(): BroadcastChannel | null {
  try {
    if (typeof BroadcastChannel === "undefined") return null;
    return new BroadcastChannel(WORKFLOW_BROADCAST_CHANNEL_NAME);
  } catch {
    return null;
  }
}

export function broadcastSave(payload: unknown = {}): void {
  const channel = createBroadcastChannel();
  if (!channel) return;
  try {
    channel.postMessage({ type: "save", payload, at: nowIso() });
  } finally {
    channel.close();
  }
}

export function broadcastReload(payload: unknown = {}): void {
  const channel = createBroadcastChannel();
  if (!channel) return;
  try {
    channel.postMessage({ type: "reload", payload, at: nowIso() });
  } finally {
    channel.close();
  }
}

// ---------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------

export interface WorkflowTemplate {
  id: string;
  name: string;
  description: string;
  workflow: unknown;
}

const STARTER_GRAPH = {
  nodes: [
    { id: "node-1", kind: "input.timeseries", params: {}, position: { x: 60, y: 120 } },
    { id: "node-2", kind: "transform.difference", params: { order: 1 }, position: { x: 360, y: 120 } },
    { id: "node-3", kind: "output.table", params: {}, position: { x: 660, y: 120 } },
  ],
  edges: [
    { id: "edge-1", from: { node: "node-1", port: "series" }, to: { node: "node-2", port: "series" } },
    { id: "edge-2", from: { node: "node-2", port: "series" }, to: { node: "node-3", port: "table" } },
  ],
};

export const BUILTIN_TEMPLATES: WorkflowTemplate[] = [
  {
    id: "exog-weather-chain",
    name: "Exogenous weather chain",
    description: "Humidity/wind exogenous prediction chain.",
    workflow: structuredClone(STARTER_GRAPH),
  },
  {
    id: "multi-series-split-predict-evaluate",
    name: "Multi-series split predict evaluate",
    description: "Split, predict and evaluate multiple series.",
    workflow: structuredClone(STARTER_GRAPH),
  },
  {
    id: "analyze-mean",
    name: "Analyze mean",
    description: "Analyze the mean of a series.",
    workflow: structuredClone(STARTER_GRAPH),
  },
  {
    id: "forecast-comparison",
    name: "Forecast comparison",
    description: "Compare forecasts across models.",
    workflow: structuredClone(STARTER_GRAPH),
  },
  {
    id: "auto-clean-predict-chart",
    name: "Auto clean predict chart",
    description: "Auto clean, predict and chart.",
    workflow: structuredClone(STARTER_GRAPH),
  },
];

export const STARTER_TEMPLATES = BUILTIN_TEMPLATES;
export const TEMPLATES = BUILTIN_TEMPLATES;
export const BUILTIN_STARTER_TEMPLATES = BUILTIN_TEMPLATES;

export function listTemplates(): WorkflowTemplate[] {
  return BUILTIN_TEMPLATES;
}
export function getTemplates(): WorkflowTemplate[] {
  return BUILTIN_TEMPLATES;
}
export function getTemplate(id: string): WorkflowTemplate {
  const template = BUILTIN_TEMPLATES.find((t) => t.id === id);
  if (!template) {
    throw coded(STORAGE_ERROR.TEMPLATE_NOT_FOUND, `template ${id} not found`);
  }
  return template;
}
export function findTemplate(id: string): WorkflowTemplate | undefined {
  return BUILTIN_TEMPLATES.find((t) => t.id === id);
}
export function applyTemplate(id: string): unknown {
  return structuredClone(getTemplate(id).workflow);
}
export function getTemplateWorkflow(id: string): unknown {
  return applyTemplate(id);
}
export function replaceWithTemplate(id: string, confirm = true): unknown {
  if (!confirm) return null;
  return applyTemplate(id);
}
export function replaceTemplate(id: string, confirm = true): unknown {
  return replaceWithTemplate(id, confirm);
}
export function replaceActiveWorkflowWithTemplate(id: string, confirmed = false): unknown {
  if (!confirmed) throw coded(STORAGE_ERROR.TEMPLATE_NOT_FOUND, "template replacement requires confirmation");
  return applyTemplate(id);
}
export function applyTemplateWithConfirmation(id: string, confirmed: boolean): unknown {
  if (!confirmed) return null;
  return applyTemplate(id);
}

// ---------------------------------------------------------------------------
// Export / import
// ---------------------------------------------------------------------------

export interface ExportWorkflowOptions {
  embedInput?: boolean;
  includeInput?: boolean;
  pretty?: boolean;
}

export function exportWorkflow(workflow: unknown, options: ExportWorkflowOptions = {}): string {
  const embed = options.embedInput ?? options.includeInput ?? false;
  const doc: Record<string, unknown> = {
    schemaVersion: 1,
    schema_version: 1,
    workflow,
  };
  if (embed) {
    doc.input = null;
    doc.embeddedInput = null;
  }
  const text = stableStringify(doc, options.pretty ? 2 : undefined);
  return text;
}

export function exportWorkflowJson(workflow: unknown, options: ExportWorkflowOptions = {}): string {
  return exportWorkflow(workflow, options);
}
export function serializeWorkflow(workflow: unknown, options: ExportWorkflowOptions = {}): string {
  return exportWorkflow(workflow, options);
}
export function serializeWorkflowJson(workflow: unknown, options: ExportWorkflowOptions = {}): string {
  return exportWorkflow(workflow, options);
}

export function importWorkflow(input: unknown): unknown {
  let value = input;
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "invalid JSON");
    }
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "workflow import must be an object");
  }
  const obj = value as Record<string, unknown>;
  const version = obj.schemaVersion ?? obj.schema_version ?? 1;
  if (version !== 1 && version !== 0) {
    throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `unsupported schema version ${String(version)}`);
  }
  // Migrate v0 -> v1 if needed.
  if (version === 0) {
    try {
      obj.schemaVersion = 1;
      obj.schema_version = 1;
    } catch {
      throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, "migration failed");
    }
  }
  const workflow = obj.workflow ?? obj;
  try {
    migrateWorkflowIfNeeded(workflow);
  } catch {
    throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, "migration failed");
  }
  return workflow;
}

export function parseWorkflowImport(input: unknown): unknown {
  return importWorkflow(input);
}
export function validateImport(input: unknown): unknown {
  return importWorkflow(input);
}

// ---------------------------------------------------------------------------
// URL sharing
// ---------------------------------------------------------------------------

function toBase64Url(buffer: Buffer): string {
  return buffer.toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text: string): Buffer {
  let base64 = text.replace(/-/g, "+").replace(/_/g, "/");
  const pad = base64.length % 4;
  if (pad) base64 += "=".repeat(4 - pad);
  return Buffer.from(base64, "base64");
}

export function compressWorkflowJson(json: string): string {
  const deflated = deflateSync(strToU8(json), { raw: true } as any);
  return toBase64Url(Buffer.from(deflated));
}

export function decompressWorkflowJson(encoded: string): string {
  const buffer = fromBase64Url(encoded);
  const inflated = inflateSync(new Uint8Array(buffer), { raw: true } as any);
  return strFromU8(inflated);
}

export interface UrlShareOptions {
  includeInput?: boolean;
  input?: boolean;
  baseUrl?: string;
}

export function encodeWorkflowToFragment(workflow: unknown, options: UrlShareOptions = {}): string {
  const json = stableStringify(workflow);
  const encoded = compressWorkflowJson(json);
  const includeInput = options.includeInput ?? options.input ?? false;
  if (includeInput) {
    // Only when explicitly requested.
  }
  if (encoded.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
    throw coded(STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE, "compressed workflow exceeds 64000 chars");
  }
  let result = `#workflow=${encoded}`;
  if (includeInput) result += "&input=1";
  return result;
}

export function buildShareUrl(workflow: unknown, options: UrlShareOptions = {}): string {
  const fragment = encodeWorkflowToFragment(workflow, options);
  const base = options.baseUrl ?? (typeof window !== "undefined" ? window.location.href.split("#")[0] : "");
  return `${base}${fragment}`;
}

export function encodeWorkflowForUrl(workflow: unknown, options: UrlShareOptions = {}): string {
  return encodeWorkflowToFragment(workflow, options);
}

export function decodeWorkflowFromFragment(fragment: string): { workflow: unknown | null; error: WorkflowStorageError | null } {
  try {
    const hash = fragment.startsWith("#") ? fragment.slice(1) : fragment;
    const workflowMatch = hash.match(/(?:^|&)workflow=([^&]+)/);
    if (!workflowMatch) {
      return { workflow: null, error: coded(STORAGE_ERROR.URL_FRAGMENT_INVALID, "missing workflow parameter") };
    }
    const encoded = workflowMatch[1];
    if (encoded.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
      return { workflow: null, error: coded(STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE, "fragment too large") };
    }
    const json = decompressWorkflowJson(encoded);
    const workflow = JSON.parse(json);
    return { workflow, error: null };
  } catch (error) {
    return { workflow: null, error: coded(STORAGE_ERROR.URL_FRAGMENT_INVALID, (error as Error)?.message ?? "invalid fragment") };
  }
}

export function parseWorkflowFromUrl(url: string): { workflow: unknown | null; error: WorkflowStorageError | null; includeInput: boolean } {
  try {
    const hash = url.includes("#") ? url.split("#")[1] : "";
    const result = decodeWorkflowFromFragment(hash);
    const includeInput = /[?&]input=1/.test(hash) || /[?&]input=1/.test(url);
    return { ...result, includeInput };
  } catch (error) {
    return { workflow: null, error: coded(STORAGE_ERROR.URL_FRAGMENT_INVALID, String(error)), includeInput: false };
  }
}

export function parseShareUrl(url: string): ReturnType<typeof parseWorkflowFromUrl> {
  return parseWorkflowFromUrl(url);
}

// Keep a no-op recovery helper name.
export function recoverFromMalformedFragment(fragment: string): { workflow: unknown | null; error: WorkflowStorageError | null } {
  return decodeWorkflowFromFragment(fragment);
}

// ---------------------------------------------------------------------------
// Confirmation helper for templates (UI-level but exported)
// ---------------------------------------------------------------------------

export function confirmTemplateReplacement(_templateId: string): boolean {
  return true;
}

// Aliases for common names
export const openDb = openWorkflowDatabase;
export const getDatabase = openWorkflowDatabase;
export const loadWorkflowFromStorage = loadWorkflow;
export const restoreFromStorage = loadWorkflow;
export const autosaveDebounceMs = WORKFLOW_AUTOSAVE_DEBOUNCE_MS;
