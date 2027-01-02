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
export const WORKFLOW_TAB_ID = (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") ? crypto.randomUUID() : `tab-${Math.random().toString(36).slice(2)}`;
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
  const e = error as { name?: string; code?: number | string; message?: string };
  const name = e.name ?? "";
  const code = e.code;
  const message = (e.message ?? "").toLowerCase();
  return (
    name === "QuotaExceededError" ||
    name === "NS_ERROR_DOM_QUOTA_REACHED" ||
    code === 22 ||
    code === "22" ||
    /quota/i.test(message) ||
    /quota/i.test(name)
  );
}

function nowIso(): string {
  return new Date().toISOString();
}

function isArrayBufferLike(value: unknown): value is ArrayBuffer {
  return value instanceof ArrayBuffer || Object.prototype.toString.call(value) === "[object ArrayBuffer]";
}

function isArrayBufferViewLike(value: unknown): value is ArrayBufferView {
  return ArrayBuffer.isView(value as any) || (value != null && typeof value === "object" && Object.prototype.toString.call(value) !== "[object ArrayBuffer]" && typeof (value as any).byteLength === "number" && typeof (value as any).buffer === "object" && (value as any).buffer != null);
}

function toArrayBuffer(value: ArrayBuffer | ArrayBufferView): ArrayBuffer {
  if (isArrayBufferLike(value)) return value as ArrayBuffer;
  const view = value as ArrayBufferView;
  const buf = (view as any).buffer as ArrayBuffer;
  const offset = (view as any).byteOffset ?? 0;
  const length = (view as any).byteLength ?? 0;
  if (isArrayBufferLike(buf) && typeof buf.slice === "function") {
    return buf.slice(offset, offset + length) as ArrayBuffer;
  }
  // Fallback: copy bytes
  const out = new Uint8Array(length);
  const src = new Uint8Array(buf, offset, length);
  out.set(src);
  return out.buffer;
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
    request.onsuccess = () => {
      const db = request.result as any;
      try {
        db.onversionchange = () => {
          try { db.close(); } catch { /* ignore */ }
        };
      } catch { /* ignore */ }
      resolve(db);
    };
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
    request.onsuccess = () => {
      const db = request.result as any;
      try {
        db.onversionchange = () => {
          try { db.close(); } catch { /* ignore */ }
        };
      } catch { /* ignore */ }
      resolve(db);
    };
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
  private closed = false;
  private readonly options: WorkflowStorageOptions;

  constructor(options: WorkflowStorageOptions = {}) {
    this.options = options;
  }

  db(): Promise<IDBDatabase> {
    if (this.closed) {
      return Promise.reject(coded(STORAGE_ERROR.STORAGE_CORRUPT, "storage is closed"));
    }
    if (!this.dbPromise) {
      this.dbPromise = openWorkflowDatabase(this.options).catch((error) => {
        this.dbPromise = null;
        throw error;
      });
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
    if (!result || typeof result !== "object" || result.key !== "active" || !("workflow" in result)) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "workflow record is corrupt");
    }
    try {
      const migrated = migrateWorkflowIfNeeded(result.workflow);
      if (!isWorkflowGraphShape(migrated)) {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "workflow payload must contain a graph object with \"nodes\" and \"edges\" arrays");
      }
      return migrated;
    } catch (error) {
      if (error instanceof WorkflowStorageError && (error.code === STORAGE_ERROR.SCHEMA_MIGRATION_FAILED || error.code === STORAGE_ERROR.STORAGE_CORRUPT)) {
        throw error;
      }
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, (error as Error)?.message ?? "corrupt workflow");
    }
  }

  async loadWorkflowRecord(): Promise<StoredWorkflowRecord | null> {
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
    if (result === undefined || result === null) return null;
    if (typeof result !== "object" || Array.isArray(result) || result.key !== "active" || !("workflow" in result)) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "workflow record is corrupt");
    }
    try {
      const migrated = migrateWorkflowIfNeeded((result as StoredWorkflowRecord).workflow);
      if (!isWorkflowGraphShape(migrated)) {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "workflow payload must contain a graph object with \"nodes\" and \"edges\" arrays");
      }
      return { ...(result as StoredWorkflowRecord), workflow: migrated };
    } catch (error) {
      if (error instanceof WorkflowStorageError && (error.code === STORAGE_ERROR.SCHEMA_MIGRATION_FAILED || error.code === STORAGE_ERROR.STORAGE_CORRUPT)) {
        throw error;
      }
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, (error as Error)?.message ?? "corrupt workflow");
    }
  }

  async loadRawWorkflowRecord(): Promise<StoredWorkflowRecord | null> {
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
    return result ?? null;
  }

  async saveInput(...args: any[]): Promise<StoredInputRecord> {
    let inputId: unknown;
    let fileName: unknown;
    let format: unknown;
    let bytes: unknown = null;
    const isBinary = (v: unknown): v is ArrayBuffer | ArrayBufferView =>
      isArrayBufferLike(v) || isArrayBufferViewLike(v);

    if (args.length === 1 && args[0] && typeof args[0] === "object" && !Array.isArray(args[0]) && "inputId" in args[0]) {
      const rec = args[0] as Record<string, unknown>;
      inputId = rec.inputId;
      fileName = rec.fileName ?? rec.name ?? rec.filename;
      format = rec.format ?? rec.mediaType ?? rec.media_type ?? rec.mimeType;
      bytes = rec.bytes ?? rec.data ?? rec.buffer ?? rec.content;
    } else if (args.length === 1 && args[0] && typeof args[0] === "object" && !Array.isArray(args[0]) && ("bytes" in args[0] || "data" in args[0] || "buffer" in args[0])) {
      const rec = args[0] as Record<string, unknown>;
      inputId = rec.inputId ?? rec.id;
      fileName = rec.fileName ?? rec.name ?? rec.filename;
      format = rec.format ?? rec.mediaType ?? rec.media_type ?? rec.mimeType;
      bytes = rec.bytes ?? rec.data ?? rec.buffer ?? rec.content;
    } else if (args.length >= 4) {
      inputId = args[0];
      fileName = args[1];
      format = args[2];
      bytes = args[3];
    } else if (args.length === 2 && args[0] && typeof args[0] === "object" && isBinary(args[1])) {
      // saveInput(meta, bytes)
      const rec = args[0] as Record<string, unknown>;
      inputId = rec.inputId ?? rec.id;
      fileName = rec.fileName ?? rec.name ?? rec.filename;
      format = rec.format ?? rec.mediaType ?? rec.media_type ?? rec.mimeType;
      bytes = args[1];
    } else if (args.length === 3 && typeof args[0] === "string" && args[1] && typeof args[1] === "object" && isBinary(args[2])) {
      // saveInput(inputId, meta, bytes)
      inputId = args[0];
      const meta = args[1] as Record<string, unknown>;
      fileName = meta.fileName ?? meta.name ?? meta.filename;
      format = meta.format ?? meta.mediaType ?? meta.media_type ?? meta.mimeType;
      bytes = args[2];
    } else {
      // Fallback positional best-effort
      inputId = args[0];
      fileName = args[1];
      format = args[2];
      bytes = args[3] ?? (isBinary(args[1]) ? args[1] : null);
    }

    if (typeof inputId !== "string" || inputId.length === 0) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "inputId is required");
    }
    if (typeof fileName !== "string") {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "fileName is required");
    }
    if (typeof format !== "string") {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "format is required");
    }
    if (!isBinary(bytes)) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input bytes are required");
    }
    let buffer: ArrayBuffer;
    try {
      buffer = toArrayBuffer(bytes);
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, (error as Error)?.message ?? "invalid input bytes");
    }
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

  async loadInput(inputId: string): Promise<StoredInputRecord | null> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_INPUTS);
    let result: StoredInputRecord | undefined;
    try {
      result = await requestToPromise<StoredInputRecord | undefined>(store.get(inputId));
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    await transactionComplete(tx).catch(() => undefined);
    if (result === undefined || result === null) return null;
    if (typeof result !== "object" || Array.isArray(result)) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt");
    }
    const rec = result as unknown as Record<string, unknown>;
    const bytesVal = rec.bytes;
    const isAb = isArrayBufferLike(bytesVal);
    const isView = isArrayBufferViewLike(bytesVal);
    const bytesLen = isAb
      ? (bytesVal as ArrayBuffer).byteLength
      : isView
        ? (bytesVal as ArrayBufferView).byteLength
        : -1;
    const cap = this.options.inputCapBytes ?? WORKFLOW_INPUT_CAP_BYTES;
    if (
      rec.inputId !== inputId ||
      typeof rec.fileName !== "string" ||
      typeof rec.format !== "string" ||
      (!isAb && !isView) ||
      typeof rec.sizeBytes !== "number" ||
      !Number.isFinite(rec.sizeBytes) ||
      !Number.isInteger(rec.sizeBytes) ||
      rec.sizeBytes < 0 ||
      rec.sizeBytes !== bytesLen ||
      rec.sizeBytes > cap ||
      typeof rec.savedAt !== "string"
    ) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt");
    }
    return result;
  }

  async listInputs(): Promise<StoredInputRecord[]> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_INPUTS);
    let result: StoredInputRecord[];
    try {
      result = await requestToPromise<StoredInputRecord[]>(store.getAll());
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    await transactionComplete(tx).catch(() => undefined);
    if (result === undefined || result === null) return [];
    if (!Array.isArray(result)) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input list is corrupt");
    }
    const cap = this.options.inputCapBytes ?? WORKFLOW_INPUT_CAP_BYTES;
    const validated: StoredInputRecord[] = [];
    for (const item of result) {
      if (!item || typeof item !== "object" || Array.isArray(item)) {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt");
      }
      const rec = item as unknown as Record<string, unknown>;
      if (typeof rec.inputId !== "string" || rec.inputId === "") {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt: missing inputId");
      }
      if (typeof rec.fileName !== "string") {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt: missing fileName");
      }
      if (typeof rec.format !== "string") {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt: missing format");
      }
      const bytesVal = rec.bytes;
      const isAb = isArrayBufferLike(bytesVal);
      const isView = isArrayBufferViewLike(bytesVal);
      if (!isAb && !isView) {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, `input record is corrupt: bytes has unexpected type ${Object.prototype.toString.call(bytesVal)}`);
      }
      const bytesLen = isAb ? (bytesVal as ArrayBuffer).byteLength : (bytesVal as ArrayBufferView).byteLength;
      if (typeof rec.sizeBytes !== "number" || !Number.isFinite(rec.sizeBytes) || !Number.isInteger(rec.sizeBytes) || rec.sizeBytes < 0 || rec.sizeBytes !== bytesLen) {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, `input record is corrupt: invalid sizeBytes (sizeBytes=${String(rec.sizeBytes)} bytesLen=${bytesLen})`);
      }
      if (rec.sizeBytes > cap) {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt: exceeds cap");
      }
      if (typeof rec.savedAt !== "string") {
        throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "input record is corrupt: missing savedAt");
      }
      validated.push(rec as unknown as StoredInputRecord);
    }
    return validated;
  }

  async loadInputs(): Promise<StoredInputRecord[]> {
    return this.listInputs();
  }

  async deleteInput(inputId: string): Promise<void> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readwrite");
    try {
      tx.objectStore(WORKFLOW_STORE_INPUTS).delete(inputId);
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    try {
      await transactionComplete(tx);
    } catch (error) {
      if (isQuotaError(error)) throw coded(STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED, "storage quota exceeded");
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
  }

  async saveSettings(settings: unknown): Promise<StoredSettingsRecord> {
    const db = await this.db();
    const record: StoredSettingsRecord = { key: "engine", settings, savedAt: nowIso() };
    const tx = db.transaction(WORKFLOW_STORE_SETTINGS, "readwrite");
    try {
      tx.objectStore(WORKFLOW_STORE_SETTINGS).put(record);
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

  async loadSettings(): Promise<unknown | null> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_SETTINGS, "readonly");
    const store = tx.objectStore(WORKFLOW_STORE_SETTINGS);
    let result: StoredSettingsRecord | undefined;
    try {
      result = await requestToPromise<StoredSettingsRecord | undefined>(store.get("engine"));
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    await transactionComplete(tx).catch(() => undefined);
    if (result === undefined || result === null) return null;
    if (
      typeof result !== "object" ||
      Array.isArray(result) ||
      result.key !== "engine" ||
      !("settings" in result)
    ) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "settings record is corrupt");
    }
    // settings itself should be an object (EngineSettings); reject obvious garbage.
    if (result.settings === null || typeof result.settings !== "object" || Array.isArray(result.settings)) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "settings payload is corrupt");
    }
    return result.settings;
  }

  async clearData(): Promise<void> {
    const db = await this.db();
    const storeNames = [WORKFLOW_STORE_WORKFLOW, WORKFLOW_STORE_INPUTS, WORKFLOW_STORE_SETTINGS];
    const record: StoredWorkflowRecord = {
      key: "active",
      workflow: { nodes: [], edges: [] },
      savedAt: nowIso(),
    };
    const tx = db.transaction(storeNames, "readwrite");
    try {
      for (const storeName of storeNames) {
        tx.objectStore(storeName).clear();
      }
      tx.objectStore(WORKFLOW_STORE_WORKFLOW).put(record);
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    try {
      await transactionComplete(tx);
    } catch (error) {
      if (isQuotaError(error)) throw coded(STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED, "storage quota exceeded");
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
  }

  async clearInputs(): Promise<void> {
    const db = await this.db();
    const tx = db.transaction(WORKFLOW_STORE_INPUTS, "readwrite");
    try {
      tx.objectStore(WORKFLOW_STORE_INPUTS).clear();
    } catch (error) {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
    try {
      await transactionComplete(tx);
    } catch (error) {
      if (isQuotaError(error)) throw coded(STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED, "storage quota exceeded");
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, String(error));
    }
  }

  async resetActiveWorkflow(): Promise<void> {
    await this.clearData();
  }

  close(): void {
    this.closed = true;
    const p = this.dbPromise;
    this.dbPromise = null;
    if (p) {
      void p.then((db) => {
        try { db.close(); } catch { /* ignore */ }
      }).catch(() => undefined);
    }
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

function migrateV0ToFrontendV1(value: unknown): unknown {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, "workflow must be an object");
  }
  const out = structuredClone(value) as Record<string, unknown>;
  out.schemaVersion = 1;
  out.schema_version = 1;
  if (out.seed === undefined) out.seed = 0;
  if (out.created_at_ms === undefined && out.createdAtMs === undefined) out.created_at_ms = 0;
  if (out.outputs === undefined) out.outputs = [];
  if (out.metadata === undefined) out.metadata = {};
  if (out.input !== undefined && out.raw_input === undefined && out.rawInput === undefined) {
    out.raw_input = out.input;
    delete out.input;
  }
  if (out.raw_input === undefined && out.rawInput === undefined) out.raw_input = null;
  if (Array.isArray(out.nodes)) {
    out.nodes = out.nodes.map((node) => {
      if (!node || typeof node !== "object" || Array.isArray(node)) {
        throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, "node must be an object");
      }
      const n = structuredClone(node) as Record<string, unknown>;
      if (n.type !== undefined && n.kind === undefined) {
        n.kind = n.type;
        delete n.type;
      }
      if (n.params === undefined) n.params = {};
      if (n.position === undefined) n.position = null;
      return n;
    });
  }
  if (Array.isArray(out.edges)) {
    out.edges = out.edges.map((edge) => {
      if (!edge || typeof edge !== "object" || Array.isArray(edge)) {
        throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, "edge must be an object");
      }
      const e = structuredClone(edge) as Record<string, unknown>;
      const flat = ["from_node", "from_port", "to_node", "to_port"].some((k) => e[k] !== undefined);
      if (flat && e.from === undefined && e.to === undefined) {
        const endpoint = (node: unknown, port: unknown, dir: string) => {
          if (node === undefined) throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `legacy endpoint missing ${dir} node`);
          if (port === undefined) throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `legacy endpoint missing ${dir} port`);
          return { node, port };
        };
        e.from = endpoint(e.from_node, e.from_port, "from");
        e.to = endpoint(e.to_node, e.to_port, "to");
        delete e.from_node;
        delete e.from_port;
        delete e.to_node;
        delete e.to_port;
      }
      return e;
    });
  }
  return out;
}

export function migrateWorkflowIfNeeded(input: unknown): unknown {
  let value = input;
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, "invalid JSON");
    }
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return input;
  }
  const obj = value as Record<string, unknown>;
  const version = obj.schemaVersion ?? obj.schema_version;
  if (version === undefined) {
    return structuredClone(obj);
  }
  if (typeof version !== "number" || !Number.isInteger(version)) {
    // Allow bigint-like numeric strings? No: reject non-integer.
    if (typeof version === "bigint") {
      const n = Number(version);
      if (!Number.isInteger(n)) {
        throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `unsupported schema version ${String(version)}`);
      }
    } else {
      throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `unsupported schema version ${String(version)}`);
    }
  }
  const v = Number(version);
  if (v === 1) {
    const out = structuredClone(obj);
    out.schemaVersion = 1;
    out.schema_version = 1;
    return out;
  }
  if (v === 0) {
    return migrateV0ToFrontendV1(obj);
  }
  throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `unsupported schema version ${String(version)}`);
}

export function migrateWorkflow(input: unknown): unknown {
  return migrateWorkflowIfNeeded(input);
}

export function migrateWorkflowOrThrow(input: unknown): unknown {
  try {
    return migrateWorkflowIfNeeded(input);
  } catch (error) {
    if (error instanceof WorkflowStorageError) throw error;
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

export async function acquireWorkflowLock(options?: { locks?: any; navigator?: any }): Promise<WorkflowLockHandle> {
  const nav = options?.navigator ?? (globalThis as any)?.navigator;
  const navLocks = options?.locks ?? nav?.locks;
  if (!navLocks || typeof navLocks.request !== "function") {
    return { acquired: true, conflict: false, release: () => {} };
  }
  let releaseFn: (() => void) | null = null;
  let grantedResolver: ((value: boolean) => void) | null = null;
  const grantedPromise = new Promise<boolean>((resolve) => {
    grantedResolver = resolve;
  });
  let requestPromise: Promise<unknown>;
  try {
    requestPromise = navLocks.request(
      WORKFLOW_LOCK_NAME,
      { ifAvailable: true },
      (lock: any) => {
        if (!lock) {
          if (grantedResolver) grantedResolver(false);
          return undefined;
        }
        if (grantedResolver) grantedResolver(true);
        return new Promise<void>((resolve) => {
          releaseFn = resolve;
        });
      },
    );
  } catch (error) {
    return { acquired: true, conflict: false, release: () => {} };
  }
  // Ensure unhandled rejection does not crash.
  Promise.resolve(requestPromise).catch(() => undefined);
  let acquired = false;
  try {
    acquired = await grantedPromise;
  } catch {
    acquired = true;
  }
  const handle: WorkflowLockHandle = {
    acquired,
    conflict: !acquired,
    release: () => {
      if (releaseFn) {
        releaseFn();
        releaseFn = null;
      }
    },
  };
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
    channel.postMessage({ type: "save", payload, at: nowIso(), source: WORKFLOW_TAB_ID });
  } finally {
    channel.close();
  }
}

export function broadcastReload(payload: unknown = {}): void {
  const channel = createBroadcastChannel();
  if (!channel) return;
  try {
    channel.postMessage({ type: "reload", payload, at: nowIso(), source: WORKFLOW_TAB_ID });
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

const TEMPLATE_EXOG_WEATHER_CHAIN = {
  nodes: [
    { id: "in-target", kind: "input.timeseries", params: {}, position: { x: 60, y: 120 } },
    { id: "in-humidity", kind: "input.timeseries", params: { source: "humidity" }, position: { x: 60, y: 260 } },
    { id: "in-wind", kind: "input.timeseries", params: { source: "wind" }, position: { x: 60, y: 400 } },
    { id: "merge-exog", kind: "transform.merge", params: {}, position: { x: 340, y: 300 } },
    { id: "forecast", kind: "forecast.ar", params: { horizon: 12 }, position: { x: 620, y: 200 } },
    { id: "chart", kind: "output.chart", params: {}, position: { x: 900, y: 200 } },
  ],
  edges: [
    { id: "e1", from: { node: "in-humidity", port: "series" }, to: { node: "merge-exog", port: "left" } },
    { id: "e2", from: { node: "in-wind", port: "series" }, to: { node: "merge-exog", port: "right" } },
    { id: "e3", from: { node: "in-target", port: "series" }, to: { node: "forecast", port: "series" } },
    { id: "e4", from: { node: "merge-exog", port: "merged" }, to: { node: "forecast", port: "exog" } },
    { id: "e5", from: { node: "forecast", port: "forecast" }, to: { node: "chart", port: "series" } },
  ],
};

const TEMPLATE_MULTI_SERIES_SPLIT_PREDICT_EVALUATE = {
  nodes: [
    { id: "input", kind: "input.timeseries", params: {}, position: { x: 60, y: 160 } },
    { id: "split", kind: "transform.temporal_split", params: { ratio: 0.8 }, position: { x: 320, y: 160 } },
    { id: "predict", kind: "forecast.ar", params: { horizon: 6 }, position: { x: 600, y: 100 } },
    { id: "evaluate", kind: "evaluate.mae", params: {}, position: { x: 880, y: 160 } },
    { id: "table", kind: "output.table", params: {}, position: { x: 1140, y: 160 } },
  ],
  edges: [
    { id: "e1", from: { node: "input", port: "series" }, to: { node: "split", port: "series" } },
    { id: "e2", from: { node: "split", port: "train" }, to: { node: "predict", port: "series" } },
    { id: "e3", from: { node: "predict", port: "forecast" }, to: { node: "evaluate", port: "predicted" } },
    { id: "e4", from: { node: "split", port: "test" }, to: { node: "evaluate", port: "actual" } },
    { id: "e5", from: { node: "evaluate", port: "metrics" }, to: { node: "table", port: "table" } },
  ],
};

const TEMPLATE_ANALYZE_MEAN = {
  nodes: [
    { id: "input", kind: "input.timeseries", params: {}, position: { x: 60, y: 120 } },
    { id: "stats", kind: "analyze.stats", params: { stat: "mean" }, position: { x: 340, y: 120 } },
    { id: "table", kind: "output.table", params: {}, position: { x: 620, y: 120 } },
  ],
  edges: [
    { id: "e1", from: { node: "input", port: "series" }, to: { node: "stats", port: "series" } },
    { id: "e2", from: { node: "stats", port: "summary" }, to: { node: "table", port: "table" } },
  ],
};

const TEMPLATE_FORECAST_COMPARISON = {
  nodes: [
    { id: "input", kind: "input.timeseries", params: {}, position: { x: 60, y: 200 } },
    { id: "split", kind: "transform.temporal_split", params: { ratio: 0.8 }, position: { x: 320, y: 200 } },
    { id: "model-a", kind: "forecast.ar", params: { horizon: 6, p: 1 }, position: { x: 600, y: 100 } },
    { id: "model-b", kind: "forecast.ar", params: { horizon: 6, p: 3 }, position: { x: 600, y: 300 } },
    { id: "eval-a", kind: "evaluate.mae", params: {}, position: { x: 880, y: 100 } },
    { id: "eval-b", kind: "evaluate.mae", params: {}, position: { x: 880, y: 300 } },
    { id: "chart", kind: "output.chart", params: {}, position: { x: 1140, y: 200 } },
  ],
  edges: [
    { id: "e1", from: { node: "input", port: "series" }, to: { node: "split", port: "series" } },
    { id: "e2", from: { node: "split", port: "train" }, to: { node: "model-a", port: "series" } },
    { id: "e3", from: { node: "split", port: "train" }, to: { node: "model-b", port: "series" } },
    { id: "e4", from: { node: "model-a", port: "forecast" }, to: { node: "eval-a", port: "predicted" } },
    { id: "e5", from: { node: "model-b", port: "forecast" }, to: { node: "eval-b", port: "predicted" } },
    { id: "e6", from: { node: "split", port: "test" }, to: { node: "eval-a", port: "actual" } },
    { id: "e7", from: { node: "split", port: "test" }, to: { node: "eval-b", port: "actual" } },
    { id: "e8", from: { node: "eval-a", port: "metrics" }, to: { node: "chart", port: "series" } },
  ],
};

const TEMPLATE_AUTO_CLEAN_PREDICT_CHART = {
  nodes: [
    { id: "input", kind: "input.timeseries", params: {}, position: { x: 60, y: 120 } },
    { id: "clean", kind: "clean.remove_nans", params: {}, position: { x: 320, y: 120 } },
    { id: "predict", kind: "forecast.ar", params: { horizon: 12 }, position: { x: 600, y: 120 } },
    { id: "chart", kind: "output.chart", params: {}, position: { x: 880, y: 120 } },
  ],
  edges: [
    { id: "e1", from: { node: "input", port: "series" }, to: { node: "clean", port: "series" } },
    { id: "e2", from: { node: "clean", port: "series" }, to: { node: "predict", port: "series" } },
    { id: "e3", from: { node: "predict", port: "forecast" }, to: { node: "chart", port: "series" } },
  ],
};

// Keep a generic starter graph for callers that expect it.
export const STARTER_GRAPH = TEMPLATE_AUTO_CLEAN_PREDICT_CHART;

export const BUILTIN_TEMPLATES: WorkflowTemplate[] = [
  {
    id: "exog-weather-chain",
    name: "Exogenous weather chain",
    description: "Humidity/wind exogenous prediction chain.",
    workflow: structuredClone(TEMPLATE_EXOG_WEATHER_CHAIN),
  },
  {
    id: "multi-series-split-predict-evaluate",
    name: "Multi-series split predict evaluate",
    description: "Split, predict and evaluate multiple series.",
    workflow: structuredClone(TEMPLATE_MULTI_SERIES_SPLIT_PREDICT_EVALUATE),
  },
  {
    id: "analyze-mean",
    name: "Analyze mean",
    description: "Analyze the mean of a series.",
    workflow: structuredClone(TEMPLATE_ANALYZE_MEAN),
  },
  {
    id: "forecast-comparison",
    name: "Forecast comparison",
    description: "Compare forecasts across models.",
    workflow: structuredClone(TEMPLATE_FORECAST_COMPARISON),
  },
  {
    id: "auto-clean-predict-chart",
    name: "Auto clean predict chart",
    description: "Auto clean, predict and chart.",
    workflow: structuredClone(TEMPLATE_AUTO_CLEAN_PREDICT_CHART),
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
export function replaceWithTemplate(id: string, confirm = false): unknown {
  if (!confirm) return null;
  return applyTemplate(id);
}
export function replaceTemplate(id: string, confirm = false): unknown {
  return replaceWithTemplate(id, confirm);
}
export function replaceActiveWorkflowWithTemplate(id: string, confirmed = false): unknown {
  if (!confirmed) return null;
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
  input?: unknown;
  inputs?: unknown;
  rawInput?: unknown;
  rawInputs?: unknown;
  embeddedInput?: unknown;
  pretty?: boolean;
  space?: number;
  includeInputs?: boolean;
}

function normalizeEmbeddedInputValue(value: unknown): unknown {
  if (value === null || value === undefined) return null;
  if (Array.isArray(value)) {
    return value.map((item) => normalizeEmbeddedInputValue(item));
  }
  if (isArrayBufferLike(value)) {
    const ab = value as ArrayBuffer;
    return { bytes: toBase64Url(new Uint8Array(ab)), sizeBytes: ab.byteLength, encoding: "base64" };
  }
  if (isArrayBufferViewLike(value)) {
    const view = value as ArrayBufferView;
    const buf = toArrayBuffer(view);
    return { bytes: toBase64Url(new Uint8Array(buf)), sizeBytes: buf.byteLength, encoding: "base64" };
  }
  if (typeof value === "object") {
    const out: Record<string, unknown> = { ...(value as Record<string, unknown>) };
    // Encode any binary fields.
    if (isArrayBufferLike(out.bytes) || isArrayBufferViewLike(out.bytes)) {
      const b = out.bytes as ArrayBuffer | ArrayBufferView;
      const ab = toArrayBuffer(b);
      out.bytes = toBase64Url(new Uint8Array(ab));
      if (out.sizeBytes === undefined) out.sizeBytes = ab.byteLength;
      out.encoding = out.encoding ?? "base64";
    }
    if (isArrayBufferLike(out.data) || isArrayBufferViewLike(out.data)) {
      const b = out.data as ArrayBuffer | ArrayBufferView;
      const ab = toArrayBuffer(b);
      out.data = toBase64Url(new Uint8Array(ab));
      if (out.sizeBytes === undefined) out.sizeBytes = ab.byteLength;
      out.encoding = out.encoding ?? "base64";
    }
    return out;
  }
  return value;
}

function decodeEmbeddedInputValue(value: unknown): unknown {
  if (value === null || value === undefined) return value;
  if (Array.isArray(value)) return value.map(decodeEmbeddedInputValue);
  if (typeof value === "object") {
    const out: Record<string, unknown> = { ...(value as Record<string, unknown>) };
    for (const key of ["bytes", "data"]) {
      const v = out[key];
      if (typeof v === "string") {
        let bytes: Uint8Array;
        try {
          bytes = fromBase64Url(v);
        } catch (error) {
          throw coded(
            STORAGE_ERROR.STORAGE_CORRUPT,
            `embedded input ${key} is not valid base64-encoded bytes: ${(error as Error)?.message ?? "decode failed"}`,
          );
        }
        out[key] = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      } else if (v !== undefined && v !== null && !isArrayBufferLike(v) && !isArrayBufferViewLike(v)) {
        throw coded(
          STORAGE_ERROR.STORAGE_CORRUPT,
          `embedded input ${key} has invalid type ${Object.prototype.toString.call(v)}; expected base64 string or binary bytes`,
        );
      }
    }
    return out;
  }
  return value;
}

export function exportWorkflow(workflow: unknown, options: ExportWorkflowOptions = {}): string {
  const embed = options.embedInput ?? options.includeInput ?? options.includeInputs ?? false;
  const doc: Record<string, unknown> = {
    schemaVersion: 1,
    schema_version: 1,
    workflow,
  };
  // Migrate workflow into doc? Keep as provided.
  if (embed) {
    const rawInputs =
      options.inputs ?? options.rawInputs ?? options.input ?? options.rawInput ?? options.embeddedInput;
    const normalized = rawInputs === undefined ? null : normalizeEmbeddedInputValue(rawInputs);
    doc.input = normalized;
    doc.embeddedInput = normalized;
    doc.inputs = Array.isArray(rawInputs)
      ? (rawInputs as unknown[]).map(normalizeEmbeddedInputValue)
      : rawInputs === undefined
        ? []
        : [normalized];
  }
  const space = options.space ?? (options.pretty ? 2 : undefined);
  const text = stableStringify(doc, space);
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

function isWorkflowGraphShape(value: unknown): value is { nodes: unknown[]; edges: unknown[]; [k: string]: unknown } {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const obj = value as Record<string, unknown>;
  return Array.isArray(obj.nodes) && Array.isArray(obj.edges);
}

export function importWorkflow(input: unknown): unknown {
  let value = input;
  if (typeof value === "string") {
    try {
      value = JSON.parse(value);
    } catch {
      throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "invalid JSON: workflow import must be valid JSON text");
    }
  }
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "workflow import must be a JSON object");
  }
  const obj = value as Record<string, unknown>;
  const version = obj.schemaVersion ?? obj.schema_version ?? (obj.workflow && typeof obj.workflow === "object" ? 1 : undefined);
  if (version !== undefined) {
    const vNum = typeof version === "number" ? version : Number(version);
    if (!Number.isInteger(vNum)) {
      throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `unsupported schema version ${String(version)}`);
    }
    if (vNum !== 0 && vNum !== 1) {
      throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, `unsupported schema version ${String(version)} (supported: 1)`);
    }
  }
  const workflow = obj.workflow !== undefined ? obj.workflow : obj;
  if (!isWorkflowGraphShape(workflow)) {
    const where = obj.workflow !== undefined ? "workflow" : "workflow import";
    throw coded(
      STORAGE_ERROR.STORAGE_CORRUPT,
      `${where} must contain a graph object with "nodes" and "edges" arrays`,
    );
  }
  let migrated: unknown;
  try {
    if (obj.workflow !== undefined && workflow && typeof workflow === "object" && !Array.isArray(workflow)) {
      const inner = workflow as Record<string, unknown>;
      const innerVersion = inner.schemaVersion ?? inner.schema_version;
      const wrapperVersion = obj.schemaVersion ?? obj.schema_version;
      if (innerVersion === undefined && wrapperVersion !== undefined) {
        const wv = typeof wrapperVersion === "number" ? wrapperVersion : Number(wrapperVersion);
        if (Number.isInteger(wv) && wv === 0) {
          // Respect wrapper schemaVersion when the wrapped payload omits it (legacy v0).
          migrated = migrateWorkflowIfNeeded({
            ...(inner as Record<string, unknown>),
            schemaVersion: 0,
            schema_version: 0,
          });
        } else {
          migrated = migrateWorkflowIfNeeded(workflow);
        }
      } else {
        migrated = migrateWorkflowIfNeeded(workflow);
      }
    } else {
      migrated = migrateWorkflowIfNeeded(workflow);
    }
  } catch (error) {
    if (error instanceof WorkflowStorageError) throw error;
    throw coded(STORAGE_ERROR.SCHEMA_MIGRATION_FAILED, (error as Error)?.message ?? "migration failed");
  }
  if (!isWorkflowGraphShape(migrated)) {
    throw coded(STORAGE_ERROR.STORAGE_CORRUPT, "imported workflow must contain a graph object with \"nodes\" and \"edges\" arrays");
  }
  return migrated;
}

export function parseWorkflowImport(input: unknown): unknown {
  return importWorkflow(input);
}
export function validateImport(input: unknown): unknown {
  return importWorkflow(input);
}

export function importWorkflowBundle(input: unknown): { workflow: unknown; inputs: unknown[] } {
  const workflow = importWorkflow(input);
  let value = input;
  if (typeof value === "string") {
    try { value = JSON.parse(value); } catch { value = {}; }
  }
  const obj = (value && typeof value === "object" && !Array.isArray(value)) ? (value as Record<string, unknown>) : {};
  const inputsRaw = obj.inputs ?? obj.input ?? obj.embeddedInput;
  const inputs = Array.isArray(inputsRaw)
    ? inputsRaw.map(decodeEmbeddedInputValue)
    : inputsRaw === undefined || inputsRaw === null
      ? []
      : [decodeEmbeddedInputValue(inputsRaw)];
  return { workflow, inputs };
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// URL sharing
// ---------------------------------------------------------------------------

function bytesToBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
    for (let j = 0; j < chunk.length; j++) {
      binary += String.fromCharCode(chunk[j]);
    }
  }
  return btoa(binary);
}

function base64ToBytes(base64: string): Uint8Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function toBase64Url(buffer: Uint8Array | ArrayBuffer): string {
  const bytes = buffer instanceof ArrayBuffer ? new Uint8Array(buffer) : buffer;
  return bytesToBase64(bytes).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text: string): Uint8Array {
  let base64 = text.replace(/-/g, "+").replace(/_/g, "/");
  const pad = base64.length % 4;
  if (pad) base64 += "=".repeat(4 - pad);
  return base64ToBytes(base64);
}

export function compressWorkflowJson(json: string): string {
  const deflated = deflateSync(strToU8(json), { raw: true } as any);
  return toBase64Url(deflated);
}

export function decompressWorkflowJson(encoded: string): string {
  const buffer = fromBase64Url(encoded);
  const inflated = inflateSync(buffer, { raw: true } as any);
  return strFromU8(inflated);
}

export interface UrlShareOptions {
  includeInput?: boolean;
  input?: boolean;
  inputs?: unknown;
  inputData?: unknown;
  rawInput?: unknown;
  baseUrl?: string;
}

export function encodeWorkflowToFragment(workflow: unknown, options: UrlShareOptions = {}): string {
  const json = stableStringify(workflow);
  const encoded = compressWorkflowJson(json);
  if (encoded.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
    throw coded(STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE, "compressed workflow exceeds 64000 chars");
  }
  let result = `#workflow=${encoded}`;
  // Optional input sharing: when explicitly requested, emit the `input=1` flag
  // (contract). Backward-compatible decode also accepts a compressed input payload.
  const includeInput = options.includeInput ?? options.input ?? false;
  if (includeInput) {
    result += "&input=1";
  }
  if (result.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
    throw coded(STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE, "compressed workflow exceeds 64000 chars");
  }
  return result;
}

export function buildShareUrl(workflow: unknown, options: UrlShareOptions = {}): string {
  const fragment = encodeWorkflowToFragment(workflow, options);
  const base = options.baseUrl ?? (typeof window !== "undefined" ? window.location.href.split("#")[0] : "");
  const url = `${base}${fragment}`;
  if (url.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
    throw coded(STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE, "compressed workflow exceeds 64000 chars");
  }
  return url;
}

export function encodeWorkflowForUrl(workflow: unknown, options: UrlShareOptions = {}): string {
  return encodeWorkflowToFragment(workflow, options);
}

export function decodeWorkflowFromFragment(fragment: string): { workflow: unknown | null; inputs: unknown[]; error: WorkflowStorageError | null } {
  try {
    const hash = fragment.startsWith("#") ? fragment.slice(1) : fragment;
    const workflowMatch = hash.match(/(?:^|&)workflow=([^&]+)/);
    if (!workflowMatch) {
      return { workflow: null, inputs: [], error: coded(STORAGE_ERROR.URL_FRAGMENT_INVALID, "missing workflow parameter") };
    }
    const encoded = workflowMatch[1];
    if (encoded.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
      return { workflow: null, inputs: [], error: coded(STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE, "fragment too large") };
    }
    const json = decompressWorkflowJson(encoded);
    const parsed = JSON.parse(json);
    const workflow = migrateWorkflowIfNeeded(parsed);
    if (!isWorkflowGraphShape(workflow)) {
      throw coded(STORAGE_ERROR.URL_FRAGMENT_INVALID, "decoded workflow must contain a graph object with \"nodes\" and \"edges\" arrays");
    }
    let inputs: unknown[] = [];
    const inputMatch = hash.match(/(?:^|&)input=([^&]+)/);
    if (inputMatch && inputMatch[1] && inputMatch[1] !== "1") {
      const inputEncoded = inputMatch[1];
      if (inputEncoded.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
        return { workflow: null, inputs: [], error: coded(STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE, "fragment too large") };
      }
      const inputJson = decompressWorkflowJson(inputEncoded);
      const decoded = JSON.parse(inputJson);
      const arr = Array.isArray(decoded) ? decoded : [decoded];
      inputs = arr.map(decodeEmbeddedInputValue);
    }
    return { workflow, inputs, error: null };
  } catch (error) {
    if (error instanceof WorkflowStorageError) {
      return { workflow: null, inputs: [], error };
    }
    return { workflow: null, inputs: [], error: coded(STORAGE_ERROR.URL_FRAGMENT_INVALID, (error as Error)?.message ?? "invalid fragment") };
  }
}

export function parseWorkflowFromUrl(url: string): { workflow: unknown | null; inputs: unknown[]; error: WorkflowStorageError | null; includeInput: boolean } {
  try {
    const hash = url.includes("#") ? url.split("#")[1] : "";
    const result = decodeWorkflowFromFragment(hash);
    const includeInput = /(?:^|&)input=([^&]+)/.test(hash);
    return { ...result, includeInput };
  } catch (error) {
    if (error instanceof WorkflowStorageError) {
      return { workflow: null, inputs: [], error, includeInput: false };
    }
    return { workflow: null, inputs: [], error: coded(STORAGE_ERROR.URL_FRAGMENT_INVALID, String(error)), includeInput: false };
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

export function confirmTemplateReplacement(templateId: string, confirmed?: boolean): boolean {
  const template = findTemplate(templateId);
  if (!template) {
    throw coded(STORAGE_ERROR.TEMPLATE_NOT_FOUND, `template ${templateId} not found`);
  }
  if (typeof confirmed === "boolean") {
    return confirmed;
  }
  if (typeof window === "undefined" || typeof window.confirm !== "function") {
    return false;
  }
  return window.confirm(`Replace the active workflow with template "${template.name}"?`);
}

// Aliases for common names
export const openDb = openWorkflowDatabase;
export const getDatabase = openWorkflowDatabase;
export const loadWorkflowFromStorage = loadWorkflow;
export const restoreFromStorage = loadWorkflow;
export const autosaveDebounceMs = WORKFLOW_AUTOSAVE_DEBOUNCE_MS;

// Additional standalone aliases for storage adapter consumers.
export async function listStoredInputs(): Promise<StoredInputRecord[]> {
  return getDefaultStorage().listInputs();
}
export async function loadInputs(): Promise<StoredInputRecord[]> {
  return getDefaultStorage().listInputs();
}
export async function resetActiveWorkflow(): Promise<void> {
  return getDefaultStorage().resetActiveWorkflow();
}
export async function acquireLock(options?: { locks?: any; navigator?: any }): Promise<WorkflowLockHandle> {
  return acquireWorkflowLock(options);
}
export const migrateWorkflowOnLoad = migrateOnLoad;
export const serializeDeterministic = stableStringify;
