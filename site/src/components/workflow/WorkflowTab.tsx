// Workflow tab: the dedicated React Flow editor with palette, inspector,
// accessible graph list, logs/timings and live states. Existing tabs are
// untouched; this component owns all of its own state.

import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { Info, X } from "lucide-react";
import { ReactFlowProvider } from "@xyflow/react";

import { createLocalExecutor, type SampleSeries } from "@/lib/workflow/executors";
import type { NodeExecutor } from "@/lib/workflow/runtime";
import { useReducedMotion } from "@/lib/workflow/use-reduced-motion";
import { DEFAULT_ENGINE_SETTINGS, type EngineSettings, type WorkflowGraph } from "@/lib/workflow/types";
import {
  WorkflowStorage,
  WorkflowStorageError,
  createAutosave,
  acquireWorkflowLock,
  createBroadcastChannel,
  broadcastSave,
  saveSettings as persistSettings,
  listTemplates,
  applyTemplate,
  exportWorkflow,
  importWorkflowBundle,
  encodeWorkflowToFragment,
  parseWorkflowFromUrl,
  STORAGE_ERROR,
  WORKFLOW_URL_FRAGMENT_MAX_CHARS,
  WORKFLOW_TAB_ID,
} from "@/lib/workflow/persistence";
import { useWorkflowEditor } from "@/lib/workflow/use-workflow-editor";
import type { TimeSeriesWasm } from "@/lib/wasm";

import { WorkflowCanvas } from "./WorkflowCanvas";
import { WorkflowInspector } from "./WorkflowInspector";
import { WorkflowLogs } from "./WorkflowLogs";
import { WorkflowPalette } from "./WorkflowPalette";
import { WorkflowToolbar } from "./WorkflowToolbar";
import { WorkflowTreeFallback } from "./WorkflowTreeFallback";
import { isEngineSettings, WorkflowSettings } from "./WorkflowSettings";
import { useWorkflowShortcuts } from "./useWorkflowShortcuts";

const SETTINGS_STORAGE_KEY = "omni:engineSettings";

function loadLegacyEngineSettings(): EngineSettings {
  if (typeof localStorage === "undefined") return { ...DEFAULT_ENGINE_SETTINGS };
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_ENGINE_SETTINGS };
    const parsed = JSON.parse(raw);
    return isEngineSettings(parsed) ? { ...DEFAULT_ENGINE_SETTINGS, ...parsed } : { ...DEFAULT_ENGINE_SETTINGS };
  } catch {
    return { ...DEFAULT_ENGINE_SETTINGS };
  }
}

export interface WorkflowTabProps {
  wasm: TimeSeriesWasm | null;
  sampleSeries: SampleSeries | null;
  /** Shown next to the toolbar so users know which data feeds the graph. */
  dataLabel?: string;
  /** Workflow name used for output download filenames. */
  workflowName?: string;
  /** When false, global keyboard shortcuts are disabled (e.g. tab hidden). */
  active?: boolean;
  /** Optional graph to open with (persistence/tests); empty by default. */
  initialGraph?: WorkflowGraph;
  /** Optional executor override (the E2E harness uses a controllable one). */
  executor?: NodeExecutor;
  /** Optional raw document fed to `input.raw` nodes. */
  rawInput?: unknown;
}

function Notice({
  notice,
  onDismiss,
}: {
  notice: NonNullable<ReturnType<typeof useWorkflowEditor>["notice"]>;
  onDismiss: () => void;
}) {
  const error = notice.kind === "error";
  // Messages are allowed to embed their own `[CODE]` prefix (the editor
  // stores the same text for notices with and without a typed code). Render
  // the code exactly once: as the chip, with the prefix removed from text.
  const code = notice.code ? `[${notice.code}]` : null;
  const message =
    code && notice.message.startsWith(code)
      ? notice.message.slice(code.length).trimStart()
      : notice.message;
  return (
    <div
      role={error ? "alert" : "status"}
      className={`flex items-start gap-2 rounded border px-2 py-1.5 text-[11px] ${
        error
          ? "border-red-300 bg-red-50 text-red-900"
          : "border-sky-200 bg-sky-50 text-sky-900"
      }`}
    >
      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
      <p className="min-w-0 flex-1">
        {code ? (
          <code className="mr-1 rounded bg-white/70 px-1 font-mono text-[10px] font-semibold">
            {code}
          </code>
        ) : null}
        {message}
      </p>
      <button
        type="button"
        onClick={onDismiss}
        className="rounded p-0.5 hover:bg-white/60 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
        aria-label="Dismiss notice"
      >
        <X className="h-3 w-3" aria-hidden />
      </button>
    </div>
  );
}

function WorkflowWorkspace({
  editor,
  reduceMotion,
  dataLabel,
  workflowName,
  shortcutScopeRef,
  settings,
  onSettingsChange,
}: {
  editor: ReturnType<typeof useWorkflowEditor>;
  reduceMotion: boolean;
  dataLabel: string;
  workflowName: string;
  shortcutScopeRef: RefObject<HTMLDivElement | null>;
  settings: EngineSettings;
  onSettingsChange: (settings: EngineSettings) => void;
}) {
  return (
    <div ref={shortcutScopeRef} className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        <WorkflowToolbar editor={editor} reduceMotion={reduceMotion} />
        <p className="text-[10px] text-slate-500" aria-live="polite">
          Data: <span className="font-medium text-slate-700">{dataLabel}</span>
          {" · "}
          {editor.graph.nodes.length} nodes / {editor.graph.edges.length} edges
          {editor.live ? " · live" : " · paused"}
        </p>
      </div>

      {editor.notice ? (
        <Notice notice={editor.notice} onDismiss={editor.dismissNotice} />
      ) : null}

      <div className="grid gap-2 xl:grid-cols-[260px_minmax(0,1fr)_300px]">
        <div className="flex min-h-0 flex-col gap-2 xl:max-h-[calc(100vh-260px)]">
          <WorkflowPalette catalog={editor.catalog} onAdd={editor.addNode} />
          <WorkflowSettings settings={settings} value={settings} onChange={onSettingsChange} onSave={onSettingsChange} />
        </div>
        <div className="flex min-w-0 flex-col gap-2">
          <WorkflowCanvas editor={editor} reduceMotion={reduceMotion} />
          <WorkflowLogs logs={editor.logs} running={editor.running} />
          <WorkflowTreeFallback editor={editor} catalog={editor.catalog} />
        </div>
        <WorkflowInspector editor={editor} workflowName={workflowName} settings={settings} />
      </div>
    </div>
  );
}

export function WorkflowTab({
  wasm,
  sampleSeries,
  dataLabel,
  workflowName,
  active = true,
  initialGraph,
  executor: executorOverride,
  rawInput,
}: WorkflowTabProps) {
  const systemReduceMotion = useReducedMotion();
  const shortcutScopeRef = useRef<HTMLDivElement>(null);
  const [settings, setSettings] = useState<EngineSettings>(() => loadLegacyEngineSettings());
  const [restoredRawInputs, setRestoredRawInputs] = useState<Record<string, unknown>>({});
  const [readOnly, setReadOnly] = useState(false);
  const [multiTabConflict, setMultiTabConflict] = useState(false);
  const [recoveryError, setRecoveryError] = useState<string | null>(null);
  const [recoveryRaw, setRecoveryRaw] = useState<string | null>(null);
  const [persistenceError, setPersistenceError] = useState<string | null>(null);
  const [shareUrl, setShareUrl] = useState<string>("");
  const [shareError, setShareError] = useState<string | null>(null);
  const [templateId, setTemplateId] = useState<string>(listTemplates()[0]?.id ?? "");
  const [exportEmbedInput, setExportEmbedInput] = useState(false);
  const [hydrationVersion, setHydrationVersion] = useState(0);
  const [hydrated, setHydrated] = useState(false);
  const hydratedRef = useRef(false);
  const readOnlyRef = useRef(false);
  const pendingRecomputeRef = useRef(false);
  const restoredInputsAppliedRef = useRef(false);
  const pendingSharedWorkflowSaveRef = useRef<unknown>(null);
  const pendingSharedInputsMapRef = useRef<Record<string, unknown> | null>(null);
  const pendingSharedInputsPersistFailedRef = useRef(false);
  const skipNextAutosaveRef = useRef(0);
  const skipNextInputAutosaveRef = useRef(0);
  const lockHandleRef = useRef<{ release: () => void } | null>(null);
  useEffect(() => { readOnlyRef.current = readOnly; }, [readOnly]);
  const reduceMotion = systemReduceMotion || settings.reduceMotion;
  useEffect(() => {
    if (typeof document === "undefined") return;
    const root = document.documentElement;
    const theme = settings.theme;
    if (theme === "dark") root.classList.add("dark");
    else if (theme === "light") root.classList.remove("dark");
    else root.classList.toggle("dark", window.matchMedia?.("(prefers-color-scheme: dark)")?.matches ?? false);
  }, [settings.theme]);
  const handleSettingsChange = (next: EngineSettings) => {
    if (readOnlyRef.current) return;
    setSettings(next);
    if (typeof indexedDB !== "undefined") {
      void persistSettings(next)
        .then(() => setPersistenceError(null))
        .catch((error: unknown) => {
          const err = error as { code?: string; message?: string };
          setPersistenceError(`[${err?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED}] Settings persistence failed: ${err?.message ?? "could not persist settings"}`);
        });
    }
    if (typeof localStorage !== "undefined") {
      try { localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(next)); } catch { /* ignore */ }
    }
  };
  const localExecutor = useMemo(
    () => createLocalExecutor({ wasm, sampleSeries, rawInput, rawInputs: restoredRawInputs }),
    [wasm, sampleSeries, rawInput, restoredRawInputs],
  );
  const executor = executorOverride ?? localExecutor;
  const editor = useWorkflowEditor({ executor, initialGraph });
  // Persist the active workflow locally and restore on mount (session outputs
  // are never persisted, so a reload recomputes fresh results).
  const storageRef = useRef(new WorkflowStorage());
  const persistenceErrorSetterRef = useRef<(value: string | null) => void>(() => undefined);
  persistenceErrorSetterRef.current = setPersistenceError;
  const autosaveRef = useRef(createAutosave((value) => {
    return (async () => {
      if (readOnlyRef.current || !hydratedRef.current) return;
      try {
        await storageRef.current.saveWorkflow(value);
        broadcastSave({ at: new Date().toISOString() });
        persistenceErrorSetterRef.current(null);
      } catch (error) {
        const err = error as { code?: string; message?: string };
        const code = err?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED;
        persistenceErrorSetterRef.current(`[${code}] Workflow autosave failed: ${err?.message ?? "could not persist workflow"}`);
      }
    })();
  }));
  const inputAutosaveRef = useRef(createAutosave((inputs: unknown) => {
    return (async () => {
      if (readOnlyRef.current || !hydratedRef.current) return;
      if (!inputs || typeof inputs !== "object" || Array.isArray(inputs)) return;
      try {
        for (const [inputId, value] of Object.entries(inputs as Record<string, unknown>)) {
          if (!value || typeof value !== "object") continue;
          const rec = value as Record<string, unknown>;
          const bytes = rec.bytes ?? rec.data ?? rec.buffer;
          const fileName = (rec.fileName ?? rec.name ?? inputId) as string;
          const format = (rec.format ?? rec.mediaType ?? "application/octet-stream") as string;
          if (!(bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes as any) || Object.prototype.toString.call(bytes) === "[object ArrayBuffer]")) {
            throw new WorkflowStorageError(
              STORAGE_ERROR.STORAGE_CORRUPT,
              `Input "${inputId}" has invalid bytes and cannot be persisted`,
            );
          }
          await storageRef.current.saveInput({ inputId, fileName, format, bytes: bytes as ArrayBuffer | ArrayBufferView });
        }
        broadcastSave({ at: new Date().toISOString(), kind: "input" });
        persistenceErrorSetterRef.current(null);
      } catch (error) {
        const err = error as { code?: string; message?: string };
        const code = err?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED;
        persistenceErrorSetterRef.current(`[${code}] Input autosave failed: ${err?.message ?? "could not persist input"}`);
      }
    })();
  }));

  const persistRawInputValue = (value: unknown) => {
    if (!value || typeof value !== "object") return;
    const rec = value as Record<string, unknown>;
    const inputId = typeof rec.inputId === "string" ? rec.inputId : "default";
    const bytes = rec.bytes ?? rec.data ?? rec.buffer;
    const fileName = typeof rec.fileName === "string" ? rec.fileName : (typeof rec.name === "string" ? rec.name : "input");
    const format = typeof rec.format === "string" ? rec.format : (typeof rec.mediaType === "string" ? rec.mediaType : "application/octet-stream");
    if (!(bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes as any)) && Object.prototype.toString.call(bytes) !== "[object ArrayBuffer]") return;
    const record = { inputId, fileName, format, bytes };
    setRestoredRawInputs((prev) => {
      const existing = prev[inputId] as Record<string, unknown> | undefined;
      if (existing && existing.bytes === bytes && existing.fileName === fileName && existing.format === format) {
        return prev;
      }
      return { ...prev, [inputId]: record };
    });
  };

  useEffect(() => {
    if (rawInput === undefined || rawInput === null) return;
    persistRawInputValue(rawInput);
    // Raw input persistence is handled by the debounced restoredRawInputs autosave effect (300ms).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rawInput]);

  useEffect(() => {
    if (typeof indexedDB === "undefined") {
      // Still handle URL fragment even without IndexedDB.
      if (typeof window !== "undefined" && window.location.hash.includes("workflow=")) {
        const parsed = parseWorkflowFromUrl(window.location.href);
        try { window.history.replaceState(null, "", window.location.pathname + window.location.search); } catch { /* ignore */ }
        if (parsed.error) {
          setRecoveryError(parsed.error.message);
        } else if (parsed.workflow && typeof parsed.workflow === "object") {
          skipNextAutosaveRef.current += 1;
          skipNextInputAutosaveRef.current += 1;
          editor.replaceGraph(parsed.workflow as WorkflowGraph);
          if (Array.isArray(parsed.inputs) && parsed.inputs.length > 0) {
            const map: Record<string, unknown> = {};
            for (let i = 0; i < parsed.inputs.length; i++) {
              const item = parsed.inputs[i] as any;
              const id = (item && typeof item === "object" && typeof item.inputId === "string") ? item.inputId : `input-${i + 1}`;
              map[id] = item;
            }
            setRestoredRawInputs(map);
          }
          restoredInputsAppliedRef.current = true;
          pendingRecomputeRef.current = true;
          if (skipNextAutosaveRef.current === 0) {
            skipNextAutosaveRef.current = 1;
          }
          hydratedRef.current = true;
          setHydrated(true);
          setHydrationVersion((v) => v + 1);
          return;
        }
      }
      if (skipNextAutosaveRef.current === 0) {
        skipNextAutosaveRef.current = 1;
      }
      hydratedRef.current = true;
      setHydrated(true);
      return;
    }
    let cancelled = false;
    (async () => {
      let loadFailed = false;
      // Acquire multi-tab lock BEFORE any hydration write/autosave.
      try {
        const h = await acquireWorkflowLock();
        if (cancelled) {
          h.release();
          return;
        }
        lockHandleRef.current = h;
        if (!h.acquired) {
          readOnlyRef.current = true;
          setReadOnly(true);
          setMultiTabConflict(true);
        }
      } catch {
        // ignore lock errors
      }
      // URL fragment recovery: malformed fragment must not corrupt active workflow.
      let urlWorkflowApplied = false;
      let urlInputs: unknown[] = [];
      if (typeof window !== "undefined" && window.location.hash.includes("workflow=")) {
        const parsed = parseWorkflowFromUrl(window.location.href);
        // Always clear the consumed fragment so it cannot re-apply on reload or leave stale state.
        try { window.history.replaceState(null, "", window.location.pathname + window.location.search); } catch { /* ignore */ }
        if (parsed.error) {
          if (!cancelled) {
            // Actionable error only; do not expose the raw fragment as recovery JSON.
            setRecoveryError(parsed.error.message);
            setRecoveryRaw(null);
          }
          // ignore fragment and continue loading stored workflow
        } else if (parsed.workflow && typeof parsed.workflow === "object") {
          // Load shared workflow into editor and persist it as the active workflow
          // (so reload restores it) when not read-only.
          if (!cancelled) {
            skipNextAutosaveRef.current += 1;
            editor.replaceGraph(parsed.workflow as WorkflowGraph);
            urlWorkflowApplied = true;
            urlInputs = Array.isArray(parsed.inputs) ? parsed.inputs : [];
            setShareUrl("");
            setShareError(null);
            setRecoveryRaw(null);
            if (!readOnlyRef.current) {
              try {
                await storageRef.current.saveWorkflow(parsed.workflow);
              } catch (error) {
                const err = error as { code?: string; message?: string };
                setPersistenceError(`[${err?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED}] Shared workflow could not be persisted: ${err?.message ?? "storage error"}`);
                // Defer retry until hydration completes (autosave is gated on hydrated).
                pendingSharedWorkflowSaveRef.current = parsed.workflow;
                skipNextAutosaveRef.current = 0;
              }
            }
          }
        }
      }

      try {
        if (!urlWorkflowApplied && initialGraph === undefined) {
          const stored = await storageRef.current.loadWorkflow();
          // Only apply stored workflow when no URL workflow was applied and no
          // explicit initialGraph prop was provided.
          if (!cancelled && stored && typeof stored === "object") {
            skipNextAutosaveRef.current += 1;
            editor.replaceGraph(stored as WorkflowGraph);
          }
        }
      } catch (error) {
        // Corrupt/migraton-failed stored workflow only blocks when we actually
        // needed it. A valid shared URL or explicit initialGraph takes precedence.
        if (!cancelled && !urlWorkflowApplied && initialGraph === undefined) {
          loadFailed = true;
          const err = error as { code?: string; message?: string };
          const code = err?.code ?? STORAGE_ERROR.STORAGE_CORRUPT;
          setRecoveryError(`[${code}] ${(err?.message ?? "Failed to load workflow")}`);
          // Try to expose raw record for recovery export (without migration).
          try {
            const raw = await (storageRef.current as any).loadRawWorkflowRecord?.();
            if (raw && !cancelled) setRecoveryRaw(JSON.stringify(raw, null, 2));
          } catch {
            // ignore
          }
        }
      }
      try {
        if (urlWorkflowApplied) {
          // Shared URL is authoritative for the workflow itself. When the URL
          // carries embedded input data, merge those inputs into the in-memory
          // state and upsert them into storage WITHOUT clearing unrelated local
          // inputs (clearing would cause data loss). A workflow-only (or flag-
          // only) share must not wipe or replace local inputs.
          const hasSharedInputs = Array.isArray(urlInputs) && urlInputs.length > 0;
          if (hasSharedInputs) {
            inputAutosaveRef.current.cancel();
            const sharedMap: Record<string, unknown> = {};
            for (let i = 0; i < urlInputs.length; i++) {
              const input = urlInputs[i] as any;
              if (!input || typeof input !== "object") continue;
              const id = typeof input.inputId === "string" ? input.inputId : `input-${i + 1}`;
              sharedMap[id] = input;
            }
            // Load existing inputs first so we merge (never wipe) local data.
            let existingMap: Record<string, unknown> = {};
            try {
              const existing = await storageRef.current.listInputs();
              if (Array.isArray(existing)) {
                for (let i = 0; i < existing.length; i++) {
                  const input = existing[i] as any;
                  if (!input || typeof input !== "object") continue;
                  const id = typeof input.inputId === "string" ? input.inputId : `input-${i + 1}`;
                  existingMap[id] = input;
                }
              }
            } catch {
              // ignore; best-effort merge base
            }
            const merged = { ...existingMap, ...sharedMap };
            if (!cancelled) {
              skipNextInputAutosaveRef.current += 1;
              setRestoredRawInputs(merged);
              restoredInputsAppliedRef.current = true;
            }
            if (!readOnlyRef.current && typeof indexedDB !== "undefined") {
              let inputsFailed = false;
              for (const [inputId, value] of Object.entries(sharedMap)) {
                const rec = value as Record<string, unknown>;
                const bytes = rec.bytes ?? rec.data ?? rec.buffer;
                if (!(bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes as any) || Object.prototype.toString.call(bytes) === "[object ArrayBuffer]")) {
                  if (!cancelled) {
                    setPersistenceError(`[${STORAGE_ERROR.STORAGE_CORRUPT}] Shared input "${inputId}" has invalid bytes and cannot be persisted`);
                  }
                  inputsFailed = true;
                  continue;
                }
                try {
                  await storageRef.current.saveInput({
                    inputId,
                    fileName: typeof rec.fileName === "string" ? rec.fileName : inputId,
                    format: typeof rec.format === "string" ? rec.format : "application/octet-stream",
                    bytes: bytes as ArrayBuffer | ArrayBufferView,
                  });
                } catch (error) {
                  const err = error as { code?: string; message?: string };
                  if (!cancelled) {
                    setPersistenceError(`[${err?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED}] Shared input persistence failed: ${err?.message ?? "could not persist input"}`);
                  }
                  inputsFailed = true;
                }
              }
              if (inputsFailed) {
                pendingSharedInputsPersistFailedRef.current = true;
                pendingSharedInputsMapRef.current = merged;
                skipNextInputAutosaveRef.current = 0;
              }
            }
          } else {
            // No embedded input payload in the URL: preserve existing local inputs.
            const inputs = await storageRef.current.listInputs();
            if (!cancelled && Array.isArray(inputs)) {
              const map: Record<string, unknown> = {};
              for (let i = 0; i < inputs.length; i++) {
                const input = inputs[i] as any;
                if (!input || typeof input !== "object") continue;
                const id = typeof input.inputId === "string" ? input.inputId : `input-${i + 1}`;
                map[id] = input;
              }
              skipNextInputAutosaveRef.current += 1;
              setRestoredRawInputs(map);
              restoredInputsAppliedRef.current = true;
            } else if (!cancelled) {
              skipNextInputAutosaveRef.current += 1;
              setRestoredRawInputs({});
              restoredInputsAppliedRef.current = true;
            }
          }
        } else {
          const inputs = await storageRef.current.listInputs();
          if (!cancelled && Array.isArray(inputs)) {
            const map: Record<string, unknown> = {};
            for (let i = 0; i < inputs.length; i++) {
              const input = inputs[i] as any;
              if (!input || typeof input !== "object") continue;
              const id = typeof input.inputId === "string" ? input.inputId : `input-${i + 1}`;
              map[id] = input;
            }
            skipNextInputAutosaveRef.current += 1;
            setRestoredRawInputs(map);
            restoredInputsAppliedRef.current = true;
          } else if (!cancelled) {
            skipNextInputAutosaveRef.current += 1;
            setRestoredRawInputs({});
            restoredInputsAppliedRef.current = true;
          }
        }
      } catch (error) {
        if (!cancelled) {
          restoredInputsAppliedRef.current = true;
          const err = error as { code?: string; message?: string };
          const code = err?.code ?? STORAGE_ERROR.STORAGE_CORRUPT;
          setRecoveryError((prev) => prev ?? `[${code}] ${(err?.message ?? "Failed to load stored inputs")}`);
        }
      }
      if (urlWorkflowApplied && !cancelled && !readOnlyRef.current) {
        broadcastSave({ at: new Date().toISOString(), kind: "shared-url" });
      }
      try {
        const storedSettings = await storageRef.current.loadSettings();
        if (!cancelled && storedSettings && isEngineSettings(storedSettings)) {
          setSettings((prev) => ({ ...prev, ...(storedSettings as EngineSettings) }));
        }
      } catch {
        // ignore
      }
      if (!cancelled) {
        // If load failed due to corruption/migration, do NOT mark hydrated in a way that allows autosave overwrite.
        if (loadFailed) {
          hydratedRef.current = false;
          setHydrated(false);
          // Prevent accidental overwrite from UI interactions, but keep Clear Data available.
          setReadOnly(true);
          readOnlyRef.current = true;
        } else {
          // Prevent hydration-triggered graph autosave from leaking a skip into
          // the first real user edit. If a hydration replace already set a skip,
          // keep it so the hydrated transition consumes it; otherwise add one so
          // the transition does not spuriously persist.
          if (skipNextAutosaveRef.current === 0) {
            skipNextAutosaveRef.current = 1;
          }
          hydratedRef.current = true;
          setHydrated(true);
          // Raw input prop that arrived before hydration is persisted by the
          // debounced restoredRawInputs autosave effect (triggered by hydrated dep).
          // Always recompute fresh results after reload/restore (session outputs are never persisted).
          // Recompute is triggered by the effect once restored inputs/state are committed.
          restoredInputsAppliedRef.current = true;
          pendingRecomputeRef.current = true;
          setHydrationVersion((v) => v + 1);

          // Retry any shared-URL persistence that failed during hydration now
          // that autosave is enabled.
          if (urlWorkflowApplied && !readOnlyRef.current) {
            if (pendingSharedWorkflowSaveRef.current) {
              const wf = pendingSharedWorkflowSaveRef.current;
              pendingSharedWorkflowSaveRef.current = null;
              skipNextAutosaveRef.current = 0;
              void storageRef.current.saveWorkflow(wf).then(() => setPersistenceError(null)).catch((error) => {
                const err = error as { code?: string; message?: string };
                setPersistenceError(`[${err?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED}] Shared workflow could not be persisted: ${err?.message ?? "storage error"}`);
                autosaveRef.current.schedule(wf);
              });
            }
            if (pendingSharedInputsPersistFailedRef.current && pendingSharedInputsMapRef.current) {
              pendingSharedInputsPersistFailedRef.current = false;
              const inputsMap = pendingSharedInputsMapRef.current;
              pendingSharedInputsMapRef.current = null;
              skipNextInputAutosaveRef.current = 0;
              void (async () => {
                for (const [inputId, value] of Object.entries(inputsMap)) {
                  const rec = value as Record<string, unknown>;
                  const bytes = rec.bytes ?? rec.data ?? rec.buffer;
                  if (!(bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes as any) || Object.prototype.toString.call(bytes) === "[object ArrayBuffer]")) continue;
                  try {
                    await storageRef.current.saveInput({
                      inputId,
                      fileName: typeof rec.fileName === "string" ? rec.fileName : inputId,
                      format: typeof rec.format === "string" ? rec.format : "application/octet-stream",
                      bytes: bytes as ArrayBuffer | ArrayBufferView,
                    });
                  } catch (error) {
                    const err = error as { code?: string; message?: string };
                    setPersistenceError(`[${err?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED}] Shared input persistence failed: ${err?.message ?? "could not persist input"}`);
                  }
                }
              })();
            }
          }
        }
      }
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Trigger fresh recompute once restored inputs have been applied to the executor.
  useEffect(() => {
    if (!pendingRecomputeRef.current) return;
    if (!hydratedRef.current) return;
    // Ensure restored inputs are in state (or at least load attempted) before running.
    if (!restoredInputsAppliedRef.current && typeof indexedDB !== "undefined") return;
    pendingRecomputeRef.current = false;
    // Invalidate any stale session outputs and recompute from persisted workflow + raw input.
    editor.invalidateAll();
    editor.runOnce();
  }, [editor, restoredRawInputs, hydrationVersion]);

  useEffect(() => {
    if (typeof indexedDB === "undefined") return;
    if (!hydrated) return;
    if (readOnly) return;
    if (skipNextAutosaveRef.current > 0) {
      skipNextAutosaveRef.current -= 1;
      return;
    }
    autosaveRef.current.schedule(editor.graph);
  }, [editor.graph, readOnly, hydrated]);

  // Persist raw inputs on change (debounced). This covers import/share-restored inputs.
  useEffect(() => {
    if (typeof indexedDB === "undefined") return;
    if (!hydratedRef.current) return;
    if (readOnly) return;
    if (skipNextInputAutosaveRef.current > 0) {
      skipNextInputAutosaveRef.current -= 1;
      return;
    }
    // Do not persist an empty map automatically; explicit clear/import/template
    // paths handle storage clearing to avoid resurrecting stale inputs.
    if (Object.keys(restoredRawInputs).length === 0) return;
    inputAutosaveRef.current.schedule(restoredRawInputs);
  }, [restoredRawInputs, readOnly, hydrated]);

  // Flush any pending autosave on unmount only, so the 300ms debounce is
  // not defeated by flushing on every graph change.
  useEffect(() => {
    return () => {
      void (async () => {
        try {
          await autosaveRef.current.flush();
        } catch {
          // ignore
        }
        try {
          await inputAutosaveRef.current.flush();
        } catch {
          // ignore
        }
        storageRef.current.close();
      })();
    };
  }, []);
  // Broadcast wiring (lock is acquired during hydration to prevent writes before conflict detection).
  useEffect(() => {
    let channel: BroadcastChannel | null = null;
    try {
      channel = createBroadcastChannel();
      if (channel) {
        channel.onmessage = (event: MessageEvent) => {
          const data = event.data as { type?: string; payload?: any; source?: string } | null;
          if (!data || (data.type !== "save" && data.type !== "reload")) return;
          if (data.source && data.source === WORKFLOW_TAB_ID) return;
          // Reload from storage on peer save/reload and recompute fresh (no output reuse).
          void (async () => {
            try {
              const [stored, inputs] = await Promise.all([
                storageRef.current.loadWorkflow(),
                storageRef.current.listInputs().catch(() => []),
              ]);
              if (stored && typeof stored === "object") {
                skipNextAutosaveRef.current += 1;
                editor.invalidateAll();
                editor.replaceGraph(stored as WorkflowGraph);
              }
              if (Array.isArray(inputs)) {
                const map: Record<string, unknown> = {};
                for (let i = 0; i < inputs.length; i++) {
                  const input = inputs[i] as any;
                  if (!input || typeof input !== "object") continue;
                  const id = typeof input.inputId === "string" ? input.inputId : `input-${i + 1}`;
                  map[id] = input;
                }
                skipNextInputAutosaveRef.current += 1;
                setRestoredRawInputs(map);
              } else {
                skipNextInputAutosaveRef.current += 1;
                setRestoredRawInputs({});
              }
              // Trigger fresh recompute after peer update once restored inputs/state are committed.
              restoredInputsAppliedRef.current = true;
              pendingRecomputeRef.current = true;
              setHydrationVersion((v) => v + 1);
            } catch {
              // ignore
            }
          })();
        };
      }
    } catch {
      // ignore
    }
    return () => {
      channel?.close();
      lockHandleRef.current?.release();
      lockHandleRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useWorkflowShortcuts(editor, active && !readOnly, shortcutScopeRef);

  const onApplyTemplate = () => {
    if (readOnly) return;
    const template = listTemplates().find((t) => t.id === templateId);
    const name = template?.name ?? templateId;
    const confirmed = typeof window !== "undefined" && typeof window.confirm === "function"
      ? window.confirm(`Replace the active workflow with template "${name}"? This cannot be undone.`)
      : false;
    if (!confirmed) return;
    try {
      const workflow = applyTemplate(templateId);
      // Cancel pending autosaves so stale workflow/inputs cannot leak after replacement.
      autosaveRef.current.cancel();
      inputAutosaveRef.current.cancel();
      // Persist the template workflow immediately (do not rely on the 300ms graph autosave).
      // Skip the next graph-effect autosave to avoid a redundant write racing with this save.
      skipNextAutosaveRef.current += 1;
      skipNextInputAutosaveRef.current += 1;
      editor.replaceGraph(workflow as WorkflowGraph);
      setRestoredRawInputs({});
      restoredInputsAppliedRef.current = true;
      setShareUrl("");
      setShareError(null);
      setRecoveryError(null);
      editor.invalidateAll();
      // Clear persisted inputs and durably persist the template as the active workflow now.
      // Persist workflow first so a crash cannot restore the old workflow with inputs already cleared.
      if (typeof indexedDB !== "undefined" && !readOnlyRef.current) {
        void (async () => {
          try {
            await storageRef.current.saveWorkflow(workflow);
            await storageRef.current.clearInputs();
            broadcastSave({ at: new Date().toISOString(), kind: "template" });
          } catch (error) {
            // Allow debounced autosave to retry if the immediate persist fails.
            skipNextAutosaveRef.current = 0;
            skipNextInputAutosaveRef.current = 0;
            autosaveRef.current.schedule(workflow);
            // Retry clearing inputs independently so a partial failure cannot
            // leave stale inputs resurrected in storage.
            try {
              await storageRef.current.clearInputs();
            } catch (clearError) {
              const cerr = clearError as { code?: string; message?: string };
              setPersistenceError(`[${cerr?.code ?? STORAGE_ERROR.STORAGE_QUOTA_EXCEEDED}] Template input clear failed: ${cerr?.message ?? "could not clear inputs"}`);
            }
            const err = error as { message?: string; code?: string };
            setRecoveryError(`[${err?.code ?? STORAGE_ERROR.STORAGE_CORRUPT}] ${err?.message ?? "Failed to persist template"}`);
          }
        })();
      }
    } catch (error) {
      const err = error as { message?: string; code?: string };
      setRecoveryError(err?.message ?? `[${STORAGE_ERROR.TEMPLATE_NOT_FOUND}] Template not found`);
    }
  };

  const collectPersistedInputs = async (): Promise<unknown[]> => {
    // Merge in-memory (most current) + persisted storage + current rawInput prop.
    // Used for workflow export embedding so "Include input" exports contain input
    // data even if the debounced autosave hasn't flushed yet or storage is unavailable.
    // URL sharing intentionally does NOT embed input bytes; it uses the `input=1` flag only.
    const map = new Map<string, unknown>();
    // Start with in-memory restored inputs (current session state).
    for (const [id, value] of Object.entries(restoredRawInputs)) {
      if (value && typeof value === "object") map.set(id, value);
    }
    // Include the live rawInput prop if it looks like an input record.
    if (rawInput && typeof rawInput === "object" && !Array.isArray(rawInput)) {
      const rec = rawInput as Record<string, unknown>;
      const bytes = rec.bytes ?? rec.data ?? rec.buffer;
      if (bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes as any) || Object.prototype.toString.call(bytes) === "[object ArrayBuffer]") {
        const id = typeof rec.inputId === "string" ? rec.inputId : "default";
        if (!map.has(id)) map.set(id, rec);
      }
    }
    // Merge persisted records (source of truth across reloads) without overriding
    // in-memory entries for the same id.
    try {
      const stored = await storageRef.current.listInputs();
      if (Array.isArray(stored)) {
        for (const rec of stored) {
          if (!rec || typeof rec !== "object") continue;
          const id = typeof (rec as any).inputId === "string" ? (rec as any).inputId : null;
          if (id && !map.has(id)) map.set(id, rec);
        }
      }
    } catch {
      // fall back to what we have
    }
    return Array.from(map.values());
  };

  const onExport = async (embedInput: boolean) => {
    try {
      const inputs = embedInput ? await collectPersistedInputs() : undefined;
      const json = exportWorkflow(editor.graph, { embedInput, inputs, includeInput: embedInput });
      const blob = new Blob([json], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${resolvedWorkflowName || "workflow"}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (error) {
      const err = error as { message?: string; code?: string };
      setRecoveryError(`[${err?.code ?? STORAGE_ERROR.STORAGE_CORRUPT}] ${err?.message ?? "Export failed"}`);
    }
  };

  const onImportFile = async (file: File | null) => {
    if (!file || readOnly) return;
    // Cancel pending autosaves so stale values cannot race with import persistence.
    autosaveRef.current.cancel();
    inputAutosaveRef.current.cancel();
    const prevGraph = editor.graph;
    const prevInputs = restoredRawInputs;
    let prevStoredInputs: unknown[] = [];
    const canPersist = typeof indexedDB !== "undefined";
    if (canPersist) {
      try {
        prevStoredInputs = await storageRef.current.listInputs();
      } catch {
        prevStoredInputs = [];
      }
    }
    const rollbackStorage = async () => {
      if (!canPersist) return;
      try {
        await storageRef.current.clearInputs();
        for (const item of prevStoredInputs) {
          const rec = item as Record<string, unknown>;
          const bytes = rec.bytes ?? rec.data ?? rec.buffer;
          if (bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes as any) || Object.prototype.toString.call(bytes) === "[object ArrayBuffer]") {
            await storageRef.current.saveInput({
              inputId: typeof rec.inputId === "string" ? rec.inputId : "input-restored",
              fileName: typeof rec.fileName === "string" ? rec.fileName : "input",
              format: typeof rec.format === "string" ? rec.format : "application/octet-stream",
              bytes: bytes as ArrayBuffer | ArrayBufferView,
            });
          }
        }
        await storageRef.current.saveWorkflow(prevGraph);
      } catch {
        // best-effort rollback
      }
    };

    try {
      const text = await file.text();
      // Do not silently fall back to a workflow-only import when the embedded
      // input bundle is corrupt: that would wipe existing inputs. Propagate the
      // validation error instead.
      const bundle = importWorkflowBundle(text);
      const workflow = bundle.workflow;
      const importedInputs = bundle.inputs;
      const nextMap: Record<string, unknown> = {};
      for (let i = 0; i < importedInputs.length; i++) {
        const item = importedInputs[i] as any;
        if (!item || typeof item !== "object" || Array.isArray(item)) {
          throw new WorkflowStorageError(
            STORAGE_ERROR.STORAGE_CORRUPT,
            `Imported embedded input ${i + 1} is invalid: expected an input record object`,
          );
        }
        const id = typeof item.inputId === "string" && item.inputId ? item.inputId : `input-${i + 1}`;
        nextMap[id] = item;
      }

      // Validate embedded inputs before mutating storage or in-memory state.
      for (const [inputId, value] of Object.entries(nextMap)) {
        const rec = value as Record<string, unknown>;
        const bytes = rec.bytes ?? rec.data ?? rec.buffer;
        if (!(bytes instanceof ArrayBuffer || ArrayBuffer.isView(bytes as any) || Object.prototype.toString.call(bytes) === "[object ArrayBuffer]")) {
          throw new WorkflowStorageError(
            STORAGE_ERROR.STORAGE_CORRUPT,
            `Imported embedded input "${inputId}" is missing valid bytes and cannot be persisted`,
          );
        }
      }

      // Persist before committing in-memory state so a mid-import failure cannot
      // leave mixed storage/UI state. Only replace/clear persisted inputs when the
      // import actually carries embedded inputs; workflow-only imports preserve
      // any previously stored raw inputs (no data loss).
      if (canPersist) {
        try {
          if (Object.keys(nextMap).length > 0) {
            await storageRef.current.clearInputs();
            for (const [inputId, value] of Object.entries(nextMap)) {
              const rec = value as Record<string, unknown>;
              const bytes = rec.bytes ?? rec.data ?? rec.buffer as ArrayBuffer | ArrayBufferView;
              await storageRef.current.saveInput({
                inputId,
                fileName: typeof rec.fileName === "string" ? rec.fileName : inputId,
                format: typeof rec.format === "string" ? rec.format : "application/octet-stream",
                bytes,
              });
            }
          }
          await storageRef.current.saveWorkflow(workflow);
        } catch (persistError) {
          await rollbackStorage();
          throw persistError;
        }
      }

      // Commit in-memory state only after persistence succeeded.
      autosaveRef.current.cancel();
      inputAutosaveRef.current.cancel();
      skipNextAutosaveRef.current += 1;
      skipNextInputAutosaveRef.current += 1;
      editor.invalidateAll();
      editor.replaceGraph(workflow as WorkflowGraph);
      setRestoredRawInputs(Object.keys(nextMap).length > 0 ? nextMap : prevInputs);
      restoredInputsAppliedRef.current = true;
      pendingRecomputeRef.current = true;
      setHydrationVersion((v) => v + 1);
      setRecoveryError(null);
      setShareUrl("");
      setShareError(null);
      broadcastSave({ at: new Date().toISOString(), kind: "import" });
    } catch (error) {
      // Ensure no partial autosave commits a mixed import.
      autosaveRef.current.cancel();
      inputAutosaveRef.current.cancel();
      skipNextAutosaveRef.current = 0;
      skipNextInputAutosaveRef.current += 1;
      // Keep previous in-memory state; do not apply partial import.
      setRestoredRawInputs(prevInputs);
      const err = error as { message?: string; code?: string };
      const code = err?.code ?? STORAGE_ERROR.STORAGE_CORRUPT;
      setRecoveryError(`[${code}] ${err?.message ?? "Import failed"}`);
    }
  };

  const onShare = async (includeInput: boolean) => {
    try {
      // URL sharing uses the `input=1` flag only (no embedded input bytes).
      // Input bytes are included only via explicit export embedding.
      const fragment = encodeWorkflowToFragment(editor.graph, { includeInput });
      const url = `${window.location.origin}${window.location.pathname}${fragment}`;
      if (url.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS || fragment.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS) {
        setShareError(`[${STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE}] Share URL exceeds ${WORKFLOW_URL_FRAGMENT_MAX_CHARS} characters`);
        setShareUrl("");
        return;
      }
      setShareUrl(url);
      setShareError(null);
    } catch (error) {
      const err = error as { code?: string; message?: string };
      setShareError(`[${err?.code ?? STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE}] ${err?.message ?? "Share failed"}`);
      setShareUrl("");
    }
  };

  const onClearData = async () => {
    if (multiTabConflict) return;
    const confirmed = typeof window !== "undefined" && typeof window.confirm === "function"
      ? window.confirm("Clear all stored workflow data and reset to an empty workflow?")
      : false;
    if (!confirmed) return;
    try {
      // Cancel pending autosaves so they cannot resurrect cleared data.
      autosaveRef.current.cancel();
      inputAutosaveRef.current.cancel();
      await storageRef.current.clearData();
      // Also clear legacy localStorage settings so stale values do not resurrect after clear.
      if (typeof localStorage !== "undefined") {
        try { localStorage.removeItem(SETTINGS_STORAGE_KEY); } catch { /* ignore */ }
      }
      skipNextAutosaveRef.current += 1;
      skipNextInputAutosaveRef.current += 1;
      editor.replaceGraph({ nodes: [], edges: [] } as WorkflowGraph);
      setRestoredRawInputs({});
      restoredInputsAppliedRef.current = true;
      setSettings({ ...DEFAULT_ENGINE_SETTINGS });
      setRecoveryError(null);
      setRecoveryRaw(null);
      setShareUrl("");
      setShareError(null);
      setReadOnly(false);
      readOnlyRef.current = false;
      hydratedRef.current = true;
      setHydrated(true);
      broadcastSave({ cleared: true });
    } catch (error) {
      const err = error as { message?: string; code?: string };
      setRecoveryError(`[${err?.code ?? STORAGE_ERROR.STORAGE_CORRUPT}] ${err?.message ?? "Clear failed"}`);
    }
  };

  // A new dataset or WASM module invalidates every cached node output: a
  // success from the previous data source must not be reused as fresh.
  const dataSourceRef = useRef({ wasm, sampleSeries });
  useEffect(() => {
    const previous = dataSourceRef.current;
    if (previous.wasm === wasm && previous.sampleSeries === sampleSeries) {
      return;
    }
    dataSourceRef.current = { wasm, sampleSeries };
    editor.invalidateAll();
  }, [editor, sampleSeries, wasm]);
  const label =
    dataLabel ??
    (sampleSeries
      ? `${sampleSeries.label ?? "series"} (${sampleSeries.values.length} samples)`
      : "no dataset loaded");
  const resolvedWorkflowName = workflowName ?? sampleSeries?.label ?? "workflow";
  const shareFragmentTooLarge = useMemo(() => {
    try {
      const fragment = encodeWorkflowToFragment(editor.graph);
      return fragment.length > WORKFLOW_URL_FRAGMENT_MAX_CHARS;
    } catch (error) {
      return (error as { code?: string })?.code === STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE;
    }
  }, [editor.graph]);
  return (
    <ReactFlowProvider>
      {multiTabConflict ? (
        <div role="alert" className="mb-2 rounded border border-amber-300 bg-amber-50 px-2 py-1 text-[11px] text-amber-900">
          Read-only: another tab holds the workflow lock (MULTI_TAB_CONFLICT). Editing is disabled.
        </div>
      ) : null}
      {recoveryError ? (
        <div role="alert" className="mb-2 rounded border border-red-300 bg-red-50 px-2 py-1.5 text-[11px] text-red-900">
          <div className="font-semibold">Workflow storage/recovery error</div>
          <div className="break-words">{recoveryError}</div>
          {recoveryRaw ? (
            <details className="mt-1">
              <summary className="cursor-pointer">Raw stored workflow JSON (recovery export)</summary>
              <textarea
                readOnly
                aria-label="Raw workflow recovery JSON"
                className="mt-1 h-32 w-full rounded border border-red-200 bg-white p-1 font-mono text-[10px]"
                value={recoveryRaw}
              />
              <button
                type="button"
                className="mt-1 rounded border border-red-300 bg-white px-2 py-0.5 text-[10px]"
                onClick={() => {
                  const blob = new Blob([recoveryRaw], { type: "application/json" });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement("a");
                  a.href = url;
                  a.download = "workflow-recovery.json";
                  a.click();
                  URL.revokeObjectURL(url);
                }}
              >
                Download raw JSON
              </button>
            </details>
          ) : null}
          <div className="mt-1 flex gap-2">
            <button
              type="button"
              className="rounded border border-red-300 bg-white px-2 py-0.5 text-[10px]"
              onClick={() => { setRecoveryError(null); setRecoveryRaw(null); }}
            >
              Dismiss
            </button>
            <button
              type="button"
              className="rounded border border-red-300 bg-white px-2 py-0.5 text-[10px]"
              onClick={() => { void onClearData(); }}
              disabled={multiTabConflict}
            >
              Reset storage
            </button>
          </div>
        </div>
      ) : null}
      {persistenceError ? (
        <div role="alert" className="mb-2 rounded border border-red-300 bg-red-50 px-2 py-1.5 text-[11px] text-red-900">
          <div className="font-semibold">Persistence error</div>
          <div className="break-words">{persistenceError}</div>
        </div>
      ) : null}
      <div className="mb-2 flex flex-wrap items-end gap-2 rounded border border-slate-200 bg-slate-50 p-2 text-[11px]">
        <label className="flex flex-col gap-0.5">
          <span className="text-[10px] font-medium text-slate-600">Template</span>
          <select
            aria-label="Starter template"
            value={templateId}
            onChange={(e) => setTemplateId(e.target.value)}
            className="rounded border border-slate-300 bg-white px-1 py-1 text-[11px]"
            disabled={readOnly || !hydrated}
          >
            {listTemplates().map((t) => (
              <option key={t.id} value={t.id}>{t.name}</option>
            ))}
          </select>
        </label>
        <button type="button" className="rounded border border-slate-300 bg-white px-2 py-1 disabled:opacity-50" onClick={onApplyTemplate} disabled={readOnly || !hydrated}>
          Replace with template
        </button>
        <label className="flex items-center gap-1 self-end rounded border border-slate-200 bg-white px-2 py-1 text-[10px] text-slate-700">
          <input
            aria-label="Include input in export"
            type="checkbox"
            checked={exportEmbedInput}
            onChange={(e) => setExportEmbedInput(e.target.checked)}
            disabled={readOnly || !hydrated}
          />
          <span>Include input</span>
        </label>
        <button type="button" className="rounded border border-slate-300 bg-white px-2 py-1 disabled:opacity-50" onClick={() => void onExport(exportEmbedInput)} disabled={readOnly || !hydrated}>
          Export workflow
        </button>
        <label className="flex flex-col gap-0.5">
          <span className="text-[10px] font-medium text-slate-600">Import workflow</span>
          <input
            aria-label="Import workflow JSON"
            type="file"
            accept="application/json,.json"
            disabled={readOnly || !hydrated}
            onChange={(e) => { void onImportFile(e.target.files?.[0] ?? null); e.target.value = ""; }}
            className="text-[10px]"
          />
        </label>
        <button type="button" className="rounded border border-slate-300 bg-white px-2 py-1 disabled:opacity-50" onClick={() => onShare(false)} disabled={readOnly || !hydrated || shareFragmentTooLarge} title={shareFragmentTooLarge ? "Workflow is too large to share as a URL" : undefined}>
          Share link
        </button>
        <button type="button" className="rounded border border-slate-300 bg-white px-2 py-1 disabled:opacity-50" onClick={() => onShare(true)} disabled={readOnly || !hydrated || shareFragmentTooLarge} title={shareFragmentTooLarge ? "Workflow is too large to share as a URL" : undefined}>
          Share link with input
        </button>
        <button type="button" className="rounded border border-red-300 bg-white px-2 py-1 text-red-700 disabled:opacity-50" onClick={() => void onClearData()} disabled={multiTabConflict}>
          Clear data
        </button>
        {shareFragmentTooLarge ? <div role="status" className="w-full text-amber-700">[{STORAGE_ERROR.URL_FRAGMENT_TOO_LARGE}] Workflow is too large to share as a URL (limit {WORKFLOW_URL_FRAGMENT_MAX_CHARS} chars). Link generation is disabled.</div> : null}
        {shareError ? <div role="alert" className="w-full text-red-700">{shareError}</div> : null}
        {shareUrl ? (
          <label className="flex w-full flex-col gap-0.5">
            <span className="text-[10px] font-medium text-slate-600">Share URL</span>
            <input aria-label="Share URL" readOnly value={shareUrl} className="w-full rounded border border-slate-300 bg-white px-1 py-1 font-mono text-[10px]" />
          </label>
        ) : null}
      </div>
      <div style={readOnly ? { pointerEvents: "none", opacity: 0.75 } : undefined} aria-disabled={readOnly ? true : undefined}>
        <WorkflowWorkspace
          editor={editor}
          reduceMotion={reduceMotion}
          dataLabel={label}
          workflowName={resolvedWorkflowName}
          shortcutScopeRef={shortcutScopeRef}
          settings={settings}
          onSettingsChange={handleSettingsChange}
        />
      </div>
    </ReactFlowProvider>
  );
}
