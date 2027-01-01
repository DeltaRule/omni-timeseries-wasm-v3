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
import { WorkflowStorage, createAutosave, acquireWorkflowLock, createBroadcastChannel, broadcastSave, saveSettings as persistSettings } from "@/lib/workflow/persistence";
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

function loadEngineSettings(): EngineSettings {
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
  const [settings, setSettings] = useState<EngineSettings>(() => loadEngineSettings());
  const [restoredRawInputs, setRestoredRawInputs] = useState<Record<string, unknown>>({});
  const [readOnly, setReadOnly] = useState(false);
  const [multiTabConflict, setMultiTabConflict] = useState(false);
  const hydratedRef = useRef(false);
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
    setSettings(next);
    if (typeof indexedDB !== "undefined") {
      void persistSettings(next).catch(() => undefined);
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
  const autosaveRef = useRef(createAutosave((value) => {
    return (async () => {
      if (readOnly) return;
      try {
        await storageRef.current.saveWorkflow(value);
        broadcastSave({ at: new Date().toISOString() });
      } catch {
        // ignore
      }
    })();
  }));
  useEffect(() => {
    if (typeof indexedDB === "undefined") {
      hydratedRef.current = true;
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const stored = await storageRef.current.loadWorkflow();
        if (!cancelled && stored && typeof stored === "object") {
          editor.replaceGraph(stored as WorkflowGraph);
        }
      } catch {
        // ignore corrupt storage; recovery handled elsewhere
      }
      try {
        const inputs = await storageRef.current.listInputs();
        if (!cancelled && Array.isArray(inputs)) {
          const map: Record<string, unknown> = {};
          for (const input of inputs) {
            if (!input || typeof input !== "object") continue;
            const id = (input as { inputId?: unknown }).inputId;
            if (typeof id !== "string") continue;
            map[id] = input;
          }
          if (!cancelled) setRestoredRawInputs(map);
        }
      } catch {
        // ignore
      }
      try {
        const storedSettings = await storageRef.current.loadSettings();
        if (!cancelled && storedSettings && isEngineSettings(storedSettings)) {
          setSettings((prev) => ({ ...prev, ...(storedSettings as EngineSettings) }));
        }
      } catch {
        // ignore
      }
      if (!cancelled) hydratedRef.current = true;
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    if (typeof indexedDB === "undefined") return;
    if (!hydratedRef.current) return;
    if (readOnly) return;
    autosaveRef.current.schedule(editor.graph);
  }, [editor.graph, readOnly]);
  // Flush any pending autosave on unmount only, so the 300ms debounce is
  // not defeated by flushing on every graph change.
  useEffect(() => {
    return () => {
      void autosaveRef.current.flush();
    };
  }, []);
  // Multi-tab lock + broadcast wiring.
  useEffect(() => {
    if (typeof navigator === "undefined") return;
    let cancelled = false;
    let handle: { acquired: boolean; conflict: boolean; release: () => void } | null = null;
    let channel: BroadcastChannel | null = null;
    (async () => {
      try {
        const h = await acquireWorkflowLock();
        if (cancelled) {
          h.release();
          return;
        }
        handle = h;
        if (!h.acquired) {
          setReadOnly(true);
          setMultiTabConflict(true);
        }
      } catch {
        // ignore
      }
      try {
        channel = createBroadcastChannel();
        if (channel) {
          channel.onmessage = (event: MessageEvent) => {
            const data = event.data as { type?: string } | null;
            if (!data || (data.type !== "save" && data.type !== "reload")) return;
            // Reload from storage on peer save/reload.
            storageRef.current.loadWorkflow().then((stored) => {
              if (stored && typeof stored === "object") {
                editor.replaceGraph(stored as WorkflowGraph);
              }
            }).catch(() => undefined);
          };
        }
      } catch {
        // ignore
      }
    })();
    return () => {
      cancelled = true;
      handle?.release();
      channel?.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useWorkflowShortcuts(editor, active, shortcutScopeRef);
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
  return (
    <ReactFlowProvider>
      {multiTabConflict ? (
        <div role="alert" className="mb-2 rounded border border-amber-300 bg-amber-50 px-2 py-1 text-[11px] text-amber-900">
          Read-only: another tab holds the workflow lock (MULTI_TAB_CONFLICT).
        </div>
      ) : null}
      <WorkflowWorkspace
        editor={editor}
        reduceMotion={reduceMotion}
        dataLabel={label}
        workflowName={resolvedWorkflowName}
        shortcutScopeRef={shortcutScopeRef}
        settings={settings}
        onSettingsChange={handleSettingsChange}
      />
    </ReactFlowProvider>
  );
}
