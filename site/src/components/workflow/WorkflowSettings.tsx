// Settings panel: engine settings fields, persistence, clear local data,
// storage usage and default output format.

import { useEffect, useState } from "react";
import { Trash2 } from "lucide-react";

import type { EngineSettings as SharedEngineSettings } from "@/lib/workflow/types";
import { DEFAULT_ENGINE_SETTINGS } from "@/lib/workflow/types";

export type WorkflowSettingsValue = SharedEngineSettings;
export type EngineSettings = WorkflowSettingsValue;
export const DEFAULT_WORKFLOW_SETTINGS: WorkflowSettingsValue = { ...DEFAULT_ENGINE_SETTINGS };
export { DEFAULT_ENGINE_SETTINGS } from "@/lib/workflow/types";

const STORAGE_KEY = "omni:engineSettings";

function loadStored(key: string = STORAGE_KEY): WorkflowSettingsValue {
  if (typeof localStorage === "undefined") return { ...DEFAULT_WORKFLOW_SETTINGS };
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return { ...DEFAULT_WORKFLOW_SETTINGS };
    const parsed = JSON.parse(raw);
    return { ...DEFAULT_WORKFLOW_SETTINGS, ...parsed };
  } catch {
    return { ...DEFAULT_WORKFLOW_SETTINGS };
  }
}

function calculateStorageUsage(storage: Storage = (typeof localStorage !== "undefined" ? localStorage : undefined as unknown as Storage)): number {
  if (!storage) return 0;
  let total = 0;
  for (let i = 0; i < storage.length; i += 1) {
    const key = storage.key(i);
    if (key === null) continue;
    const value = storage.getItem(key) ?? "";
    // UTF-16 storage: 2 bytes per char for key and value.
    total += (key.length + value.length) * 2;
  }
  return total;
}

export interface WorkflowSettingsProps {
  settings?: Partial<WorkflowSettingsValue>;
  initialSettings?: Partial<WorkflowSettingsValue>;
  value?: Partial<WorkflowSettingsValue>;
  onChange?: (settings: WorkflowSettingsValue) => void;
  onSave?: (settings: WorkflowSettingsValue) => void;
  onClearData?: () => void;
  clearLocalData?: () => void;
  storageUsage?: number;
  storageKey?: string;
}

export function WorkflowSettings(props: WorkflowSettingsProps) {
  const {
    settings,
    initialSettings,
    value,
    onChange,
    onSave,
    onClearData,
    clearLocalData,
    storageUsage,
    storageKey,
  } = props;
  const key = storageKey ?? STORAGE_KEY;
  const [error, setError] = useState<string | null>(null);
  const [state, setState] = useState<WorkflowSettingsValue>(() => {
    const base = loadStored(key);
    return { ...base, ...(initialSettings ?? {}), ...(settings ?? {}), ...(value ?? {}) };
  });

  useEffect(() => {
    if (settings || value) {
      setState((prev) => ({ ...prev, ...(settings ?? {}), ...(value ?? {}) }));
    }
  }, [settings, value]);

  const update = (patch: Partial<WorkflowSettingsValue>) => {
    const next = { ...state, ...patch };
    // basic validation
    let err: string | null = null;
    if (!next.timezone || next.timezone.trim() === "") err = "SETTINGS_INVALID: timezone must not be empty";
    else if (!Number.isFinite(next.seed)) err = "SETTINGS_INVALID: seed must be a number";
    else if (!Number.isInteger(next.maxWorkers) || next.maxWorkers < 1) err = "SETTINGS_INVALID: maxWorkers must be at least 1";
    else if (!Number.isInteger(next.debounceMs) || next.debounceMs < 0) err = "SETTINGS_INVALID: debounceMs must be non-negative";
    else if (!Number.isInteger(next.previewMaxPoints) || next.previewMaxPoints < 1) err = "SETTINGS_INVALID: previewMaxPoints must be at least 1";
    else if (next.workBudget !== null && (!Number.isInteger(next.workBudget) || next.workBudget <= 0)) err = "SETTINGS_INVALID: workBudget must be positive or null";
    if (err) {
      setError(err);
      return;
    }
    setError(null);
    setState(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      /* ignore */
    }
    onChange?.(next);
    onSave?.(next);
  };

  const handleClear = () => {
    try {
      localStorage.clear();
    } catch {
      /* ignore */
    }
    setError(null);
    setState({ ...DEFAULT_WORKFLOW_SETTINGS });
    onClearData?.();
    clearLocalData?.();
  };

  const usage = storageUsage ?? (typeof localStorage !== "undefined" ? calculateStorageUsage(localStorage) : 0);

  return (
    <section aria-label="Settings" className="space-y-2 rounded-lg border border-slate-200 bg-white p-3">
      <h2 className="text-xs font-semibold text-slate-800">Settings</h2>
      <div className="grid grid-cols-2 gap-2 text-[11px]">
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">timezone</span>
          <input
            aria-label="timezone"
            value={state.timezone}
            onChange={(e) => update({ timezone: e.target.value })}
            className="h-7 rounded border border-slate-300 px-1.5"
          />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">seed</span>
          <input
            aria-label="seed"
            type="number"
            value={state.seed}
            onChange={(e) => update({ seed: Number(e.target.value) })}
            className="h-7 rounded border border-slate-300 px-1.5"
          />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">maxWorkers</span>
          <input
            aria-label="maxWorkers"
            type="number"
            value={state.maxWorkers}
            onChange={(e) => update({ maxWorkers: Number(e.target.value) })}
            className="h-7 rounded border border-slate-300 px-1.5"
          />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">debounceMs</span>
          <input
            aria-label="debounceMs"
            type="number"
            value={state.debounceMs}
            onChange={(e) => update({ debounceMs: Number(e.target.value) })}
            className="h-7 rounded border border-slate-300 px-1.5"
          />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">previewMaxPoints</span>
          <input
            aria-label="previewMaxPoints"
            type="number"
            value={state.previewMaxPoints}
            onChange={(e) => update({ previewMaxPoints: Number(e.target.value) })}
            className="h-7 rounded border border-slate-300 px-1.5"
          />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">workBudget</span>
          <input
            aria-label="workBudget"
            type="number"
            value={state.workBudget ?? ""}
            onChange={(e) => update({ workBudget: e.target.value === "" ? null : Number(e.target.value) })}
            className="h-7 rounded border border-slate-300 px-1.5"
          />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">theme</span>
          <select
            aria-label="theme"
            value={state.theme}
            onChange={(e) => update({ theme: e.target.value as WorkflowSettingsValue["theme"] })}
            className="h-7 rounded border border-slate-300 px-1.5"
          >
            <option value="system">system</option>
            <option value="light">light</option>
            <option value="dark">dark</option>
          </select>
        </label>
        <label className="flex items-center gap-1.5">
          <input
            aria-label="reduceMotion"
            type="checkbox"
            checked={state.reduceMotion}
            onChange={(e) => update({ reduceMotion: e.target.checked })}
          />
          <span className="text-slate-500">reduceMotion</span>
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="text-slate-500">default output format</span>
          <select
            aria-label="default output format"
            value={state.defaultOutputFormat ?? "csv"}
            onChange={(e) => update({ defaultOutputFormat: e.target.value as "csv" | "tsv" | "json" })}
            className="h-7 rounded border border-slate-300 px-1.5"
          >
            <option value="csv">csv</option>
            <option value="tsv">tsv</option>
            <option value="json">json</option>
          </select>
        </label>
      </div>
      {error ? (
        <div className="text-[10px] text-red-700" role="alert">{error}</div>
      ) : null}
      <div className="text-[10px] text-slate-500">
        Storage usage: {usage} bytes
      </div>
      <button
        type="button"
        onClick={handleClear}
        className="inline-flex items-center gap-1 rounded border border-red-300 bg-red-50 px-1.5 py-0.5 text-[10px] font-medium text-red-800"
      >
        <Trash2 className="h-3 w-3" aria-hidden /> Clear local data
      </button>
    </section>
  );
}

export default WorkflowSettings;
