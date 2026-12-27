// Settings panel: engine settings fields, persistence, clear local data,
// storage usage and default output format.

import { useEffect, useRef, useState } from "react";
import { Trash2 } from "lucide-react";

import type { EngineSettings as SharedEngineSettings } from "@/lib/workflow/types";
import { DEFAULT_ENGINE_SETTINGS } from "@/lib/workflow/types";

export type WorkflowSettingsValue = SharedEngineSettings;
export type EngineSettings = WorkflowSettingsValue;
export const DEFAULT_WORKFLOW_SETTINGS: WorkflowSettingsValue = { ...DEFAULT_ENGINE_SETTINGS };
export { DEFAULT_ENGINE_SETTINGS } from "@/lib/workflow/types";

const STORAGE_KEY = "omni:engineSettings";

export function isEngineSettings(value: unknown): value is WorkflowSettingsValue {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const v = value as Record<string, unknown>;
  if (typeof v.timezone !== "string" || v.timezone.trim() === "") return false;
  if (typeof v.seed !== "number" || !Number.isFinite(v.seed)) return false;
  if (typeof v.maxWorkers !== "number" || !Number.isInteger(v.maxWorkers) || v.maxWorkers < 1) return false;
  if (typeof v.debounceMs !== "number" || !Number.isInteger(v.debounceMs) || v.debounceMs < 0) return false;
  if (typeof v.previewMaxPoints !== "number" || !Number.isInteger(v.previewMaxPoints) || v.previewMaxPoints < 1) return false;
  if (v.workBudget !== null && (typeof v.workBudget !== "number" || !Number.isInteger(v.workBudget) || (v.workBudget as number) <= 0)) return false;
  if (v.theme !== "system" && v.theme !== "light" && v.theme !== "dark") return false;
  if (typeof v.reduceMotion !== "boolean") return false;
  if (v.defaultOutputFormat !== undefined && v.defaultOutputFormat !== "csv" && v.defaultOutputFormat !== "tsv" && v.defaultOutputFormat !== "json") return false;
  return true;
}

export function validateEngineSettings(value: unknown): WorkflowSettingsValue | null {
  if (!isEngineSettings(value)) return null;
  return { ...DEFAULT_WORKFLOW_SETTINGS, ...(value as Partial<WorkflowSettingsValue>) };
}

function loadStored(key: string = STORAGE_KEY): WorkflowSettingsValue {
  if (typeof localStorage === "undefined") return { ...DEFAULT_WORKFLOW_SETTINGS };
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return { ...DEFAULT_WORKFLOW_SETTINGS };
    const parsed = JSON.parse(raw);
    const validated = validateEngineSettings(parsed);
    return validated ?? { ...DEFAULT_WORKFLOW_SETTINGS };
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


function NumericSettingField({
  label,
  value,
  onChange,
  onClearError,
}: {
  label: string;
  value: number | null;
  onChange: (value: number | null) => void;
  onClearError?: () => void;
}) {
  const [draft, setDraft] = useState(value === null ? "" : String(value));
  const lastValueRef = useRef(value);

  useEffect(() => {
    if (Object.is(value, lastValueRef.current)) return;
    lastValueRef.current = value;
    setDraft(value === null ? "" : String(value));
  }, [value]);

  return (
    <label className="flex flex-col gap-0.5">
      <span className="text-slate-500">{label}</span>
      <input
        aria-label={label}
        type="text"
        inputMode="decimal"
        value={draft}
        onChange={(e) => {
          setDraft(e.target.value);
          const text = e.target.value.trim();
          if (text === "") {
            onChange(null);
            return;
          }
          const num = Number(text);
          onChange(Number.isFinite(num) ? num : NaN);
        }}
        onBlur={() => {
          setDraft(lastValueRef.current === null ? "" : String(lastValueRef.current));
          onClearError?.();
        }}
        className="h-7 rounded border border-slate-300 px-1.5"
      />
    </label>
  );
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

  const initialSettingsRef = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (!initialSettings) return;
    const sig = JSON.stringify(initialSettings);
    if (sig === initialSettingsRef.current) return;
    initialSettingsRef.current = sig;
    setState((prev) => ({ ...prev, ...initialSettings }));
  }, [initialSettings]);

  useEffect(() => {
    if (settings || value) {
      setState((prev) => ({ ...prev, ...(settings ?? {}), ...(value ?? {}) }));
    }
  }, [settings, value]);

  const update = (patch: Partial<WorkflowSettingsValue>) => {
    const next = { ...state, ...patch };
    if (!isEngineSettings(next)) {
      setError("SETTINGS_INVALID: invalid settings");
      return;
    }
    setError(null);
    setState(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      setError("SETTINGS_INVALID: storage write failed");
    }
    onChange?.(next);
    onSave?.(next);
  };

  const handleClear = () => {
    let failed = false;
    try {
      localStorage.clear();
    } catch {
      try {
        localStorage.removeItem(key);
      } catch {
        failed = true;
      }
    }
    if (failed) setError("SETTINGS_INVALID: storage clear failed");
    else setError(null);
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
        <NumericSettingField
          label="seed"
          value={state.seed}
          onChange={(v) => update({ seed: v as number })}
          onClearError={() => setError(null)}
        />
        <NumericSettingField
          label="maxWorkers"
          value={state.maxWorkers}
          onChange={(v) => update({ maxWorkers: v as number })}
          onClearError={() => setError(null)}
        />
        <NumericSettingField
          label="debounceMs"
          value={state.debounceMs}
          onChange={(v) => update({ debounceMs: v as number })}
          onClearError={() => setError(null)}
        />
        <NumericSettingField
          label="previewMaxPoints"
          value={state.previewMaxPoints}
          onChange={(v) => update({ previewMaxPoints: v as number })}
          onClearError={() => setError(null)}
        />
        <NumericSettingField
          label="workBudget"
          value={state.workBudget}
          onChange={(v) => update({ workBudget: v })}
          onClearError={() => setError(null)}
        />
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
