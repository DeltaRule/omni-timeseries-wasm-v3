// Run logs and timings. `role="log"` + `aria-live="polite"` announces new
// entries; level badges are text, never colour-only.

import { useMemo, useState } from "react";
import { ScrollText } from "lucide-react";

import type { LogLevel, WorkflowLogEntry } from "@/lib/workflow/runtime";

import { formatDuration } from "./workflow-meta";

const LEVEL_CLASSES: Record<LogLevel, string> = {
  debug: "bg-slate-100 text-slate-700",
  info: "bg-sky-100 text-sky-800",
  warn: "bg-amber-100 text-amber-800",
  error: "bg-red-100 text-red-800",
};

function formatTime(timestamp: number): string {
  const date = new Date(timestamp);
  const pad = (value: number, size = 2) => String(value).padStart(size, "0");
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(
    date.getSeconds(),
  )}.${pad(date.getMilliseconds(), 3)}`;
}

export function WorkflowLogs({
  logs,
  running,
}: {
  logs: readonly WorkflowLogEntry[];
  running: boolean;
}) {
  const [level, setLevel] = useState<"all" | LogLevel>("all");
  const filtered = useMemo(
    () => (level === "all" ? logs : logs.filter((entry) => entry.level === level)),
    [level, logs],
  );
  const visible = filtered.slice(-100);
  return (
    <details open className="rounded-lg border border-slate-200 bg-white">
      <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-xs font-semibold text-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500">
        <ScrollText className="h-3.5 w-3.5" aria-hidden />
        Logs &amp; timings
        <span className="rounded-full bg-slate-100 px-1.5 text-[9px] font-medium text-slate-600">
          {logs.length}
        </span>
        <span
          className={`ml-auto inline-flex items-center gap-1 rounded-full px-1.5 py-0.5 text-[9px] font-semibold ${
            running ? "bg-sky-100 text-sky-800" : "bg-slate-100 text-slate-600"
          }`}
          aria-live="polite"
        >
          {running ? "running" : "idle"}
        </span>
        <label className="sr-only" htmlFor="workflow-log-level">
          Filter log level
        </label>
        <select
          id="workflow-log-level"
          value={level}
          onClick={(event) => event.stopPropagation()}
          onChange={(event) => setLevel(event.target.value as "all" | LogLevel)}
          className="h-6 rounded border border-slate-300 bg-white px-1 text-[10px] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200"
        >
          <option value="all">all levels</option>
          <option value="info">info</option>
          <option value="warn">warn</option>
          <option value="error">error</option>
          <option value="debug">debug</option>
        </select>
      </summary>
      <div
        role="log"
        aria-live="polite"
        aria-label="Workflow run log"
        className="max-h-48 overflow-y-auto border-t border-slate-200 px-2 py-1"
      >
        {visible.length === 0 ? (
          <p className="px-1 py-3 text-center text-[11px] text-slate-500">
            No log entries yet. Press Run or enable Live.
          </p>
        ) : (
          <ol className="space-y-0.5">
            {visible.map((entry) => (
              <li
                key={entry.id}
                className="flex items-start gap-1.5 rounded px-1 py-0.5 text-[10px] odd:bg-slate-50"
              >
                <time
                  dateTime={new Date(entry.timestamp).toISOString()}
                  className="shrink-0 font-mono text-slate-500"
                >
                  {formatTime(entry.timestamp)}
                </time>
                <span
                  className={`shrink-0 rounded px-1 text-[9px] font-semibold uppercase ${LEVEL_CLASSES[entry.level]}`}
                >
                  {entry.level}
                </span>
                {entry.nodeId ? (
                  <span className="shrink-0 font-mono text-slate-500">
                    {entry.nodeId}
                  </span>
                ) : null}
                <span className="min-w-0 flex-1 text-slate-700">{entry.message}</span>
                {entry.durationMs !== undefined ? (
                  <span className="shrink-0 font-mono text-slate-500">
                    {formatDuration(entry.durationMs)}
                  </span>
                ) : null}
              </li>
            ))}
          </ol>
        )}
      </div>
    </details>
  );
}
