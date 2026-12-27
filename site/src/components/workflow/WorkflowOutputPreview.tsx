// Output preview: CSV/TSV/JSON/Graph tabs for a selected output port, with
// sampled virtualized table, forecast graph, stale/running/error/empty states
// and explicit downloads.

import { useEffect, useMemo, useState } from "react";
import { Area, AreaChart, CartesianGrid, Legend, Line, LineChart, XAxis, YAxis } from "recharts";
import { Download, Loader2 } from "lucide-react";

import { ChartContainer } from "@/components/ui/chart";
import type { GraphNode } from "@/lib/workflow/types";
import { payloadToSeries, payloadToTable, serializePayload, downloadText, isGraphablePayload, isoTimestamp } from "@/lib/workflow/preview";

export interface WorkflowOutputPreviewProps {
  // Node outputs keyed by port name.
  outputs?: Record<string, unknown>;
  output?: unknown;
  payload?: unknown;
  value?: unknown;
  data?: unknown;
  ports?: string[];
  selectedPort?: string;
  onPortChange?: (port: string) => void;
  maxPoints?: number;
  previewMaxPoints?: number;
  workflowName?: string;
  nodeId?: string;
  node?: GraphNode;
  state?: "idle" | "running" | "stale" | "error" | "empty" | "success";
  stale?: boolean;
  error?: unknown;
  onCancel?: () => void;
  onDownload?: (format: "csv" | "tsv" | "json", port: string) => void;
  onDownloadAll?: () => void;
  downloadAll?: boolean;
}

const TABS = ["CSV", "TSV", "JSON", "Graph"] as const;
type Tab = (typeof TABS)[number];

function errorMessage(error: unknown): string {
  if (!error) return "";
  if (typeof error === "string") return error;
  if (typeof error === "object") {
    const e = error as { code?: string; message?: string };
    if (e.code || e.message) return `${e.code ? e.code + ": " : ""}${e.message ?? ""}`.trim();
  }
  return String(error);
}

export function WorkflowOutputPreview(props: WorkflowOutputPreviewProps) {
  const {
    outputs,
    output,
    payload,
    value,
    data,
    ports: portsProp,
    selectedPort: selectedPortProp,
    onPortChange,
    maxPoints,
    previewMaxPoints,
    workflowName = "workflow",
    nodeId,
    node,
    state,
    stale: staleProp,
    error,
    onCancel,
    onDownload,
    onDownloadAll,
    downloadAll = true,
  } = props;

  const limit = maxPoints ?? previewMaxPoints ?? 2000;
  const resolvedNodeId = nodeId ?? node?.id ?? "node";

  // Resolve ports + payload.
  const resolvedOutputs: Record<string, unknown> = useMemo(() => {
    if (outputs && typeof outputs === "object" && !Array.isArray(outputs)) return outputs as Record<string, unknown>;
    const single = output ?? payload ?? value ?? data;
    if (single !== undefined) {
      // If ports provided, map first port to single payload.
      if (portsProp && portsProp.length > 0) {
        const map: Record<string, unknown> = {};
        map[portsProp[0]] = single;
        return map;
      }
      return { output: single };
    }
    return {};
  }, [outputs, output, payload, value, data, portsProp]);

  const ports = portsProp ?? Object.keys(resolvedOutputs);
  const [internalPort, setInternalPort] = useState<string>(ports[0] ?? "output");
  const selectedPort = selectedPortProp ?? internalPort;
  useEffect(() => {
    if (!ports.includes(selectedPort) && ports.length > 0) {
      const next = ports[0];
      setInternalPort(next);
      onPortChange?.(next);
    }
  }, [ports, selectedPort, onPortChange]);
  const handlePortChange = (next: string) => {
    if (selectedPortProp === undefined) setInternalPort(next);
    onPortChange?.(next);
  };

  const currentPayload = resolvedOutputs[selectedPort];
  const table = useMemo(() => payloadToTable(currentPayload, limit), [currentPayload, limit]);
  const graphable = isGraphablePayload(currentPayload);
  const series = useMemo(() => payloadToSeries(currentPayload), [currentPayload]);

  const [tab, setTab] = useState<Tab>("CSV");
  const running = state === "running";
  const stale = staleProp || state === "stale";
  const hasError = state === "error" || !!error;
  const isEmpty = !running && !hasError && table.rows.length === 0;

  const handleDownload = (format: "csv" | "tsv" | "json") => {
    if (onDownload) {
      onDownload(format, selectedPort);
      return;
    }
    try {
      const text = serializePayload(currentPayload, format);
      const mime = format === "json" ? "application/json" : "text/plain";
      const filename = `${workflowName}__${resolvedNodeId}__${selectedPort}.${format}`;
      downloadText(filename, text, mime);
    } catch {
      if (typeof window !== "undefined") {
        window.alert("DOWNLOAD_FAILED");
      }
    }
  };

  const handleDownloadAll = () => {
    if (onDownloadAll) {
      onDownloadAll();
      return;
    }
    const bundle: Record<string, unknown> = {};
    for (const port of ports) {
      bundle[port] = resolvedOutputs[port];
    }
    const text = JSON.stringify(bundle, null, 2);
    downloadText(`${workflowName}__${resolvedNodeId}__all.json`, text, "application/json");
  };

  return (
    <section aria-label="Output preview" className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <label className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
          Output port
          <select
            aria-label="Output port"
            value={selectedPort}
            onChange={(e) => handlePortChange(e.target.value)}
            className="ml-2 h-7 rounded border border-slate-300 bg-white px-1.5 text-[11px]"
          >
            {ports.length === 0 ? <option value="output">output</option> : ports.map((p) => (
              <option key={p} value={p}>{p}</option>
            ))}
          </select>
        </label>
        {stale ? (
          <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[9px] font-semibold text-amber-800" aria-label="stale">
            stale
          </span>
        ) : null}
      </div>

      {hasError ? (
        <div className="rounded border border-red-200 bg-red-50 px-1.5 py-1 text-[10px] text-red-800" role="alert">
          {errorMessage(error) || "Preview failed"}
        </div>
      ) : null}
      {!hasError && currentPayload === undefined && ports.length > 0 ? (
        <div className="rounded border border-red-200 bg-red-50 px-1.5 py-1 text-[10px] text-red-800" role="alert">
          PORT_NOT_FOUND: {selectedPort}
        </div>
      ) : null}

      {running ? (
        <div className="flex items-center gap-2 text-[10px] text-slate-600" role="status">
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
          Running…
          {onCancel ? (
            <button type="button" onClick={onCancel} className="rounded border border-slate-300 px-1.5 py-0.5 text-[10px]">
              Cancel
            </button>
          ) : null}
        </div>
      ) : null}

      <div role="tablist" aria-label="Preview format" className="flex gap-1">
        {TABS.map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className={`rounded border px-2 py-0.5 text-[10px] font-semibold ${tab === t ? "border-sky-500 bg-sky-50 text-sky-800" : "border-slate-300 bg-white text-slate-600"}`}
          >
            {t}
          </button>
        ))}
      </div>

      <div role="tabpanel" aria-label={`${tab} preview`} className="rounded border border-slate-200 bg-white p-2">
        {isEmpty ? (
          <p className="text-[10px] text-slate-500">No rows</p>
        ) : tab === "JSON" ? (
          <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-all font-mono text-[9px] text-slate-700">
            {serializePayload(currentPayload, "json")}
          </pre>
        ) : tab === "Graph" ? (
          graphable ? (
            <div className="h-48 w-full">
              {series.length > 1 || (series[0]?.lower && series[0]?.upper) ? (
                <ChartContainer config={{}} className="aspect-auto h-48 w-full">
                  <AreaChart data={series[0]?.timestamps.map((ts, i) => {
                    const row: Record<string, unknown> = { t: isoTimestamp(ts) };
                    series.forEach((s) => { row[s.name] = s.values[i] ?? null; });
                    const s0 = series[0];
                    if (s0.lower) row.lower = s0.lower[i] ?? null;
                    if (s0.upper) row.upper = s0.upper[i] ?? null;
                    return row;
                  }) ?? []}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="t" minTickGap={40} />
                    <YAxis width={48} />
                    {series[0]?.lower && series[0]?.upper ? (
                      <Area dataKey="upper" stroke="none" fill="hsl(var(--chart-1))" fillOpacity={0.15} />
                    ) : null}
                    {series.map((s) => (
                      <Line key={s.name} dataKey={s.name} type="monotone" dot={false} stroke="hsl(var(--chart-2))" />
                    ))}
                    <Legend />
                  </AreaChart>
                </ChartContainer>
              ) : (
                <ChartContainer config={{}} className="aspect-auto h-48 w-full">
                  <LineChart data={series[0]?.timestamps.map((ts, i) => ({ t: isoTimestamp(ts), value: series[0].values[i] ?? null })) ?? []}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="t" minTickGap={40} />
                    <YAxis width={48} />
                    <Line dataKey="value" type="monotone" dot={false} />
                  </LineChart>
                </ChartContainer>
              )}
            </div>
          ) : (
            <p className="text-[10px] text-slate-500">Graph not supported for this output</p>
          )
        ) : (
          <div className="max-h-48 overflow-auto">
            <table className="w-full text-[10px]">
              <thead>
                <tr>
                  {table.columns.map((c) => (
                    <th key={c.key} className="border-b px-1 py-0.5 text-left font-semibold">{c.label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {table.rows.length === 0 ? (
                  <tr><td colSpan={table.columns.length || 1} className="px-1 py-2 text-center text-slate-500">No rows</td></tr>
                ) : (
                  table.rows.map((row, i) => (
                    <tr key={i}>
                      {table.columns.map((c) => (
                        <td key={c.key} className="border-b px-1 py-0.5 font-mono">
                          {row[c.key] === null || row[c.key] === undefined ? "" : String(row[c.key])}
                        </td>
                      ))}
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-1">
        <button type="button" onClick={() => handleDownload("csv")} className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium">
          <Download className="h-3 w-3" aria-hidden /> Download CSV
        </button>
        <button type="button" onClick={() => handleDownload("tsv")} className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium">
          <Download className="h-3 w-3" aria-hidden /> Download TSV
        </button>
        <button type="button" onClick={() => handleDownload("json")} className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium">
          <Download className="h-3 w-3" aria-hidden /> Download JSON
        </button>
        {downloadAll && ports.length > 1 ? (
          <button type="button" onClick={handleDownloadAll} className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium">
            <Download className="h-3 w-3" aria-hidden /> Download all
          </button>
        ) : null}
      </div>
    </section>
  );
}

export default WorkflowOutputPreview;
