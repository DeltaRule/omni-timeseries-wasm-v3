// Output preview: CSV/TSV/JSON/Graph tabs for a selected output port, with
// sampled virtualized table, forecast graph, stale/running/error/empty states
// and explicit downloads.

import { useEffect, useMemo, useRef, useState } from "react";
import { Area, ComposedChart, CartesianGrid, Legend, Line, LineChart, XAxis, YAxis } from "recharts";
import { Download, Loader2 } from "lucide-react";

import { ChartContainer } from "@/components/ui/chart";
import type { GraphNode } from "@/lib/workflow/types";
import {
  payloadToSeries,
  payloadToTable,
  payloadRowCount,
  serializePayload,
  downloadText,
  buildDownloadFilename,
  isGraphablePayload,
  buildGraphChartData,
} from "@/lib/workflow/preview";

export interface WorkflowOutputPreviewProps {
  // Node outputs keyed by port name.
  outputs?: Record<string, unknown>;
  output?: unknown;
  payload?: unknown;
  value?: unknown;
  data?: unknown;
  ports?: string[];
  /** Ports available to "Download all" (defaults to ports/all outputs). */
  downloadPorts?: string[];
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
  onDownloadAll?: (format: "csv" | "tsv" | "json") => void;
  downloadAll?: boolean;
  defaultOutputFormat?: "csv" | "tsv" | "json";
}

const TABS = ["CSV", "TSV", "JSON", "Graph"] as const;
const SERIES_COLORS = ["#2563eb", "#16a34a", "#dc2626", "#d97706", "#7c3aed", "#0891b2"];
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

interface VirtualTableProps {
  table: ReturnType<typeof payloadToTable>;
}

function VirtualTable({ table }: VirtualTableProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  useEffect(() => {
    setScrollTop(0);
    if (containerRef.current) containerRef.current.scrollTop = 0;
  }, [table]);
  const rowHeight = 22;
  const fallbackViewport = 192;
  const viewportHeight = containerRef.current?.clientHeight || fallbackViewport;
  const visibleCount = Math.ceil(viewportHeight / rowHeight) + 6;
  const startIndex = Math.max(0, Math.floor(scrollTop / rowHeight) - 2);
  const endIndex = Math.min(table.rows.length, startIndex + visibleCount);
  const topPadding = startIndex * rowHeight;
  const bottomPadding = Math.max(0, (table.rows.length - endIndex) * rowHeight);

  return (
    <div
      ref={containerRef}
      className="max-h-48 overflow-auto"
      onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}
      aria-label="Preview table"
      data-testid="virtualized-table"
    >
      <table className="w-full text-[10px]" aria-rowcount={table.rows.length}>
        <thead>
          <tr aria-rowindex={1}>
            {table.columns.map((c) => (
              <th key={c.key} id={`col-${c.key}`} className="border-b px-1 py-0.5 text-left font-semibold" scope="col">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {topPadding > 0 ? (
            <tr aria-hidden="true" style={{ height: topPadding }}>
              <td colSpan={table.columns.length || 1} />
            </tr>
          ) : null}
          {table.rows.slice(startIndex, endIndex).map((row, i) => (
            <tr key={startIndex + i} style={{ height: rowHeight }} aria-rowindex={startIndex + i + 2}>
              {table.columns.map((c) => (
                <td key={c.key} headers={`col-${c.key}`} className="border-b px-1 py-0.5 font-mono">
                  {row[c.key] === null || row[c.key] === undefined ? "" : String(row[c.key])}
                </td>
              ))}
            </tr>
          ))}
          {bottomPadding > 0 ? (
            <tr aria-hidden="true" style={{ height: bottomPadding }}>
              <td colSpan={table.columns.length || 1} />
            </tr>
          ) : null}
          {table.rows.length === 0 ? (
            <tr>
              <td colSpan={table.columns.length || 1} className="px-1 py-2 text-center text-slate-500">
                No rows
              </td>
            </tr>
          ) : null}
        </tbody>
      </table>
    </div>
  );
}

export function WorkflowOutputPreview(props: WorkflowOutputPreviewProps) {
  const {
    outputs,
    output,
    payload,
    value,
    data,
    ports: portsProp,
    downloadPorts: downloadPortsProp,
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
    defaultOutputFormat,
  } = props;

  const rawLimit = maxPoints ?? previewMaxPoints ?? 2000;
  const limit = Number.isFinite(rawLimit) && rawLimit >= 0 ? Math.floor(rawLimit) : 2000;
  const resolvedNodeId = nodeId ?? node?.id ?? "node";

  // Resolve ports + payload.
  const resolvedOutputs: Record<string, unknown> = useMemo(() => {
    if (outputs && typeof outputs === "object" && !Array.isArray(outputs)) return outputs as Record<string, unknown>;
    const single = output ?? payload ?? value ?? data;
    if (single !== undefined) {
      if (Array.isArray(portsProp) && portsProp.length > 0) {
        const map: Record<string, unknown> = {};
        map[portsProp[0]] = single;
        return map;
      }
      if (portsProp === undefined) {
        return { output: single };
      }
      return {};
    }
    return {};
  }, [outputs, output, payload, value, data, portsProp]);

  const ports = useMemo(() => (portsProp !== undefined ? portsProp : Object.keys(resolvedOutputs)), [portsProp, resolvedOutputs]);
  const [internalPort, setInternalPort] = useState<string>(ports[0] ?? "");
  const selectedPortRaw = selectedPortProp ?? internalPort;
  // Respect a controlled selectedPort verbatim, including invalid ones, so
  // that the PORT_NOT_FOUND state stays reachable. Only the uncontrolled
  // (internal) port is auto-corrected to a valid port.
  // When an explicit (possibly filtered) port list is empty, do not fall
  // back to a stale/hidden output.
  const selectedPort = (() => {
    if (portsProp !== undefined && ports.length === 0) {
      // Controlled selection must remain reachable for PORT_NOT_FOUND.
      if (selectedPortProp !== undefined) return selectedPortProp;
      // Uncontrolled: explicit empty port list means no visible outputs.
      return "";
    }
    if (selectedPortProp !== undefined) return selectedPortProp;
    if (ports.length > 0 && !ports.includes(selectedPortRaw)) return ports[0];
    return selectedPortRaw;
  })();
  useEffect(() => {
    if (selectedPortProp !== undefined) return;
    if (ports.length === 0) {
      if (internalPort !== "") {
        setInternalPort("");
        onPortChange?.("");
      }
      return;
    }
    if (!ports.includes(internalPort)) {
      const next = ports[0];
      setInternalPort(next);
      onPortChange?.(next);
    }
  }, [ports, internalPort, selectedPortProp, onPortChange]);
  const handlePortChange = (next: string) => {
    if (selectedPortProp === undefined) setInternalPort(next);
    onPortChange?.(next);
  };

  const currentPayload = selectedPort ? resolvedOutputs[selectedPort] : undefined;
  const outputProduced =
    selectedPort !== "" &&
    Object.prototype.hasOwnProperty.call(resolvedOutputs, selectedPort) &&
    resolvedOutputs[selectedPort] !== undefined;
  const table = useMemo(() => {
    try {
      return payloadToTable(currentPayload, limit);
    } catch {
      return { columns: [], rows: [] };
    }
  }, [currentPayload, limit]);
  const totalRowCount = useMemo(() => {
    try {
      return payloadRowCount(currentPayload);
    } catch {
      return table.rows.length;
    }
  }, [currentPayload, table.rows.length]);
  const sampled = totalRowCount > table.rows.length;
  const graphable = isGraphablePayload(currentPayload);
  const series = useMemo(() => payloadToSeries(currentPayload), [currentPayload]);

  const initialTab = (defaultOutputFormat?.toUpperCase() as Tab | undefined);
  const [tab, setTab] = useState<Tab>(initialTab && TABS.includes(initialTab) ? initialTab : "CSV");
  useEffect(() => {
    const next = (defaultOutputFormat?.toUpperCase() as Tab | undefined);
    if (next && TABS.includes(next)) {
      setTab(next);
    }
  }, [defaultOutputFormat]);
  const running = state === "running";
  const stale = staleProp || state === "stale";
  const hasError = state === "error" || !!error;
  const portNotFound =
    !hasError &&
    !running &&
    selectedPort !== "" &&
    (ports.length > 0 || selectedPortProp !== undefined || portsProp !== undefined) &&
    (!ports.includes(selectedPort) || !outputProduced);
  const showNoRows = !hasError && !running && !portNotFound && table.rows.length === 0;

  const [legendVisible, setLegendVisible] = useState(true);

  const handleDownload = async (format: "csv" | "tsv" | "json") => {
    if (!selectedPort) {
      if (typeof window !== "undefined") window.alert("PORT_NOT_FOUND");
      return;
    }
    if (onDownload) {
      try {
        await onDownload(format, selectedPort);
      } catch {
        if (typeof window !== "undefined") window.alert("DOWNLOAD_FAILED");
      }
      return;
    }
    try {
      if (!Object.prototype.hasOwnProperty.call(resolvedOutputs, selectedPort) || resolvedOutputs[selectedPort] === undefined) {
        if (typeof window !== "undefined") window.alert("PORT_NOT_FOUND: output not produced");
        return;
      }
      const text = serializePayload(currentPayload, format);
      const mime = format === "json" ? "application/json" : "text/plain";
      const filename = buildDownloadFilename(workflowName, resolvedNodeId, selectedPort, format);
      downloadText(filename, text, mime);
    } catch {
      if (typeof window !== "undefined") {
        window.alert("DOWNLOAD_FAILED");
      }
    }
  };

  const handleDownloadAll = async (format: "csv" | "tsv" | "json") => {
    if (onDownloadAll) {
      try {
        await onDownloadAll(format);
      } catch {
        if (typeof window !== "undefined") window.alert("DOWNLOAD_FAILED");
      }
      return;
    }
    try {
      const targets =
        downloadPortsProp !== undefined
          ? downloadPortsProp
          : portsProp !== undefined
            ? ports
            : (ports.length > 0 ? ports : Object.keys(resolvedOutputs));
      if (targets.length === 0) {
        if (typeof window !== "undefined") window.alert("PORT_NOT_FOUND");
        return;
      }
      const missing = targets.filter(
        (port) => !Object.prototype.hasOwnProperty.call(resolvedOutputs, port) || resolvedOutputs[port] === undefined,
      );
      const available = targets.filter(
        (port) => Object.prototype.hasOwnProperty.call(resolvedOutputs, port) && resolvedOutputs[port] !== undefined,
      );
      if (available.length === 0) {
        if (typeof window !== "undefined") window.alert(`PORT_NOT_FOUND: output not produced (${missing.join(", ")})`);
        return;
      }
      const files = available.map((port) => {
        const text = serializePayload(resolvedOutputs[port], format);
        const filename = buildDownloadFilename(workflowName, resolvedNodeId, port, format);
        const mime = format === "json" ? "application/json" : "text/plain";
        return { filename, text, mime };
      });
      for (const file of files) {
        downloadText(file.filename, file.text, file.mime);
      }
      if (missing.length > 0) {
        if (typeof window !== "undefined") window.alert(`PORT_NOT_FOUND: output not produced (${missing.join(", ")})`);
      }
    } catch {
      if (typeof window !== "undefined") window.alert("DOWNLOAD_FAILED");
    }
  };

  const hasNonNullable = (arr: unknown) =>
    Array.isArray(arr) && (arr as unknown[]).some((v) => v !== null && v !== undefined);
  const hasBand = hasNonNullable(series[0]?.lower) && hasNonNullable(series[0]?.upper);

  const chartData = useMemo(() => buildGraphChartData(series, limit), [series, limit]);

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
            {ports.length === 0 ? <option value="">(none)</option> : null}
            {ports.length > 0 && !ports.includes(selectedPort) ? (
              <option value={selectedPort}>{selectedPort} (missing)</option>
            ) : null}
            {ports.map((p) => (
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
      {portNotFound ? (
        <div className="rounded border border-red-200 bg-red-50 px-1.5 py-1 text-[10px] text-red-800" role="alert">
          PORT_NOT_FOUND: {selectedPort}{ports.includes(selectedPort) ? " (output not produced)" : ""}
        </div>
      ) : null}

      {running ? (
        <div className="flex items-center gap-2 text-[10px] text-slate-600" role="status">
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
          Running…
          <button type="button" onClick={() => onCancel?.()} className="rounded border border-slate-300 px-1.5 py-0.5 text-[10px]">
            Cancel
          </button>
        </div>
      ) : null}

      {sampled ? (
        <div className="rounded border border-amber-200 bg-amber-50 px-1.5 py-1 text-[10px] text-amber-800" role="status">
          PREVIEW_TOO_LARGE: showing {table.rows.length} of {totalRowCount} rows
        </div>
      ) : null}

      <div role="tablist" aria-label="Preview format" className="flex gap-1">
        {TABS.map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            id={`preview-tab-${t}`}
            aria-controls={`preview-panel-${t}`}
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                setTab(t);
              }
            }}
            className={`rounded border px-2 py-0.5 text-[10px] font-semibold ${tab === t ? "border-sky-500 bg-sky-50 text-sky-800" : "border-slate-300 bg-white text-slate-600"}`}
          >
            {t}
          </button>
        ))}
      </div>

      <div role="tabpanel" id={`preview-panel-${tab}`} aria-label={`${tab} preview`} className="rounded border border-slate-200 bg-white p-2">
        {hasError || portNotFound ? (
          <p className="text-[10px] text-slate-500">No preview available.</p>
        ) : showNoRows ? (
          <p className="text-[10px] text-slate-500">No rows</p>
        ) : tab === "JSON" ? (
          (() => {
            try {
              return (
                <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-all font-mono text-[9px] text-slate-700">
                  {serializePayload(currentPayload, "json", limit)}
                </pre>
              );
            } catch (e) {
              const msg = e instanceof Error ? e.message : String(e);
              return (
                <p className="text-[10px] text-red-700" role="alert">
                  DOWNLOAD_FAILED: {msg || "preview serialization failed"}
                </p>
              );
            }
          })()
        ) : tab === "Graph" ? (
          graphable ? (
            <div className="h-48 w-full">
              <div className="flex items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => setLegendVisible((v) => !v)}
                  className="rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[9px] font-medium"
                  aria-pressed={legendVisible}
                >
                  {legendVisible ? "Hide legend" : "Show legend"}
                </button>
                <span className="text-[9px] text-slate-500">Zoom/pan: not supported</span>
              </div>
              {series.length > 0 && (series.length > 1 || hasBand) ? (
                <ChartContainer config={{}} className="aspect-auto h-40 w-full">
                  <ComposedChart width={400} height={160} data={chartData}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="t" minTickGap={40} />
                    <YAxis width={48} />
                    {hasBand ? (
                      <Area dataKey="band" type="monotone" stroke="none" fill="hsl(var(--chart-1))" fillOpacity={0.18} name="interval" />
                    ) : null}
                    {series.map((s, i) => (
                      <Line key={s.name} dataKey={s.name} type="monotone" dot={false} stroke={SERIES_COLORS[i % SERIES_COLORS.length]} />
                    ))}
                    {legendVisible ? <Legend /> : null}
                  </ComposedChart>
                </ChartContainer>
              ) : (
                <ChartContainer config={{}} className="aspect-auto h-40 w-full">
                  <LineChart width={400} height={160} data={chartData}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="t" minTickGap={40} />
                    <YAxis width={48} />
                    <Line dataKey={series[0]?.name ?? "value"} type="monotone" dot={false} stroke={SERIES_COLORS[0]} />
                    {legendVisible ? <Legend /> : null}
                  </LineChart>
                </ChartContainer>
              )}
            </div>
          ) : (
            <p className="text-[10px] text-slate-500">Graph not supported for this output</p>
          )
        ) : (
          <VirtualTable table={table} />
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
        {downloadAll && (downloadPortsProp ?? ports).length > 0 ? (
          <>
            <button type="button" onClick={() => handleDownloadAll("csv")} className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium">
              <Download className="h-3 w-3" aria-hidden /> Download all CSV
            </button>
            <button type="button" onClick={() => handleDownloadAll("tsv")} className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium">
              <Download className="h-3 w-3" aria-hidden /> Download all TSV
            </button>
            <button type="button" onClick={() => handleDownloadAll("json")} className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-medium">
              <Download className="h-3 w-3" aria-hidden /> Download all JSON
            </button>
          </>
        ) : null}
      </div>
    </section>
  );
}

export default WorkflowOutputPreview;
