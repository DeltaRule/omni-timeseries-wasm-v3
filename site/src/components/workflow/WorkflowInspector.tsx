// Inspector: selected node/edge details, parameter editing, live state,
// timings, errors and per-node force-rerun/cancel controls.

import { useEffect, useMemo, useRef, useState } from "react";
import {
  Play,
  Square,
  Trash2,
} from "lucide-react";

import { enumOptions } from "@/lib/workflow/catalog";
import { edgeColorLabel, nodeStatusMeta } from "@/lib/workflow/state";
import type { JsonValue, ParamSpec, ParamType } from "@/lib/workflow/types";
import type { WorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { WorkflowOutputPreview } from "./WorkflowOutputPreview";

import {
  EDGE_DOT_CLASSES,
  PORT_CLASSES,
  STATUS_CLASSES,
  STATUS_ICONS,
  formatDuration,
  formatOutputValue,
  nodeDisplayName,
} from "./workflow-meta";

/** Input port types that can be typed in directly instead of connected. */
const SCALAR_INPUT_TYPES: ReadonlySet<string> = new Set([
  "Number",
  "String",
  "Boolean",
]);

function parseParamValue(spec: ParamSpec, text: string): unknown {
  if (text === "") {
    return undefined;
  }
  if (spec.type === "Number") {
    const value = Number(text);
    return Number.isFinite(value) ? value : undefined;
  }
  if (spec.type === "Integer") {
    const value = Number(text);
    return Number.isInteger(value) ? value : undefined;
  }
  if (spec.type === "Boolean") {
    return text === "true";
  }
  return text;
}

/**
 * `JSON.parse` accepts overflowing numbers such as `1e999` and turns them
 * into `Infinity`/`-Infinity`. Those are not `JsonValue`s (and serialise as
 * `null`), so validate the parsed tree before storing it.
 */
function isJsonValue(value: unknown): value is JsonValue {
  if (value === null) {
    return true;
  }
  switch (typeof value) {
    case "string":
    case "boolean":
      return true;
    case "number":
      return Number.isFinite(value);
    case "object": {
      if (Array.isArray(value)) {
        return value.every(isJsonValue);
      }
      return Object.values(value as Record<string, unknown>).every(isJsonValue);
    }
    default:
      return false;
  }
}

function JsonParamField({
  spec,
  value,
  onChange,
}: {
  spec: ParamSpec;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const [draft, setDraft] = useState(
    value === undefined ? "" : JSON.stringify(value, null, 2),
  );
  const lastValueRef = useRef(value);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (Object.is(value, lastValueRef.current)) return;
    lastValueRef.current = value;
    setDraft(value === undefined ? "" : JSON.stringify(value, null, 2));
    setError(null);
  }, [value]);
  return (
    <div>
      <label
        htmlFor={`param-${spec.name}`}
        className="mb-0.5 block text-[10px] font-semibold text-slate-700"
      >
        {spec.name}
        <span className="ml-1 font-normal text-slate-400">{spec.type}</span>
        {spec.required ? (
          <span className="ml-1 text-red-600" aria-label="required">
            *
          </span>
        ) : null}
      </label>
      <textarea
        id={`param-${spec.name}`}
        value={draft}
        rows={3}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={() => {
          if (draft.trim() === "") {
            if (spec.required) {
              setError("FORM_VALIDATION_FAILED: required");
              return;
            }
            setError(null);
            lastValueRef.current = undefined;
            onChange(undefined);
            return;
          }
          try {
            const parsed: unknown = JSON.parse(draft);
            if (!isJsonValue(parsed)) {
              setError("FORM_VALIDATION_FAILED: JSON numbers must be finite");
              return;
            }
            setError(null);
            lastValueRef.current = parsed;
            onChange(parsed);
          } catch {
            setError("FORM_VALIDATION_FAILED: Invalid JSON");
          }
        }}
        aria-invalid={error !== null}
        aria-describedby={error ? `param-${spec.name}-error` : spec.description ? `param-${spec.name}-help` : undefined}
        className="w-full rounded border border-slate-300 bg-white px-1.5 py-1 font-mono text-[11px] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200"
      />
      {error ? (
        <p id={`param-${spec.name}-error`} className="mt-0.5 text-[10px] text-red-700" role="alert">
          {error}
        </p>
      ) : spec.description ? (
        <p id={`param-${spec.name}-help`} className="mt-0.5 text-[10px] text-slate-500">
          {spec.description}
        </p>
      ) : null}
    </div>
  );
}

function formatParamValue(value: unknown): string {
  return value === undefined || value === null ? "" : String(value);
}

/**
 * Text/number/integer parameter editor.
 *
 * The input keeps a local draft: intermediate text ("-", "1e", "") is never
 * written back, so it cannot delete the stored parameter. Only a parseable
 * value commits while typing; an empty field clears the parameter on blur.
 * This also makes negative numbers typeable (a `type="number"` input drops
 * the lone "-" before it reaches onChange).
 */
function ScalarParamField({
  spec,
  value,
  onChange,
}: {
  spec: ParamSpec;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  const [draft, setDraft] = useState(() => formatParamValue(value));
  const lastValueRef = useRef(value);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!Object.is(value, lastValueRef.current)) {
      lastValueRef.current = value;
      setDraft(formatParamValue(value));
      setError(null);
    }
  }, [value]);

  /** Returns whether `text` is a value the parameter can hold. */
  const commit = (text: string, final: boolean): boolean => {
    if (text.trim() === "") {
      if (final) {
        if (spec.required) {
          setError("FORM_VALIDATION_FAILED: required");
          return false;
        }
        setError(null);
        lastValueRef.current = undefined;
        onChange(undefined);
      }
      return final;
    }
    const parsed = parseParamValue(spec, text);
    if (parsed === undefined) {
      if (final) setError(`FORM_VALIDATION_FAILED: invalid value for ${spec.name}`);
      return false;
    }
    setError(null);
    lastValueRef.current = parsed;
    onChange(parsed);
    return true;
  };

  const numeric = spec.type === "Number" || spec.type === "Integer";
  const id = `param-${spec.name}`;
  return (
    <div>
      <label
        htmlFor={id}
        className="mb-0.5 block text-[10px] font-semibold text-slate-700"
      >
        {spec.name}
        <span className="ml-1 font-normal text-slate-400">{spec.type}</span>
        {spec.required ? (
          <span className="ml-1 text-red-600" aria-label="required">
            *
          </span>
        ) : null}
      </label>
      <input
        id={id}
        type="text"
        inputMode={numeric ? "decimal" : undefined}
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            event.currentTarget.blur();
          }
        }}
        onBlur={(event) => {
          if (!commit(event.target.value, true)) {
            setDraft(formatParamValue(lastValueRef.current));
          }
        }}
        aria-invalid={error !== null}
        aria-describedby={error ? `param-${spec.name}-error` : spec.description ? `param-${spec.name}-help` : undefined}
        className="h-7 w-full rounded border border-slate-300 bg-white px-1.5 text-[11px] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200"
      />
      {error ? (
        <p id={`param-${spec.name}-error`} className="mt-0.5 text-[10px] text-red-700" role="alert">
          {error}
        </p>
      ) : null}
      {spec.description ? (
        <p id={`param-${spec.name}-help`} className="mt-0.5 text-[10px] text-slate-500">{spec.description}</p>
      ) : null}
    </div>
  );
}

function ParamField({
  spec,
  value,
  onChange,
}: {
  spec: ParamSpec;
  value: unknown;
  onChange: (value: unknown) => void;
}) {
  if (spec.type === "JSON") {
    return <JsonParamField spec={spec} value={value} onChange={onChange} />;
  }
  const options = enumOptions(spec);
  const id = `param-${spec.name}`;
  return (
    <div>
      <label
        htmlFor={id}
        className="mb-0.5 block text-[10px] font-semibold text-slate-700"
      >
        {spec.name}
        <span className="ml-1 font-normal text-slate-400">{spec.type}</span>
        {spec.required ? (
          <span className="ml-1 text-red-600" aria-label="required">
            *
          </span>
        ) : null}
      </label>
      {options ? (
        <select
          id={id}
          aria-describedby={spec.description ? `${id}-help` : undefined}
          value={typeof value === "string" ? value : ""}
          onChange={(event) =>
            // "(default)" removes the override instead of storing "".
            onChange(event.target.value === "" ? undefined : event.target.value)
          }
          className="h-7 w-full rounded border border-slate-300 bg-white px-1.5 text-[11px] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200"
        >
          <option value="">(default)</option>
          {options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      ) : spec.type === "Boolean" ? (
        <input
          id={id}
          type="checkbox"
          aria-describedby={spec.description ? `${id}-help` : undefined}
          checked={value === true}
          onChange={(event) => onChange(event.target.checked)}
          className="h-3.5 w-3.5 rounded border-slate-300 text-sky-600 focus:ring-sky-500"
        />
      ) : (
        <ScalarParamField spec={spec} value={value} onChange={onChange} />
      )}
      {spec.description ? (
        <p id={`param-${spec.name}-help`} className="mt-0.5 text-[10px] text-slate-500">{spec.description}</p>
      ) : null}
    </div>
  );
}

function AdvancedJsonEditor({
  params,
  specs = [],
  onChange,
}: {
  params: Record<string, unknown>;
  specs?: ParamSpec[];
  onChange: (next: Record<string, unknown>) => void;
}) {
  const [draft, setDraft] = useState(() =>
    JSON.stringify(params ?? {}, null, 2),
  );
  const lastParamsRef = useRef(params);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (document.activeElement === textareaRef.current) return;
    if (Object.is(params, lastParamsRef.current)) return;
    lastParamsRef.current = params;
    setDraft(JSON.stringify(params ?? {}, null, 2));
    setError(null);
  }, [params]);
  return (
    <div className="space-y-1">
      <label className="text-[10px] font-semibold text-slate-700" htmlFor="advanced-json">
        Advanced JSON
      </label>
      <textarea
        id="advanced-json"
        ref={textareaRef}
        value={draft}
        rows={6}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => {
          // Never overwrite newer external param changes with a stale focused draft.
          if (!Object.is(params, lastParamsRef.current)) {
            const lastSynced = JSON.stringify(lastParamsRef.current ?? {}, null, 2);
            const userEdited = draft !== lastSynced;
            lastParamsRef.current = params;
            setDraft(JSON.stringify(params ?? {}, null, 2));
            setError(
              userEdited
                ? "ADVANCED_JSON_INVALID: parameters changed externally; re-apply your edits"
                : null,
            );
            return;
          }
          try {
            const parsed = JSON.parse(draft);
            if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
              throw new Error("params must be a JSON object");
            }
            // Validate finite numbers
            const check = (v: unknown, path: string): string | null => {
              if (v === null) return null;
              if (typeof v === "number") {
                return Number.isFinite(v) ? null : `${path}: non-finite number`;
              }
              if (Array.isArray(v)) {
                for (let i = 0; i < v.length; i += 1) {
                  const r = check(v[i], `${path}[${i}]`);
                  if (r) return r;
                }
                return null;
              }
              if (typeof v === "object") {
                for (const [k, val] of Object.entries(v as Record<string, unknown>)) {
                  const r = check(val, `${path}.${k}`);
                  if (r) return r;
                }
                return null;
              }
              return null;
            };
            const err = check(parsed, "$");
            if (err) {
              setError(`ADVANCED_JSON_INVALID: ${err}`);
              return;
            }
            for (const spec of specs) {
              if (spec.required && (parsed as Record<string, unknown>)[spec.name] === undefined) {
                setError(`ADVANCED_JSON_INVALID: missing required ${spec.name}`);
                return;
              }
            }
            setError(null);
            lastParamsRef.current = parsed as Record<string, unknown>;
            onChange(parsed as Record<string, unknown>);
          } catch (e) {
            setError(`ADVANCED_JSON_INVALID: ${(e as Error).message}`);
          }
        }}
        aria-invalid={error !== null}
        className="w-full rounded border border-slate-300 bg-white px-1.5 py-1 font-mono text-[11px] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200"
      />
      {error ? (
        <p className="text-[10px] text-red-700" role="alert">
          {error}
        </p>
      ) : (
        <p className="text-[10px] text-slate-500">Edit all parameters as JSON.</p>
      )}
    </div>
  );
}


function ParamTabs({
  specs,
  params,
  onParamChange,
  onAdvancedChange,
}: {
  specs: ParamSpec[];
  params: Record<string, unknown>;
  onParamChange: (name: string, value: unknown) => void;
  onAdvancedChange: (next: Record<string, unknown>) => void;
}) {
  const [tab, setTab] = useState<"form" | "advanced">("form");
  return (
    <div className="space-y-2">
      <div role="tablist" aria-label="Parameter editor" className="flex gap-1">
        <button
          type="button"
          role="tab"
          id="param-tab-form"
          aria-controls="param-panel-form"
          aria-selected={tab === "form"}
          onClick={() => setTab("form")}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              setTab("form");
            }
          }}
          className="rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-semibold"
        >
          Form
        </button>
        <button
          type="button"
          role="tab"
          id="param-tab-advanced"
          aria-controls="param-panel-advanced"
          aria-selected={tab === "advanced"}
          onClick={() => setTab("advanced")}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              setTab("advanced");
            }
          }}
          className="rounded border border-slate-300 bg-white px-1.5 py-0.5 text-[10px] font-semibold"
        >
          Advanced JSON
        </button>
      </div>
      {tab === "form" ? (
        <div role="tabpanel" id="param-panel-form" aria-labelledby="param-tab-form" className="space-y-2">
          {specs.map((spec) => (
            <ParamField
              key={spec.name}
              spec={spec}
              value={params[spec.name]}
              onChange={(value) => onParamChange(spec.name, value)}
            />
          ))}
        </div>
      ) : (
        <div role="tabpanel" id="param-panel-advanced" aria-label="Advanced JSON editor">
          <AdvancedJsonEditor params={params} specs={specs} onChange={onAdvancedChange} />
        </div>
      )}
    </div>
  );
}

export function WorkflowInspector({
  editor,
  workflowName = "workflow",
  settings,
}: {
  editor: WorkflowEditor;
  workflowName?: string;
  settings?: { previewMaxPoints?: number; defaultOutputFormat?: "csv" | "tsv" | "json" };
}) {
  const {
    graph,
    manifests,
    nodeStates,
    edgeColors,
    outputs,
    selectedNodeIds,
    selectedEdgeIds,
  } = editor;
  const selectedNodes = graph.nodes.filter((node) =>
    selectedNodeIds.includes(node.id),
  );
  const selectedEdges = graph.edges.filter((edge) =>
    selectedEdgeIds.includes(edge.id),
  );
  const headingRef = useRef<HTMLHeadingElement>(null);
  const restoreFocusRef = useRef(false);

  // Deleting the selected node unmounts its delete button. Return focus to
  // the inspector heading instead of letting it fall back to <body>.
  useEffect(() => {
    if (!restoreFocusRef.current) {
      return;
    }
    restoreFocusRef.current = false;
    headingRef.current?.focus();
  }, [selectedEdgeIds, selectedNodeIds]);

  // Memoise output port names even though they are only meaningful for a
  // single selected node: hooks must run unconditionally.
  const primaryNode = selectedNodes.length === 1 ? selectedNodes[0] : null;
  const primaryManifest = primaryNode ? manifests.get(primaryNode.kind) : undefined;
  const primaryNodeOutput = primaryNode ? outputs[primaryNode.id] : undefined;
  const allPrimaryOutputEntries = useMemo<{ name: string; type: string | null }[]>(() => {
    if (!primaryNode) return [];
    return [
      ...(primaryManifest?.outputs ?? []).map((port) => ({
        name: port.name,
        type: port.type as string,
      })),
      ...Object.keys(primaryNodeOutput ?? {})
        .filter((name) => !(primaryManifest?.outputs ?? []).some((port) => port.name === name))
        .map((name) => ({ name, type: null })),
    ];
  }, [primaryManifest, primaryNode, primaryNodeOutput]);
  const primaryOutputEntries = useMemo<{ name: string; type: string | null }[]>(() => {
    if (!primaryNode) return [];
    const visibility = primaryNode.ui?.outputVisibility;
    if (!visibility) return allPrimaryOutputEntries;
    return allPrimaryOutputEntries.filter((e) => visibility[e.name] !== false);
  }, [allPrimaryOutputEntries, primaryNode]);
  const primaryOutputPortNames = useMemo(
    () => primaryOutputEntries.map((e) => e.name),
    [primaryOutputEntries],
  );
  const allPrimaryOutputPortNames = useMemo(
    () => allPrimaryOutputEntries.map((e) => e.name),
    [allPrimaryOutputEntries],
  );

  if (selectedNodes.length === 0 && selectedEdges.length === 0) {
    return (
      <aside
        className="flex min-h-0 flex-col rounded-lg border border-slate-200 bg-white p-3"
        aria-label="Node inspector"
      >
        <h2
          ref={headingRef}
          tabIndex={-1}
          className="text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-sky-500"
        >
          Inspector
        </h2>
        <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
          Select a node or edge to inspect its ports, parameters, status,
          duration and logs. Drag a node from the palette (or press Add) to
          start. The accessible graph tree below the canvas mirrors every
          action with plain buttons.
        </p>
        <dl className="mt-3 grid grid-cols-2 gap-1 text-[11px]">
          <dt className="text-slate-500">Nodes</dt>
          <dd className="text-right font-medium text-slate-800">{graph.nodes.length}</dd>
          <dt className="text-slate-500">Edges</dt>
          <dd className="text-right font-medium text-slate-800">{graph.edges.length}</dd>
          <dt className="text-slate-500">Live</dt>
          <dd className="text-right font-medium text-slate-800">
            {editor.live ? "on" : "paused"}
          </dd>
        </dl>
      </aside>
    );
  }

  if (selectedNodes.length !== 1) {
    const count = selectedNodes.length;
    return (
      <aside
        className="flex min-h-0 flex-col gap-2 rounded-lg border border-slate-200 bg-white p-3"
        aria-label="Node inspector"
      >
        <h2
          ref={headingRef}
          tabIndex={-1}
          className="text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-sky-500"
        >
          {count > 0 ? `${count} nodes selected` : `${selectedEdges.length} edge(s) selected`}
        </h2>
        <ul className="space-y-1 text-[11px] text-slate-600">
          {selectedNodes.map((node) => (
            <li key={node.id} className="truncate font-mono">
              {node.id} · {node.kind}
            </li>
          ))}
          {selectedEdges.map((edge) => (
            <li key={edge.id} className="truncate font-mono">
              {edge.id} · {edge.from.node}:{edge.from.port} →{" "}
              {edge.to.node}:{edge.to.port}
            </li>
          ))}
        </ul>
        <button
          type="button"
          onClick={() => {
            restoreFocusRef.current = true;
            editor.deleteSelection();
          }}
          className="inline-flex h-7 items-center justify-center gap-1 rounded border border-red-300 bg-red-50 text-[11px] font-medium text-red-800 hover:bg-red-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500"
          aria-label="Delete selection"
        >
          <Trash2 className="h-3.5 w-3.5" aria-hidden />
          Delete selection
        </button>
      </aside>
    );
  }

  const node = selectedNodes[0];
  const manifest = primaryManifest;
  const runtime = nodeStates[node.id];
  const state = runtime?.state ?? "unconfigured";
  const StatusIcon = STATUS_ICONS[state];
  const status = nodeStatusMeta(state);
  const incoming = graph.edges.filter((edge) => edge.to.node === node.id);
  const outgoing = graph.edges.filter((edge) => edge.from.node === node.id);
  const active = state === "running" || state === "queued";
  const connectedInputs = new Set(
    incoming
      .filter((edge) => !edge.invalidReason)
      .map((edge) => edge.to.port),
  );
  // Raw WASM scalars are ordinary input ports (no ParamSpec), so they need
  // an inline editor whenever no edge supplies them.
  const literalInputs = (manifest?.inputs ?? []).filter(
    (port) =>
      SCALAR_INPUT_TYPES.has(port.type) &&
      !connectedInputs.has(port.name) &&
      !(manifest?.params ?? []).some((spec) => spec.name === port.name),
  );
  const nodeOutput = primaryNodeOutput;
  const outputEntries = primaryOutputEntries;
  const outputPortNames = primaryOutputPortNames;
  const setNodeParam = (name: string, value: unknown) => {
    const next = { ...node.params };
    if (value === undefined) {
      delete next[name];
    } else {
      next[name] = value as JsonValue;
    }
    editor.updateParams(node.id, next);
  };

  return (
    <aside
      className="flex min-h-0 flex-col gap-2 overflow-y-auto rounded-lg border border-slate-200 bg-white p-3"
      aria-label="Node inspector"
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <h2
            ref={headingRef}
            tabIndex={-1}
            className="truncate text-xs font-semibold text-slate-800 focus:outline-none focus:ring-2 focus:ring-sky-500"
          >
            {manifest ? nodeDisplayName(manifest.name) : node.kind}
          </h2>
          <p className="truncate font-mono text-[10px] text-slate-500">
            {node.id} · {node.kind}
          </p>
        </div>
        <span
          className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-semibold ${STATUS_CLASSES[state]}`}
          aria-label={status.ariaLabel}
        >
          <StatusIcon className="h-2.5 w-2.5" aria-hidden />
          {status.label}
        </span>
      </div>

      {manifest ? (
        <p className="text-[11px] leading-snug text-slate-600">{manifest.description}</p>
      ) : null}

      <dl className="grid grid-cols-2 gap-1 text-[10px]">
        <dt className="text-slate-500">Duration</dt>
        <dd className="text-right font-medium text-slate-800">
          {formatDuration(runtime?.durationMs)}
        </dd>
        <dt className="text-slate-500">Category</dt>
        <dd className="text-right font-medium text-slate-800">
          {manifest?.category ?? "unknown"}
        </dd>
        <dt className="text-slate-500">Source</dt>
        <dd className="text-right font-medium text-slate-800">
          {manifest?.source.kind === "RawWasm" ? "raw WASM" : "curated"}
        </dd>
      </dl>

      {runtime?.error ? (
        <p className="rounded border border-red-200 bg-red-50 px-1.5 py-1 text-[10px] text-red-800" role="alert">
          {runtime.error}
        </p>
      ) : null}

      <div className="flex gap-1">
        <button
          type="button"
          onClick={() => editor.rerunNode(node.id)}
          className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded border border-slate-300 bg-white text-[11px] font-medium text-slate-700 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 disabled:opacity-40"
          aria-label={`Force rerun ${node.id}`}
        >
          <Play className="h-3 w-3" aria-hidden />
          Rerun
        </button>
        <button
          type="button"
          onClick={() => editor.cancelNode(node.id)}
          disabled={!active}
          className="inline-flex h-7 flex-1 items-center justify-center gap-1 rounded border border-slate-300 bg-white text-[11px] font-medium text-slate-700 hover:bg-red-50 hover:text-red-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500 disabled:opacity-40"
          aria-label={`Cancel ${node.id}`}
        >
          <Square className="h-3 w-3" aria-hidden />
          Cancel
        </button>
        <button
          type="button"
          onClick={() => {
            restoreFocusRef.current = true;
            editor.deleteItems([node.id]);
          }}
          className="inline-flex h-7 items-center justify-center rounded border border-red-300 bg-red-50 px-1.5 text-red-700 hover:bg-red-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500"
          aria-label={`Delete ${node.id}`}
        >
          <Trash2 className="h-3 w-3" aria-hidden />
        </button>
      </div>

      {manifest && manifest.params.length > 0 ? (
        <section aria-label="Node parameters" className="space-y-2">
          <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            Parameters
          </h3>
          <ParamTabs
            specs={manifest.params}
            params={node.params}
            onParamChange={(name, value) => setNodeParam(name, value)}
            onAdvancedChange={(next) => editor.updateParams(node.id, next)}
          />
        </section>
      ) : null}

      {literalInputs.length > 0 ? (
        <section aria-label="Literal input values" className="space-y-2">
          <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            Input values
          </h3>
          <p className="text-[10px] text-slate-500">
            Unconnected scalar inputs can be set directly here.
          </p>
          {literalInputs.map((port) => (
            <ParamField
              key={`literal:${port.name}`}
              spec={{
                name: port.name,
                // SCALAR_INPUT_TYPES guarantees this is Number/String/Boolean.
                type: port.type as ParamType,
                required: !port.optional,
                default: undefined,
                description: port.description,
              }}
              value={node.params[port.name]}
              onChange={(value) => setNodeParam(port.name, value)}
            />
          ))}
        </section>
      ) : null}

      {manifest ? (
        <section aria-label="Ports" className="space-y-1">
          <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            Ports
          </h3>
          {[...manifest.inputs.map((port) => ({ ...port, direction: "input" as const })),
            ...manifest.outputs.map((port) => ({ ...port, direction: "output" as const }))].map(
            (port) => (
              <div
                key={`${port.direction}:${port.name}`}
                className="flex items-center justify-between gap-1 text-[10px]"
                title={port.description}
              >
                <span className="truncate text-slate-700">
                  {port.direction === "input" ? "←" : "→"} {port.name}
                </span>
                <span
                  className={`shrink-0 rounded border px-1 text-[9px] font-semibold ${PORT_CLASSES[port.type]}`}
                >
                  {port.type}
                  {port.optional ? "?" : ""}
                </span>
              </div>
            ),
          )}
        </section>
      ) : null}

      {allPrimaryOutputEntries.length > 0 ? (
        <section aria-label="Output visibility" className="space-y-1">
          <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
            Output visibility
          </h3>
          {allPrimaryOutputEntries.map((port) => {
            const visible = node.ui?.outputVisibility?.[port.name] !== false;
            return (
              <label key={port.name} className="flex items-center gap-1.5 text-[10px]">
                <input
                  type="checkbox"
                  aria-label={`output visibility ${port.name}`}
                  checked={visible}
                  onChange={(e) => {
                    const next = { ...(node.ui?.outputVisibility ?? {}) };
                    next[port.name] = e.target.checked;
                    editor.updateNodeUi(node.id, { outputVisibility: next });
                  }}
                />
                <span>{port.name}</span>
              </label>
            );
          })}
        </section>
      ) : null}

      <section aria-label="Node outputs" className="space-y-1">
        <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
          Outputs
        </h3>
        {outputEntries.length === 0 ? (
          <p className="text-[10px] text-slate-400">No outputs produced yet.</p>
        ) : (
          outputEntries.map((entry) => (
            <div key={`value:${entry.name}`} className="text-[10px]">
              <div className="flex items-center justify-between gap-1">
                <span className="truncate text-slate-700">{entry.name}</span>
                {entry.type ? (
                  <span
                    className={`shrink-0 rounded border px-1 text-[9px] font-semibold ${
                      PORT_CLASSES[entry.type as keyof typeof PORT_CLASSES] ??
                      PORT_CLASSES.JSON
                    }`}
                  >
                    {entry.type}
                  </span>
                ) : null}
              </div>
              <pre
                className="mt-0.5 max-h-24 overflow-auto whitespace-pre-wrap break-all rounded bg-slate-50 px-1 py-0.5 font-mono text-[9px] leading-snug text-slate-700"
                aria-label={`Output ${entry.name}`}
              >
                {formatOutputValue(nodeOutput?.[entry.name])}
              </pre>
            </div>
          ))
        )}
      </section>

      <WorkflowOutputPreview
        outputs={nodeOutput ?? {}}
        ports={outputPortNames}
        downloadPorts={allPrimaryOutputPortNames}
        workflowName={workflowName}
        nodeId={node.id}
        node={node}
        state={state === "running" ? "running" : state === "error" ? "error" : state === "stale" ? "stale" : undefined}
        stale={state === "stale" || (state === "running" && !!nodeOutput && Object.keys(nodeOutput).length > 0)}
        error={state === "error" ? runtime?.error : undefined}
        onCancel={() => editor.cancelNode(node.id)}
        previewMaxPoints={settings?.previewMaxPoints}
        defaultOutputFormat={settings?.defaultOutputFormat}
      />

      <section aria-label="Connections" className="space-y-1">
        <h3 className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
          Connections
        </h3>
        {incoming.length === 0 && outgoing.length === 0 ? (
          <p className="text-[10px] text-slate-400">Not connected yet.</p>
        ) : (
          <ul className="space-y-0.5 text-[10px]">
            {[...incoming, ...outgoing].map((edge) => {
              const color = edgeColors[edge.id] ?? "grey";
              return (
                <li key={edge.id} className="flex items-center gap-1">
                  <span
                    className={`h-2 w-2 shrink-0 rounded-full ${EDGE_DOT_CLASSES[color] ?? EDGE_DOT_CLASSES.grey}`}
                    aria-hidden
                  />
                  <span className="min-w-0 flex-1 truncate font-mono">
                    {edge.from.node}:{edge.from.port} → {edge.to.node}:{edge.to.port}
                  </span>
                  <span className="sr-only">{edgeColorLabel(color)}</span>
                  <span className="shrink-0 text-[9px] uppercase text-slate-500">
                    {color}
                  </span>
                  {edge.invalidReason ? (
                    <span className="shrink-0 rounded bg-red-100 px-1 text-[9px] text-red-800">
                      {edge.invalidReason}
                    </span>
                  ) : null}
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </aside>
  );
}
