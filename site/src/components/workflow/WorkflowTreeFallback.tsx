// Accessible list fallback for the canvas: every graph action is a plain
// button, so adding, connecting and deleting works with Tab/Enter only
// (no pointer and no colour perception required).

import { useEffect, useRef, useState } from "react";
import { ArrowRight, ListTree, Trash2 } from "lucide-react";

import { edgeColorLabel, nodeStatusMeta } from "@/lib/workflow/state";
import type { NodeManifest, PortRef } from "@/lib/workflow/types";
import type { WorkflowEditor } from "@/lib/workflow/use-workflow-editor";

import { STATUS_CLASSES, STATUS_ICONS, formatDuration, formatOutputValue } from "./workflow-meta";

interface WorkflowTreeFallbackProps {
  editor: WorkflowEditor;
  catalog: readonly NodeManifest[];
}

export function WorkflowTreeFallback({
  editor,
  catalog,
}: WorkflowTreeFallbackProps) {
  const [kind, setKind] = useState(catalog[0]?.name ?? "");
  const [pendingSource, setPendingSource] = useState<PortRef | null>(null);

  // Drop a pending connection source whose node no longer exists (deleted via
  // canvas, inspector, keyboard or tree) so the UI never offers a connect to
  // a missing node.
  useEffect(() => {
    if (
      pendingSource &&
      !editor.graph.nodes.some((node) => node.id === pendingSource.node)
    ) {
      setPendingSource(null);
      setMessage(null);
    }
  }, [editor.graph.nodes, pendingSource]);
  const [message, setMessage] = useState<string | null>(null);
  const summaryRef = useRef<HTMLElement>(null);
  const nodeButtonRefs = useRef(new Map<string, HTMLButtonElement>());
  const pendingFocusRef = useRef<string | "summary" | null>(null);

  // Deleting the focused control removes it from the DOM. Move focus to the
  // next node control (or the list heading) so keyboard users are not
  // dropped onto <body>.
  useEffect(() => {
    const pending = pendingFocusRef.current;
    if (!pending) {
      return;
    }
    pendingFocusRef.current = null;
    if (pending === "summary") {
      summaryRef.current?.focus();
    } else {
      nodeButtonRefs.current.get(pending)?.focus();
    }
  }, [editor.graph.edges, editor.graph.nodes]);

  const chooseSource = (source: PortRef) => {
    setPendingSource(source);
    setMessage(
      `Output ${source.node}:${source.port} selected. Choose an input port to connect.`,
    );
  };

  const chooseTarget = (target: PortRef) => {
    if (!pendingSource) {
      setMessage("Choose an output port first, then an input port.");
      return;
    }
    const ok = editor.connect(pendingSource, target);
    setMessage(
      ok
        ? `Connected ${pendingSource.node}:${pendingSource.port} to ${target.node}:${target.port}.`
        : "Connection rejected: see the error notice for the exact reason.",
    );
    setPendingSource(null);
  };

  return (
    <details
      className="rounded-lg border border-slate-200 bg-white"
      data-testid="workflow-tree"
    >
      <summary
        ref={summaryRef}
        className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-xs font-semibold text-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
      >
        <ListTree className="h-3.5 w-3.5" aria-hidden />
        Accessible graph list
        <span className="ml-auto text-[10px] font-normal text-slate-500">
          keyboard add / connect / delete
        </span>
      </summary>
      <div className="border-t border-slate-200 p-2">
        <div className="mb-2 flex flex-wrap items-end gap-1.5">
          <label htmlFor="workflow-tree-add" className="text-[10px] font-semibold text-slate-700">
            Add node
          </label>
          <select
            id="workflow-tree-add"
            value={kind}
            onChange={(event) => setKind(event.target.value)}
            className="h-7 max-w-[260px] rounded border border-slate-300 bg-white px-1 text-[11px] focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200"
          >
            {catalog.map((manifest) => (
              <option key={manifest.name} value={manifest.name}>
                {manifest.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => {
              const id = editor.addNode(kind);
              setMessage(id ? `Added ${kind} (${id}).` : "Could not add that node.");
            }}
            className="h-7 rounded border border-slate-300 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            aria-label={`Add ${kind} node`}
          >
            Add
          </button>
          <button
            type="button"
            onClick={() => {
              const next = !editor.live;
              editor.setLive(next);
              setMessage(next ? "Live updates started." : "Live updates paused.");
            }}
            className="h-7 rounded border border-slate-300 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            aria-pressed={editor.live}
            aria-label="Toggle live updates"
          >
            {editor.live ? "Pause live" : "Start live"}
          </button>
          <button
            type="button"
            onClick={() => {
              editor.runOnce();
              setMessage("Run requested.");
            }}
            className="h-7 rounded border border-slate-300 bg-white px-2 text-[11px] font-medium text-slate-700 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
            aria-label="Run workflow once"
          >
            Run
          </button>
        </div>

        <p className="mb-1 text-[10px] text-slate-500">
          {pendingSource
            ? `Connecting from ${pendingSource.node}:${pendingSource.port}`
            : "Tip: choose an output port, then an input port."}
        </p>
        <p
          className="mb-2 min-h-4 rounded bg-slate-50 px-1.5 py-1 text-[10px] text-slate-700"
          role="status"
          aria-live="polite"
        >
          {message ?? "No action yet."}
        </p>

        <ol className="space-y-2" aria-label="Workflow nodes">
          {editor.graph.nodes.map((node, index) => {
            const manifest = editor.manifests.get(node.kind);
            const runtime = editor.nodeStates[node.id];
            const state = runtime?.state ?? "unconfigured";
            const status = nodeStatusMeta(state);
            const StatusIcon = STATUS_ICONS[state];
            const selected = editor.selectedNodeIds.includes(node.id);
            const nodeOutput = editor.outputs[node.id];
            return (
              <li
                key={node.id}
                className="rounded border border-slate-200 p-1.5"
                aria-label={`Node ${index + 1}: ${node.id}`}
              >
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    ref={(element) => {
                      if (element) {
                        nodeButtonRefs.current.set(node.id, element);
                      } else {
                        nodeButtonRefs.current.delete(node.id);
                      }
                    }}
                    onClick={() => editor.select([node.id])}
                    aria-pressed={selected}
                    aria-label={`Select node ${node.id} (${node.kind})`}
                    className="min-w-0 flex-1 truncate text-left font-mono text-[11px] font-medium text-slate-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
                  >
                    {node.id} · {node.kind}
                  </button>
                  <span
                    className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-semibold ${STATUS_CLASSES[state]}`}
                    aria-label={status.ariaLabel}
                  >
                    <StatusIcon className="h-2.5 w-2.5" aria-hidden />
                    {status.label}
                  </span>
                  <span className="text-[9px] text-slate-500">
                    {formatDuration(runtime?.durationMs)}
                  </span>
                  <button
                    type="button"
                    onClick={() => editor.rerunNode(node.id)}
                    className="rounded border border-slate-300 px-1 text-[9px] hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
                    aria-label={`Force rerun node ${node.id}`}
                  >
                    Rerun
                  </button>
                  <button
                    type="button"
                    onClick={() => editor.cancelNode(node.id)}
                    className="rounded border border-slate-300 px-1 text-[9px] hover:bg-red-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500"
                    aria-label={`Cancel node ${node.id}`}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      const index = editor.graph.nodes.findIndex(
                        (entry) => entry.id === node.id,
                      );
                      const next =
                        editor.graph.nodes[index + 1] ??
                        editor.graph.nodes[index - 1];
                      pendingFocusRef.current = next ? next.id : "summary";
                      editor.deleteItems([node.id]);
                    }}
                    className="rounded border border-red-300 bg-red-50 p-0.5 text-red-700 hover:bg-red-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500"
                    aria-label={`Delete node ${node.id}`}
                  >
                    <Trash2 className="h-3 w-3" aria-hidden />
                  </button>
                </div>
                {runtime?.error ? (
                  <p className="mt-1 rounded bg-red-50 px-1 text-[10px] text-red-800" role="alert">
                    {runtime.error}
                  </p>
                ) : null}
                {manifest ? (
                  <div className="mt-1 grid gap-1 sm:grid-cols-2">
                    <div>
                      <p className="text-[9px] font-semibold uppercase text-slate-500">
                        Inputs
                      </p>
                      {manifest.inputs.length === 0 ? (
                        <p className="text-[10px] text-slate-400">none</p>
                      ) : (
                        <ul className="space-y-0.5">
                          {manifest.inputs.map((port) => (
                            <li key={`in:${port.name}`}>
                              <button
                                type="button"
                                onClick={() =>
                                  chooseTarget({ node: node.id, port: port.name })
                                }
                                className={`w-full rounded border px-1 py-0.5 text-left text-[10px] hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                                  pendingSource ? "border-sky-300" : "border-slate-200"
                                }`}
                                aria-label={`Connect to input ${port.name} of node ${node.id}, type ${port.type}${port.optional ? ", optional" : ""}`}
                              >
                                <ArrowRight className="mr-1 inline h-2.5 w-2.5" aria-hidden />
                                {port.name} · {port.type}
                                {port.optional ? " (optional)" : ""}
                              </button>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                    <div>
                      <p className="text-[9px] font-semibold uppercase text-slate-500">
                        Outputs
                      </p>
                      {manifest.outputs.length === 0 ? (
                        <p className="text-[10px] text-slate-400">none</p>
                      ) : (
                        <ul className="space-y-0.5">
                          {manifest.outputs.map((port) => (
                            <li key={`out:${port.name}`}>
                              <button
                                type="button"
                                onClick={() =>
                                  chooseSource({ node: node.id, port: port.name })
                                }
                                aria-pressed={
                                  pendingSource?.node === node.id &&
                                  pendingSource?.port === port.name
                                }
                                aria-label={`Connect from output ${port.name} of node ${node.id}, type ${port.type}${port.optional ? ", optional" : ""}`}
                                className={`w-full rounded border px-1 py-0.5 text-left text-[10px] hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                                  pendingSource?.node === node.id &&
                                  pendingSource?.port === port.name
                                    ? "border-sky-500 bg-sky-50"
                                    : "border-slate-200"
                                }`}
                              >
                                {port.name} · {port.type}
                                {port.optional ? " (optional)" : ""}
                                <ArrowRight className="ml-1 inline h-2.5 w-2.5" aria-hidden />
                              </button>
                            </li>
                          ))}
                        </ul>
                      )}
                    </div>
                  </div>
                ) : null}
                {nodeOutput && Object.keys(nodeOutput).length > 0 ? (
                  <div className="mt-1">
                    <p className="text-[9px] font-semibold uppercase text-slate-500">
                      Output values
                    </p>
                    <ul className="space-y-0.5">
                      {Object.entries(nodeOutput).map(([name, value]) => (
                        <li
                          key={`value:${name}`}
                          className="font-mono text-[10px] text-slate-600"
                        >
                          {name}:{" "}
                          <span className="break-all">
                            {formatOutputValue(value)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : null}
              </li>
            );
          })}
        </ol>

        {editor.graph.nodes.length === 0 ? (
          <p className="py-2 text-center text-[11px] text-slate-500">
            The graph is empty. Choose a node type above and press Add.
          </p>
        ) : null}

        <h3 className="mt-3 text-[10px] font-semibold uppercase tracking-wide text-slate-500">
          Edges
        </h3>
        {editor.graph.edges.length === 0 ? (
          <p className="text-[10px] text-slate-400">No edges yet.</p>
        ) : (
          <ul className="space-y-0.5" aria-label="Workflow edges">
            {editor.graph.edges.map((edge) => {
              const color = editor.edgeColors[edge.id] ?? "grey";
              return (
                <li key={edge.id} className="flex items-center gap-1 text-[10px]">
                  <span className="min-w-0 flex-1 truncate font-mono">
                    {edge.from.node}:{edge.from.port} → {edge.to.node}:{edge.to.port}
                  </span>
                  <span className="shrink-0 rounded bg-slate-100 px-1 text-slate-700">
                    {color} · {edgeColorLabel(color)}
                  </span>
                  {edge.invalidReason ? (
                    <span className="shrink-0 rounded bg-red-100 px-1 text-red-800">
                      {edge.invalidReason}
                    </span>
                  ) : null}
                  <button
                    type="button"
                    onClick={() => {
                      pendingFocusRef.current = "summary";
                      editor.deleteItems([], [edge.id]);
                    }}
                    className="rounded border border-red-300 bg-red-50 p-0.5 text-red-700 hover:bg-red-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-red-500"
                    aria-label={`Delete edge from ${edge.from.node} ${edge.from.port} to ${edge.to.node} ${edge.to.port}`}
                  >
                    <Trash2 className="h-3 w-3" aria-hidden />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </details>
  );
}
