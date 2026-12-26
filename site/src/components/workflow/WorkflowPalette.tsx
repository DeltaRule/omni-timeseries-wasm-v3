// Searchable node palette: curated semantic categories first, then the
// Advanced section containing every raw WASM export node.

import { useDeferredValue, useMemo, useState } from "react";
import { ChevronDown, Search, X } from "lucide-react";

import {
  categoryOrder,
  groupByCategory,
  searchManifests,
} from "@/lib/workflow/catalog";
import type { NodeManifest } from "@/lib/workflow/types";

import {
  CATEGORY_ICONS,
  CATEGORY_LABELS,
} from "./workflow-meta";

export const PALETTE_DRAG_TYPE = "application/x-workflow-node";

interface WorkflowPaletteProps {
  catalog: readonly NodeManifest[];
  onAdd: (kind: string) => void;
}

function PaletteItem({
  manifest,
  onAdd,
}: {
  manifest: NodeManifest;
  onAdd: (kind: string) => void;
}) {
  return (
    <li>
      <button
        type="button"
        draggable
        onDragStart={(event) => {
          event.dataTransfer.setData(PALETTE_DRAG_TYPE, manifest.name);
          event.dataTransfer.effectAllowed = "copy";
        }}
        onClick={() => onAdd(manifest.name)}
        className="group w-full rounded border border-transparent px-2 py-1.5 text-left hover:border-slate-200 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
        aria-label={`Add ${manifest.name} node`}
        title={manifest.description}
      >
        <span className="block truncate font-mono text-[11px] font-medium text-slate-800">
          {manifest.name}
        </span>
        <span className="mt-0.5 block truncate text-[10px] text-slate-500 group-hover:whitespace-normal">
          {manifest.description}
        </span>
      </button>
    </li>
  );
}

export function WorkflowPalette({ catalog, onAdd }: WorkflowPaletteProps) {
  const [query, setQuery] = useState("");
  const [openCategories, setOpenCategories] = useState<Set<string>>(
    () => new Set(["Input", "Transform"]),
  );
  const deferredQuery = useDeferredValue(query);
  const matches = useMemo(
    () => searchManifests(catalog, deferredQuery),
    [catalog, deferredQuery],
  );
  const groups = useMemo(() => groupByCategory(matches), [matches]);
  const searching = deferredQuery.trim() !== "";
  const ordered = useMemo(() => {
    const rank = new Map(categoryOrder().map((category, index) => [category, index]));
    return [...groups].sort(
      (left, right) => (rank.get(left.category) ?? 0) - (rank.get(right.category) ?? 0),
    );
  }, [groups]);

  return (
    <section
      className="flex min-h-0 flex-col rounded-lg border border-slate-200 bg-white"
      aria-label="Node palette"
    >
      <div className="border-b border-slate-200 p-2">
        <label htmlFor="workflow-palette-search" className="sr-only">
          Search nodes
        </label>
        <div className="relative">
          <Search
            className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400"
            aria-hidden
          />
          <input
            id="workflow-palette-search"
            type="search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search nodes…"
            className="h-8 w-full rounded border border-slate-300 bg-white pl-7 pr-7 text-xs text-slate-800 placeholder:text-slate-400 focus:border-sky-500 focus:outline-none focus:ring-2 focus:ring-sky-200"
            aria-describedby="workflow-palette-count"
          />
          {query ? (
            <button
              type="button"
              onClick={() => setQuery("")}
              className="absolute right-1 top-1/2 -translate-y-1/2 rounded p-1 text-slate-500 hover:bg-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500"
              aria-label="Clear node search"
            >
              <X className="h-3 w-3" aria-hidden />
            </button>
          ) : null}
        </div>
        <p id="workflow-palette-count" className="mt-1 text-[10px] text-slate-500">
          {matches.length} node type{matches.length === 1 ? "" : "s"}
          {searching ? ` matching “${deferredQuery.trim()}”` : " available"}
        </p>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto p-1.5">
        {ordered.length === 0 ? (
          <p className="px-2 py-6 text-center text-xs text-slate-500" role="status">
            No node matches that search.
          </p>
        ) : (
          ordered.map(({ category, manifests }) => {
            const Icon = CATEGORY_ICONS[category];
            return (
              <details
                key={category}
                open={searching || openCategories.has(category)}
                onToggle={(event) => {
                  const isOpen = (event.currentTarget as HTMLDetailsElement).open;
                  setOpenCategories((current) => {
                    const next = new Set(current);
                    if (isOpen) {
                      next.add(category);
                    } else {
                      next.delete(category);
                    }
                    return next;
                  });
                }}
                className="group/category mb-1 rounded"
              >
                <summary className="flex cursor-pointer list-none items-center gap-1.5 rounded px-2 py-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-600 hover:bg-slate-50 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-500">
                  <ChevronDown
                    className="h-3 w-3 transition-transform group-open/category:rotate-0 -rotate-90"
                    aria-hidden
                  />
                  <Icon className="h-3.5 w-3.5" aria-hidden />
                  <span className="flex-1">{CATEGORY_LABELS[category]}</span>
                  <span className="rounded-full bg-slate-100 px-1.5 text-[9px] font-medium text-slate-600">
                    {manifests.length}
                  </span>
                </summary>
                <ul className="mt-0.5 space-y-0.5 pl-1" aria-label={`${CATEGORY_LABELS[category]} nodes`}>
                  {manifests.map((manifest) => (
                    <PaletteItem
                      key={manifest.name}
                      manifest={manifest}
                      onAdd={onAdd}
                    />
                  ))}
                </ul>
              </details>
            );
          })
        )}
      </div>
    </section>
  );
}
