// Searchable, offline documentation browser: every doc entry is bundled in
// the JS build, so search and navigation work with no network (GitHub Pages
// sub-path included). Keyboard support: arrow keys move through results,
// Enter opens one, Escape clears the query. The result count is announced in
// a live region and the selected entry is a real article with headings.
import { useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";

import { InfoTip } from "@/components/InfoTip";
import { type DocsFocusRequest } from "@/components/help-context";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  DOC_CATEGORY_LABELS,
  DOC_CATEGORY_ORDER,
  docEntryById,
  searchDocs,
  type DocCategory,
  type DocEntry,
} from "@/lib/docs";

function CategoryFilter({
  category,
  onChange,
}: {
  category: DocCategory | "all";
  onChange: (category: DocCategory | "all") => void;
}) {
  return (
    <div
      className="flex flex-wrap gap-2"
      role="group"
      aria-label="Filter documentation by category"
    >
      <Button
        type="button"
        size="sm"
        variant={category === "all" ? "default" : "outline"}
        aria-pressed={category === "all"}
        onClick={() => onChange("all")}
      >
        All
      </Button>
      {DOC_CATEGORY_ORDER.map((value) => (
        <Button
          key={value}
          type="button"
          size="sm"
          variant={category === value ? "default" : "outline"}
          aria-pressed={category === value}
          onClick={() => onChange(value)}
        >
          {DOC_CATEGORY_LABELS[value]}
        </Button>
      ))}
    </div>
  );
}

function DocDetails({ entry }: { entry: DocEntry | null }) {
  if (!entry) {
    return (
      <article className="rounded-md border p-4 text-sm text-muted-foreground">
        <h3 className="font-medium text-foreground">No matching entry</h3>
        <p className="mt-1">
          Try a shorter query, or clear the category filter. Search ignores case,
          accents and underscores.
        </p>
      </article>
    );
  }
  return (
    <article
      aria-labelledby="docs-entry-title"
      className="space-y-3 rounded-md border p-4"
    >
      <div className="flex flex-wrap items-center gap-2">
        <Badge variant="secondary">{DOC_CATEGORY_LABELS[entry.category]}</Badge>
        {entry.exportName ? (
          <code className="text-xs">{entry.exportName}</code>
        ) : entry.controlId ? (
          <code className="text-xs">{entry.controlId}</code>
        ) : null}
      </div>
      <h3 id="docs-entry-title" className="text-lg font-semibold">
        {entry.title}
      </h3>
      <p className="text-sm">{entry.summary}</p>
      {entry.formula ? (
        <pre className="overflow-x-auto rounded-md bg-muted p-3 text-xs">
          <code>{entry.formula}</code>
        </pre>
      ) : null}
      {entry.body ? (
        <p className="text-sm text-muted-foreground">{entry.body}</p>
      ) : null}
      {entry.references && entry.references.length > 0 ? (
        <section aria-label="References and citations" className="space-y-1">
          <h4 className="text-sm font-semibold">References &amp; citations</h4>
          <ul className="list-disc space-y-1 pl-5 text-xs text-muted-foreground">
            {entry.references.map((reference) => (
              <li key={`${entry.id}-${reference.label}`}>
                <strong>{reference.label}</strong>{" "}
                {reference.href ? (
                  <a
                    href={reference.href}
                    className="underline underline-offset-2"
                  >
                    {reference.citation}
                  </a>
                ) : (
                  <>— {reference.citation}</>
                )}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
    </article>
  );
}

export function DocsBrowser({
  focusRequest,
  className,
}: {
  /** Open a specific entry (e.g. from a tutorial's "Read docs" button). */
  focusRequest?: DocsFocusRequest | null;
  className?: string;
}) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<DocCategory | "all">("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [highlighted, setHighlighted] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const resultsRef = useRef<HTMLUListElement>(null);

  const results = useMemo(
    () => searchDocs(query, { category }),
    [query, category],
  );

  // Keep the keyboard cursor inside the current result list: a category or
  // query change can shrink it below the old index, and with no results
  // ArrowDown must not produce index -1.
  useEffect(() => {
    setHighlighted((current) =>
      Math.max(0, Math.min(current, results.length - 1)),
    );
  }, [results.length]);

  // Arrow-key navigation only moves the logical cursor; in the fixed-height
  // scroll container the highlighted option can be out of view. Keep it
  // visible so the aria-activedescendant and the visual highlight agree.
  useEffect(() => {
    const active = resultsRef.current?.querySelector<HTMLElement>(
      '[data-active="true"]',
    );
    active?.scrollIntoView?.({ block: "nearest" });
  }, [highlighted, results]);

  const changeCategory = (next: DocCategory | "all") => {
    setCategory(next);
    setHighlighted(0);
    setSelectedId(null);
  };

  useEffect(() => {
    if (!focusRequest) {
      return;
    }
    const entry = docEntryById(focusRequest.id);
    if (!entry) {
      return;
    }
    setCategory("all");
    setQuery(entry.title);
    setSelectedId(entry.id);
    // The keyboard cursor (aria-activedescendant) must point at the opened
    // entry, not at the first result: another entry can outrank it for the
    // same query (shorter title, earlier category). Compute the index from
    // the same search the results list will show.
    const nextResults = searchDocs(entry.title, { category: "all" });
    const index = nextResults.findIndex(
      (result) => result.entry.id === entry.id,
    );
    setHighlighted(index >= 0 ? index : 0);
    inputRef.current?.focus();
    // The nonce makes a repeated request for the same entry fire again.
  }, [focusRequest?.id, focusRequest?.nonce]);

  const selected =
    results.find((result) => result.entry.id === selectedId)?.entry ??
    results[0]?.entry ??
    null;

  const onSearchKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      if (results.length === 0) {
        return;
      }
      setHighlighted((current) => Math.min(current + 1, results.length - 1));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setHighlighted((current) => Math.max(current - 1, 0));
    } else if (event.key === "Enter") {
      event.preventDefault();
      const result = results[highlighted];
      if (result) {
        setSelectedId(result.entry.id);
      }
    } else if (event.key === "Escape") {
      setQuery("");
      setSelectedId(null);
      setHighlighted(0);
    }
  };

  return (
    <section
      id="docs"
      aria-labelledby="docs-heading"
      className={className ?? "space-y-3"}
    >
      <div className="flex flex-wrap items-center gap-2">
        <h2 id="docs-heading" className="text-lg font-semibold">
          Documentation, glossary &amp; formulas
        </h2>
        <InfoTip controlId="docs-search" />
      </div>
      <p className="text-sm text-muted-foreground">
        Search every UI option, concept, formula and WASM export. Everything is
        bundled: this search works offline.
      </p>
      <div className="space-y-1">
        <Label htmlFor="docs-search">Search docs</Label>
        <Input
          ref={inputRef}
          id="docs-search"
          type="search"
          role="searchbox"
          value={query}
          placeholder="e.g. rolling mean, ADF, MAPE, export name…"
          aria-describedby="docs-search-help"
          aria-controls="docs-results"
          // aria-activedescendant only works for an option the input owns;
          // aria-controls alone does not establish that relationship.
          aria-owns={results.length > 0 ? "docs-results" : undefined}
          aria-activedescendant={
            results[highlighted]
              ? `docs-result-${results[highlighted].entry.id}`
              : undefined
          }
          onChange={(event) => {
            setQuery(event.target.value);
            setSelectedId(null);
            setHighlighted(0);
          }}
          onKeyDown={onSearchKeyDown}
        />
        <p id="docs-search-help" className="text-xs text-muted-foreground">
          Case-, accent- and underscore-insensitive. Every word must match.
          Arrow keys move, Enter opens, Escape clears.
        </p>
      </div>
      <CategoryFilter category={category} onChange={changeCategory} />
      <p role="status" aria-live="polite" className="text-sm font-medium">
        {results.length} matching entr{results.length === 1 ? "y" : "ies"}
        {query ? ` for “${query}”` : ""}
        {category === "all" ? "" : ` in ${DOC_CATEGORY_LABELS[category]}`}
      </p>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)]">
        {results.length === 0 ? (
          <p
            id="docs-results"
            className="rounded-md border p-3 text-sm text-muted-foreground"
          >
            Nothing matches. Clear the query or the category filter.
          </p>
        ) : (
          <ul
            ref={resultsRef}
            id="docs-results"
            role="listbox"
            aria-label="Documentation results"
            className="max-h-96 space-y-1 overflow-y-auto rounded-md border p-2"
          >
            {results.map((result, index) => {
              const selectedOption = selected?.id === result.entry.id;
              return (
                <li
                  key={result.entry.id}
                  id={`docs-result-${result.entry.id}`}
                  role="option"
                  aria-selected={selectedOption}
                  data-active={index === highlighted ? "true" : undefined}
                  tabIndex={-1}
                  onClick={() => {
                    setSelectedId(result.entry.id);
                    setHighlighted(index);
                  }}
                  onMouseEnter={() => setHighlighted(index)}
                  className={
                    index === highlighted
                      ? "cursor-pointer rounded-sm bg-accent px-2 py-1.5 text-sm text-accent-foreground"
                      : "cursor-pointer rounded-sm px-2 py-1.5 text-sm hover:bg-accent/60"
                  }
                >
                  <span className="font-medium">{result.entry.title}</span>
                  <span className="block text-xs text-muted-foreground">
                    {DOC_CATEGORY_LABELS[result.entry.category]} ·{" "}
                    {result.entry.summary}
                  </span>
                </li>
              );
            })}
          </ul>
        )}
        <p className="sr-only" aria-live="polite">
          {selected ? `Showing ${selected.title}` : "No entry selected"}
        </p>
        <DocDetails entry={selected} />
      </div>
    </section>
  );
}
