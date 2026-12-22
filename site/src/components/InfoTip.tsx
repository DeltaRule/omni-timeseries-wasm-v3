// Accessible, dependency-free help tooltip: a real <button> with an
// aria-describedby tooltip (role="tooltip") shown on hover and keyboard
// focus, plus a link to the matching offline doc entry. The tooltip text is
// always in the DOM (hidden visually until shown), so screen readers can
// announce it without hovering. useId keeps the tooltip ids unique when the
// same control (e.g. the progress panel) is rendered twice.
import { useId, type ReactNode } from "react";

import { useHelp } from "@/components/help-context";
import { docEntryById, docEntryForControl } from "@/lib/docs";
import { cn } from "@/lib/utils";

export function InfoTip({
  controlId,
  docId,
  label,
  children,
  className,
}: {
  /** UI control id from docs.ts (e.g. "dataset-select"). */
  controlId?: string;
  /** Explicit doc entry id, taking precedence over controlId. */
  docId?: string;
  /** Short accessible name for the help button. */
  label?: string;
  /** Override the tooltip body; defaults to the doc entry's summary. */
  children?: ReactNode;
  className?: string;
}) {
  const entry = docId
    ? docEntryById(docId)
    : controlId
      ? docEntryForControl(controlId)
      : undefined;
  const title = label ?? entry?.title ?? controlId ?? "this option";
  const reactId = useId().replace(/[^A-Za-z0-9_-]/g, "");
  const tooltipId = `tooltip-${docId ?? controlId ?? "help"}-${reactId}`;
  const help = useHelp();
  return (
    <span className={cn("group relative inline-flex items-center align-middle", className)}>
      <button
        type="button"
        aria-label={`Help: ${title}`}
        aria-describedby={tooltipId}
        className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-muted-foreground/40 text-[11px] font-semibold text-muted-foreground hover:border-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        i
      </button>
      {/* The popover is a plain container: role="tooltip" is only the
          non-interactive text (APG: tooltips never receive focus), while
          the docs action beside it stays a real, focusable control. */}
      <span className="pointer-events-none absolute left-0 top-full z-30 mt-1 hidden w-72 max-w-[80vw] rounded-md border bg-popover p-3 text-left text-xs font-normal leading-relaxed text-popover-foreground shadow-md group-focus-within:block group-hover:block">
        <span id={tooltipId} role="tooltip" className="block">
          {children ?? entry?.summary ?? "No documentation entry for this option yet."}
        </span>
        {entry ? (
          help ? (
            <button
              type="button"
              onClick={() => help.openDoc(entry.id)}
              className="pointer-events-auto mt-2 block text-left font-medium text-primary underline underline-offset-2"
            >
              Open docs: {entry.title}
            </button>
          ) : (
            <a
              href="#docs"
              className="pointer-events-auto mt-2 block font-medium text-primary underline underline-offset-2"
            >
              Open docs: {entry.title}
            </a>
          )
        ) : null}
      </span>
    </span>
  );
}
