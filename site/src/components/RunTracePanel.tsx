// "What ran" trace panel: renders the grouped RunTraceEntry log built by
// lib/run-trace.ts. Status is always text (never colour alone), and each
// entry shows its inputs, output and caught error side by side.
import { InfoTip } from "@/components/InfoTip";
import { Badge } from "@/components/ui/badge";
import { formatRunDuration } from "@/lib/format";
import {
  TRACE_STATUS_LABELS,
  traceCounts,
  type TraceEntry,
  type TraceGroup,
  type TraceStatus,
} from "@/lib/run-trace";

function statusVariant(
  status: TraceStatus,
): "default" | "secondary" | "destructive" | "outline" {
  switch (status) {
    case "error":
      return "destructive";
    case "warning":
      return "default";
    case "done":
      return "secondary";
    default:
      return "outline";
  }
}

function TraceEntryRow({ entry }: { entry: TraceEntry }) {
  const facts: { label: string; value: string; error?: boolean }[] = [];
  if (entry.input) {
    facts.push({ label: "Input", value: entry.input });
  }
  if (entry.output) {
    facts.push({ label: "Output", value: entry.output });
  }
  if (entry.error) {
    facts.push({ label: "Error", value: entry.error, error: true });
  }
  return (
    <li className="rounded-md border p-2 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <Badge variant={statusVariant(entry.status)}>
          {TRACE_STATUS_LABELS[entry.status]}
        </Badge>
        <span className="font-medium">{entry.label}</span>
        {entry.durationMs !== undefined ? (
          <Badge variant="outline" className="font-mono">
            {formatRunDuration(entry.durationMs)}
          </Badge>
        ) : null}
      </div>
      {facts.length > 0 ? (
        <dl className="mt-1 grid gap-x-3 gap-y-0.5 text-xs sm:grid-cols-[auto_1fr]">
          {facts.map((fact) => (
            <div key={fact.label} className="contents">
              <dt className="font-medium text-muted-foreground">{fact.label}</dt>
              <dd
                className={
                  fact.error ? "break-words text-destructive" : "break-words"
                }
              >
                {fact.value}
              </dd>
            </div>
          ))}
        </dl>
      ) : null}
    </li>
  );
}

export function RunTracePanel({
  groups,
  className,
}: {
  groups: TraceGroup[];
  className?: string;
}) {
  const counts = traceCounts(groups);
  return (
    <section
      id="run-trace"
      aria-labelledby="run-trace-heading"
      className={className ?? "space-y-3"}
    >
      <div className="flex flex-wrap items-center gap-2">
        <h2 id="run-trace-heading" className="text-lg font-semibold">
          What ran (run trace)
        </h2>
        <InfoTip controlId="run-trace" />
      </div>
      <p role="status" className="text-sm text-muted-foreground">
        {counts.total} entries · {counts.done} done · {counts.errors} error
        {counts.errors === 1 ? "" : "s"} · {counts.warnings} partial ·{" "}
        {counts.skipped} skipped/cancelled · {counts.pending} pending
      </p>
      <details className="rounded-md border p-3">
        <summary className="cursor-pointer select-none text-sm font-medium">
          Show inputs, pipeline steps, auto work, WASM exports and errors
        </summary>
        <div className="mt-3 space-y-4">
          {groups.map((group) => (
            <section
              key={group.id}
              aria-labelledby={`trace-group-${group.id}`}
              className="space-y-2"
            >
              <h3
                id={`trace-group-${group.id}`}
                className="text-sm font-semibold"
              >
                {group.title}
                {group.description ? (
                  <span className="ml-2 font-normal text-muted-foreground">
                    {group.description}
                  </span>
                ) : null}
              </h3>
              {group.entries.length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  Nothing recorded in this group yet.
                </p>
              ) : (
                <ul className="space-y-1.5">
                  {group.entries.map((entry) => (
                    <TraceEntryRow key={entry.id} entry={entry} />
                  ))}
                </ul>
              )}
            </section>
          ))}
        </div>
      </details>
    </section>
  );
}
