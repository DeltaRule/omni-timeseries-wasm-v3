// Guided tutorials rendered in-app: choose a walkthrough, follow ordered
// steps, mark them done, read the linked offline doc entries and perform the
// step's action with one click where the page supports it.
import { useMemo, useState } from "react";

import { InfoTip } from "@/components/InfoTip";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { docEntryById } from "@/lib/docs";
import { exampleById } from "@/lib/examples";
import {
  TUTORIALS,
  type TutorialAction,
  type TutorialId,
} from "@/lib/tutorials";

/** Human label for a tutorial action button. */
export function tutorialActionLabel(action: TutorialAction): string {
  switch (action.kind) {
    case "set-mode":
      return action.mode === "auto" ? "Switch to Auto mode" : "Switch to Manual mode";
    case "load-dataset": {
      const example = exampleById(action.datasetId);
      return `Load ${example?.title ?? action.datasetId}`;
    }
    case "open-tab":
      return `Open the ${action.tab} tab`;
    case "open-advanced":
      return action.open ? "Open advanced settings" : "Close advanced settings";
    case "open-docs":
      return `Read docs: ${docEntryById(action.docId)?.title ?? action.docId}`;
  }
}

export function TutorialPanel({
  onAction,
  tutorialId: tutorialIdProp,
  onTutorialChange,
  completed: completedProp,
  onToggleStep,
  className,
}: {
  onAction: (action: TutorialAction) => void;
  /** Controlled tutorial selection (HelpCenter keeps it alive across views). */
  tutorialId?: TutorialId;
  onTutorialChange?: (id: TutorialId) => void;
  /** Controlled completed-step keys (`tutorialId:stepId`). */
  completed?: ReadonlySet<string>;
  onToggleStep?: (key: string) => void;
  className?: string;
}) {
  const [internalTutorialId, setInternalTutorialId] =
    useState<TutorialId>("auto");
  const [internalCompleted, setInternalCompleted] = useState<Set<string>>(
    () => new Set(),
  );
  const tutorialId = tutorialIdProp ?? internalTutorialId;
  const completed = completedProp ?? internalCompleted;
  const selectTutorial = onTutorialChange ?? setInternalTutorialId;
  const toggleStep =
    onToggleStep ??
    ((key: string) =>
      setInternalCompleted((previous) => {
        const next = new Set(previous);
        if (next.has(key)) {
          next.delete(key);
        } else {
          next.add(key);
        }
        return next;
      }));

  const tutorial = useMemo(
    () => TUTORIALS.find((entry) => entry.id === tutorialId) ?? TUTORIALS[0],
    [tutorialId],
  );
  if (!tutorial) {
    return null;
  }
  const doneCount = tutorial.steps.filter((step) =>
    completed.has(`${tutorial.id}:${step.id}`),
  ).length;
  // Only the first incomplete step is the current one; marking every
  // not-done step aria-current would report many "current" steps.
  const currentStepId = tutorial.steps.find(
    (step) => !completed.has(`${tutorial.id}:${step.id}`),
  )?.id;

  return (
    <section
      id="tutorials"
      aria-labelledby="tutorials-heading"
      className={className ?? "space-y-3"}
    >
      <div className="flex flex-wrap items-center gap-2">
        <h2 id="tutorials-heading" className="text-lg font-semibold">
          Guided tutorials
        </h2>
        <InfoTip controlId="tutorials" />
      </div>
      <div
        className="flex flex-wrap gap-2"
        role="group"
        aria-label="Choose a tutorial"
      >
        {TUTORIALS.map((entry) => (
          <Button
            key={entry.id}
            type="button"
            size="sm"
            variant={entry.id === tutorial.id ? "default" : "outline"}
            aria-pressed={entry.id === tutorial.id}
            onClick={() => selectTutorial(entry.id)}
          >
            {entry.title}
          </Button>
        ))}
      </div>
      <div className="space-y-1">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="font-semibold">{tutorial.title}</h3>
          <Badge variant="secondary">{tutorial.level}</Badge>
          <Badge variant="outline">
            {doneCount}/{tutorial.steps.length} steps done
          </Badge>
        </div>
        <p className="text-sm text-muted-foreground">{tutorial.summary}</p>
        <p className="text-sm">
          <strong>Outcome:</strong> {tutorial.outcome}
        </p>
      </div>
      <ol className="space-y-3">
        {tutorial.steps.map((step, index) => {
          const key = `${tutorial.id}:${step.id}`;
          const done = completed.has(key);
          return (
            <li
              key={step.id}
              aria-current={step.id === currentStepId ? "step" : undefined}
              className="space-y-2 rounded-md border p-3"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <p className="font-medium">
                  {index + 1}. {step.title}
                </p>
                <label className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <input
                    type="checkbox"
                    checked={done}
                    aria-label={`Mark step ${index + 1} done: ${step.title}`}
                    onChange={() => toggleStep(key)}
                  />
                  Done
                </label>
              </div>
              <p className="text-sm text-muted-foreground">{step.body}</p>
              <div className="flex flex-wrap items-center gap-2">
                {step.action ? (
                  <Button
                    type="button"
                    size="sm"
                    variant="secondary"
                    onClick={() => onAction(step.action as TutorialAction)}
                  >
                    {tutorialActionLabel(step.action)}
                  </Button>
                ) : null}
                {step.docIds.map((docId) => (
                  <Button
                    key={docId}
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => onAction({ kind: "open-docs", docId })}
                  >
                    Docs: {docEntryById(docId)?.title ?? docId}
                  </Button>
                ))}
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
