// Always-available help centre: guided tutorials, the searchable offline
// docs and the example gallery in one place. The open view and docs focus live
// in App via help-context, so contextual InfoTip links anywhere on the page
// can open a specific doc entry; app-changing tutorial actions (mode, dataset,
// tab) are forwarded to the page.
import { useState } from "react";

import { DocsBrowser } from "@/components/DocsBrowser";
import { ExampleGallery } from "@/components/ExampleGallery";
import { TutorialPanel } from "@/components/TutorialPanel";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  useHelp,
  type DocsFocusRequest,
  type HelpView,
} from "@/components/help-context";
import type { TutorialAction, TutorialId } from "@/lib/tutorials";

const HELP_VIEWS: { id: HelpView; label: string }[] = [
  { id: "tutorials", label: "Guided tutorials" },
  { id: "docs", label: "Docs & glossary" },
  { id: "examples", label: "Example datasets" },
];

export function HelpCenter({
  view,
  onViewChange,
  docsFocus,
  availableDatasetIds,
  selectedDatasetId,
  onSelectDataset,
  onTutorialAction,
  className,
}: {
  view: HelpView;
  onViewChange: (view: HelpView) => void;
  /** Entry the docs browser should open (from a tooltip or tutorial link). */
  docsFocus: DocsFocusRequest | null;
  availableDatasetIds: readonly string[];
  selectedDatasetId: string;
  onSelectDataset: (id: string) => void;
  /** App-level tutorial actions; "open-docs" is handled here. */
  onTutorialAction: (action: TutorialAction) => void;
  className?: string;
}) {
  const help = useHelp();
  // Kept here (not inside the conditionally-rendered TutorialPanel) so
  // switching to Docs or Examples and back never loses the chosen tutorial
  // or the steps already marked Done.
  const [tutorialId, setTutorialId] = useState<TutorialId>("auto");
  const [completedSteps, setCompletedSteps] = useState<Set<string>>(
    () => new Set(),
  );

  const toggleTutorialStep = (key: string) => {
    setCompletedSteps((previous) => {
      const next = new Set(previous);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  };

  const handleTutorialAction = (action: TutorialAction) => {
    if (action.kind === "open-docs") {
      help?.openDoc(action.docId);
      return;
    }
    onTutorialAction(action);
  };

  return (
    <Card id="help" className={className ?? "mb-6"}>
      <CardHeader className="pb-3">
        <CardTitle className="text-base">
          Help &amp; docs — learn every option in-app
        </CardTitle>
        <CardDescription>
          New here? Follow the <strong>Auto</strong> tutorial first: it loads an
          example, keeps Auto mode selected and walks through every result. All
          of this is bundled, so it keeps working offline on GitHub Pages.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div
          className="flex flex-wrap gap-2"
          role="group"
          aria-label="Choose a help section"
        >
          {HELP_VIEWS.map((entry) => (
            <Button
              key={entry.id}
              type="button"
              size="sm"
              variant={view === entry.id ? "default" : "outline"}
              aria-pressed={view === entry.id}
              onClick={() => onViewChange(entry.id)}
            >
              {entry.label}
            </Button>
          ))}
        </div>
        {view === "tutorials" ? (
          <TutorialPanel
            onAction={handleTutorialAction}
            tutorialId={tutorialId}
            onTutorialChange={setTutorialId}
            completed={completedSteps}
            onToggleStep={toggleTutorialStep}
          />
        ) : null}
        {view === "docs" ? <DocsBrowser focusRequest={docsFocus} /> : null}
        {view === "examples" ? (
          <ExampleGallery
            availableDatasetIds={availableDatasetIds}
            selectedDatasetId={selectedDatasetId}
            onSelectDataset={onSelectDataset}
          />
        ) : null}
      </CardContent>
    </Card>
  );
}
