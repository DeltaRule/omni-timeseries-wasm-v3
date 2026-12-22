// Example dataset gallery: described, categorised examples of the verified
// fixture datasets with one-click load. The data itself is the fixture copied
// into ./data/ at build time; this component only presents it.
import { useState } from "react";

import { InfoTip } from "@/components/InfoTip";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  EXAMPLE_CATEGORY_LABELS,
  EXAMPLE_CATEGORY_ORDER,
  examplesInCategory,
  type ExampleCategory,
} from "@/lib/examples";

export function ExampleGallery({
  availableDatasetIds,
  selectedDatasetId,
  onSelectDataset,
  initialCategory = "all",
  className,
}: {
  /** Dataset ids present in the generated manifest (missing ones are hidden). */
  availableDatasetIds: readonly string[];
  selectedDatasetId: string;
  onSelectDataset: (id: string) => void;
  /** Category shown first (default: all); useful for deep links and tests. */
  initialCategory?: ExampleCategory | "all";
  className?: string;
}) {
  const [category, setCategory] = useState<ExampleCategory | "all">(
    initialCategory,
  );
  const available = new Set(availableDatasetIds);
  const examples = examplesInCategory(category).filter((example) =>
    available.has(example.id),
  );

  return (
    <section
      id="example-gallery"
      aria-labelledby="example-gallery-heading"
      className={className ?? "space-y-3"}
    >
      <div className="flex flex-wrap items-center gap-2">
        <h2 id="example-gallery-heading" className="text-lg font-semibold">
          Example datasets
        </h2>
        <InfoTip controlId="example-gallery" />
      </div>
      <p className="text-sm text-muted-foreground">
        One click loads a verified fixture end-to-end through the normal
        pipeline. Descriptions say what each series is good for.
      </p>
      <div
        className="flex flex-wrap gap-2"
        role="group"
        aria-label="Filter examples by category"
      >
        <Button
          type="button"
          size="sm"
          variant={category === "all" ? "default" : "outline"}
          aria-pressed={category === "all"}
          onClick={() => setCategory("all")}
        >
          All examples
        </Button>
        {EXAMPLE_CATEGORY_ORDER.map((value) => (
          <Button
            key={value}
            type="button"
            size="sm"
            variant={category === value ? "default" : "outline"}
            aria-pressed={category === value}
            onClick={() => setCategory(value)}
          >
            {EXAMPLE_CATEGORY_LABELS[value]}
          </Button>
        ))}
      </div>
      {examples.length === 0 ? (
        <p className="text-sm text-muted-foreground">
          No example in this category is available in the current dataset
          manifest. Drop your own CSV instead.
        </p>
      ) : (
        <ul className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {examples.map((example) => {
            const selected = example.id === selectedDatasetId;
            return (
              <li key={example.id}>
                <article
                  aria-labelledby={`example-${example.id}-title`}
                  className="flex h-full flex-col gap-2 rounded-md border p-3"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <h3
                      id={`example-${example.id}-title`}
                      className="font-medium"
                    >
                      {example.title}
                    </h3>
                    <Badge variant="outline">
                      {EXAMPLE_CATEGORY_LABELS[example.category]}
                    </Badge>
                    <Badge variant="secondary">{example.difficulty}</Badge>
                  </div>
                  <p className="text-sm text-muted-foreground">
                    {example.description}
                  </p>
                  <ul className="list-disc space-y-0.5 pl-5 text-xs text-muted-foreground">
                    {example.highlights.map((highlight) => (
                      <li key={highlight}>{highlight}</li>
                    ))}
                  </ul>
                  <div className="mt-auto flex items-center gap-2 pt-2">
                    <Button
                      type="button"
                      size="sm"
                      variant={selected ? "secondary" : "default"}
                      aria-pressed={selected}
                      aria-label={`${selected ? "Reload" : "Load"} example: ${example.title}`}
                      onClick={() => onSelectDataset(example.id)}
                    >
                      {selected ? "Reload example" : "Load example"}
                    </Button>
                    <code className="text-xs text-muted-foreground">
                      {example.id}
                    </code>
                  </div>
                </article>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
