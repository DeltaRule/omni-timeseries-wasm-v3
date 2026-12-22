import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { DocsBrowser } from "./DocsBrowser";
import { ExampleGallery } from "./ExampleGallery";
import { HelpCenter } from "./HelpCenter";
import { HelpProvider, type HelpController } from "./help-context";
import { InfoTip } from "./InfoTip";
import { RunTracePanel } from "./RunTracePanel";
import { TutorialPanel, tutorialActionLabel } from "./TutorialPanel";
import { buildRunTrace } from "@/lib/run-trace";

const DATASET_IDS = [
  "air_passengers",
  "mauna_loa_co2",
  "weather_hourly",
  "sunspots",
  "synthetic_seeded",
  "calendar_dst_business_day",
];

function traceGroups() {
  return buildRunTrace({
    datasetLabel: "AirPassengers",
    parsed: { rowCount: 144, columnNames: ["passengers"] },
    clean: {
      timestamps: BigInt64Array.from([0n, 1n]),
      values: Float64Array.from([1, 2]),
      extraColumns: [],
      columnNames: ["passengers"],
      selectedColumnIndex: 0,
      notes: [],
      rawRows: 144,
      duplicatesCollapsed: 0,
      missingFilledBy: null,
      missingCount: 0,
    },
    selectedColumn: "passengers",
    valueColumnCount: 1,
    mode: "auto",
    method: "pearson",
    model: "holt-winters-additive",
    includeCalendarSines: true,
    futureRowsAppliedText: "",
    steps: [
      { label: "1 · Upload one CSV", status: "done", detail: "144 rows" },
      { label: "2 · NaN removal & cleaning", status: "error", detail: "[NO_DATA] boom" },
    ],
    analysisStatus: "error",
    analysisError: "[NO_DATA] boom",
    bundle: null,
    showcaseStatus: "idle",
    showcaseError: null,
    showcaseResults: [],
  });
}

describe("InfoTip", () => {
  it("renders an accessible help button and tooltip linked by aria-describedby", () => {
    const markup = renderToStaticMarkup(
      <InfoTip controlId="dataset-select" />,
    );
    expect(markup).toContain('aria-label="Help: Bundled dataset selector"');
    const described = /aria-describedby="([^"]+)"/.exec(markup)?.[1];
    expect(described).toBeTruthy();
    expect(described).toMatch(/^tooltip-dataset-select-/);
    expect(markup).toContain(`id="${described}"`);
    expect(markup).toContain('role="tooltip"');
    expect(markup).toContain("Loads one of the verified fixture datasets");
    expect(markup).toContain('href="#docs"');
    expect(markup).toContain("Open docs: Bundled dataset selector");
  });

  it("gives repeated tooltips unique ids in one render tree", () => {
    const markup = renderToStaticMarkup(
      <div>
        <InfoTip controlId="progress-cancel" />
        <InfoTip controlId="progress-cancel" />
      </div>,
    );
    const ids = [...markup.matchAll(/aria-describedby="([^"]+)"/g)].map(
      (match) => match[1],
    );
    expect(ids).toHaveLength(2);
    expect(ids[0]).toBeTruthy();
    expect(ids[1]).toBeTruthy();
    expect(ids[0]).not.toBe(ids[1]);
  });

  it("renders a docs button when a help controller is available", () => {
    const controller: HelpController = { openDoc: () => {} };
    const markup = renderToStaticMarkup(
      <HelpProvider value={controller}>
        <InfoTip controlId="dataset-select" />
      </HelpProvider>,
    );
    expect(markup).toContain("Open docs: Bundled dataset selector");
    expect(markup).toMatch(/<button[^>]*>Open docs:/);
    expect(markup).not.toContain('href="#docs"');
  });

  it("accepts an explicit doc id and custom body", () => {
    const markup = renderToStaticMarkup(
      <InfoTip docId="concept-adf" label="ADF">
        custom body
      </InfoTip>,
    );
    expect(markup).toContain('aria-label="Help: ADF"');
    expect(markup).toContain("custom body");
    expect(markup).toContain("Open docs: ADF test (unit root)");
  });
});

describe("DocsBrowser", () => {
  it("renders a labelled search, live result count, filters and an entry article", () => {
    const markup = renderToStaticMarkup(<DocsBrowser />);
    expect(markup).toContain('id="docs"');
    expect(markup).toContain('for="docs-search"');
    expect(markup).toContain('id="docs-search"');
    expect(markup).toContain('role="searchbox"');
    expect(markup).toContain('aria-describedby="docs-search-help"');
    expect(markup).toContain('aria-controls="docs-results"');
    expect(markup).toContain('role="status"');
    expect(markup).toContain("matching entr");
    expect(markup).toContain("Getting started");
    expect(markup).toContain("Quick start: analyse your first CSV");
    expect(markup).toContain("Search every UI option");
    expect(markup).toContain('aria-label="Documentation results"');
    expect(markup).toContain('role="listbox"');
    expect(markup).toContain('role="option"');
    expect(markup).toMatch(/aria-activedescendant="docs-result-/);
    expect(markup).toMatch(/id="docs-result-/);
    expect(markup).toContain("Showing ");
    expect(markup).toContain('id="docs-entry-title"');
  });
});

describe("TutorialPanel", () => {
  it("renders tutorial choices, ordered steps, doc buttons and action buttons", () => {
    const markup = renderToStaticMarkup(<TutorialPanel onAction={() => {}} />);
    expect(markup).toContain('id="tutorials"');
    expect(markup).toContain("Guided tutorials");
    expect(markup).toContain("Your first analysis with Auto mode");
    expect(markup).toContain("Load an example dataset");
    expect(markup).toContain("Switch to Auto mode");
    expect(markup).toContain("Docs: Bundled dataset selector");
    expect(markup).toContain("steps done");
    expect(markup).toContain('type="checkbox"');
  });

  it("labels every action kind", () => {
    expect(tutorialActionLabel({ kind: "set-mode", mode: "manual" })).toBe(
      "Switch to Manual mode",
    );
    expect(
      tutorialActionLabel({ kind: "load-dataset", datasetId: "air_passengers" }),
    ).toBe("Load AirPassengers");
    expect(tutorialActionLabel({ kind: "open-tab", tab: "showcase" })).toBe(
      "Open the showcase tab",
    );
    expect(
      tutorialActionLabel({ kind: "open-docs", docId: "concept-adf" }),
    ).toBe("Read docs: ADF test (unit root)");
    expect(
      tutorialActionLabel({ kind: "open-docs", docId: "missing-doc" }),
    ).toBe("Read docs: missing-doc");
  });
});

describe("ExampleGallery", () => {
  it("renders every available example with a one-click load", () => {
    const markup = renderToStaticMarkup(
      <ExampleGallery
        availableDatasetIds={DATASET_IDS}
        selectedDatasetId="air_passengers"
        onSelectDataset={() => {}}
      />,
    );
    expect(markup).toContain('id="example-gallery"');
    expect(markup).toContain("AirPassengers");
    expect(markup).toContain("Mauna Loa CO₂");
    expect(markup).toContain("Sunspots");
    expect(markup).toContain("Hourly weather (multi-column)");
    expect(markup).toContain("Seeded synthetic irregular series");
    expect(markup).toContain("Generated NY business days (DST)");
    expect(markup).toContain("Reload example");
    expect(markup).toContain("Load example");
    expect(markup).toContain("Weather &amp; climate");
    expect(markup).toContain('aria-pressed="true"');
  });

  it("hides examples missing from the manifest and explains an empty category", () => {
    const markup = renderToStaticMarkup(
      <ExampleGallery
        availableDatasetIds={["mauna_loa_co2"]}
        selectedDatasetId="mauna_loa_co2"
        initialCategory="airline"
        onSelectDataset={() => {}}
      />,
    );
    expect(markup).toContain("No example in this category");
    expect(markup).not.toContain("AirPassengers");
    expect(markup).not.toContain("Sunspots");

    const allMarkup = renderToStaticMarkup(
      <ExampleGallery
        availableDatasetIds={["mauna_loa_co2"]}
        selectedDatasetId="mauna_loa_co2"
        onSelectDataset={() => {}}
      />,
    );
    expect(allMarkup).toContain("Mauna Loa CO₂");
    expect(allMarkup).not.toContain("AirPassengers");
  });
});

describe("RunTracePanel", () => {
  it("renders counts, groups and per-entry inputs/outputs/errors", () => {
    const markup = renderToStaticMarkup(<RunTracePanel groups={traceGroups()} />);
    expect(markup).toContain('id="run-trace"');
    expect(markup).toContain("What ran (run trace)");
    expect(markup).toContain("entries ·");
    expect(markup).toContain("Inputs");
    expect(markup).toContain("Pipeline steps");
    expect(markup).toContain("Analysis exports");
    expect(markup).toContain("Showcase exports");
    expect(markup).toContain("Needs attention");
    expect(markup).toContain("[NO_DATA] boom");
    expect(markup).toContain("AirPassengers");
    expect(markup).toContain("Show inputs, pipeline steps, auto work, WASM exports and errors");
  });
});

describe("HelpCenter", () => {
  const baseProps = {
    view: "tutorials" as const,
    onViewChange: () => {},
    docsFocus: null,
    availableDatasetIds: DATASET_IDS,
    selectedDatasetId: "air_passengers",
    onSelectDataset: () => {},
    onTutorialAction: () => {},
  };

  it("opens on the tutorials view and forwards the action contract", () => {
    const markup = renderToStaticMarkup(<HelpCenter {...baseProps} />);
    expect(markup).toContain('id="help"');
    expect(markup).toContain("Help &amp; docs");
    expect(markup).toContain("Guided tutorials");
    expect(markup).toContain("Docs &amp; glossary");
    expect(markup).toContain("Example datasets");
    expect(markup).toContain("Your first analysis with Auto mode");
    expect(markup).toContain('aria-pressed="true"');
    // Docs and gallery are not rendered until their view is chosen.
    expect(markup).not.toContain('id="docs-search"');
    expect(markup).not.toContain('id="example-gallery"');
  });

  it("renders the docs browser when the docs view is selected", () => {
    const markup = renderToStaticMarkup(
      <HelpCenter {...baseProps} view="docs" />,
    );
    expect(markup).toContain('id="docs-search"');
    expect(markup).toContain('aria-label="Documentation results"');
    expect(markup).not.toContain('id="example-gallery"');
  });

  it("renders the example gallery when the examples view is selected", () => {
    const markup = renderToStaticMarkup(
      <HelpCenter {...baseProps} view="examples" />,
    );
    expect(markup).toContain('id="example-gallery"');
    expect(markup).toContain("Load example");
    expect(markup).not.toContain('id="docs-search"');
  });
});
