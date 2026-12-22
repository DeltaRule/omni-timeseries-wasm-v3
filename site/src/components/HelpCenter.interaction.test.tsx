// Interaction tests for the help centre components (jsdom + Testing
// Library). The SSR suites cover markup; these exercise the behaviour the
// ticket requires: docs search keys, category/highlight reset, focus
// requests, tooltip doc links, gallery loads, tutorial actions and progress
// retention across the Docs view.
// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { useMemo, useRef, useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { DocsBrowser } from "./DocsBrowser";
import { ExampleGallery } from "./ExampleGallery";
import { HelpCenter } from "./HelpCenter";
import {
  HelpProvider,
  type DocsFocusRequest,
  type HelpController,
  type HelpView,
} from "./help-context";
import { InfoTip } from "./InfoTip";
import { TutorialPanel } from "./TutorialPanel";

const DATASET_IDS = [
  "air_passengers",
  "mauna_loa_co2",
  "weather_hourly",
  "sunspots",
  "synthetic_seeded",
  "calendar_dst_business_day",
];

afterEach(() => {
  cleanup();
});

function activeDescendant(input: HTMLElement): HTMLElement | null {
  const id = input.getAttribute("aria-activedescendant");
  return id ? document.getElementById(id) : null;
}

describe("DocsBrowser interactions", () => {
  it("filters as you type and clears on Escape", () => {
    render(<DocsBrowser />);
    const input = screen.getByRole("searchbox", { name: "Search docs" });
    fireEvent.change(input, { target: { value: "adf" } });
    expect((input as HTMLInputElement).value).toBe("adf");
    expect(screen.getByText(/matching entr/).textContent).toContain("adf");
    expect(screen.getAllByRole("option").length).toBeGreaterThan(0);
    fireEvent.keyDown(input, { key: "Escape" });
    expect((input as HTMLInputElement).value).toBe("");
  });

  it("resets the keyboard cursor when the category changes", () => {
    render(<DocsBrowser />);
    const input = screen.getByRole("searchbox", { name: "Search docs" });
    fireEvent.change(input, { target: { value: "a" } });
    for (let i = 0; i < 5; i += 1) {
      fireEvent.keyDown(input, { key: "ArrowDown" });
    }
    expect(activeDescendant(input)?.getAttribute("role")).toBe("option");

    fireEvent.click(screen.getByRole("button", { name: "Formulas" }));
    const listbox = screen.getByRole("listbox", {
      name: "Documentation results",
    });
    const options = within(listbox).getAllByRole("option");
    expect(options.length).toBeGreaterThan(0);
    // The cursor is the first entry of the new list, not a stale index.
    expect(activeDescendant(input)?.id).toBe(options[0]?.id);
    expect(options[0]?.getAttribute("aria-selected")).toBe("true");
  });

  it("does not move the cursor to -1 when there are no results", () => {
    render(<DocsBrowser />);
    const input = screen.getByRole("searchbox", { name: "Search docs" });
    fireEvent.change(input, { target: { value: "zzzznomatch" } });
    expect(screen.queryByRole("listbox")).toBeNull();
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(input.getAttribute("aria-activedescendant")).toBeNull();
    expect(screen.getByText(/Nothing matches/)).toBeTruthy();
  });

  it("drops a stale selection when the query changes or is cleared", () => {
    render(<DocsBrowser />);
    const input = screen.getByRole("searchbox", { name: "Search docs" });
    fireEvent.change(input, { target: { value: "series" } });
    const options = screen.getAllByRole("option");
    expect(options.length).toBeGreaterThan(1);
    fireEvent.click(options[1] as HTMLElement);
    expect(options[1]?.getAttribute("aria-selected")).toBe("true");

    // Typing resets the selection together with the keyboard cursor, so the
    // details pane and aria-selected never lag behind the active option.
    fireEvent.change(input, { target: { value: "series s" } });
    const afterTyping = screen.getAllByRole("option");
    expect(afterTyping[0]?.getAttribute("aria-selected")).toBe("true");
    expect(
      afterTyping.filter((option) => option.getAttribute("aria-selected") === "true"),
    ).toHaveLength(1);

    // Escape clears the query and the selection too.
    fireEvent.click(screen.getAllByRole("option")[2] as HTMLElement);
    fireEvent.keyDown(input, { key: "Escape" });
    const afterEscape = screen.getAllByRole("option");
    expect(afterEscape[0]?.getAttribute("aria-selected")).toBe("true");
    expect(
      afterEscape.filter((option) => option.getAttribute("aria-selected") === "true"),
    ).toHaveLength(1);
  });

  it("scrolls the active option into view as the cursor moves", () => {
    const scrolled: string[] = [];
    const original = Element.prototype.scrollIntoView;
    Element.prototype.scrollIntoView = function scrollIntoView(this: Element) {
      scrolled.push(this.id);
    };
    try {
      render(<DocsBrowser />);
      const input = screen.getByRole("searchbox", { name: "Search docs" });
      for (let i = 0; i < 3; i += 1) {
        fireEvent.keyDown(input, { key: "ArrowDown" });
      }
      expect(scrolled.at(-1)).toBe(input.getAttribute("aria-activedescendant"));
    } finally {
      if (original) {
        Element.prototype.scrollIntoView = original;
      } else {
        delete (Element.prototype as { scrollIntoView?: unknown }).scrollIntoView;
      }
    }
  });

  it("owns the results listbox so Enter opens the active option", () => {
    render(<DocsBrowser />);
    const input = screen.getByRole("searchbox", { name: "Search docs" });
    fireEvent.change(input, { target: { value: "adf" } });
    expect(input.getAttribute("aria-owns")).toBe("docs-results");
    fireEvent.keyDown(input, { key: "ArrowDown" });
    const active = activeDescendant(input);
    const activeTitle = active?.querySelector("span")?.textContent;
    expect(activeTitle).toBeTruthy();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(document.getElementById("docs-entry-title")?.textContent).toBe(
      activeTitle,
    );
  });

  it("opens and focuses a requested entry", () => {
    render(<DocsBrowser focusRequest={{ id: "concept-adf", nonce: 1 }} />);
    const input = screen.getByRole("searchbox", { name: "Search docs" }) as HTMLInputElement;
    expect(input.value).toBe("ADF test (unit root)");
    expect(document.activeElement).toBe(input);
    expect(document.getElementById("docs-entry-title")?.textContent).toBe(
      "ADF test (unit root)",
    );
  });

  it("moves the keyboard cursor to a requested entry that is not the first result", () => {
    // Searching "rolling_features_series" also matches the longer
    // rolling_features_window_series, which sorts first. Opening the former
    // must leave the cursor on it, not on the first result.
    render(
      <DocsBrowser
        focusRequest={{ id: "export-rolling_features_series", nonce: 2 }}
      />,
    );
    const input = screen.getByRole("searchbox", { name: "Search docs" });
    const active = activeDescendant(input);
    expect(active?.id).toBe("docs-result-export-rolling_features_series");
    expect(active?.getAttribute("aria-selected")).toBe("true");
    expect(document.getElementById("docs-entry-title")?.textContent).toBe(
      "rolling_features_series",
    );
  });

  it("opens the UI entry for the future-rows control, not its glossary namesake", () => {
    render(<DocsBrowser focusRequest={{ id: "ui-future-rows", nonce: 3 }} />);
    const input = screen.getByRole("searchbox", { name: "Search docs" });
    expect(activeDescendant(input)?.id).toBe("docs-result-ui-future-rows");
    expect(document.getElementById("docs-entry-title")?.textContent).toBe(
      "Future rows CSV",
    );
  });

  it("renders bundled reference links as real anchors", () => {
    render(<DocsBrowser focusRequest={{ id: "export-rolling_mean_series", nonce: 2 }} />);
    const link = screen.getByRole("link", { name: /api-reference\.md/ });
    expect(link.getAttribute("href")).toBe("./api-reference.md");
  });
});

describe("InfoTip interactions", () => {
  it("opens the exact doc entry through the help controller", () => {
    const openDoc = vi.fn();
    const controller: HelpController = { openDoc };
    render(
      <HelpProvider value={controller}>
        <InfoTip controlId="dataset-select" />
      </HelpProvider>,
    );
    fireEvent.click(
      screen.getByRole("button", { name: "Open docs: Bundled dataset selector" }),
    );
    expect(openDoc).toHaveBeenCalledWith("ui-dataset-select");
  });

  it("keeps role=tooltip text-only: the docs action is a sibling control", () => {
    const controller: HelpController = { openDoc: () => {} };
    render(
      <HelpProvider value={controller}>
        <InfoTip controlId="dataset-select" />
      </HelpProvider>,
    );
    const tooltip = screen.getByRole("tooltip");
    // APG: tooltip content never receives focus, so no interactive
    // descendants (the docs button lives outside the tooltip element).
    expect(within(tooltip).queryByRole("button")).toBeNull();
    expect(within(tooltip).queryByRole("link")).toBeNull();
    expect(tooltip.textContent).toContain("Loads one of the verified fixture datasets");
    expect(
      screen.getByRole("button", { name: "Open docs: Bundled dataset selector" }),
    ).toBeTruthy();
  });
});

describe("ExampleGallery interactions", () => {
  it("filters by category and loads the clicked example", () => {
    const onSelectDataset = vi.fn();
    render(
      <ExampleGallery
        availableDatasetIds={DATASET_IDS}
        selectedDatasetId="air_passengers"
        onSelectDataset={onSelectDataset}
      />,
    );
    // The selected example stays actionable: it reloads instead of
    // silently doing nothing (or superseding an in-flight load).
    expect(
      screen.getByRole("button", { name: /^Reload example: AirPassengers$/ }),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Weather & climate" }));
    expect(screen.queryByRole("heading", { name: "AirPassengers" })).toBeNull();
    const heading = screen.getByRole("heading", {
      name: "Hourly weather (multi-column)",
    });
    const article = heading.closest("article");
    expect(article).not.toBeNull();
    fireEvent.click(
      within(article as HTMLElement).getByRole("button", {
        name: /^Load example: Hourly weather \(multi-column\)$/,
      }),
    );
    expect(onSelectDataset).toHaveBeenCalledWith("weather_hourly");
  });
});

describe("TutorialPanel interactions", () => {
  it("tracks done steps and forwards action and docs buttons", () => {
    const onAction = vi.fn();
    render(<TutorialPanel onAction={onAction} />);
    expect(screen.getByText("0/8 steps done")).toBeTruthy();
    const checkboxes = screen.getAllByRole("checkbox");
    fireEvent.click(checkboxes[0] as HTMLElement);
    expect(screen.getByText("1/8 steps done")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Switch to Auto mode" }));
    expect(onAction).toHaveBeenCalledWith({ kind: "set-mode", mode: "auto" });
    fireEvent.click(
      screen.getAllByRole("button", { name: /^Docs: / })[0] as HTMLElement,
    );
    expect(onAction).toHaveBeenCalledWith({
      kind: "open-docs",
      docId: "ui-dataset-select",
    });
  });

  it("marks only the first incomplete step current and names every checkbox", () => {
    render(<TutorialPanel onAction={() => {}} />);
    const items = () => screen.getAllByRole("listitem");
    const current = () =>
      items().filter((item) => item.getAttribute("aria-current") === "step");
    expect(current()).toHaveLength(1);
    expect(current()[0]).toBe(items()[0]);
    expect(
      screen.getByRole("checkbox", {
        name: "Mark step 1 done: Load an example dataset",
      }),
    ).toBeTruthy();

    fireEvent.click(screen.getAllByRole("checkbox")[0] as HTMLElement);
    expect(current()).toHaveLength(1);
    expect(current()[0]).toBe(items()[1]);
  });
});

function HelpHarness({
  onTutorialAction = () => {},
}: {
  onTutorialAction?: (action: unknown) => void;
}) {
  const [view, setView] = useState<HelpView>("tutorials");
  const [docsFocus, setDocsFocus] = useState<DocsFocusRequest | null>(null);
  const nonce = useRef(0);
  const controller = useMemo<HelpController>(
    () => ({
      openDoc: (id: string) => {
        nonce.current += 1;
        setDocsFocus({ id, nonce: nonce.current });
        setView("docs");
      },
    }),
    [],
  );
  return (
    <HelpProvider value={controller}>
      <HelpCenter
        view={view}
        onViewChange={setView}
        docsFocus={docsFocus}
        availableDatasetIds={DATASET_IDS}
        selectedDatasetId="air_passengers"
        onSelectDataset={() => {}}
        onTutorialAction={onTutorialAction}
      />
    </HelpProvider>
  );
}

describe("HelpCenter progress retention", () => {
  it("keeps the chosen tutorial and done steps after a docs link switches view", () => {
    render(<HelpHarness />);
    fireEvent.click(
      screen.getByRole("button", {
        name: "Manual model picking and exogenous forecasts",
      }),
    );
    expect(screen.getByText("0/11 steps done")).toBeTruthy();
    fireEvent.click(screen.getAllByRole("checkbox")[0] as HTMLElement);
    expect(screen.getByText("1/11 steps done")).toBeTruthy();
    fireEvent.click(
      screen.getAllByRole("button", { name: /^Docs: / })[0] as HTMLElement,
    );
    // The docs view replaced the tutorial view...
    expect(screen.getByRole("searchbox", { name: "Search docs" })).toBeTruthy();
    // ...and coming back keeps both the tutorial and the done step.
    fireEvent.click(screen.getByRole("button", { name: "Guided tutorials" }));
    expect(
      screen.getByRole("button", {
        name: "Manual model picking and exogenous forecasts",
      }).getAttribute("aria-pressed"),
    ).toBe("true");
    expect(screen.getByText("1/11 steps done")).toBeTruthy();
  });
});
