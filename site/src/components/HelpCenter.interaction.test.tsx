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

  it("opens and focuses a requested entry", () => {
    render(<DocsBrowser focusRequest={{ id: "concept-adf", nonce: 1 }} />);
    const input = screen.getByRole("searchbox", { name: "Search docs" }) as HTMLInputElement;
    expect(input.value).toBe("ADF test (unit root)");
    expect(document.activeElement).toBe(input);
    expect(document.getElementById("docs-entry-title")?.textContent).toBe(
      "ADF test (unit root)",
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
      screen.getByRole("button", { name: "Reload example" }),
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
        name: "Load example",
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
