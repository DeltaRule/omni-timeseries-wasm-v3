import { describe, expect, it } from "vitest";

import {
  TUTORIALS,
  missingTutorialDocIds,
  tutorialById,
  tutorialDocIds,
  type TutorialAction,
} from "./tutorials";

const TUTORIAL_IDS = [
  "auto",
  "manual-exog",
  "chain-builder",
  "configuration-sharing",
] as const;

function isAction(value: unknown): value is TutorialAction {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const kind = (value as { kind?: unknown }).kind;
  return (
    kind === "set-mode" ||
    kind === "load-dataset" ||
    kind === "open-tab" ||
    kind === "open-advanced" ||
    kind === "open-docs"
  );
}

describe("guided tutorials", () => {
  it("provides all four required walkthroughs with unique step ids", () => {
    expect(TUTORIALS.map((tutorial) => tutorial.id)).toEqual([...TUTORIAL_IDS]);
    for (const id of TUTORIAL_IDS) {
      const tutorial = tutorialById(id);
      expect(tutorial, id).toBeDefined();
      expect(tutorial?.steps.length, id).toBeGreaterThanOrEqual(6);
      const stepIds = tutorial?.steps.map((step) => step.id) ?? [];
      expect(new Set(stepIds).size).toBe(stepIds.length);
    }
  });

  it("links only to doc entries that exist", () => {
    for (const tutorial of TUTORIALS) {
      expect(missingTutorialDocIds(tutorial), tutorial.id).toEqual([]);
      expect(tutorialDocIds(tutorial).length).toBeGreaterThanOrEqual(4);
      for (const step of tutorial.steps) {
        expect(step.docIds.length, `${tutorial.id}:${step.id}`).toBeGreaterThan(0);
        expect(step.title.length).toBeGreaterThan(0);
        expect(step.body.length).toBeGreaterThan(0);
      }
    }
  });

  it("uses only well-formed actions", () => {
    for (const tutorial of TUTORIALS) {
      for (const step of tutorial.steps) {
        if (step.action === undefined) {
          continue;
        }
        expect(isAction(step.action), `${tutorial.id}:${step.id}`).toBe(true);
        if (step.action.kind === "set-mode") {
          expect(["auto", "manual"]).toContain(step.action.mode);
        }
        if (step.action.kind === "open-tab") {
          expect(["analyse", "showcase", "hosting"]).toContain(
            step.action.tab,
          );
        }
        if (step.action.kind === "load-dataset") {
          expect(step.action.datasetId.length).toBeGreaterThan(0);
        }
      }
    }
  });

  it("makes the Auto tutorial executable end-to-end", () => {
    const auto = tutorialById("auto");
    const actions = auto?.steps.flatMap((step) =>
      step.action ? [step.action] : [],
    );
    expect(
      actions?.some(
        (action) => action.kind === "set-mode" && action.mode === "auto",
      ),
    ).toBe(true);
    expect(
      actions?.some((action) => action.kind === "load-dataset"),
    ).toBe(true);
    expect(
      actions?.some(
        (action) => action.kind === "open-tab" && action.tab === "analyse",
      ),
    ).toBe(true);
  });

  it("makes the Manual/exog tutorial cover mode, method, model and future rows", () => {
    const manual = tutorialById("manual-exog");
    const docIds = manual ? tutorialDocIds(manual) : [];
    for (const id of [
      "ui-analysis-mode",
      "ui-feature-method",
      "ui-forecast-model",
      "ui-future-rows",
      "ui-advanced-settings",
    ]) {
      expect(docIds, id).toContain(id);
    }
    expect(
      manual?.steps.some(
        (step) =>
          step.action?.kind === "set-mode" && step.action.mode === "manual",
      ),
    ).toBe(true);
    // The walkthrough loads the bundled multi-column example (the exogenous
    // path needs several numeric columns) and opens the advanced panel that
    // holds the method/model selectors.
    expect(
      manual?.steps.some(
        (step) =>
          step.action?.kind === "load-dataset" &&
          step.action.datasetId === "weather_hourly",
      ),
    ).toBe(true);
    expect(
      manual?.steps.some(
        (step) =>
          step.action?.kind === "open-advanced" && step.action.open === true,
      ),
    ).toBe(true);
  });

  it("opens advanced settings before asking for the hidden method/model selectors", () => {
    const chain = tutorialById("chain-builder");
    const steps = chain?.steps ?? [];
    const openedAdvanced = steps.findIndex(
      (step) => step.action?.kind === "open-advanced" && step.action.open,
    );
    const usesSelectors = steps.findIndex(
      (step) =>
        step.docIds.includes("ui-feature-method") ||
        step.docIds.includes("ui-forecast-model"),
    );
    expect(openedAdvanced).toBeGreaterThanOrEqual(0);
    expect(usesSelectors).toBeGreaterThan(openedAdvanced);
  });

  it("makes the chain future-rows step reachable: multi-column data, then Auto", () => {
    const chain = tutorialById("chain-builder");
    const steps = chain?.steps ?? [];
    const future = steps.findIndex((step) => step.id === "chain-future");
    const weather = steps.findIndex(
      (step) =>
        step.action?.kind === "load-dataset" &&
        step.action.datasetId === "weather_hourly",
    );
    const auto = steps.findIndex(
      (step) =>
        step.action?.kind === "set-mode" && step.action.mode === "auto",
    );
    expect(weather).toBeGreaterThanOrEqual(0);
    // Auto must be restored after the weather load (the earlier steps may
    // have switched to Manual) and before the future-rows step.
    expect(auto).toBeGreaterThan(weather);
    expect(future).toBeGreaterThan(auto);
  });

  it("returns undefined for an unknown tutorial id", () => {
    // @ts-expect-error -- deliberately invalid id
    expect(tutorialById("nope")).toBeUndefined();
  });
});
