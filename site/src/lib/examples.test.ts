import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import {
  EXAMPLE_CATEGORY_LABELS,
  EXAMPLE_CATEGORY_ORDER,
  EXAMPLE_DATASETS,
  exampleById,
  examplesInCategory,
} from "./examples";
import { tutorialById } from "./tutorials";

const FIXTURE_IDS = [
  "air_passengers",
  "mauna_loa_co2",
  "weather_hourly",
  "sunspots",
  "synthetic_seeded",
  "calendar_dst_business_day",
];

describe("example dataset gallery", () => {
  it("describes every bundled fixture exactly once", () => {
    expect(EXAMPLE_DATASETS.map((example) => example.id).sort()).toEqual(
      [...FIXTURE_IDS].sort(),
    );
    const ids = EXAMPLE_DATASETS.map((example) => example.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("gives every example a category, description, highlights and difficulty", () => {
    for (const example of EXAMPLE_DATASETS) {
      expect(EXAMPLE_CATEGORY_ORDER, example.id).toContain(example.category);
      expect(EXAMPLE_CATEGORY_LABELS[example.category].length).toBeGreaterThan(0);
      expect(example.title.length).toBeGreaterThan(0);
      expect(example.description.length).toBeGreaterThan(20);
      expect(example.highlights.length).toBeGreaterThan(0);
      expect(["beginner", "intermediate"]).toContain(example.difficulty);
    }
  });

  it("points tutorials at real tutorials", () => {
    for (const example of EXAMPLE_DATASETS) {
      if (example.tutorialId) {
        expect(tutorialById(example.tutorialId), example.id).toBeDefined();
      }
    }
  });

  it("bundles a multi-column example for the Manual/exog walkthrough", () => {
    // The exogenous path needs more than one numeric column; the hourly
    // weather example is that dataset and the manual tutorial loads it.
    const weather = exampleById("weather_hourly");
    expect(weather?.tutorialId).toBe("manual-exog");
    const header = readFileSync(
      new URL("./fixtures/weather.csv", import.meta.url),
      "utf8",
    )
      .split("\n")[0]
      .split(",");
    expect(header.length).toBeGreaterThan(2);
    expect(header).toContain("temperature_2m");
  });

  it("covers the airline, weather, irregular and calendar shapes", () => {
    const categories = new Set(
      EXAMPLE_DATASETS.map((example) => example.category),
    );
    for (const category of EXAMPLE_CATEGORY_ORDER) {
      expect(categories.has(category), category).toBe(true);
    }
  });

  it("filters by category and looks up by id", () => {
    expect(examplesInCategory("all")).toHaveLength(EXAMPLE_DATASETS.length);
    expect(
      examplesInCategory("weather").every(
        (example) => example.category === "weather",
      ),
    ).toBe(true);
    expect(exampleById("air_passengers")?.category).toBe("airline");
    expect(exampleById("missing")).toBeUndefined();
  });
});
