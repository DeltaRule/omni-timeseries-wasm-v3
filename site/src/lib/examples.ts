// Example dataset gallery metadata. The datasets themselves are the verified
// fixtures copied into ./data/ at build time (see verification/fixtures and
// NOTICE); this module only adds the human descriptions the gallery shows and
// never duplicates the data. One click loads an example through the same
// bundled-dataset path as the selector.
import type { TutorialId } from "./tutorials";

export type ExampleCategory =
  | "airline"
  | "weather"
  | "irregular"
  | "calendar";

export const EXAMPLE_CATEGORY_ORDER: readonly ExampleCategory[] = [
  "airline",
  "weather",
  "irregular",
  "calendar",
];

export const EXAMPLE_CATEGORY_LABELS: Readonly<Record<ExampleCategory, string>> =
  {
    airline: "Airline & business",
    weather: "Weather & climate",
    irregular: "Irregular sampling",
    calendar: "Calendar & time zones",
  };

export interface ExampleDataset {
  /** Same id as the fixture dataset in the manifest. */
  id: string;
  title: string;
  category: ExampleCategory;
  description: string;
  /** What the series is good for, one line each. */
  highlights: string[];
  difficulty: "beginner" | "intermediate";
  /** The tutorial that uses this example, if any. */
  tutorialId?: TutorialId;
}

export const EXAMPLE_DATASETS: ExampleDataset[] = [
  {
    id: "air_passengers",
    title: "AirPassengers",
    category: "airline",
    description:
      "Monthly international airline passengers, 1949–1960: a strong upward trend with a multiplicative seasonal shape.",
    highlights: [
      "Classic seasonal benchmark (Holt–Winters, SARIMA)",
      "Single value column, 144 samples",
      "Good first run in Auto mode",
    ],
    difficulty: "beginner",
    tutorialId: "auto",
  },
  {
    id: "mauna_loa_co2",
    title: "Mauna Loa CO₂",
    category: "weather",
    description:
      "Monthly atmospheric CO₂ concentration, 1959–1997: a rising trend plus an annual cycle.",
    highlights: [
      "Weather/climate series with seasonality",
      "Try STL/MSTL decomposition and seasonal smoothing",
      "Single value column, 468 samples",
    ],
    difficulty: "beginner",
    tutorialId: "auto",
  },
  {
    id: "weather_hourly",
    title: "Hourly weather (multi-column)",
    category: "weather",
    description:
      "Hourly temperature, relative humidity and wind speed for January 2024 (one month): several numeric columns on one timestamp axis.",
    highlights: [
      "Multi-column: value-column selector, exogenous ranking and the multivariate models",
      "Use it for the Manual/exog tutorial",
      "744 hourly samples, no missing values",
    ],
    difficulty: "intermediate",
    tutorialId: "manual-exog",
  },
  {
    id: "sunspots",
    title: "Sunspots",
    category: "weather",
    description:
      "Yearly sunspot counts, 1700–2008: a long, noisy quasi-periodic record including zero values.",
    highlights: [
      "Zero-containing data: watch the MAPE “unavailable” explanation",
      "Long history for ACF/PACF and spectral analysis",
      "Single value column, 309 samples",
    ],
    difficulty: "intermediate",
  },
  {
    id: "synthetic_seeded",
    title: "Seeded synthetic irregular series",
    category: "irregular",
    description:
      "A deterministic pseudo-random series on an uneven time axis, generated from a fixed seed.",
    highlights: [
      "Irregular sampling: cleaning, frequency inference, Lomb–Scargle",
      "Reproducible (same seed, same values)",
      "Good for the custom chain tutorial",
    ],
    difficulty: "intermediate",
    tutorialId: "chain-builder",
  },
  {
    id: "calendar_dst_business_day",
    title: "Generated NY business days (DST)",
    category: "calendar",
    description:
      "New York business-day timestamps across the March 2024 daylight-saving change.",
    highlights: [
      "Calendar zones, business-day grids and DST handling",
      "Shows why a zone is trialled instead of assuming UTC",
      "Generated from the documented rule, not scraped",
    ],
    difficulty: "intermediate",
  },
];

export function exampleById(id: string): ExampleDataset | undefined {
  return EXAMPLE_DATASETS.find((example) => example.id === id);
}

export function examplesInCategory(
  category: ExampleCategory | "all",
): ExampleDataset[] {
  return category === "all"
    ? EXAMPLE_DATASETS
    : EXAMPLE_DATASETS.filter((example) => example.category === category);
}
