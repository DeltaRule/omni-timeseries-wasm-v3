// Guided, in-app tutorials for the flows a new user needs: Auto, Manual with
// exogenous features, the custom chain builder (composing cleaning, column,
// method/model, calendar and future rows, then per-function inputs) and
// configuration/sharing (offline PWA, docs search, hosting).
//
// Each step carries the doc entries to read and an optional action the page
// can perform for you (switch mode, load an example, open a tab), so a
// tutorial is executable guidance rather than prose alone. Everything is
// bundled: no external documentation is needed.
import { docEntryById } from "./docs";

export type TutorialId =
  | "auto"
  | "manual-exog"
  | "chain-builder"
  | "configuration-sharing";

export type TutorialAction =
  | { kind: "set-mode"; mode: "auto" | "manual" }
  | { kind: "load-dataset"; datasetId: string }
  | { kind: "open-tab"; tab: "analyse" | "showcase" | "hosting" }
  | { kind: "open-advanced"; open: boolean }
  | { kind: "open-docs"; docId: string };

export interface TutorialStep {
  id: string;
  title: string;
  body: string;
  /** Doc entry ids to read for this step (must exist in DOC_ENTRIES). */
  docIds: string[];
  /** Optional one-click action the page can perform. */
  action?: TutorialAction;
}

export interface Tutorial {
  id: TutorialId;
  title: string;
  level: "beginner" | "intermediate";
  summary: string;
  /** What you can do at the end, in one sentence. */
  outcome: string;
  steps: TutorialStep[];
}

export const TUTORIALS: Tutorial[] = [
  {
    id: "auto",
    title: "Your first analysis with Auto mode",
    level: "beginner",
    summary:
      "One CSV in, a complete analysis out: cleaning, feature selection and the best forecast, all picked for you.",
    outcome: "You can run Auto end-to-end and read every result it reports.",
    steps: [
      {
        id: "auto-load",
        title: "Load an example dataset",
        body:
          "Press the button to load AirPassengers (monthly airline passengers, 1949–1960) through the same path as the dataset selector. If you have your own CSV, drag it anywhere onto the page instead.",
        docIds: ["ui-dataset-select", "ui-example-gallery"],
        action: { kind: "load-dataset", datasetId: "air_passengers" },
      },
      {
        id: "auto-mode",
        title: "Keep Auto mode selected",
        body:
          "Auto is the default and runs the whole pipeline without further choices. The method and model selectors are disabled because every method and every model runs anyway.",
        docIds: ["ui-analysis-mode", "start-auto-vs-manual"],
        action: { kind: "set-mode", mode: "auto" },
      },
      {
        id: "auto-stepper",
        title: "Read the five-step pipeline",
        body:
          "The stepper is the honest status: upload → NaN removal & cleaning → analyse → feature selection → prediction. Statuses are words (Done, Partial, Needs attention, Skipped, Not started), and each step has a one-line detail. While it runs, the progress panel names the export and offers Cancel.",
        docIds: ["ui-pipeline-stepper", "ui-progress-cancel"],
        action: { kind: "open-tab", tab: "analyse" },
      },
      {
        id: "auto-headline",
        title: "Read the headline cards",
        body:
          "MAE and RMSE are in the data's units (lower is better); the best-lag card names the consensus winner; the ADF p-value says whether a unit root could be rejected. The held-out slice never entered the fit.",
        docIds: ["concept-mae-rmse", "concept-held-out", "concept-adf"],
      },
      {
        id: "auto-winner",
        title: "See why the auto winner won",
        body:
          "The feature-selection card ranks every lag by mean rank across methods; the prediction card lists every model's held-out scores and stars the pick. A flat line is diagnosed, not left silent, and a failed model is named with its [CODE].",
        docIds: ["concept-consensus-ranking", "concept-flat-forecast"],
      },
      {
        id: "auto-trace",
        title: "Inspect what actually ran",
        body:
          "Open 'What ran' to see the inputs you supplied, each pipeline step's output, each analysis export's ok/error and any error messages. It is built from the same state as the page, so it cannot claim a step ran that the stepper shows as skipped.",
        docIds: ["ui-run-trace"],
      },
      {
        id: "auto-showcase",
        title: "Explore one WASM function",
        body:
          "Every export runs live on your dataset in the 'All WASM functions' tab. Open Inputs on a card, change a value and only that function re-runs; a card in the error state is a caught [CODE] error, not a crash.",
        docIds: ["ui-showcase-inputs", "ui-family-filter"],
        action: { kind: "open-tab", tab: "showcase" },
      },
      {
        id: "auto-offline",
        title: "Keep going offline",
        body:
          "After the first load the PWA precaches the whole build, including these docs and the datasets. Install it and the same analysis works with no network.",
        docIds: ["start-offline", "concept-pwa"],
      },
    ],
  },
  {
    id: "manual-exog",
    title: "Manual model picking and exogenous forecasts",
    level: "intermediate",
    summary:
      "Choose the feature-selection method and forecast model yourself, then feed future exogenous values so the multivariate models can forecast.",
    outcome:
      "You can compare models deliberately and unblock the exogenous path with a future-rows CSV.",
    steps: [
      {
        id: "manual-load",
        title: "Load a multi-column example",
        body:
          "Load the hourly weather example: a timestamp plus temperature, humidity and wind columns. A multi-column CSV is required for the exogenous path (the other bundled examples have a single value column).",
        docIds: ["ui-dataset-select", "ui-example-gallery", "concept-fixture"],
        action: { kind: "load-dataset", datasetId: "weather_hourly" },
      },
      {
        id: "manual-auto-pass",
        title: "Keep Auto for the multivariate pass",
        body:
          "Auto mode runs the multivariate stage: it ranks the other columns and calendar sines against your target, then tries the exogenous models. The Multivariate card in the Analyse tab shows what was selected and why some models are blocked.",
        docIds: ["ui-analysis-mode", "concept-exogenous", "ui-value-column"],
        action: { kind: "open-tab", tab: "analyse" },
      },
      {
        id: "manual-future",
        title: "Supply future exogenous values",
        body:
          "When the Multivariate card lists missing external columns, the exogenous models need those values for the future horizon. The card's header template names the timestamp and every required column exactly as in the upload; paste or upload rows and press “Use future rows”. Rows apply on click, so typing does not re-run every model, and without them the models stay blocked with the reason shown. If only calendar sines were selected, the date features are generated automatically and nothing needs pasting.",
        docIds: ["ui-future-rows", "concept-future-rows", "concept-exogenous"],
      },
      {
        id: "manual-multi",
        title: "Read the multiple-entries ranking",
        body:
          "Every other entry is ranked against your target, with calendar sine candidates (day/week/month/year) in the same table. Constant candidates are excluded with the reason named, and the per-period table keeps every period visible.",
        docIds: ["ui-calendar-sines"],
      },
      {
        id: "manual-mode",
        title: "Switch to Manual mode",
        body:
          "Manual stops the auto pipeline from running: the method and model selectors below become active, and the headline cards show the model you picked instead of auto's winner.",
        docIds: ["ui-analysis-mode", "start-auto-vs-manual"],
        action: { kind: "set-mode", mode: "manual" },
      },
      {
        id: "manual-advanced",
        title: "Open advanced settings",
        body:
          "The method and model selectors are hidden behind progressive disclosure so the first screen stays simple. Open the panel: opening it changes no default.",
        docIds: ["ui-advanced-settings", "ui-feature-method", "ui-forecast-model"],
        action: { kind: "open-advanced", open: true },
      },
      {
        id: "manual-method",
        title: "Pick a feature-selection method",
        body:
          "Pearson is linear correlation, Spearman rank correlation, F-regression the ANOVA F of a linear model, mutual information non-linear dependence. Scores from different methods are not comparable; compare rankings within one method.",
        docIds: ["ui-feature-method", "concept-feature-selection"],
      },
      {
        id: "manual-model",
        title: "Pick a forecast model",
        body:
          "Every option maps to a real WASM export. Try Holt–Winters on the weather series, then switch to ARIMA and compare the held-out MAE/RMSE on the same slice.",
        docIds: ["ui-forecast-model", "concept-held-out"],
      },
      {
        id: "manual-column",
        title: "Choose the value column",
        body:
          "On a multi-column CSV, this decides which column is feature-selected and predicted; the others are ranked against it and feed the multi-series showcase runners.",
        docIds: ["ui-value-column", "concept-exogenous"],
      },
      {
        id: "manual-compare",
        title: "Compare the leaderboard honestly",
        body:
          "Held-out and training RMSE are never ranked in one pool. If you selected the model by looking at the held-out score, that score is a selection score, not an unbiased estimate; pick another model to score it on a slice it was not selected on.",
        docIds: ["concept-held-out", "concept-mape-smape"],
      },
      {
        id: "manual-back",
        title: "Return to Auto to see the exogenous models run",
        body:
          "With valid future rows applied, switch back to Auto: the multivariate card now reports each exogenous method's held-out score (or its [CODE] error) instead of blocking them.",
        docIds: ["ui-analysis-mode", "concept-exogenous"],
        action: { kind: "set-mode", mode: "auto" },
      },
    ],
  },
  {
    id: "chain-builder",
    title: "Build your own analysis chain",
    level: "intermediate",
    summary:
      "Compose the pieces yourself: dataset → cleaning → target column → method/model → calendar candidates → future rows → per-function inputs.",
    outcome:
      "You can assemble and inspect a custom chain and reset any part of it.",
    steps: [
      {
        id: "chain-load",
        title: "Start from an irregular example",
        body:
          "The seeded synthetic series has deliberately uneven spacing, so you can watch cleaning, frequency inference and grid resampling do real work.",
        docIds: ["ui-example-gallery", "concept-cleaned-series"],
        action: { kind: "load-dataset", datasetId: "synthetic_seeded" },
      },
      {
        id: "chain-clean",
        title: "Watch cleaning run first",
        body:
          "Sorting, de-duplication and missing-sample filling always run before feature selection or prediction. The cleaning notes name every operation and the fill method; an all-missing column is an error, not a zero series.",
        docIds: ["concept-missing-data", "concept-cleaned-series"],
        action: { kind: "open-tab", tab: "analyse" },
      },
      {
        id: "chain-advanced",
        title: "Reveal advanced settings only when needed",
        body:
          "Progressive disclosure keeps the first screen simple: the method and model selectors are collapsed, and opening them never changes a default. Open the panel now so the next step's selectors are visible.",
        docIds: ["ui-advanced-settings"],
        action: { kind: "open-advanced", open: true },
      },
      {
        id: "chain-method-model",
        title: "Choose method and model",
        body:
          "Manual mode makes both selectors active. The method decides how lag features are ranked; the model decides which forecast export is fitted and scored. Compare them on the same held-out slice before trusting a winner.",
        docIds: ["ui-feature-method", "ui-forecast-model", "concept-held-out"],
        action: { kind: "set-mode", mode: "manual" },
      },
      {
        id: "chain-column",
        title: "Pick the target column",
        body:
          "On multi-column data the chosen column is the target; the rest become candidate exogenous entries. Changing it re-runs the chain against the new target.",
        docIds: ["ui-value-column"],
      },
      {
        id: "chain-calendar",
        title: "Add or remove calendar candidates",
        body:
          "Calendar sines join the multiple-entries ranking. Toggle them off when you only care about CSV columns; the per-period table still accounts for every period that was excluded.",
        docIds: ["ui-calendar-sines"],
      },
      {
        id: "chain-future-example",
        title: "Load a multi-column example for future rows",
        body:
          "The future-rows editor lives on the Multivariate card, which needs several numeric columns. Load the hourly weather example: it is the bundled multi-column series (the other examples have a single value column).",
        docIds: ["ui-example-gallery", "concept-exogenous"],
        action: { kind: "load-dataset", datasetId: "weather_hourly" },
      },
      {
        id: "chain-future-auto",
        title: "Switch back to Auto to see the Multivariate card",
        body:
          "The multivariate stage runs in Auto mode, so the card (and its future-rows editor) appears once Auto is selected again. Manual mode still works, but it does not run that stage.",
        docIds: ["ui-analysis-mode", "concept-exogenous"],
        action: { kind: "set-mode", mode: "auto" },
      },
      {
        id: "chain-future",
        title: "Add future rows",
        body:
          "Future values unlock the exogenous models beyond the end of the data. On the Multivariate card's future-rows editor, the header template tells you exactly which timestamp and external columns are required (copy their names from the upload); paste or upload rows and press “Use future rows”. Rows apply on click so typing does not re-run every model, and a parse error stays visible instead of being swallowed.",
        docIds: ["ui-future-rows", "concept-future-rows"],
      },
      {
        id: "chain-inputs",
        title: "Customise one function",
        body:
          "In the showcase, open Inputs on a card and change a parameter: only that function re-runs, defaults apply elsewhere, and stale keys are ignored. Reset one card or all of them; the tab header sums the per-function timings.",
        docIds: ["ui-showcase-inputs", "ui-family-filter"],
        action: { kind: "open-tab", tab: "showcase" },
      },
      {
        id: "chain-search",
        title: "Find any option again",
        body:
          "Search the docs for any control id, export name or concept: results are ranked, keyboard-navigable and bundled for offline use. This is the same registry the tooltips open.",
        docIds: ["ui-docs-search"],
        action: { kind: "open-docs", docId: "ui-docs-search" },
      },
    ],
  },
  {
    id: "configuration-sharing",
    title: "Configure, share and use it offline",
    level: "beginner",
    summary:
      "Understand what the page stores (nothing on a server), how to share a dataset, host your own copy and keep offline caches clean.",
    outcome:
      "You can install the app, share what you analysed, and update or host it safely.",
    steps: [
      {
        id: "config-install",
        title: "Install the PWA",
        body:
          "Open the page once online, then use the browser's Install action. The service worker precaches the exact build: the JS chunks (which include these docs), the WASM glue and binary, the datasets and the icons.",
        docIds: ["concept-pwa", "start-offline"],
      },
      {
        id: "config-offline",
        title: "Check that it works offline",
        body:
          "Disconnect the network and reload: navigations fall back to the cached index, and docs search still works because it is an in-memory search over the bundled registry. Every analysis is local WASM, so nothing else needs the network either.",
        docIds: ["ui-docs-search", "concept-wasm"],
      },
      {
        id: "config-share",
        title: "Share what you analysed",
        body:
          "There is no server-side state: share the CSV (or the future-rows text) and the settings you used (mode, method, model, column). Anyone can reproduce the run by loading the same file with the same choices; bundled examples are already reproducible by name.",
        docIds: ["concept-fixture", "ui-dataset-select"],
      },
      {
        id: "config-update",
        title: "Update safely",
        body:
          "The cache name embeds a content hash: an unchanged build keeps its cache, and a new deploy installs beside the old one, activates and deletes the old. The page reloads once when the new worker takes control.",
        docIds: ["concept-pwa"],
      },
      {
        id: "config-host",
        title: "Host your own copy or inspect this one",
        body:
          "The build output is a static directory with relative URLs, so it works on GitHub Pages under a repository sub-path as well as any static host. The Hosting tab shows the workflow, the loaded WASM size/SHA-256 and the build commands.",
        docIds: ["start-offline", "reference-rust-wasm"],
        action: { kind: "open-tab", tab: "hosting" },
      },
      {
        id: "config-find",
        title: "Find any option again",
        body:
          "Docs search matches titles, aliases, summaries and details; underscores and accents are ignored, and every token must match. Use arrow keys and Enter to open an entry, Escape to clear.",
        docIds: ["ui-docs-search", "ui-advanced-settings"],
      },
    ],
  },
];

export function tutorialById(id: TutorialId): Tutorial | undefined {
  return TUTORIALS.find((tutorial) => tutorial.id === id);
}

/** Every doc id referenced by a tutorial step, in order, without duplicates. */
export function tutorialDocIds(tutorial: Tutorial): string[] {
  return [...new Set(tutorial.steps.flatMap((step) => step.docIds))];
}

/** Doc ids referenced by a tutorial that are missing from the docs registry. */
export function missingTutorialDocIds(tutorial: Tutorial): string[] {
  return tutorialDocIds(tutorial).filter((id) => docEntryById(id) === undefined);
}
