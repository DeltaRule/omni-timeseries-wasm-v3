// Offline documentation, glossary, formulas and references for the site.
//
// Everything here is bundled into the JavaScript build: the docs browser
// searches this in-memory registry, so it works with no network (the PWA
// precaches the bundle) and on a GitHub Pages sub-path. The per-export
// entries are derived from the live showcase registry, so a new WASM
// export cannot ship without a searchable doc entry (the same registry is
// enforced by the site-wasm-coverage gate).
import apiReferenceMarkdown from "../../../docs/api-reference.md?raw";

import { FORECAST_MODEL_KEYS, FORECAST_MODEL_LABELS } from "./pipeline";
import { SHOWCASE, type ShowcaseEntry } from "./showcase";

/** One row of the per-export tables in docs/api-reference.md. */
export interface ApiReferenceRow {
  inputs: string;
  output: string;
  notes: string;
}

/**
 * Flatten the inline markdown used in the reference tables (code spans,
 * emphasis, links) to the plain text the docs details pane renders.
 * Code spans are protected first and restored last: a `*` or `__` inside
 * one is a literal operator (`starts * evals * n`), never emphasis.
 */
export function plainInlineMarkdown(text: string): string {
  const codeSpans: string[] = [];
  const protectedText = text.replace(/`([^`]*)`/g, (_match, code: string) => {
    codeSpans.push(code);
    return `\u0000${codeSpans.length - 1}\u0000`;
  });
  return protectedText
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    .replace(/\u0000(\d+)\u0000/g, (_match, index: string) => codeSpans[Number(index)] ?? "");
}

function apiReferenceCells(line: string): string[] {
  return line
    .split(/(?<!\\)\|/)
    .map((cell) => cell.replaceAll("\\|", "|").trim());
}

/**
 * Column roles of one signature table, resolved from its header row.
 * `output` is -1 when the table has no Output column, and `extras`
 * keeps every remaining descriptive column so none is ever read as one.
 */
interface SignatureColumns {
  inputs: number;
  output: number;
  extras: number[];
}

function signatureColumns(header: string): SignatureColumns | null {
  const cells = apiReferenceCells(header);
  // The export name is always the first column.
  if (!/^export/i.test(cells[1] ?? "")) {
    return null;
  }
  const inputs = cells.findIndex(
    (cell, index) => index > 1 && /inputs?$/i.test(cell),
  );
  if (inputs < 0) {
    return null;
  }
  const output = cells.findIndex(
    (cell, index) => index > inputs && /^output/i.test(cell),
  );
  const extras = cells
    .map((cell, index) => ({ cell, index }))
    .filter(
      ({ cell, index }) => index > inputs && index !== output && cell.length > 0,
    )
    .map(({ index }) => index);
  return { inputs, output, extras };
}

/**
 * A non-Output column that keeps its header label in the summary.
 * §2.5's forecast table documents the model and the metrics window
 * (Export | Extra inputs | Model (fixed choices) | Fitted window for
 * metrics); neither column is the export's return value. Other extra
 * columns (Notes, Semantics, Window / gap semantics, …) are plain notes.
 */
function apiReferenceExtraLabel(header: string): string | null {
  if (/^model\b/i.test(header)) {
    return "Model";
  }
  if (/^fitted window/i.test(header)) {
    return "Fitted window for metrics";
  }
  return null;
}

/**
 * Parse the per-export rows of docs/api-reference.md (sections 2.x).
 * The markdown is bundled into the offline site, so every export's
 * argument, return-shape and error notes are readable with no network.
 * Escaped pipes (\|) inside cells are unescaped, inline markdown is
 * flattened to plain text and the first row for an export wins (tables
 * are grouped by family; if a name ever repeats, the first row is kept).
 *
 * Column roles come from each table's header, never from position alone.
 * A table describes a signature when it has an Export first column and
 * an Inputs column; its Output column (when present) is the return value
 * and every other column is kept as notes. §2.5's forecast table has no
 * Output column, so its model/layout text stays a labelled note instead
 * of being mislabelled as what the export returns. §2.6's complexity
 * table also starts its rows with an export name but has no Inputs
 * column, and it precedes several export definitions (§2.10 onwards), so
 * accepting it would document those exports with their budget row.
 */
export function parseApiReferenceRows(
  markdown: string,
): Map<string, ApiReferenceRow> {
  const rows = new Map<string, ApiReferenceRow>();
  // Only the exported-functions section: later tables also name exports but
  // their columns are Python references/tolerances, not inputs/outputs.
  const start = markdown.indexOf("## 2. Exported functions");
  const end = markdown.indexOf("\n## 3.");
  const section =
    start >= 0 ? markdown.slice(start, end > start ? end : undefined) : markdown;
  const lines = section.split("\n");
  let table: { columns: SignatureColumns; headers: string[] } | null = null;
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index] ?? "";
    if (!line.startsWith("|")) {
      table = null;
      continue;
    }
    // A header row is the line directly above the | --- | separator.
    const next = lines[index + 1] ?? "";
    if (next.startsWith("|") && /^[\s|:-]+$/.test(next) && next.includes("-")) {
      const columns = signatureColumns(line);
      table = columns ? { columns, headers: apiReferenceCells(line) } : null;
      continue;
    }
    // Separator and data rows share the table's columns; only parse data
    // rows of a signature table.
    if (!table || /^[\s|:-]+$/.test(line)) {
      continue;
    }
    const current = table;
    const cells = apiReferenceCells(line);
    const name = /^`([a-z_][a-z0-9_]*)(?:\([^`]*\))?`/.exec(cells[1] ?? "")?.[1];
    if (!name || rows.has(name)) {
      continue;
    }
    const notes = current.columns.extras
      .map((column) => {
        const value = plainInlineMarkdown(cells[column] ?? "");
        if (!value) {
          return "";
        }
        const label = apiReferenceExtraLabel(current.headers[column] ?? "");
        return label ? `${label}: ${value}` : value;
      })
      .filter(Boolean)
      .join(" · ");
    rows.set(name, {
      inputs: plainInlineMarkdown(cells[current.columns.inputs] ?? ""),
      output:
        current.columns.output >= 0
          ? plainInlineMarkdown(cells[current.columns.output] ?? "")
          : "",
      notes,
    });
  }
  return rows;
}

export const API_REFERENCE_ROWS = parseApiReferenceRows(apiReferenceMarkdown);

/** Concise inputs/output/notes line for one export, or empty if absent. */
export function apiReferenceSummary(exportName: string): string {
  const row = API_REFERENCE_ROWS.get(exportName);
  if (!row) {
    return "";
  }
  const parts = [
    row.inputs ? `Inputs: ${row.inputs}.` : "",
    row.output ? `Returns: ${row.output}.` : "",
    row.notes ? `Notes: ${row.notes}.` : "",
  ];
  return parts.filter(Boolean).join(" ");
}

/** Documentation kinds, in the order the browser lists them. */
export type DocCategory =
  | "start"
  | "concept"
  | "ui"
  | "formula"
  | "export"
  | "reference";

export const DOC_CATEGORY_ORDER: readonly DocCategory[] = [
  "start",
  "concept",
  "ui",
  "formula",
  "export",
  "reference",
];

export const DOC_CATEGORY_LABELS: Readonly<Record<DocCategory, string>> = {
  start: "Getting started",
  concept: "Glossary",
  ui: "UI options",
  formula: "Formulas",
  export: "WASM exports",
  reference: "References",
};

/** One citation. Plain text by default so it reads offline; `href` only
 * ever points at a file bundled with the site (never the network). */
export interface DocReference {
  label: string;
  citation: string;
  href?: string;
}

export interface DocEntry {
  id: string;
  title: string;
  category: DocCategory;
  summary: string;
  /** Longer explanation, rendered as plain paragraphs. */
  body?: string;
  /** Plain-text formula (never an image), rendered in a <code> block. */
  formula?: string;
  /** Extra searchable aliases (synonyms, export names, control ids). */
  terms?: string[];
  references?: DocReference[];
  /** UI control this entry documents (ui entries). */
  controlId?: string;
  /** WASM export this entry documents (export entries). */
  exportName?: string;
}

export interface DocSearchOptions {
  category?: DocCategory | "all";
  limit?: number;
}

export interface DocSearchResult {
  entry: DocEntry;
  score: number;
  matchedTerms: string[];
}

const START_ENTRIES: DocEntry[] = [
  {
    id: "start-quick-start",
    title: "Quick start: analyse your first CSV",
    category: "start",
    summary:
      "Load an example or drop a CSV, keep Auto mode, and read the five-step pipeline.",
    body:
      "The page opens in Auto mode. Either choose a bundled dataset (or an example from the gallery) or drag a CSV anywhere onto the page. Auto mode cleans the series, analyses it, ranks features and fits every forecast model, then picks the best one. The stepper shows each step as Done, Partial, Needs attention, Skipped or Not started, and the headline cards show the winning model's metrics. Switch to Manual to choose the feature-selection method and forecast model yourself.",
    terms: ["first run", "onboarding", "beginner"],
  },
  {
    id: "start-auto-vs-manual",
    title: "Auto vs Manual mode",
    category: "start",
    summary:
      "Auto runs everything and picks the winner; Manual lets you choose the method and model.",
    body:
      "Auto is the default: one CSV in, complete analysis out, with the consensus lag and best held-out model picked for you. Manual exposes the feature-selection method and forecast-model selectors, so you can score a specific model or compare methods yourself. Both modes run the same WASM exports in a Web Worker and can be cancelled.",
    terms: ["mode", "automatic", "manual"],
  },
  {
    id: "start-reading-results",
    title: "Reading the results",
    category: "start",
    summary:
      "The stepper says what ran, headline cards say how good it was, and the leaderboard says why.",
    body:
      "Start with the stepper: it is the honest status of every stage. The four headline cards show the selected model's MAE, RMSE, best lag and ADF p-value. Below them the chart draws the observed series, rolling mean and held-out/future forecast, with a data table underneath every chart. The prediction leaderboard lists every model's held-out scores; a star marks the auto pick, and diagnostics explain flat paths, unavailable MAPE and failed models. The 'What ran' trace records the inputs, outputs and errors of the whole run.",
    terms: ["metrics", "stepper", "leaderboard", "trace"],
  },
  {
    id: "start-offline",
    title: "Works offline, installable",
    category: "start",
    summary:
      "After the first load the PWA precaches everything, including these docs and the datasets.",
    body:
      "The build ships a service worker that precaches the exact version of every asset: the JavaScript chunks (which contain this documentation), the WASM glue and binary, the datasets and the icons. On a later visit with no network the app, the docs search and every analysis still work. Browsers offer to install it; on GitHub Pages it works under a repository sub-path because every URL is relative.",
    terms: ["offline", "PWA", "install", "GitHub Pages"],
  },
];

const CONCEPT_ENTRIES: DocEntry[] = [
  {
    id: "concept-cleaned-series",
    title: "Cleaned series",
    category: "concept",
    summary:
      "The finite, sorted, de-duplicated series the pipeline actually analyses.",
    body:
      "Dropped rows are parsed first, then cleaned: timestamps are sorted with sort_series, duplicate timestamps collapsed with deduplicate_series, and missing samples filled explicitly through interpolate_series or impute_series. The cleaning notes say exactly what happened (how many missing samples, which fill method, how many duplicates). A column with no observed sample at all is a cleaning error, never a fabricated zero series.",
    terms: ["cleaning", "NaN removal", "missing data", "duplicates"],
  },
  {
    id: "concept-missing-data",
    title: "Missing samples and how they are filled",
    category: "concept",
    summary:
      "Empty cells, NA and NaN are missing; interpolation or imputation fills them and says which.",
    body:
      "Missing samples are never silently dropped. Gaps between observed samples are filled by linear interpolation where the export supports it, otherwise by imputation; the UI reports the method in the 'missing filled by' badge and in the cleaning notes. Leading/trailing holes and all-missing columns have explicit rules: an all-missing column is an error.",
    terms: ["NA", "NaN", "impute", "interpolate", "gap"],
  },
  {
    id: "concept-seasonal-period",
    title: "Seasonal period",
    category: "concept",
    summary:
      "The dominant repeating length, detected from the detrended spectrum; absent for constant/trend-only series.",
    body:
      "The period is estimated from the dominant FFT bin of the detrended series (linear, then quadratic, cubic and log detrending retries). On sub-daily data the daily cadence is re-scored against the FFT answer so slow drift cannot masquerade as a multi-day season. Constant and exact-trend series report no period; exports that require a period then use a minimal fallback that the UI labels as a fallback, never as detected.",
    terms: ["periodicity", "seasonality", "FFT", "cycle"],
  },
  {
    id: "concept-lag",
    title: "Lag",
    category: "concept",
    summary: "How many observations back a feature looks (lag 1 = the previous sample).",
    body:
      "Lag features are always past-only: lag k at time t is the value at t-k, never a future value. Feature selection ranks these lags, and the forecast models use them as autoregressive terms. The lag matrix is capped at 12 lags and may shrink further for short series or to respect the mutual-information work budget; the UI always shows the width actually used.",
    terms: ["lag feature", "autoregressive", "past-only"],
  },
  {
    id: "concept-acf-pacf",
    title: "ACF and PACF",
    category: "concept",
    summary:
      "Autocorrelation at each lag, and partial autocorrelation with shorter lags removed.",
    formula:
      "ACF: ρ_k = Σₜ (xₜ − x̄)(xₜ₋ₖ − x̄) / Σₜ (xₜ − x̄)²\nPACF: the lag-k coefficient of an AR(k) fit (Yule–Walker, ywadjusted)",
    body:
      "The ACF measures how strongly the series correlates with itself at each lag. The PACF removes the effect of the shorter lags, so a sharp PACF cut-off suggests an AR order. Bars are plotted with exact values in a table beside them.",
    terms: ["autocorrelation", "partial autocorrelation", "correlogram"],
    references: [
      {
        label: "Box, Jenkins & Reinsel",
        citation: "Box, G. E. P., Jenkins, G. M. & Reinsel, G. C. (2015). Time Series Analysis: Forecasting and Control, 5th ed. Wiley.",
      },
    ],
  },
  {
    id: "concept-adf",
    title: "ADF test (unit root)",
    category: "concept",
    summary:
      "Augmented Dickey–Fuller test; the null is a unit root (non-stationary).",
    formula:
      "Δxₜ = α + βt + γxₜ₋₁ + Σᵢ δᵢΔxₜ₋ᵢ + εₜ   (test γ = 0)",
    body:
      "A small p-value (≤ 0.05) rejects the unit-root null, so the series is plausibly stationary. A large p-value does not prove non-stationarity; it means the test could not reject it. The lag is the largest valid design lag up to 4, with a smaller labelled lag when that design is singular. Regression 'c' includes a constant.",
    terms: ["Dickey-Fuller", "unit root", "stationarity"],
    references: [
      {
        label: "Dickey & Fuller (1979)",
        citation: "Dickey, D. A. & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. Journal of the American Statistical Association, 74(366), 427–431.",
      },
      {
        label: "Said & Dickey (1984)",
        citation: "Said, S. E. & Dickey, D. A. (1984). Testing for unit roots in autoregressive-moving average models of unknown order. Biometrika, 71(3), 599–607.",
      },
      {
        label: "MacKinnon (1994)",
        citation: "MacKinnon, J. G. (1994). Approximate asymptotic distribution functions for unit-root and cointegration tests. Journal of Business & Economic Statistics, 12(2), 167–176.",
      },
    ],
  },
  {
    id: "concept-kpss",
    title: "KPSS test (stationarity)",
    category: "concept",
    summary:
      "The null is the opposite of ADF: KPSS assumes stationarity and tests against a unit root.",
    body:
      "KPSS complements ADF: rejecting KPSS (small p-value) suggests non-stationarity, while not rejecting it is consistent with a stationary series. Read both tests together: ADF not rejecting plus KPSS rejecting is strong evidence of a unit root; the reverse combination suggests stationarity.",
    terms: ["stationarity", "unit root", "complement"],
    references: [
      {
        label: "Kwiatkowski et al. (1992)",
        citation: "Kwiatkowski, D., Phillips, P. C. B., Schmidt, P. & Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. Journal of Econometrics, 54(1–3), 159–178.",
      },
    ],
  },
  {
    id: "concept-held-out",
    title: "Training slice and held-out slice",
    category: "concept",
    summary:
      "The first 80% trains the model; the remaining tail scores it and never entered the fit.",
    body:
      "Every model is fitted on the first 80% of the cleaned series (the training slice) and scored on the rest (the held-out tail). A held-out score is honest only for models you did not select on it: when auto mode ranks models by held-out RMSE, that score is also the selection score, and the UI labels it as such. Training metrics come from inside the fit and are never ranked against held-out ones.",
    terms: ["train/test split", "out-of-sample", "validation"],
  },
  {
    id: "concept-mae-rmse",
    title: "MAE and RMSE",
    category: "concept",
    summary: "Average absolute error, and the square root of the average squared error.",
    formula: "MAE = (1/n) Σ |yᵢ − ŷᵢ|\nRMSE = √((1/n) Σ (yᵢ − ŷᵢ)²)",
    body:
      "Both are in the units of the data (lower is better). RMSE penalises large errors more heavily than MAE. Neither is scale-free, so compare models on the same series only.",
    terms: ["metrics", "error", "accuracy"],
    references: [
      {
        label: "Hyndman & Koehler (2006)",
        citation: "Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22(4), 679–688.",
      },
    ],
  },
  {
    id: "concept-mape-smape",
    title: "MAPE and sMAPE",
    category: "concept",
    summary:
      "Percentage errors; MAPE is unavailable when an actual is zero, sMAPE stays finite.",
    formula:
      "MAPE = (100/n) Σ |(yᵢ − ŷᵢ) / yᵢ|   (undefined for yᵢ = 0)\nsMAPE = (100/n) Σ 2|yᵢ − ŷᵢ| / (|yᵢ| + |ŷᵢ|)",
    body:
      "MAPE divides by the actual value, so a zero actual makes it undefined: the UI shows “—” and explains why instead of dropping the row silently. sMAPE is zero-safe but still scale-dependent. Both are percentages in the tables.",
    terms: ["percentage error", "zero actual", "sMAPE"],
    references: [
      {
        label: "Makridakis (1993)",
        citation: "Makridakis, S. (1993). Accuracy measures: theoretical and practical concerns. International Journal of Forecasting, 9(4), 527–529.",
      },
    ],
  },
  {
    id: "concept-feature-selection",
    title: "Feature selection",
    category: "concept",
    summary:
      "Rank past-only lag features (or CSV columns) by a chosen score against the target.",
    body:
      "Pearson measures linear correlation, Spearman rank correlation, F-regression the ANOVA F statistic of a linear model, and mutual information non-linear dependence. Scores from different methods live on different scales and are never compared directly: auto mode ranks per method and averages ranks (consensus) instead.",
    terms: ["pearson", "spearman", "f_regression", "mutual_info", "ranking"],
  },
  {
    id: "concept-consensus-ranking",
    title: "Consensus ranking",
    category: "concept",
    summary:
      "Average the per-method ranks of each lag, penalising lags a method did not rank; the lowest mean rank wins.",
    body:
      "Each method ranks features best-first. For every lag the consensus adds its rank from each successful method that ranked it, and for each successful method that did not (a shrunk matrix or a failed method) a penalty of that method's ranked-feature count + 1; the mean divides by all successful rankings, not only those that included the lag. The lowest mean rank wins, ties break to the smaller lag, and the winner's methods-including count reports how many rankings actually contained it. This is why scores on different scales are never compared: only ordinal ranks are averaged.",
    terms: ["mean rank", "auto winner", "best lag"],
  },
  {
    id: "concept-exogenous",
    title: "Exogenous features",
    category: "concept",
    summary:
      "Explanatory columns from outside the target series, used by ARIMAX/VARX-style models.",
    body:
      "Exogenous features are the other CSV columns (and calendar sines) selected as relevant to the target. Their future values are required to forecast beyond the data: without a future-rows CSV the exogenous models are blocked with the reason shown, never silently dropped. Date-derived features for future timestamps are generated automatically.",
    terms: ["exog", "external regressors", "ARIMAX", "VARX"],
  },
  {
    id: "concept-future-rows",
    title: "Future exogenous values",
    category: "concept",
    summary:
      "Timestamp plus the selected external columns, named exactly as in the upload, for the forecast horizon.",
    body:
      "Future rows supply the external values the exogenous models need beyond the end of the series. Paste them, append them or upload a CSV; the header template on the card names the exact columns. Typing never re-runs every model: rows are applied on click, so you can prepare a horizon and then use it.",
    terms: ["future rows csv", "future exogenous", "horizon", "forecast inputs"],
  },
  {
    id: "concept-forecast-interval",
    title: "Prediction intervals",
    category: "concept",
    summary:
      "A lower/upper band around a forecast at a chosen confidence level, where the export supports it.",
    body:
      "An interval is not a guarantee: it states a range that should contain the future value at the requested confidence if the model is right. A wider interval means more uncertainty. Forecast cards plot the bounds when the export returns them.",
    terms: ["confidence", "interval", "uncertainty"],
  },
  {
    id: "concept-flat-forecast",
    title: "Flat forecast diagnostics",
    category: "concept",
    summary:
      "Why a forecast line can be flat: by design (SES), constant input, or a degenerate fit.",
    body:
      "A flat line is not always a bug. Simple exponential smoothing's multi-step forecast is the final level by definition, so it is flat by design and the chart also draws its varying one-step fitted path. A constant input explains any model's flat path. A flat ARIMA on non-constant input is called degenerate rather than excused.",
    terms: ["constant forecast", "diagnostic", "SES"],
  },
  {
    id: "concept-worker-cancel",
    title: "Web Worker and cancellation",
    category: "concept",
    summary:
      "Heavy WASM work runs off the main thread and can be cancelled; the page stays usable.",
    body:
      "A pool of Web Workers runs the analysis and the function showcase, reporting progress at stage, method, model and function boundaries. A synchronous WASM call cannot be interrupted, so cancelling terminates that worker and respawns a fresh one: you never wait for the runaway call to finish, and the page never freezes. Where Workers are unavailable the same queue runs inline.",
    terms: ["progress", "cancel", "responsive", "worker pool"],
  },
  {
    id: "concept-wasm",
    title: "WebAssembly (WASM)",
    category: "concept",
    summary:
      "The Rust crate compiled to wasm32 and loaded in the browser; all computation is local.",
    body:
      "Every number on the page comes from the Rust/WASM module compiled from this repository: there is no server round-trip and no external runtime for compute. The module is loaded once from ./wasm/ and runs both on the main thread (light UI helpers) and in workers (heavy analysis).",
    terms: ["Rust", "wasm-bindgen", "local compute"],
  },
  {
    id: "concept-fixture",
    title: "Bundled example datasets",
    category: "concept",
    summary:
      "The verified series copied from verification/fixtures at build time, plus the multi-column weather example, never hand-duplicated.",
    body:
      "AirPassengers, Mauna Loa CO₂, sunspots, a seeded synthetic irregular series and a generated New York business-day series come from verification/fixtures with their source and licence manifests (see NOTICE). The hourly weather example (temperature, humidity, wind) is the site's own multi-column test fixture, bundled so the exogenous/multivariate path can be tried end-to-end. The fixture series are the same data the Rust golden tests use, so the page and the crate agree by construction.",
    terms: ["datasets", "examples", "fixtures", "multi-column"],
  },
  {
    id: "concept-pwa",
    title: "Installable offline PWA",
    category: "concept",
    summary:
      "A service worker precaches the exact build; later visits work with no network.",
    body:
      "The cache name embeds a content hash of every precached file: an unchanged build keeps its cache, a new deploy installs beside the old one, activates and deletes the old. Navigations are network-first with the cached index as the offline fallback. All URLs are relative, so it works on a Pages sub-path.",
    terms: ["service worker", "offline", "cache", "install"],
    references: [
      {
        label: "W3C Service Workers",
        citation: "W3C (2019). Service Workers 1. W3C Candidate Recommendation, https://www.w3.org/TR/service-workers-1/ (read offline: the implementation is in this repository).",
      },
    ],
  },
];

const UI_ENTRIES: DocEntry[] = [
  {
    id: "ui-analysis-mode",
    title: "Analysis mode (Auto / Manual)",
    category: "ui",
    controlId: "analysis-mode",
    summary:
      "Auto runs the whole pipeline and picks the winner; Manual enables the method and model selectors.",
    body:
      "Auto is the default. Manual stops the auto pipeline from running: it uses your feature-selection method and forecast model instead of ranking every method and model itself, and the auto-only multivariate stage does not run. The mode also decides which headline results are shown: auto's pick in auto mode, your model in manual mode, never one substituted for the other.",
    terms: ["auto", "manual", "mode"],
  },
  {
    id: "ui-dataset-select",
    title: "Bundled dataset selector",
    category: "ui",
    controlId: "dataset-select",
    summary:
      "Loads one of the verified fixture datasets instead of a dropped file.",
    body:
      "Selecting a dataset cancels any in-flight file read and loads the fixture from ./data/. The example gallery below offers the same datasets with descriptions and one-click load. Choosing 'Dropped file' keeps your uploaded CSV.",
    terms: ["dataset", "fixture", "example"],
  },
  {
    id: "ui-feature-method",
    title: "Feature-selection method",
    category: "ui",
    controlId: "method-select",
    summary:
      "Pearson, Spearman, F-regression or mutual information; disabled in Auto mode.",
    body:
      "The method scores past-only lag features against the target. In Auto mode every auto method runs and the consensus decides; in Manual mode this selector chooses the single method. Mutual information is capped by a work budget and the lag width is shrunk to respect it, which the UI reports.",
    terms: ["pearson", "spearman", "f_regression", "mutual_info"],
  },
  {
    id: "ui-value-column",
    title: "Value column to analyse",
    category: "ui",
    controlId: "value-column-select",
    summary:
      "Which numeric column of a multi-column CSV is feature-selected and predicted.",
    body:
      "Default: the first numeric column. The other columns are ranked against it in the multiple-entries feature selection and feed the multi-series showcase runners. Changing the column re-runs the pipeline with the new target.",
    terms: ["column", "target", "multi-column"],
  },
  {
    id: "ui-forecast-model",
    title: "Forecast model",
    category: "ui",
    controlId: "model-select",
    summary:
      "The manual-mode model scored on the held-out tail; Auto ignores it and fits every model.",
    body:
      `Every key maps to a real WASM export (the site-manual-forecast-models gate enforces it). The ${FORECAST_MODEL_KEYS.length} models are ${FORECAST_MODEL_KEYS.map((key) => `“${FORECAST_MODEL_LABELS[key]}”`).join(", ")}. In Auto mode the selector is disabled because every model runs anyway.`,
    terms: ["model", "ARIMA", "ETS", "Theta", "Holt-Winters"],
  },
  {
    id: "ui-calendar-sines",
    title: "Calendar sine candidates",
    category: "ui",
    controlId: "calendar-sines-toggle",
    summary:
      "Include day/week/month/year sine features in the multiple-entries ranking.",
    body:
      "Each sine is sin(0) at its period start, peaks mid-period and returns toward 0 at the period end. Toggle them off to rank only the CSV columns. Constant candidates on an axis are excluded with the reason named, and the per-period table still lists every candidate.",
    terms: ["calendar", "date features", "sine"],
  },
  {
    id: "ui-future-rows",
    title: "Future rows CSV",
    category: "ui",
    controlId: "future-rows",
    summary:
      "Paste or upload the future timestamp and external columns the exogenous models need.",
    body:
      "The header must name the timestamp plus every selected external column exactly as in the upload. Rows apply on click so typing does not re-run every model; a parse error stays visible. Without future rows the exogenous models are blocked with the reason, never silently dropped.",
    terms: ["future exogenous", "horizon", "multivariate"],
  },
  {
    id: "ui-family-filter",
    title: "Filter by family",
    category: "ui",
    controlId: "family-filter",
    summary: "Limits the function showcase to one family of exports.",
    body:
      "Families group the exports by purpose (statistics, forecasts, calendar, multi-series, …). Filtering is purely visual: every function still ran on the current dataset and the tab header keeps the total.",
    terms: ["showcase", "family", "filter"],
  },
  {
    id: "ui-showcase-inputs",
    title: "Per-function inputs",
    category: "ui",
    controlId: "showcase-inputs",
    summary:
      "Every tunable argument the showcase exposes is editable on its card; changing one re-runs just that function.",
    body:
      "Values start at the defaults the page always used and are merged per function. Stale keys are ignored. Both per-card resets and the global reset restore the defaults. Inputs are labelled with help text where the range is not obvious.",
    terms: ["parameters", "defaults", "reset"],
  },
  {
    id: "ui-docs-search",
    title: "Docs search",
    category: "ui",
    controlId: "docs-search",
    summary:
      "Type to search every doc entry; results update live and the count is announced.",
    body:
      "Search is case-insensitive and ignores accents and underscores, so 'rolling mean' finds rolling_mean_series. Every token must match somewhere, and title matches rank first. Arrow keys move through the result list, Enter opens the focused entry, and Escape clears the search. All matching happens locally in the bundle.",
    terms: ["search", "keyboard", "accessible"],
  },
  {
    id: "ui-pipeline-stepper",
    title: "Pipeline stepper",
    category: "ui",
    controlId: "pipeline-steps",
    summary:
      "Five steps with a text status and one-line detail: what ran and what needs attention.",
    body:
      "Statuses are always words, never colour alone: Done, Partial, Needs attention, Skipped, Not started. While the worker is running the progress panel replaces it and names the export currently running, with a Cancel button.",
    terms: ["steps", "status", "progress"],
  },
  {
    id: "ui-run-trace",
    title: "What ran (run trace)",
    category: "ui",
    controlId: "run-trace",
    summary:
      "An inspectable log of inputs, pipeline steps, WASM exports and errors for the current run.",
    body:
      "The trace is always visible, including when the worker fails or is cancelled, and groups the dataset and settings you supplied, each pipeline step with its output, the auto pipeline's stages/methods/candidates/multivariate models, the multiple-entries ranking, each analysis export with ok/error, and the showcase functions with their durations. It is built from the same state the page renders, so it can never claim a step ran that the stepper shows as skipped. A future-rows parse error is reported as not applied, because the pipeline received none.",
    terms: ["log", "trace", "debug", "what ran"],
  },
  {
    id: "ui-example-gallery",
    title: "Example dataset gallery",
    category: "ui",
    controlId: "example-gallery",
    summary:
      "Described example datasets with one-click load: airline, weather, irregular, calendar.",
    body:
      "Each example names the series, what makes it interesting and what to try first. One click loads it through the same bundled-dataset path as the selector, so it runs end-to-end with the full analysis. Most are the verified fixtures; the hourly weather example is the site's multi-column test fixture, and none is hand-copied data.",
    terms: ["examples", "gallery", "datasets"],
  },
  {
    id: "ui-tutorials",
    title: "Guided tutorials",
    category: "ui",
    controlId: "tutorials",
    summary:
      "Step-by-step in-app walkthroughs for Auto, Manual/exog, the custom chain builder and configuration/sharing.",
    body:
      "Each tutorial lists ordered steps with the doc entry to read and, where possible, a button that performs the step (switch mode, load an example, open a tab). You can follow the whole walkthrough or jump to a step; nothing is hidden behind an external link.",
    terms: ["tutorial", "walkthrough", "learning"],
  },
  {
    id: "ui-advanced-settings",
    title: "Advanced settings",
    category: "ui",
    controlId: "advanced-settings",
    summary:
      "The less-used feature-selection method and forecast-model selectors stay collapsed until you open them.",
    body:
      "Progressive disclosure keeps the first screen beginner-friendly: the method and model selectors live in a collapsed panel and are only enabled in Manual mode. Opening the panel never changes a default on its own, and a tutorial can open it for you. Calendar candidates, future rows and per-function inputs are separate controls documented in their own entries.",
    terms: ["progressive disclosure", "advanced", "collapse"],
  },
  {
    id: "ui-progress-cancel",
    title: "Progress and Cancel",
    category: "ui",
    controlId: "progress-cancel",
    summary:
      "A real progress bar (with aria-valuenow) plus Cancel for the running worker job.",
    body:
      "The percentage and detail line name the stage/export in progress. Cancel terminates the busy worker and respawns a fresh one; the cancelled panel offers Run again. Errors offer Retry instead.",
    terms: ["cancel", "retry", "progressbar"],
  },
];

const FORMULA_ENTRIES: DocEntry[] = [
  {
    id: "formula-descriptive",
    title: "Population moments",
    category: "formula",
    summary:
      "Mean, population variance, skewness and excess kurtosis, as computed by descriptive_stats_series.",
    formula:
      "mean = (1/n) Σ xᵢ\nvariance = (1/n) Σ (xᵢ − mean)²\nmₖ = (1/n) Σ (xᵢ − mean)ᵏ\nskewness = m₃ / m₂^(3/2)\nexcess kurtosis = m₄ / m₂² − 3",
    body:
      "Population (biased) moments match SciPy's default ddof=0. The table shows all eight returned values, including sum, min, max and count.",
    terms: ["mean", "variance", "skew", "kurtosis", "descriptive"],
  },
  {
    id: "formula-error-metrics",
    title: "Forecast error metrics",
    category: "formula",
    summary: "MAE, RMSE, MAPE and sMAPE as shown on the leaderboards.",
    formula:
      "MAE = (1/n) Σ |yᵢ − ŷᵢ|\nRMSE = √((1/n) Σ (yᵢ − ŷᵢ)²)\nMAPE = (100/n) Σ |(yᵢ − ŷᵢ)/yᵢ|  (yᵢ ≠ 0)\nsMAPE = (100/n) Σ 2|yᵢ − ŷᵢ| / (|yᵢ| + |ŷᵢ|)",
    body:
      "Lower is better for all four. MAPE is null (rendered “—”) when any actual is zero; sMAPE is the zero-safe alternative. Metrics are computed only on the held-out slice unless labelled training.",
    terms: ["MAE", "RMSE", "MAPE", "sMAPE", "accuracy"],
  },
  {
    id: "formula-ses",
    title: "Simple exponential smoothing (SES)",
    category: "formula",
    summary: "A level updated by α; multi-step forecasts are the final level, by definition.",
    formula:
      "ℓₜ = αxₜ + (1 − α)ℓₜ₋₁\nŷₜ₊ₕ = ℓₜ",
    body:
      "Because the forecast is the last level for every horizon, the multi-step path is flat by design. The page also draws the one-step fitted path, which is the part of SES that varies, and labels the flatness.",
    terms: ["SES", "exponential smoothing", "level"],
    references: [
      {
        label: "Hyndman & Athanasopoulos",
        citation: "Hyndman, R. J. & Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts.",
      },
    ],
  },
  {
    id: "formula-holt",
    title: "Holt linear trend (damped)",
    category: "formula",
    summary: "Level plus a damped trend; the damping factor φ shrinks the trend as the horizon grows.",
    formula:
      "ℓₜ = αxₜ + (1 − α)(ℓₜ₋₁ + φbₜ₋₁)\nbₜ = β(ℓₜ − ℓₜ₋₁) + (1 − β)φbₜ₋₁\nŷₜ₊ₕ = ℓₜ + (φ + φ² + … + φʰ)bₜ",
    body:
      "With φ = 1 this is the classic Holt method; damping avoids the straight-line trend running away far beyond the data.",
    terms: ["Holt", "trend", "damped"],
  },
  {
    id: "formula-holt-winters",
    title: "Holt–Winters additive",
    category: "formula",
    summary: "Level, trend and a seasonal component of length m, added to the forecast.",
    formula:
      "ℓₜ = α(xₜ − sₜ₋ₘ) + (1 − α)(ℓₜ₋₁ + bₜ₋₁)\nbₜ = β(ℓₜ − ℓₜ₋₁) + (1 − β)bₜ₋₁\nsₜ = γ(xₜ − ℓₜ₋₁ − bₜ₋₁) + (1 − γ)sₜ₋ₘ\nŷₜ₊ₕ = ℓₜ + hbₜ + sₜ₊ₕ₋ₘ⌈h/m⌉",
    body:
      "The seasonal period comes from the detected period, or the labelled fallback when none was detected. Additive seasonality assumes a constant seasonal amplitude.",
    terms: ["Holt-Winters", "seasonal smoothing", "triple exponential"],
  },
  {
    id: "formula-seasonal-naive",
    title: "Seasonal naive",
    category: "formula",
    summary: "Repeat the value from the same season one period earlier.",
    formula: "ŷₜ₊ₕ = yₜ₊ₕ₋ₘ⌈h/m⌉",
    body:
      "The simplest seasonal baseline: no parameters beyond the period m. It is a strong benchmark on stable seasonal data and a weak one on trending data.",
    terms: ["naive", "baseline", "seasonal"],
  },
  {
    id: "formula-ar",
    title: "Autoregressive model AR(p)",
    category: "formula",
    summary: "Regress the series on its own p past values plus noise.",
    formula: "xₜ = c + Σᵢ₌₁ᵖ φᵢxₜ₋ᵢ + εₜ",
    body:
      "Fitted by OLS on the training slice. The order is chosen from the sample count (and capped) by arOrderForTrainCount, with a fallback when the design is singular.",
    terms: ["AR", "autoregression", "OLS"],
    references: [
      {
        label: "Hamilton (1994)",
        citation: "Hamilton, J. D. (1994). Time Series Analysis. Princeton University Press.",
      },
    ],
  },
  {
    id: "formula-arima",
    title: "ARIMA / SARIMA",
    category: "formula",
    summary: "Autoregressive integrated moving average, with a seasonal airline form when a period is detected.",
    formula:
      "φ(B)(1 − B)ᵈ(1 − Bˢ)ᴰ xₜ = θ(B)Θ(Bˢ) εₜ\nφ(B) = 1 − ΣφᵢBⁱ,  θ(B) = 1 + ΣθᵢBⁱ",
    body:
      "A detected seasonal period uses the airline form (0,1,1)(0,1,1,s); otherwise ARIMA(1,1,1) is used, never the degenerate (0,1,1). Estimation is conditional-sum-of-squares style, with the documented deviation from statsmodels' MLE recorded in the parity report.",
    terms: ["ARIMA", "SARIMA", "airline", "integration"],
    references: [
      {
        label: "Hyndman & Khandakar (2008)",
        citation: "Hyndman, R. J. & Khandakar, Y. (2008). Automatic time series forecasting: the forecast package for R. Journal of Statistical Software, 27(3), 1–22.",
      },
    ],
  },
  {
    id: "formula-ets",
    title: "ETS (error, trend, seasonality)",
    category: "formula",
    summary: "Exponential-smoothing state space with AICc-guided component selection.",
    formula:
      "yₜ = ℓₜ₋₁ + φbₜ₋₁ + sₜ₋ₘ + εₜ\nAICc = AIC + 2k(k+1)/(n − k − 1)",
    body:
      "The model picks among error/trend/seasonal variants and scores them with AICc, penalising extra parameters on short series. Simulated prediction intervals carry the documented 15% parity allowance.",
    terms: ["ETS", "state space", "AICc"],
    references: [
      {
        label: "Hyndman et al. (2002)",
        citation: "Hyndman, R. J., Koehler, A. B., Snyder, R. D. & Grose, S. (2002). A state space framework for automatic forecasting using exponential smoothing methods. International Journal of Forecasting, 18(3), 439–454.",
      },
    ],
  },
  {
    id: "formula-theta",
    title: "Theta method",
    category: "formula",
    summary: "Deseasonalise, combine a theta line with SES, then reseasonalise.",
    formula:
      "Zₜ(0) = a + b·t   (linear trend)\nZₜ(2) = 2yₜ − (a + b·t)\nŷₜ₊ₕ = SES(Z(2)) + (h/2)·b",
    body:
      "A theta of 0 gives the linear regression line and θ = 2 amplifies the curvature around it; the method averages an SES forecast of the θ = 2 line with half the trend slope. It is a robust M3-winning benchmark.",
    terms: ["Theta", "benchmark", "deseasonalise"],
    references: [
      {
        label: "Assimakopoulos & Nikolopoulos (2000)",
        citation: "Assimakopoulos, V. & Nikolopoulos, K. (2000). The theta model: a decomposition approach to forecasting. International Journal of Forecasting, 16(4), 521–530.",
      },
    ],
  },
  {
    id: "formula-garch",
    title: "GARCH / GJR-GARCH / EGARCH",
    category: "formula",
    summary: "Conditional-variance models for volatility clustering.",
    formula:
      "GARCH(1,1): σ²ₜ = ω + αε²ₜ₋₁ + βσ²ₜ₋₁\nGJR: σ²ₜ = ω + αε²ₜ₋₁ + γε²ₜ₋₁·1[εₜ₋₁<0] + βσ²ₜ₋₁\nEGARCH: ln σ²ₜ = ω + α(|zₜ₋₁| − E|z|) + γzₜ₋₁ + β ln σ²ₜ₋₁",
    body:
      "GARCH captures volatility clustering; GJR adds asymmetry for negative shocks; EGARCH models the log variance so it is automatically positive and asymmetric.",
    terms: ["volatility", "ARCH", "heteroscedasticity"],
    references: [
      {
        label: "Engle (1982)",
        citation: "Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica, 50(4), 987–1007.",
      },
      {
        label: "Bollerslev (1986)",
        citation: "Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics, 31(3), 307–327.",
      },
      {
        label: "Glosten et al. (1993)",
        citation: "Glosten, L. R., Jagannathan, R. & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. Journal of Finance, 48(5), 1779–1801.",
      },
      {
        label: "Nelson (1991)",
        citation: "Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: a new approach. Econometrica, 59(2), 347–370.",
      },
    ],
  },
  {
    id: "formula-granger",
    title: "Granger causality",
    category: "formula",
    summary: "Does past x improve the forecast of y beyond y's own past?",
    formula:
      "yₜ = c + Σᵢ αᵢyₜ₋ᵢ + Σⱼ βⱼxₜ₋ⱼ + εₜ   (F-test on all βⱼ = 0)",
    body:
      "Rejecting all β = 0 means x Granger-causes y: x's past carries information about y's future beyond y's own history. It is predictive evidence, not philosophical causation.",
    terms: ["causality", "predictive", "F-test"],
    references: [
      {
        label: "Granger (1969)",
        citation: "Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. Econometrica, 37(3), 424–438.",
      },
    ],
  },
  {
    id: "formula-johansen",
    title: "Johansen cointegration",
    category: "formula",
    summary: "Trace and max-eigenvalue tests for shared long-run equilibria in a vector series.",
    formula:
      "LR_trace(r) = −T Σᵢ₌ᵣ₊₁ᵖ ln(1 − λᵢ)\nLR_max(r, r+1) = −T ln(1 − λᵣ₊₁)",
    body:
      "A cointegrating rank r > 0 means r independent long-run relationships exist among the variables, so a VECM (not a VAR in differences alone) is the right model. Critical values depend on the deterministic-term assumption.",
    terms: ["cointegration", "VECM", "rank", "eigenvalue"],
    references: [
      {
        label: "Johansen (1991)",
        citation: "Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. Econometrica, 59(6), 1551–1580.",
      },
    ],
  },
  {
    id: "formula-zivot-andrews",
    title: "Zivot–Andrews structural-break unit-root test",
    category: "formula",
    summary: "A unit-root test that allows one endogenous break, so it does not fake stationarity from a break.",
    formula:
      "xₜ = μ + θ·DUₜ(λ) + βt + γ·DTₜ(λ) + αxₜ₋₁ + ΣδᵢΔxₜ₋ᵢ + εₜ\nλ* = argminₜ t-stat(α)",
    body:
      "The break date is chosen where the unit-root statistic is most favourable, and its critical values account for that search. The null is a unit root with a possibly one-time break; rejecting suggests stationarity around a break. ADF can confuse a break with a unit root, which is why this test exists.",
    terms: ["structural break", "unit root", "Zivot", "Andrews"],
    references: [
      {
        label: "Zivot & Andrews (1992)",
        citation: "Zivot, E. & Andrews, D. W. K. (1992). Further evidence on the great crash, the oil-price shock, and the unit-root hypothesis. Journal of Business & Economic Statistics, 10(3), 251–270.",
      },
    ],
  },
  {
    id: "formula-stl",
    title: "STL / MSTL decomposition",
    category: "formula",
    summary: "Loess-based seasonal-trend decomposition, with MSTL iterating several seasonal periods.",
    formula:
      "STL (additive): xₜ = Tₜ + Sₜ + Rₜ\nMSTL: xₜ = Tₜ + Σⱼ Sₜ⁽ʲ⁾ + Rₜ",
    body:
      "STL alternates loess smoothing of the seasonal and trend components with robustness iterations that down-weight outliers. MSTL applies it for each seasonal period in turn. The page plots trend and seasonal components with a table of every point.",
    terms: ["STL", "MSTL", "loess", "decomposition"],
    references: [
      {
        label: "Cleveland et al. (1990)",
        citation: "Cleveland, R. B., Cleveland, W. S., McRae, J. E. & Terpenning, I. (1990). STL: a seasonal-trend decomposition procedure based on loess. Journal of Official Statistics, 6(1), 3–73.",
      },
      {
        label: "Bandara et al. (2021)",
        citation: "Bandara, K., Hyndman, R. J. & Bergmeir, C. (2021). MSTL: a seasonal-trend decomposition algorithm for time series with multiple seasonal patterns. arXiv:2107.13462.",
      },
    ],
  },
  {
    id: "formula-spectral",
    title: "Welch PSD, spectrogram and Lomb–Scargle",
    category: "formula",
    summary:
      "Frequency-domain summaries for regular grids (Welch, spectrogram) and irregular sampling (Lomb–Scargle).",
    formula:
      "Welch: average |FFT(window·segment)|² over overlapping segments\nLomb–Scargle: P(ω) ∝ [Σ(xₜ − x̄)cos ω(tₜ − τ)]²/Σcos² + [Σ(xₜ − x̄)sin ω(tₜ − τ)]²/Σsin²",
    body:
      "Welch trades resolution for variance reduction; the spectrogram repeats it over time windows. Lomb–Scargle is the least-squares periodogram for unevenly spaced samples, so an irregular axis can still be analysed.",
    terms: ["spectrum", "FFT", "periodogram", "irregular"],
    references: [
      {
        label: "Welch (1967)",
        citation: "Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra. IEEE Transactions on Audio and Electroacoustics, 15(2), 70–73.",
      },
      {
        label: "Lomb (1976) / Scargle (1982)",
        citation: "Lomb, N. R. (1976). Least-squares frequency analysis of unequally spaced data. Astrophysics and Space Science, 39, 447–462. Scargle, J. D. (1982). Studies in astronomical time series analysis. II. Astrophysical Journal, 263, 835–853.",
      },
    ],
  },
  {
    id: "formula-information-criteria",
    title: "AIC, BIC and AICc",
    category: "formula",
    summary: "Penalised likelihood scores used to choose model orders.",
    formula:
      "AIC = 2k − 2 ln L\nBIC = k ln n − 2 ln L\nAICc = AIC + 2k(k+1)/(n − k − 1)",
    body:
      "All three reward fit and penalise parameters; BIC penalises more strongly on large n and AICc corrects AIC for small samples. Lower is better.",
    terms: ["model selection", "likelihood", "AIC", "BIC"],
  },
];

/** Extra documentation merged into the generated per-export entry. */
const EXPORT_DOC_OVERRIDES: Readonly<
  Record<string, Pick<DocEntry, "body" | "formula" | "references">>
> = {
  descriptive_stats_series: {
    formula:
      "returns [count, sum, min, max, mean, std(population), skewness, excess kurtosis]",
    references: [
      {
        label: "SciPy",
        citation: "SciPy reference: scipy.stats.describe / skew / kurtosis with bias=True (population moments).",
      },
    ],
  },
  augmented_dickey_fuller_series: {
    formula: "Δxₜ = α + βt + γxₜ₋₁ + ΣδᵢΔxₜ₋ᵢ + εₜ",
    references: [
      {
        label: "Dickey & Fuller (1979)",
        citation: "Dickey, D. A. & Fuller, W. A. (1979). JASA, 74(366), 427–431.",
      },
    ],
  },
  kpss_test_series: {
    references: [
      {
        label: "Kwiatkowski et al. (1992)",
        citation: "Kwiatkowski, D. et al. (1992). Journal of Econometrics, 54(1–3), 159–178.",
      },
    ],
  },
  phillips_perron_series: {
    references: [
      {
        label: "Phillips & Perron (1988)",
        citation: "Phillips, P. C. B. & Perron, P. (1988). Testing for a unit root in time series regression. Biometrika, 75(2), 335–346.",
      },
    ],
  },
  arch_lm_test_series: {
    references: [
      {
        label: "Engle (1982)",
        citation: "Engle, R. F. (1982). Econometrica, 50(4), 987–1007 (Lagrange-multiplier test for ARCH).",
      },
    ],
  },
  garch_volatility_series: {
    formula: "σ²ₜ = ω + αε²ₜ₋₁ + βσ²ₜ₋₁",
    references: [
      {
        label: "Bollerslev (1986)",
        citation: "Bollerslev, T. (1986). Journal of Econometrics, 31(3), 307–327.",
      },
    ],
  },
  granger_causality_series: {
    references: [
      {
        label: "Granger (1969)",
        citation: "Granger, C. W. J. (1969). Econometrica, 37(3), 424–438.",
      },
    ],
  },
  johansen_cointegration_series: {
    references: [
      {
        label: "Johansen (1991)",
        citation: "Johansen, S. (1991). Econometrica, 59(6), 1551–1580.",
      },
    ],
  },
  zivot_andrews_test_series: {
    references: [
      {
        label: "Zivot & Andrews (1992)",
        citation: "Zivot, E. & Andrews, D. W. K. (1992). Journal of Business & Economic Statistics, 10(3), 251–270.",
      },
    ],
  },
};

/** Family-level reading for the generated export entries. */
const FAMILY_REFERENCES: Readonly<Record<string, DocReference[]>> = {
  "Statistics & decomposition": [
    {
      label: "Hyndman & Athanasopoulos",
      citation: "Hyndman, R. J. & Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts.",
    },
  ],
  Forecasts: [
    {
      label: "Hyndman & Athanasopoulos",
      citation: "Hyndman, R. J. & Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts.",
    },
  ],
  "Features": [
    {
      label: "Hyndman & Athanasopoulos",
      citation: "Hyndman, R. J. & Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts.",
    },
  ],
  "Calendar & frequency": [
    {
      label: "Hamilton (1994)",
      citation: "Hamilton, J. D. (1994). Time Series Analysis. Princeton University Press.",
    },
  ],
  "Multi-series": [
    {
      label: "Lütkepohl (2005)",
      citation: "Lütkepohl, H. (2005). New Introduction to Multiple Time Series Analysis. Springer.",
    },
  ],
};

function exportEntry(entry: ShowcaseEntry): DocEntry {
  const params = entry.params ?? [];
  const paramLines = params.map((param) => {
    const help =
      param.help ??
      (param.options
        ? `one of ${param.options.map((option) => JSON.stringify(option)).join(", ")}`
        : `default ${String(param.defaultValue)}`);
    return `${param.label} (${param.key}): ${help}`;
  });
  const override = EXPORT_DOC_OVERRIDES[entry.name];
  return {
    id: `export-${entry.name}`,
    title: entry.name,
    category: "export",
    exportName: entry.name,
    summary: entry.blurb,
    body: [
      `Family: ${entry.family}.`,
      paramLines.length > 0 ? `Inputs: ${paramLines.join(" ")}` : "",
      apiReferenceSummary(entry.name),
      override?.body ?? "",
    ]
      .filter(Boolean)
      .join(" "),
    ...(override?.formula ? { formula: override.formula } : {}),
    terms: [entry.name.replaceAll("_", " "), entry.family],
    references: [
      {
        label: "Bundled API reference",
        citation: `api-reference.md (shipped with this offline site) documents ${entry.name}'s arguments, return shape, error codes and Python reference.`,
        href: "./api-reference.md",
      },
      ...(override?.references ?? []),
      ...(FAMILY_REFERENCES[entry.family] ?? []),
    ],
  };
}

const REFERENCE_ENTRIES: DocEntry[] = [
  {
    id: "reference-textbooks",
    title: "Textbooks and general references",
    category: "reference",
    summary:
      "The general time-series works the method and formula entries cite.",
    body:
      "These are the standard references for the methods implemented here. They are listed as citations only: the page never fetches them, so everything remains usable offline.",
    terms: ["bibliography", "citations", "books"],
    references: [
      {
        label: "Box, Jenkins & Reinsel (2015)",
        citation: "Box, G. E. P., Jenkins, G. M. & Reinsel, G. C. (2015). Time Series Analysis: Forecasting and Control, 5th ed. Wiley.",
      },
      {
        label: "Hyndman & Athanasopoulos (2021)",
        citation: "Hyndman, R. J. & Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd ed. OTexts.",
      },
      {
        label: "Hamilton (1994)",
        citation: "Hamilton, J. D. (1994). Time Series Analysis. Princeton University Press.",
      },
      {
        label: "Lütkepohl (2005)",
        citation: "Lütkepohl, H. (2005). New Introduction to Multiple Time Series Analysis. Springer.",
      },
      {
        label: "Shumway & Stoffer (2017)",
        citation: "Shumway, R. H. & Stoffer, D. S. (2017). Time Series Analysis and Its Applications, 4th ed. Springer.",
      },
    ],
  },
  {
    id: "reference-software",
    title: "Software references and parity",
    category: "reference",
    summary:
      "SciPy, statsmodels and scikit-learn are the numerical references the parity report compares against.",
    body:
      "The Rust implementation is compared against Python reference implementations in verification/ and the results are recorded in the parity report shipped with this offline site (parity-report.md) with per-operation tolerances. A deviation is documented, never silently accepted. These are implementation references: the deployed page needs none of them at runtime.",
    terms: ["SciPy", "statsmodels", "scikit-learn", "pandas", "parity"],
    references: [
      {
        label: "Bundled parity report",
        citation:
          "parity-report.md (shipped with this offline site) lists the measured per-operation errors against these libraries.",
        href: "./parity-report.md",
      },
      {
        label: "SciPy",
        citation: "Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature Methods, 17, 261–272.",
      },
      {
        label: "statsmodels",
        citation: "Seabold, S. & Perktold, J. (2010). statsmodels: econometric and statistical modeling with Python. Proceedings of the 9th Python in Science Conference.",
      },
      {
        label: "scikit-learn",
        citation: "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
      },
    ],
  },
  {
    id: "reference-rust-wasm",
    title: "Rust, WebAssembly and the web platform",
    category: "reference",
    summary:
      "The runtime stack: Rust, wasm-bindgen and the web platform APIs (Workers, service workers, Pages).",
    body:
      "All computation is the Rust crate compiled to wasm32-unknown-unknown and loaded through wasm-bindgen's web target. The UI is React rendered by Vite; heavy work uses Web Workers; offline support is a service worker. None of these needs a backend.",
    terms: ["Rust", "wasm-bindgen", "Web Worker", "service worker", "Vite", "React"],
    references: [
      {
        label: "Rust & WebAssembly",
        citation: "The Rust Programming Language (2024) and the WebAssembly specification, https://webassembly.github.io/spec/.",
      },
      {
        label: "wasm-bindgen",
        citation: "wasm-bindgen guide, https://rustwasm.github.io/wasm-bindgen/.",
      },
      {
        label: "Web Workers",
        citation: "WHATWG HTML Living Standard, section on Web Workers.",
      },
    ],
  },
];

/**
 * Every searchable doc entry: curated getting-started, glossary, UI, formula
 * and reference entries, plus one generated entry per WASM export in the
 * live showcase registry (so export coverage cannot drift).
 */
export const DOC_ENTRIES: DocEntry[] = [
  ...START_ENTRIES,
  ...CONCEPT_ENTRIES,
  ...UI_ENTRIES,
  ...FORMULA_ENTRIES,
  ...SHOWCASE.map(exportEntry),
  ...REFERENCE_ENTRIES,
];

const DOC_ENTRIES_BY_ID = new Map(DOC_ENTRIES.map((entry) => [entry.id, entry]));

/** Doc entry for a UI control id (e.g. "dataset-select"), or undefined. */
const DOC_ENTRIES_BY_CONTROL = new Map(
  UI_ENTRIES.filter((entry) => entry.controlId).map((entry) => [
    entry.controlId as string,
    entry,
  ]),
);

export function docEntryById(id: string): DocEntry | undefined {
  return DOC_ENTRIES_BY_ID.get(id);
}

export function docEntryForControl(controlId: string): DocEntry | undefined {
  return DOC_ENTRIES_BY_CONTROL.get(controlId);
}

export function docEntryForExport(exportName: string): DocEntry | undefined {
  return DOC_ENTRIES_BY_ID.get(`export-${exportName}`);
}

export function docEntriesInCategory(category: DocCategory): DocEntry[] {
  return DOC_ENTRIES.filter((entry) => entry.category === category);
}

/**
 * Case-, accent- and punctuation-insensitive text used by the search.
 * Underscores and dashes become spaces so "rolling mean" matches
 * `rolling_mean_series`.
 */
export function normalizeDocText(text: string): string {
  return text
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function tokenize(query: string): string[] {
  return [...new Set(normalizeDocText(query).split(" ").filter(Boolean))];
}

function fieldScore(field: string, token: string, weight: number): number {
  if (field === "") {
    return 0;
  }
  if (field === token) {
    return weight * 3;
  }
  if (field.startsWith(`${token} `) || field.endsWith(` ${token}`)) {
    return weight * 2;
  }
  if (field.split(" ").includes(token)) {
    return weight;
  }
  if (field.includes(token)) {
    return weight * 0.5;
  }
  return 0;
}

function entryScore(entry: DocEntry, tokens: string[]): number {
  const title = normalizeDocText(entry.title);
  const terms = normalizeDocText(
    [
      entry.terms?.join(" ") ?? "",
      entry.controlId ?? "",
      entry.exportName ?? "",
    ].join(" "),
  );
  const summary = normalizeDocText(entry.summary);
  const detail = normalizeDocText(
    [entry.body ?? "", entry.formula ?? "", ...(entry.references ?? []).flatMap((reference) => [reference.label, reference.citation])].join(
      " ",
    ),
  );
  let total = 0;
  for (const token of tokens) {
    const best = Math.max(
      fieldScore(title, token, 10),
      fieldScore(terms, token, 7),
      fieldScore(summary, token, 4),
      fieldScore(detail, token, 1),
    );
    if (best === 0) {
      return 0;
    }
    total += best;
  }
  return total;
}

const CATEGORY_INDEX = new Map(
  DOC_CATEGORY_ORDER.map((category, index) => [category, index]),
);

/**
 * Offline full-text search over DOC_ENTRIES. Every query token must match
 * (AND semantics); results are ranked by where they matched (title, aliases,
 * summary, detail) and then by category order and title. An empty query
 * lists the category in reading order, which is what the browser shows
 * before you type.
 */
export function searchDocs(
  query: string,
  options: DocSearchOptions = {},
): DocSearchResult[] {
  const category = options.category ?? "all";
  const limit = options.limit ?? 200;
  const tokens = tokenize(query);
  const pool =
    category === "all"
      ? DOC_ENTRIES
      : DOC_ENTRIES.filter((entry) => entry.category === category);
  const byReadingOrder = (a: DocEntry, b: DocEntry) =>
    (CATEGORY_INDEX.get(a.category) ?? 0) - (CATEGORY_INDEX.get(b.category) ?? 0) ||
    a.title.localeCompare(b.title);
  if (tokens.length === 0) {
    return [...pool]
      .sort(byReadingOrder)
      .slice(0, limit)
      .map((entry) => ({ entry, score: 0, matchedTerms: [] }));
  }
  const results: DocSearchResult[] = [];
  for (const entry of pool) {
    const score = entryScore(entry, tokens);
    if (score > 0) {
      results.push({ entry, score, matchedTerms: tokens });
    }
  }
  results.sort((a, b) => b.score - a.score || byReadingOrder(a.entry, b.entry));
  return results.slice(0, limit);
}

/** The UI controls the page instruments with a tooltip or doc link. */
export const MAJOR_CONTROL_IDS = [
  "analysis-mode",
  "dataset-select",
  "method-select",
  "value-column-select",
  "model-select",
  "calendar-sines-toggle",
  "future-rows",
  "family-filter",
  "showcase-inputs",
  "docs-search",
  "pipeline-steps",
  "run-trace",
  "example-gallery",
  "tutorials",
  "advanced-settings",
  "progress-cancel",
] as const;
