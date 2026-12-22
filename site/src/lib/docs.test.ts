import { describe, expect, it } from "vitest";

import {
  API_REFERENCE_ROWS,
  DOC_CATEGORY_LABELS,
  DOC_CATEGORY_ORDER,
  DOC_ENTRIES,
  MAJOR_CONTROL_IDS,
  docEntriesInCategory,
  docEntryById,
  docEntryForControl,
  docEntryForExport,
  normalizeDocText,
  parseApiReferenceRows,
  plainInlineMarkdown,
  searchDocs,
} from "./docs";
import { FORECAST_MODEL_KEYS, FORECAST_MODEL_LABELS } from "./pipeline";
import { SHOWCASE } from "./showcase";

describe("docs registry", () => {
  it("has a unique id for every entry", () => {
    const ids = DOC_ENTRIES.map((entry) => entry.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("has a unique title for every entry", () => {
    // Two entries with the same title are indistinguishable in search
    // results and in the details pane heading: opening one by id could show
    // the other. Titles must be unique (aliases belong in `terms`).
    const titles = DOC_ENTRIES.map((entry) => entry.title);
    const duplicates = titles.filter(
      (title, index) => titles.indexOf(title) !== index,
    );
    expect(duplicates).toEqual([]);
  });

  it("finds every entry when searching its exact title", () => {
    // The docs browser opens an entry by searching its title; an entry that
    // its own title cannot find would open nothing.
    for (const entry of DOC_ENTRIES) {
      const ids = searchDocs(entry.title).map((result) => result.entry.id);
      expect(ids, entry.id).toContain(entry.id);
    }
  });

  it("documents every live WASM export from the showcase registry", () => {
    // Export coverage is derived from the same registry the
    // site-wasm-coverage gate enforces, so a new export cannot ship
    // without searchable docs.
    for (const { name } of SHOWCASE) {
      const entry = docEntryForExport(name);
      expect(entry, name).toBeDefined();
      expect(entry?.category).toBe("export");
      expect(entry?.summary.length, name).toBeGreaterThan(0);
      expect(entry?.id).toBe(`export-${name}`);
      // Every export points at the API reference bundled with the site.
      expect(entry?.references?.length, name).toBeGreaterThan(0);
      expect(entry?.references?.[0]?.citation, name).toContain(
        "api-reference.md",
      );
      expect(entry?.references?.[0]?.href, name).toBe("./api-reference.md");
      // The per-export inputs/output/error notes are inlined from the
      // same document, so they are readable offline without opening it.
      expect(API_REFERENCE_ROWS.has(name), name).toBe(true);
      expect(entry?.body, name).toContain("Inputs:");
      // Tables with an Output column inline it as "Returns:"; the §2.5
      // forecast table has no Output column and keeps its model/layout
      // text as "Model:" instead (never mislabelled as the return value).
      expect(entry?.body, name).toMatch(/Returns:|Model:/);
    }
  });

  it("never reads the forecast table's model column as a return value", () => {
    // docs/api-reference.md §2.5 is Export | Extra inputs | Model (fixed
    // choices) | Fitted window for metrics. The model text describes the
    // fitted model (and often its layout), not what the export returns.
    for (const name of [
      "seasonal_naive_forecast_series",
      "holt_forecast_series",
      "forecast_backtest_series",
      "ets_forecast_series",
    ]) {
      const row = API_REFERENCE_ROWS.get(name);
      expect(row, name).toBeDefined();
      expect(row?.output, name).toBe("");
      expect(row?.notes, name).toContain("Model:");
      expect(row?.notes, name).toContain("Fitted window for metrics:");
      const body = docEntryForExport(name)?.body ?? "";
      expect(body, name).not.toContain("Returns:");
      expect(body, name).toContain("Model:");
    }
  });

  it("documents every major UI control", () => {
    for (const controlId of MAJOR_CONTROL_IDS) {
      const entry = docEntryForControl(controlId);
      expect(entry, controlId).toBeDefined();
      expect(entry?.category).toBe("ui");
    }
  });

  it("fills every category and gives formulas a real formula", () => {
    for (const category of DOC_CATEGORY_ORDER) {
      expect(docEntriesInCategory(category).length, category).toBeGreaterThan(0);
      expect(DOC_CATEGORY_LABELS[category].length).toBeGreaterThan(0);
    }
    for (const entry of docEntriesInCategory("formula")) {
      expect(entry.formula, entry.id).toBeTruthy();
    }
  });

  it("attaches citations to reference entries", () => {
    const references = docEntriesInCategory("reference");
    expect(references.length).toBeGreaterThan(0);
    for (const entry of references) {
      expect(entry.references?.length, entry.id).toBeGreaterThan(0);
      for (const reference of entry.references ?? []) {
        expect(reference.citation.length).toBeGreaterThan(20);
      }
    }
  });

  it("looks entries up by id", () => {
    expect(docEntryById("concept-cleaned-series")?.title).toBe("Cleaned series");
    expect(docEntryById("no-such-entry")).toBeUndefined();
  });

  it("renders API-reference markdown as plain text", () => {
    expect(
      plainInlineMarkdown("`bigint` ms · **strictly greater** · [guide](x.md)"),
    ).toBe("bigint ms · strictly greater · guide");
    // Emphasis markers inside code spans are literal operators, not markup.
    expect(
      plainInlineMarkdown("`starts * evals * n` and `a__b__c` plus *italics*"),
    ).toBe("starts * evals * n and a__b__c plus italics");
    // Emphasis may wrap a code span without breaking either.
    expect(plainInlineMarkdown("**bold `x * y` more**")).toBe("bold x * y more");
    const rows = parseApiReferenceRows(
      [
        "## 2. Exported functions",
        "### 2.1 Signatures",
        "| Export | Inputs | Output | Notes |",
        "| --- | --- | --- | --- |",
        "| `demo_export(ts)` | series + `window_ms` | `number` | **never** NaN |",
        "### 2.2 Complexity",
        "| Export(s) | Complexity | Limit (constant) | Notes |",
        "| --- | --- | --- | --- |",
        "| `demo_export` / `later_export` | `O(n * w)` | `n <= 10` | cost row, not a signature |",
        "### 2.3 Later signature",
        "| Export | Inputs | Output | Notes |",
        "| --- | --- | --- | --- |",
        "| `later_export(ts, mode)` | series + `mode` | `number` | the real row |",
        "### 2.4 Forecasts",
        "| Export | Extra inputs | Model (fixed choices) | Fitted window for metrics |",
        "| --- | --- | --- | --- |",
        "| `forecast_export(ts, horizon)` | `horizon >= 1` | Holt linear trend | `t = 1..n-1` |",
        "## 3. Python reference",
        "| `demo_export` | `scipy` |",
      ].join("\n"),
    );
    expect(rows.get("demo_export")).toEqual({
      inputs: "series + window_ms",
      output: "number",
      notes: "never NaN",
    });
    // §2.6 precedes some export definitions; its cost row must not win.
    expect(rows.get("later_export")).toEqual({
      inputs: "series + mode",
      output: "number",
      notes: "the real row",
    });
    // The forecast table has no Output column: its model and window are
    // labelled notes, never a fabricated return value.
    expect(rows.get("forecast_export")).toEqual({
      inputs: "horizon >= 1",
      output: "",
      notes: "Model: Holt linear trend · Fitted window for metrics: t = 1..n-1",
    });
    // The real bundled reference: these exports are defined after §2.6's
    // complexity table, which also names them, so each must show its
    // signature row rather than the cost/budget row.
    expect(API_REFERENCE_ROWS.get("ewma_series")?.inputs).toContain("mode");
    expect(API_REFERENCE_ROWS.get("ewma_series")?.inputs).not.toContain(
      "recurrence",
    );
    expect(
      API_REFERENCE_ROWS.get("rolling_mean_window_series")?.inputs,
    ).toContain("min_periods");
    expect(API_REFERENCE_ROWS.get("ewma_std_series")?.inputs).toContain(
      "as above",
    );
    expect(API_REFERENCE_ROWS.get("welch_psd_series")?.inputs).toContain(
      "nperseg",
    );
    expect(API_REFERENCE_ROWS.get("lomb_scargle_series")?.inputs).toContain(
      "frequencies",
    );
    for (const name of [
      "johansen_cointegration_series",
      "vecm_fit_series",
      "varmax_fit_series",
    ]) {
      expect(API_REFERENCE_ROWS.get(name)?.inputs, name).toContain("endog");
    }
    expect(API_REFERENCE_ROWS.get("merge_series")?.inputs).toContain(
      "join_mode",
    );
    // Every export entry's inlined reference notes are plain text: the
    // details pane does not render markdown.
    for (const { name } of SHOWCASE) {
      const body = docEntryForExport(name)?.body ?? "";
      expect(body, name).not.toContain("`");
      // `**` is not asserted absent: inside a protected code span it is a
      // literal power operator (e.g. `resid**2` in the ARCH-LM notes), and
      // plainInlineMarkdown's own test covers emphasis flattening.
      expect(body, name).not.toContain("](");
    }
  });

  it("lists every forecast model in the model doc entry", () => {
    const body = docEntryForControl("model-select")?.body ?? "";
    for (const key of FORECAST_MODEL_KEYS) {
      expect(body, key).toContain(FORECAST_MODEL_LABELS[key]);
    }
  });

  it("does not claim every export argument is editable", () => {
    const entry = docEntryForControl("showcase-inputs");
    expect(entry?.summary).toContain("tunable argument");
    expect(entry?.summary).not.toContain("Every argument");
  });
});

describe("normalizeDocText", () => {
  it("ignores case, accents, underscores and punctuation", () => {
    expect(normalizeDocText("Café_NAÏVE  rolling-mean")).toBe(
      "cafe naive rolling mean",
    );
    expect(normalizeDocText("  ")).toBe("");
  });
});

describe("searchDocs", () => {
  it("finds a multi-word concept through underscores", () => {
    const results = searchDocs("rolling mean");
    expect(results.length).toBeGreaterThan(0);
    expect(results.map((result) => result.entry.title)).toContain(
      "rolling_mean_series",
    );
  });

  it("is case- and accent-insensitive", () => {
    const lower = searchDocs("mauna loa").map((result) => result.entry.id);
    const upper = searchDocs("MAUNA LOA").map((result) => result.entry.id);
    expect(lower.length).toBeGreaterThan(0);
    expect(upper).toEqual(lower);
  });

  it("requires every query token (AND semantics)", () => {
    expect(searchDocs("garch nonexistenttoken")).toEqual([]);
    const garch = searchDocs("garch");
    expect(garch.length).toBeGreaterThan(0);
  });

  it("ranks title matches above detail-only matches", () => {
    const results = searchDocs("adf");
    expect(results.length).toBeGreaterThan(1);
    expect(results[0]?.entry.title.toLowerCase()).toContain("adf");
  });

  it("lists a category in reading order for an empty query", () => {
    const results = searchDocs("", { category: "formula" });
    expect(results.length).toBe(docEntriesInCategory("formula").length);
    expect(results.every((result) => result.entry.category === "formula")).toBe(
      true,
    );
  });

  it("filters by category and honours the limit", () => {
    const exports = searchDocs("", { category: "export" });
    expect(exports.length).toBe(SHOWCASE.length);
    expect(searchDocs("", { limit: 3 })).toHaveLength(3);
    expect(
      searchDocs("forecast", { category: "formula" }).every(
        (result) => result.entry.category === "formula",
      ),
    ).toBe(true);
  });

  it("returns no matches for a blank registry category query that cannot match", () => {
    expect(searchDocs("zzzznomatch")).toEqual([]);
  });
});
