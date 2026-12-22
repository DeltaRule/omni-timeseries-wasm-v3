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
      expect(entry?.body, name).toContain("Returns:");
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
    const rows = parseApiReferenceRows(
      [
        "## 2. Exported functions",
        "| `demo_export(ts)` | series + `window_ms` | `number` | **never** NaN |",
        "## 3. Python reference",
        "| `demo_export` | `scipy` |",
      ].join("\n"),
    );
    expect(rows.get("demo_export")).toEqual({
      inputs: "series + window_ms",
      output: "number",
      notes: "never NaN",
    });
    // Every export entry's inlined reference notes are plain text: the
    // details pane does not render markdown.
    for (const { name } of SHOWCASE) {
      const body = docEntryForExport(name)?.body ?? "";
      expect(body, name).not.toContain("`");
      expect(body, name).not.toContain("**");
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
