// Real-WASM smoke test: runs the *actual* pipeline/showcase code
// against the *actual* built `--target web` package
// (site/public/wasm/, produced by wasm-pack in site/build.sh) over
// every bundled fixture — the stub-based suites cannot catch
// stub-vs-real parameter-domain mismatches (e.g. an ADF lag the
// real export rejects). Skipped (not failed) when the WASM package
// has not been built, so a bare `npm test` stays green; build.sh
// always builds the package first and runs this file explicitly.
import { existsSync, readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { beforeAll, describe, expect, it } from "vitest";

import { parseDroppedCsv } from "./csv";
import {
  cleanColumnOptions,
  cleanSeries,
  runAnalysisBundle,
  selectCleanColumn,
} from "./pipeline";
import { makeShowcaseContext, runShowcase } from "./showcase";
import type { CleanSeries } from "./pipeline";
import type { TimeSeriesWasm } from "./wasm";

const here = path.dirname(fileURLToPath(import.meta.url)); // site/src/lib
const wasmGluePath = path.join(here, "../../public/wasm/time_series_wasm_v3.js");
const wasmBytesPath = path.join(here, "../../public/wasm/time_series_wasm_v3_bg.wasm");
const fixturesDir = path.join(here, "../../../verification/fixtures");
const hasRealWasm = existsSync(wasmGluePath) && existsSync(wasmBytesPath);

const fixtureCsvs = hasRealWasm
  ? readdirSync(fixturesDir)
      .filter((name) => name.endsWith(".csv"))
      .sort()
  : [];

describe.skipIf(!hasRealWasm)("real WASM pipeline (built package)", () => {
  let wasm: TimeSeriesWasm;

  beforeAll(async () => {
    // Same loading shape as lib/wasm.ts, from the filesystem.
    const glueUrl = pathToFileURL(wasmGluePath).href;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const glue: any = await import(/* @vite-ignore */ glueUrl);
    await glue.default({ module_or_path: readFileSync(wasmBytesPath) });
    wasm = glue as unknown as TimeSeriesWasm;
  }, 60_000);

  it("loads the built artefact and reports a crate version", () => {
    expect(typeof wasm.crate_version()).toBe("string");
    expect(wasm.crate_version().length).toBeGreaterThan(0);
  });

  for (const csvName of fixtureCsvs) {
    it(
      `cleanSeries + runAnalysisBundle + showcase are graceful on ${csvName}`,
      () => {
        const text = readFileSync(path.join(fixturesDir, csvName), "utf8");
        const parsed = parseDroppedCsv(text, {
          isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
        });
        const clean = cleanSeries(wasm, parsed);
        expect(clean.values.length).toBeGreaterThan(0);
        expect([...clean.values].every((v) => Number.isFinite(v))).toBe(true);

        const bundle = runAnalysisBundle(wasm, clean, {
          method: "pearson",
          model: "holt-winters-additive",
        });
        expect(bundle.clean).toBe(clean);
        // Core sections must really succeed against the real exports
        // (this is what stub-only tests cannot prove).
        expect(bundle.summary.status, bundle.summary.status === "error" ? bundle.summary.message : "").toBe("ok");
        expect(bundle.descriptive.status).toBe("ok");
        if (bundle.descriptive.status === "ok") {
          expect(bundle.descriptive.value).toHaveLength(8);
          expect(bundle.descriptive.value.every((v) => Number.isFinite(v))).toBe(true);
        }
        // Every other section is either ok with finite numbers or a
        // graceful caught [CODE] error — never a crash/undefined.
        for (const section of [
          bundle.acf,
          bundle.pacf,
          bundle.features,
          bundle.forecast,
          bundle.seasonal,
          bundle.downsampled,
        ]) {
          expect(["ok", "error"]).toContain(section.status);
          if (section.status === "error") {
            expect(section.message.length).toBeGreaterThan(0);
          }
        }

        const results = runShowcase(makeShowcaseContext(wasm, clean));
        expect(results).toHaveLength(41);
        for (const result of results) {
          expect(result.summary.length, result.name).toBeGreaterThan(0);
          // An *ok* card must never report a leaked JS `undefined`
          // value (the n=2..3 impute bug). Error cards quote the
          // WASM message verbatim, whose prose may legitimately
          // contain the word ("MAPE is undefined for a zero actual").
          if (result.status === "ok") {
            expect(result.summary, result.name).not.toContain("undefined");
          }
        }
      },
      120_000,
    );
  }

  it("ACF/PACF showcase runners error (not ok/NaN) at n=1 against real WASM", () => {
    // Regression: at n=1 maxLag=0, so lag-1 ACF/PACF do not exist; the
    // runners used to report ok cards claiming `lag-1 ACF = NaN`
    // (verified against this real build).
    const clean: CleanSeries = {
      timestamps: BigInt64Array.from([0n]),
      values: Float64Array.from([42]),
      extraColumns: [],
      columnNames: ["value"],
      selectedColumnIndex: 0,
      notes: [],
      rawRows: 1,
      duplicatesCollapsed: 0,
      missingFilledBy: null,
      missingCount: 0,
    };
    const results = runShowcase(makeShowcaseContext(wasm, clean));
    for (const name of ["autocorrelation_series", "partial_autocorrelation_series"]) {
      const result = results.find((r) => r.name === name);
      expect(result?.status, name).toBe("error");
      expect(result?.summary, name).toMatch(/at least 2 samples/);
      expect(result?.summary, name).not.toContain("NaN");
    }
  });

  it(
    "handles a fractional-seconds, missing-marker, multi-column drop",
    () => {
      const rows = Array.from({ length: 24 }, (_, i) => {
        const a = i === 10 ? "" : `${100 + i * 2}`;
        return `${1700000000 + i}.5,${a},${900 - i}`;
      });
      const text = ["timestamp_s,a,b", ...rows].join("\n");
      const parsed = parseDroppedCsv(text, {
        isoToEpochMs: (s) => wasm.iso_timestamp_to_epoch_ms(s),
      });
      const clean = cleanSeries(wasm, parsed);
      expect(clean.columnNames).toEqual(["a", "b"]);
      expect([...clean.values].every((v) => Number.isFinite(v))).toBe(true);

      const selected = selectCleanColumn(clean, 1);
      expect(cleanColumnOptions(selected).map((o) => o.name)).toEqual(["a", "b"]);
      const bundle = runAnalysisBundle(wasm, selected, {
        method: "pearson",
        model: "holt",
      });
      expect(bundle.descriptive.status).toBe("ok");
      if (bundle.descriptive.status === "ok") {
        // Column b runs 900, 899, ... — its sum differs from column a.
        expect(bundle.descriptive.value[1]).toBeGreaterThan(10_000);
      }
      const results = runShowcase(makeShowcaseContext(wasm, selected));
      expect(results).toHaveLength(41);
      for (const result of results) {
        if (result.status === "ok") {
          expect(result.summary, result.name).not.toContain("undefined");
        }
      }
    },
    120_000,
  );
});
