import { describe, expect, it } from "vitest";

import type { ParsedCsv } from "./csv";
import {
  LARGE_FILE_ROWS,
  VERY_LARGE_FILE_ROWS,
  assessLargeFile,
  chartDownsamplingNote,
  workBudgetPlan,
} from "./large-file";
import { AUTO_MUTUAL_INFO_MAX_SAMPLES } from "./auto-pipeline";
import { MAX_CSV_ROWS } from "./csv";
import { MAX_FEATURE_LAG, MAX_MUTUAL_INFO_PAIR_VISITS } from "./pipeline";

/** Only the metadata fields assessLargeFile reads are needed here. */
function parsed(rows: number, columns = 1): ParsedCsv {
  return {
    rowCount: rows,
    columnNames: Array.from({ length: columns }, (_, index) => `value${index + 1}`),
  } as ParsedCsv;
}

describe("workBudgetPlan", () => {
  it("keeps the full lag matrix for a small series", () => {
    const plan = workBudgetPlan(100);
    expect(plan.autoMutualInfo).toBe(true);
    expect(plan.mutualInfoMaxLag).toBe(MAX_FEATURE_LAG);
    expect(plan.mutualInfoPairVisits).toBeLessThanOrEqual(MAX_MUTUAL_INFO_PAIR_VISITS);
    expect(plan.notes.join(" ")).toContain("fits the full");
  });

  it("shrinks the manual matrix and skips auto mutual_info past the ceiling", () => {
    const samples = AUTO_MUTUAL_INFO_MAX_SAMPLES + 1;
    const plan = workBudgetPlan(samples);
    expect(plan.autoMutualInfo).toBe(false);
    expect(plan.mutualInfoMaxLag).not.toBeNull();
    expect(plan.mutualInfoMaxLag as number).toBeLessThan(MAX_FEATURE_LAG);
    expect(plan.mutualInfoPairVisits as number).toBeLessThanOrEqual(
      MAX_MUTUAL_INFO_PAIR_VISITS,
    );
    expect(plan.notes.join(" ")).toMatch(/Auto mode skips mutual_info/);
    expect(plan.notes.join(" ")).toMatch(/shrinks its lag matrix/);
  });

  it("reports that mutual_info cannot run at all on a huge series", () => {
    const plan = workBudgetPlan(10_000);
    expect(plan.autoMutualInfo).toBe(false);
    expect(plan.mutualInfoMaxLag).toBeNull();
    expect(plan.mutualInfoPairVisits).toBeNull();
    expect(plan.notes.join(" ")).toMatch(/cannot run at this size/);
  });

  it("is deterministic", () => {
    expect(workBudgetPlan(12_345)).toEqual(workBudgetPlan(12_345));
  });
});

describe("chartDownsamplingNote", () => {
  it("is silent at or below the cap and names the plotted count above it", () => {
    expect(chartDownsamplingNote(900, 900)).toBeNull();
    expect(chartDownsamplingNote(10, 900)).toBeNull();
    const note = chartDownsamplingNote(2000, 900);
    expect(note).toMatch(/Charts plot \d+ of 2000 points per series/);
    expect(note).toContain("tables and statistics use all 2000");
  });
});

describe("assessLargeFile", () => {
  it("stays quiet for a comfortably small CSV", () => {
    const assessment = assessLargeFile(parsed(100));
    expect(assessment.level).toBe("ok");
    expect(assessment.messages).toEqual([]);
  });

  it("warns about downsampling and budgets for a large CSV", () => {
    const assessment = assessLargeFile(parsed(LARGE_FILE_ROWS + 1, 3));
    expect(assessment.level).toBe("large");
    expect(assessment.valueColumnCount).toBe(3);
    expect(assessment.estimatedBytes).toBeGreaterThan(0);
    const text = assessment.messages.join(" ");
    expect(text).toContain("Large file:");
    expect(text).toMatch(/Charts plot \d+ of \d+ points/);
    expect(text).toMatch(/Auto mode skips mutual_info/);
    expect(text).not.toContain("smoother run");
  });

  it("recommends splitting a very large CSV", () => {
    const assessment = assessLargeFile(parsed(VERY_LARGE_FILE_ROWS, 2));
    expect(assessment.level).toBe("very-large");
    expect(assessment.messages.join(" ")).toMatch(/split the file by time range/);
  });

  it("warns when approaching the parser's hard row cap", () => {
    const assessment = assessLargeFile(parsed(Math.floor(MAX_CSV_ROWS * 0.9)));
    expect(assessment.messages.join(" ")).toMatch(/row CSV limit/);
  });

  it("is deterministic and honours a custom chart cap", () => {
    expect(assessLargeFile(parsed(50_000), 240)).toEqual(
      assessLargeFile(parsed(50_000), 240),
    );
    expect(assessLargeFile(parsed(50_000), 240).messages.join(" ")).toContain(
      "240",
    );
  });
});
