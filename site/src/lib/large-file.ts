// Large-file guidance: what a dropped CSV will cost and which adaptive
// budgets apply, in plain language for a non-developer.
//
// Everything here is derived from the SAME constants the pipeline uses
// (the mutual-info pair budget, the auto-mode sample ceiling, the lag
// cap and the CSV row cap), so the guidance cannot drift from the real
// behaviour: it explains when auto mode will skip mutual_info, how wide
// the manual lag matrix can be, and when charts are downsampled.
import { AUTO_MUTUAL_INFO_MAX_SAMPLES } from "./auto-pipeline";
import { MAX_CSV_ROWS, type ParsedCsv } from "./csv";
import { stridedIndices } from "./format";
import {
  MAX_FEATURE_LAG,
  MAX_MUTUAL_INFO_PAIR_VISITS,
  featureMaxLagForLength,
  mutualInfoPairVisits,
} from "./pipeline";

/** Rows above which the page warns that compute can get slow. */
export const LARGE_FILE_ROWS = 20_000;
/** Rows above which the page recommends splitting/reducing the file. */
export const VERY_LARGE_FILE_ROWS = 200_000;
/** Value cells (rows × columns) thresholds for the same levels. */
export const LARGE_FILE_CELLS = 200_000;
export const VERY_LARGE_FILE_CELLS = 2_000_000;

export type LargeFileLevel = "ok" | "large" | "very-large";

export interface WorkBudgetPlan {
  samples: number;
  /** Whether auto mode attempts mutual_info at the full lag width. */
  autoMutualInfo: boolean;
  /** Widest mutual-info lag matrix manual mode can use, or null if none fits. */
  mutualInfoMaxLag: number | null;
  /** Pair visits at that width (null when no width fits the budget). */
  mutualInfoPairVisits: number | null;
  notes: string[];
}

/**
 * Adaptive work budgets for a series of `samples` observations. These
 * mirror what the pipeline actually does: auto mode only adds
 * mutual_info when the full-width matrix fits the WASM pair budget, and
 * manual mode shrinks the lag width until it does.
 */
export function workBudgetPlan(samples: number): WorkBudgetPlan {
  const autoMutualInfo = samples <= AUTO_MUTUAL_INFO_MAX_SAMPLES;
  let mutualInfoMaxLag: number | null = null;
  try {
    mutualInfoMaxLag = featureMaxLagForLength(samples, "mutual_info");
  } catch {
    mutualInfoMaxLag = null;
  }
  const pairVisits =
    mutualInfoMaxLag === null ? null : mutualInfoPairVisits(samples, mutualInfoMaxLag);
  const notes: string[] = [];
  if (!autoMutualInfo) {
    notes.push(
      `Auto mode skips mutual_info above ${AUTO_MUTUAL_INFO_MAX_SAMPLES} samples (the full ${MAX_FEATURE_LAG}-lag matrix would exceed the WASM pair-visit budget of ${MAX_MUTUAL_INFO_PAIR_VISITS.toLocaleString("en-GB")}); the other auto methods still run.`,
    );
  }
  if (mutualInfoMaxLag === null) {
    notes.push(
      `mutual_info cannot run at this size even with a 1-lag matrix (${MAX_MUTUAL_INFO_PAIR_VISITS.toLocaleString("en-GB")} pair visits); split or downsample the series first.`,
    );
  } else if (mutualInfoMaxLag < MAX_FEATURE_LAG) {
    notes.push(
      `Manual mutual_info shrinks its lag matrix to ${mutualInfoMaxLag} lag(s) here (${(pairVisits ?? 0).toLocaleString("en-GB")} pair visits, within the budget).`,
    );
  } else {
    notes.push(
      `mutual_info fits the full ${MAX_FEATURE_LAG}-lag matrix here (${(pairVisits ?? 0).toLocaleString("en-GB")} pair visits).`,
    );
  }
  return {
    samples,
    autoMutualInfo,
    mutualInfoMaxLag,
    mutualInfoPairVisits: pairVisits,
    notes,
  };
}

export interface LargeFileAssessment {
  level: LargeFileLevel;
  rowCount: number;
  valueColumnCount: number;
  /** Rough browser-memory estimate for the parsed + cleaned copies. */
  estimatedBytes: number;
  estimatedMegabytes: number;
  chartPointCap: number;
  budget: WorkBudgetPlan;
  /** Plain-language guidance, empty for a comfortably small file. */
  messages: string[];
}

/** Human-friendly chart note for a series longer than the plotted cap. */
export function chartDownsamplingNote(
  length: number,
  maxPoints: number,
): string | null {
  if (!Number.isFinite(length) || length <= maxPoints) {
    return null;
  }
  const plotted = stridedIndices(length, maxPoints).length;
  return `Charts plot ${plotted} of ${length} points per series (evenly strided, first and last kept); tables and statistics use all ${length}.`;
}

/**
 * Assess a parsed CSV. `chartPointCap` is the chart's point cap (900 in
 * the page, 240 in the showcase), used only for the downsampling wording.
 */
export function assessLargeFile(
  parsed: ParsedCsv,
  chartPointCap = 900,
): LargeFileAssessment {
  const rowCount = parsed.rowCount;
  const valueColumnCount = Math.max(1, parsed.columnNames.length);
  const cells = rowCount * valueColumnCount;
  // Parsed columns + cleaned columns + timestamps, roughly: two 8-byte
  // copies per cell plus two timestamp axes.
  const estimatedBytes = rowCount * (16 * valueColumnCount + 16);
  const estimatedMegabytes = estimatedBytes / (1024 * 1024);
  const level: LargeFileLevel =
    rowCount >= VERY_LARGE_FILE_ROWS || cells >= VERY_LARGE_FILE_CELLS
      ? "very-large"
      : rowCount >= LARGE_FILE_ROWS || cells >= LARGE_FILE_CELLS
        ? "large"
        : "ok";
  const budget = workBudgetPlan(rowCount);
  const messages: string[] = [];
  if (level !== "ok") {
    messages.push(
      `Large file: ${rowCount.toLocaleString("en-GB")} rows × ${valueColumnCount} value column(s) (about ${estimatedMegabytes.toFixed(1)} MB in browser memory). It is still analysed locally in this browser (nothing is uploaded), but heavy exports can take a while.`,
    );
    messages.push(chartDownsamplingNote(rowCount, chartPointCap) ??
      `Charts cap each series at ${chartPointCap} plotted points.`);
    messages.push(...budget.notes);
    if (rowCount >= MAX_CSV_ROWS * 0.8) {
      messages.push(
        `This is close to the ${MAX_CSV_ROWS.toLocaleString("en-GB")}-row CSV limit; split it by time range before it is rejected.`,
      );
    }
    if (level === "very-large") {
      messages.push(
        "For a smoother run, split the file by time range or drop value columns you do not need: all computation is client-side, so the browser's memory is the hard limit.",
      );
    }
  }
  return {
    level,
    rowCount,
    valueColumnCount,
    estimatedBytes,
    estimatedMegabytes,
    chartPointCap,
    budget,
    messages,
  };
}
