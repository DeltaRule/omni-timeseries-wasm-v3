// The function showcase: one live runner per exported WASM function
// (all 67), each executed against the currently loaded cleaned series
// when the page renders. The pre-commit `site-wasm-coverage` hook
// (site/scripts/check-wasm-coverage.mjs) parses src/ffi.rs, extracts
// the `name: "<export>"` entries below, and verifies every export both
// has a showcase entry here AND is actually called (`wasm.<name>(`)
// from a non-test source file under site/src — so the showcase cannot
// silently drift behind the Rust surface when an export is added.
//
// A runner that cannot run on the current dataset (too few samples, an
// irregular axis, a constant series, a work budget) returns an error
// result carrying the stable `[CODE]` prefix instead of throwing: the
// card shows the caught code, which is itself the demonstration that
// the boundary returns Result rather than aborting.
import {
  CALENDAR_SINE_PERIODS,
  FALLBACK_SEASONAL_PERIOD,
  arForecastWithFallback,
  arOrderForTrainCount,
  bucketStartTimestamps,
  callForecastWithZeroActualShift,
  cleanColumnOptions,
  estimatePeriod,
  featureMaxLagForLength,
  forecastTrainCount,
  gridStartTimestamps,
  hasRegularGridInAnyZone,
  medianGapMs,
  runAdfTest,
  tryZones,
  upsampleGridEndExclusive,
  type CleanSeries,
  type WasmForecastFlat,
} from "./pipeline";

// Re-exported so existing imports from "./showcase" keep working; the
// implementation lives in pipeline.ts (shared with the analysis
// bundle's calendar sections, avoiding an import cycle).
export { tryZones };
import {
  errorMessage,
  extractErrorCode,
  formatDateMs,
  formatNumber,
  stridedIndices,
  timestampsNeedTimeLabels,
} from "./format";
import type { TimeSeriesWasm } from "./wasm";

export interface ChartPoint {
  index: number;
  label: string;
  value: number;
}

export interface ChartSeries {
  name: string;
  dashed?: boolean;
  data: ChartPoint[];
}

export interface ShowcaseContext {
  wasm: TimeSeriesWasm;
  timestamps: BigInt64Array;
  values: Float64Array;
  clean: CleanSeries;
  /** Detected seasonal period, or null when none was detected. */
  period: number | null;
  medianGap: bigint;
}

export interface ShowcaseResult {
  name: string;
  family: string;
  blurb: string;
  status: "ok" | "error";
  summary: string;
  code: string | null;
  details?: { label: string; value: string }[];
  series?: ChartSeries[];
  table?: { head: string[]; rows: string[][] };
}

interface RunnerOutput {
  summary: string;
  details?: { label: string; value: string }[];
  series?: ChartSeries[];
  table?: { head: string[]; rows: string[][] };
}

export interface ShowcaseEntry {
  name: string;
  family: string;
  blurb: string;
  run: (ctx: ShowcaseContext) => RunnerOutput;
}

const MAX_CHART_POINTS = 240;

function points(
  values: readonly number[],
  timestamps?: readonly bigint[],
  offset = 0,
): ChartPoint[] {
  // ceil-based stride via stridedIndices: at most MAX_CHART_POINTS
  // points (floor(len/cap) plotted 250 for len=1000) and the final
  // point is always included (the old walk stopped at 996).
  const includeTime = timestamps ? timestampsNeedTimeLabels(timestamps) : false;
  const out: ChartPoint[] = [];
  for (const i of stridedIndices(values.length, MAX_CHART_POINTS)) {
    const index = offset + i;
    out.push({
      index,
      label: timestamps?.[index] !== undefined ? formatDateMs(timestamps[index] as bigint, includeTime) : String(index),
      value: values[i] as number,
    });
  }
  return out;
}

function series(
  name: string,
  values: readonly number[],
  timestamps?: readonly bigint[],
  offset = 0,
  dashed = false,
): ChartSeries {
  return { name, dashed, data: points(values, timestamps, offset) };
}

/**
 * One-line summary of a (possibly very large) result array. Min/max are
 * found with an explicit loop: spreading a large dropped CSV's worth of
 * values into `Math.min(...values)` overflows the call stack
 * (`RangeError: Maximum call stack size exceeded`), which would turn a
 * legitimate large input into a spurious error card.
 */
export function summarizeArray(label: string, values: readonly number[]): string {
  if (values.length === 0) {
    return `${label}: empty`;
  }
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  let hasFinite = false;
  for (const value of values) {
    if (Number.isFinite(value)) {
      hasFinite = true;
      if (value < min) min = value;
      if (value > max) max = value;
    }
  }
  const minText = hasFinite ? formatNumber(min) : "none";
  const maxText = hasFinite ? formatNumber(max) : "none";
  return (
    `${label}: n=${values.length}, first=${formatNumber(values[0] as number)}, ` +
    `last=${formatNumber(values[values.length - 1] as number)}, ` +
    `min=${minText}, max=${maxText}`
  );
}

/**
 * Copy of the series with two interior samples holed to NaN, for the
 * missing-data showcase runners. Needs at least four samples so the hole
 * keeps an observed sample on both sides (`mid-1` and `mid+2`): with
 * fewer, writing `holed[mid+1]` falls off the end of the typed array and
 * reading the fill back yields `undefined`, which must never be reported
 * as a successful ("ok") result — throw here and let the runner's error
 * card carry the explanation instead. For larger series the hole stays
 * near the middle but never so far along that `mid+2` runs past the end.
 */
function holedInteriorPair(values: Float64Array): { holed: Float64Array; mid: number } {
  if (values.length < 4) {
    throw new Error(
      `needs at least 4 samples to hole two interior samples with observed brackets on both sides (got ${values.length})`,
    );
  }
  const mid = Math.min(Math.floor(values.length / 2), values.length - 3);
  const holed = Float64Array.from(values);
  holed[mid] = Number.NaN;
  holed[mid + 1] = Number.NaN;
  return { holed, mid };
}

function labelledDetails(
  labels: readonly string[],
  values: readonly number[],
  digits = 3,
): { label: string; value: string }[] {
  return labels.map((label, i) => ({
    label,
    value: formatNumber(values[i] as number, digits),
  }));
}

function twoSeries(ctx: ShowcaseContext): {
  timestamps: BigInt64Array;
  values: Float64Array;
  lengths: number[];
  grid: BigInt64Array;
  description: string;
} {
  const extra = ctx.clean.extraColumns[0];
  if (extra && extra.values.length === ctx.values.length) {
    return {
      timestamps: BigInt64Array.from([...ctx.timestamps, ...ctx.timestamps]),
      values: Float64Array.from([...ctx.values, ...extra.values]),
      lengths: [ctx.values.length, extra.values.length],
      grid: BigInt64Array.from(ctx.timestamps),
      description: `primary column vs "${extra.name}" (same timestamps)`,
    };
  }
  const n = ctx.values.length;
  const bStart = Math.floor(n * 0.25);
  const aEnd = Math.max(bStart + 1, Math.ceil(n * 0.75));
  const aTs = ctx.timestamps.slice(0, aEnd);
  const bTs = ctx.timestamps.slice(bStart);
  return {
    timestamps: BigInt64Array.from([...aTs, ...bTs]),
    values: Float64Array.from([
      ...ctx.values.slice(0, aEnd),
      ...ctx.values.slice(bStart),
    ]),
    lengths: [aTs.length, bTs.length],
    grid: BigInt64Array.from(bTs),
    description:
      "two overlapping time slices of the primary column (first 75% and last 75%)",
  };
}

// tryZones is implemented in pipeline.ts (first successful zone wins,
// the first error is thrown when every zone fails) and imported above.

/** Period actually passed to period-requiring exports for this context. */
function effectivePeriod(ctx: ShowcaseContext): number {
  return ctx.period ?? FALLBACK_SEASONAL_PERIOD;
}

function periodNote(ctx: ShowcaseContext): string {
  return ctx.period === null
    ? ` (fallback period ${FALLBACK_SEASONAL_PERIOD}: no seasonal period detected)`
    : ` (period ${ctx.period})`;
}

function forecastSlice(ctx: ShowcaseContext, horizon = 12): {
  trainTimestamps: BigInt64Array;
  trainValues: Float64Array;
  horizon: number;
} {
  const trainCount = forecastTrainCount(ctx.values.length);
  return {
    trainTimestamps: ctx.timestamps.slice(0, trainCount),
    trainValues: ctx.values.slice(0, trainCount),
    horizon,
  };
}

function forecastSummary(flat: WasmForecastFlat): string {
  const mapeText =
    flat.mape !== null ? `${formatNumber(flat.mape)}%` : "unavailable (zero actual in training window)";
  const base =
    `${summarizeArray("forecasts", flat.forecasts)}; training MAE=${formatNumber(flat.mae)}, ` +
    `RMSE=${formatNumber(flat.rmse)}, MAPE=${mapeText}`;
  return flat.shiftedBy !== null
    ? `${base}; zero actual in training window: fitted on the series shifted by +${formatNumber(flat.shiftedBy)} and shifted back (exact for additive models)`
    : base;
}

export const SHOWCASE_FAMILIES = [
  "Identity & placeholders",
  "Gaps, windows & resampling",
  "Missing data",
  "Statistics & decomposition",
  "Features",
  "Forecasts",
  "Calendar & frequency",
  "Multi-series",
] as const;

export const SHOWCASE: ShowcaseEntry[] = [
  // --- Identity & placeholders -------------------------------------------
  {
    name: "crate_version",
    family: "Identity & placeholders",
    blurb: "Crate version string (CARGO_PKG_VERSION).",
    run: (ctx) => ({
      summary: ctx.wasm.crate_version(),
    }),
  },
  {
    name: "placeholder_summary",
    family: "Identity & placeholders",
    blurb: "count/start/end/mean/min/max summary string.",
    run: (ctx) => ({
      summary: ctx.wasm.placeholder_summary(ctx.timestamps, ctx.values, "summary"),
    }),
  },
  {
    name: "placeholder_mean",
    family: "Identity & placeholders",
    blurb: "Mean of an owned flat values array.",
    run: (ctx) => ({
      summary: `mean=${formatNumber(ctx.wasm.placeholder_mean([...ctx.values]), 6)}`,
    }),
  },
  {
    name: "placeholder_count_in_window",
    family: "Identity & placeholders",
    blurb: "Samples in the half-open window [first, midpoint).",
    run: (ctx) => {
      const mid = ctx.timestamps[Math.floor(ctx.timestamps.length / 2)] as bigint;
      const count = ctx.wasm.placeholder_count_in_window(
        ctx.timestamps,
        ctx.timestamps[0] as bigint,
        mid,
      );
      return { summary: `count in [first, midpoint) = ${count} of ${ctx.values.length}` };
    },
  },

  // --- Gaps, windows & resampling -----------------------------------------
  {
    name: "largest_gap_ms",
    family: "Gaps, windows & resampling",
    blurb: "Largest gap between consecutive timestamps.",
    run: (ctx) => ({
      summary: `${String(ctx.wasm.largest_gap_ms(ctx.timestamps))}ms is the widest gap in this axis`,
    }),
  },
  {
    name: "count_gaps_over_ms",
    family: "Gaps, windows & resampling",
    blurb: "Gaps strictly greater than the median gap.",
    run: (ctx) => ({
      summary: `${ctx.wasm.count_gaps_over_ms(ctx.timestamps, ctx.medianGap)} gap(s) exceed the median gap of ${String(ctx.medianGap)}ms`,
    }),
  },
  {
    name: "rolling_mean_series",
    family: "Gaps, windows & resampling",
    blurb: "Trailing rolling mean over (t - 3×median gap, t].",
    run: (ctx) => {
      const window = ctx.medianGap > 0n ? ctx.medianGap * 3n : 1n;
      const rolled = ctx.wasm.rolling_mean_series(ctx.timestamps, ctx.values, window);
      return {
        summary: summarizeArray("rolling mean", [...rolled]),
        series: [
          series("observed", [...ctx.values], [...ctx.timestamps]),
          series("rolling mean", [...rolled], [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "rolling_mean_window_series",
    family: "Gaps, windows & resampling",
    blurb: "Centred count-window mean over 5 observations (edges omitted, never NaN).",
    run: (ctx) => {
      const rolled = ctx.wasm.rolling_mean_window_series(ctx.timestamps, ctx.values, "centred", 5, 5);
      // Centred window 5 emits anchors 2..n-3: label by those timestamps.
      const anchors = ctx.timestamps.slice(2, 2 + rolled.length);
      return {
        summary: summarizeArray("centred rolling mean", [...rolled]),
        series: [
          series("observed", [...ctx.values], [...ctx.timestamps]),
          series("centred rolling mean", [...rolled], [...anchors]),
        ],
      };
    },
  },
  {
    name: "rolling_std_window_series",
    family: "Gaps, windows & resampling",
    blurb: "Trailing count-window population std over 5 observations.",
    run: (ctx) => {
      const rolled = ctx.wasm.rolling_std_window_series(ctx.timestamps, ctx.values, "trailing_count", 5, 5);
      const anchors = ctx.timestamps.slice(ctx.timestamps.length - rolled.length);
      return {
        summary: summarizeArray("rolling std (count)", [...rolled]),
        series: [series("rolling std (count)", [...rolled], [...anchors])],
      };
    },
  },
  {
    name: "rolling_features_window_series",
    family: "Gaps, windows & resampling",
    blurb: "Forward count-window feature rows (mean column charted).",
    run: (ctx) => {
      const rows = ctx.wasm.rolling_features_window_series(ctx.timestamps, ctx.values, "forward", 4, 4);
      const means: number[] = [];
      for (let index = 0; index + 7 <= rows.length; index += 7) {
        means.push(rows[index] as number);
      }
      const anchors = ctx.timestamps.slice(0, means.length);
      return {
        summary: `${means.length} forward feature rows (mean charted; full rows are 7-wide)`,
        series: [series("forward feature mean", means, [...anchors])],
      };
    },
  },
  {
    name: "rolling_features_window_selected_series",
    family: "Gaps, windows & resampling",
    blurb: "Trailing count-window selected columns (mean,slope charted as rows follow caller order).",
    run: (ctx) => {
      const rows = ctx.wasm.rolling_features_window_selected_series(ctx.timestamps, ctx.values, "trailing_count", 4, 4, "mean,slope");
      const width = 2;
      const means: number[] = [];
      for (let index = 0; index + width <= rows.length; index += width) {
        means.push(rows[index] as number);
      }
      const anchors = ctx.timestamps.slice(ctx.timestamps.length - means.length);
      return {
        summary: `${means.length} trailing feature rows × 2 selected columns (mean,slope)`,
        series: [series("trailing selected mean", means, [...anchors])],
      };
    },
  },
  {
    name: "ewma_series",
    family: "Gaps, windows & resampling",
    blurb: "EWMA mean (span 10, adjust=true) per observation.",
    run: (ctx) => {
      const smoothed = ctx.wasm.ewma_series(ctx.timestamps, ctx.values, "span", 10, true);
      return {
        summary: summarizeArray("ewma mean", [...smoothed]),
        series: [
          series("observed", [...ctx.values], [...ctx.timestamps]),
          series("ewma mean", [...smoothed], [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "ewma_std_series",
    family: "Gaps, windows & resampling",
    blurb: "EWMA std (alpha 0.3, adjust=false), pandas ewm formula.",
    run: (ctx) => {
      const spread = ctx.wasm.ewma_std_series(ctx.timestamps, ctx.values, "alpha", 0.3, false);
      return {
        summary: summarizeArray("ewma std", [...spread]),
        series: [series("ewma std", [...spread], [...ctx.timestamps])],
      };
    },
  },
  {
    name: "downsample_series",
    family: "Gaps, windows & resampling",
    blurb: "Mean per 4×median-gap bucket (empty buckets are errors).",
    run: (ctx) => {
      const bucket = ctx.medianGap > 0n ? ctx.medianGap * 4n : 1n;
      const firstTs = ctx.timestamps[0] as bigint;
      const end = (ctx.timestamps[ctx.timestamps.length - 1] as bigint) + (ctx.medianGap > 0n ? ctx.medianGap : 1n);
      const out = ctx.wasm.downsample_series(ctx.timestamps, ctx.values, firstTs, end, bucket, "mean");
      // Bucket k is labelled by its bucket start (first + k*bucket), not
      // by observation k: pass the starts so the chart axis is bucket time.
      const bucketStarts = bucketStartTimestamps(firstTs, bucket, out.length);
      return {
        summary: summarizeArray("bucket means", [...out]),
        series: [series("downsampled mean", [...out], bucketStarts)],
      };
    },
  },
  {
    name: "upsample_series_linear",
    family: "Gaps, windows & resampling",
    blurb: "Linear interpolation back onto the median-gap grid.",
    run: (ctx) => {
      const last = ctx.timestamps[ctx.timestamps.length - 1] as bigint;
      const first = ctx.timestamps[0] as bigint;
      const step = ctx.medianGap > 0n ? ctx.medianGap : 1n;
      // Half-open grid (`first + k*step < grid_end`): pass
      // last + 1 (i64-guarded) or the final observed point is
      // dropped (n=2 yielded a 1-point "upsampled" series).
      const out = ctx.wasm.upsample_series_linear(
        ctx.timestamps,
        ctx.values,
        first,
        upsampleGridEndExclusive(last),
        step,
        ctx.wasm.largest_gap_ms(ctx.timestamps),
      );
      // Upsampled point k sits on the grid we requested (first + k*step):
      // label it with that date, never a bare 0,1,2,... index.
      const grid = gridStartTimestamps(first, step, out.length);
      return {
        summary: summarizeArray("upsampled (linear)", [...out]),
        series: [series("upsampled linear", [...out], grid)],
      };
    },
  },

  // --- Missing data --------------------------------------------------------
  {
    name: "impute_series",
    family: "Missing data",
    blurb: "Forward-fill an artificially holed copy (middle samples set NaN).",
    run: (ctx) => {
      const { holed, mid } = holedInteriorPair(ctx.values);
      const filled = ctx.wasm.impute_series(ctx.timestamps, holed, "forward_fill");
      return {
        summary: `recovered holed samples ${formatNumber(filled[mid] as number)} and ${formatNumber(filled[mid + 1] as number)} (originals ${formatNumber(ctx.values[mid] as number)}, ${formatNumber(ctx.values[mid + 1] as number)})`,
        series: [
          series("original", [...ctx.values], [...ctx.timestamps]),
          series("forward-filled", [...filled], [...ctx.timestamps]),
        ],
      };
    },
  },
  {
    name: "interpolate_series",
    family: "Missing data",
    blurb: "Linear interpolation of an artificially holed copy.",
    run: (ctx) => {
      const { holed, mid } = holedInteriorPair(ctx.values);
      // The gate must cover the bracket around the two holed samples;
      // holedInteriorPair guarantees observed samples at mid-1 and mid+2.
      const bracket =
        (ctx.timestamps[mid + 2] as bigint) - (ctx.timestamps[mid - 1] as bigint);
      const filled = ctx.wasm.interpolate_series(
        ctx.timestamps,
        holed,
        "linear",
        bracket,
      );
      return {
        summary: `${summarizeArray("interpolated copy", [...filled])}; recovered ${formatNumber(filled[mid] as number)}, ${formatNumber(filled[mid + 1] as number)}`,
        series: [series("interpolated", [...filled], [...ctx.timestamps])],
      };
    },
  },
  {
    name: "upsample_series",
    family: "Missing data",
    blurb: "Nearest-neighbour upsampling onto the median-gap grid.",
    run: (ctx) => {
      const last = ctx.timestamps[ctx.timestamps.length - 1] as bigint;
      const first = ctx.timestamps[0] as bigint;
      const step = ctx.medianGap > 0n ? ctx.medianGap : 1n;
      // Half-open grid, as in upsample_series_linear above: the
      // exclusive end must be last + 1 (i64-guarded) to include
      // the final observed point.
      const out = ctx.wasm.upsample_series(
        ctx.timestamps,
        ctx.values,
        first,
        upsampleGridEndExclusive(last),
        step,
        ctx.wasm.largest_gap_ms(ctx.timestamps),
        "nearest",
      );
      // Same requested grid as upsample_series_linear: date labels,
      // not bare indices.
      const grid = gridStartTimestamps(first, step, out.length);
      return {
        summary: summarizeArray("upsampled (nearest)", [...out]),
        series: [series("upsampled nearest", [...out], grid)],
      };
    },
  },

  // --- Statistics & decomposition ------------------------------------------
  {
    name: "descriptive_stats_series",
    family: "Statistics & decomposition",
    blurb: "Population moments matching SciPy defaults.",
    run: (ctx) => ({
      summary: "Population moments over the cleaned series.",
      details: labelledDetails(
        ["count", "sum", "min", "max", "mean", "std", "skew", "kurtosis excess"],
        [...ctx.wasm.descriptive_stats_series(ctx.timestamps, ctx.values, 0, false)],
      ),
    }),
  },
  {
    name: "rolling_std_series",
    family: "Statistics & decomposition",
    blurb: "Trailing rolling population std over (t - 3×median gap, t].",
    run: (ctx) => {
      const window = ctx.medianGap > 0n ? ctx.medianGap * 3n : 1n;
      const out = ctx.wasm.rolling_std_series(ctx.timestamps, ctx.values, window);
      return {
        summary: summarizeArray("rolling std", [...out]),
        series: [series("rolling std", [...out], [...ctx.timestamps])],
      };
    },
  },
  {
    name: "autocorrelation_series",
    family: "Statistics & decomposition",
    blurb: "ACF (adjusted=False) at observation lags 0 up to lag 20 (capped by series length).",
    run: (ctx) => {
      const maxLag = Math.min(20, Math.max(0, ctx.values.length - 1));
      if (maxLag < 1) {
        // n=1: maxLag=0, so there is no lag-1 value to report. Calling
        // the export anyway and formatting `acf[1] ?? NaN` produced an
        // "ok" card claiming `lag-1 ACF = NaN` (verified vs real WASM).
        throw new Error(
          `ACF needs at least 2 samples for a lag-1 value (got n=${ctx.values.length})`,
        );
      }
      const acf = [...ctx.wasm.autocorrelation_series(ctx.timestamps, ctx.values, maxLag, false, false, 0, true)];
      if (acf[1] === undefined) {
        throw new Error(
          `ACF returned no lag-1 value for n=${ctx.values.length} (maxLag=${maxLag})`,
        );
      }
      return {
        summary: `lag-1 ACF = ${formatNumber(acf[1])}`,
        series: [series("ACF", acf)],
      };
    },
  },
  {
    name: "partial_autocorrelation_series",
    family: "Statistics & decomposition",
    blurb: "PACF (ywadjusted) at observation lags 0 up to lag 20 (capped by series length).",
    run: (ctx) => {
      const maxLag = Math.min(20, Math.floor(ctx.values.length / 2));
      if (maxLag < 1) {
        // Same n=1 defect as ACF: maxLag=0 has no lag-1 PACF, so an
        // "ok" card must never claim `lag-1 PACF = NaN`.
        throw new Error(
          `PACF needs at least 2 samples for a lag-1 value (got n=${ctx.values.length})`,
        );
      }
      const pacf = [...ctx.wasm.partial_autocorrelation_series(ctx.timestamps, ctx.values, maxLag, "ywadjusted", 0)];
      if (pacf[1] === undefined) {
        throw new Error(
          `PACF returned no lag-1 value for n=${ctx.values.length} (maxLag=${maxLag})`,
        );
      }
      return {
        summary: `lag-1 PACF = ${formatNumber(pacf[1])}`,
        series: [series("PACF", pacf)],
      };
    },
  },
  {
    name: "augmented_dickey_fuller_series",
    family: "Statistics & decomposition",
    blurb: "ADF unit-root test, largest valid lag up to 4 (smaller lag if that design is singular), regression \"c\" (MacKinnon p).",
    run: (ctx) => {
      const outcome = runAdfTest(ctx.wasm, ctx.timestamps, ctx.values);
      return {
        summary: `Unit-root test, lag ${outcome.lag} (null: non-stationary).`,
        details: labelledDetails(
          ["statistic", "p-value", "critical 1%", "critical 5%", "critical 10%"],
          outcome.values,
        ),
      };
    },
  },
  {
    name: "kpss_test_series",
    family: "Statistics & decomposition",
    blurb: "KPSS stationarity test (null: level-stationary), automatic truncation lag (statsmodels kpss).",
    run: (ctx) => {
      const raw = [...ctx.wasm.kpss_test_series(ctx.timestamps, ctx.values, "c", "", 0)];
      return {
        summary: `Stationarity test, lags ${raw[2]} (null: level-stationary).`,
        details: labelledDetails(
          ["statistic", "p-value", "lags", "critical 10%", "critical 5%", "critical 2.5%", "critical 1%"],
          raw,
        ),
      };
    },
  },
  {
    name: "seasonal_decompose_series",
    family: "Statistics & decomposition",
    blurb: "Classical additive decomposition at the estimated period.",
    run: (ctx) => {
      const period = effectivePeriod(ctx);
      const raw = [...ctx.wasm.seasonal_decompose_series(ctx.timestamps, ctx.values, period, "additive", true, "0", "UTC")];
      const n = ctx.values.length;
      const filterLength = period % 2 === 0 ? period + 1 : period;
      const offset = Math.floor(filterLength / 2);
      const trend = raw.slice(n, n + (n - filterLength + 1));
      return {
        summary: `period=${period}${periodNote(ctx)}; trend/resid start at index ${offset} (statsmodels NaN edges omitted)`,
        series: [
          series("trend", trend, [...ctx.timestamps], offset),
          series("seasonal", raw.slice(0, n), [...ctx.timestamps]),
        ],
      };
    },
  },

  // --- Features --------------------------------------------------------------
  {
    name: "lag_features_series",
    family: "Features",
    blurb: "Past-only lag matrix (lags 1 up to lag 12, capped by series length) aligned to its targets.",
    run: (ctx) => {
      if (ctx.values.length < 2) {
        throw new Error(
          `lag features need at least 2 samples (max_lag must be >= 1 and < n; got n=${ctx.values.length})`,
        );
      }
      const maxLag = Math.min(12, ctx.values.length - 1);
      const matrix = [...ctx.wasm.lag_features_series(ctx.timestamps, ctx.values, maxLag)];
      const rows = ctx.values.length - maxLag;
      // Show only rows/lags that exist: at small n the matrix can
      // have a single row (n=2..12 give rows=1) and/or fewer than 3
      // lag columns. Mapping a fixed [0, 1, 2] produced empty
      // segments ("1.000 |  | ") and claimed "(lag1,lag2,lag3)"
      // when maxLag=1.
      const shownRows = Math.min(3, rows);
      const shownLags = Math.min(3, maxLag);
      const head = Array.from({ length: shownRows }, (_, r) =>
        matrix
          .slice(r * maxLag, r * maxLag + shownLags)
          .map((v) => formatNumber(v))
          .join(", "),
      );
      const lagLabel = Array.from(
        { length: shownLags },
        (_, i) => `lag${i + 1}`,
      ).join(",");
      return {
        summary: `${rows} rows × ${maxLag} lags; first ${shownRows} row(s) (${lagLabel}): ${head.join(" | ")}`,
      };
    },
  },
  {
    name: "differenced_series",
    family: "Features",
    blurb: "Lag-1 differences x_t - x_{t-1}.",
    run: (ctx) => {
      const out = [...ctx.wasm.differenced_series(ctx.timestamps, ctx.values, 1)];
      return {
        summary: summarizeArray("differences", out),
        series: [series("differenced (lag 1)", out, [...ctx.timestamps], 1)],
      };
    },
  },
  {
    name: "rolling_features_series",
    family: "Features",
    blurb: "Per-sample [mean,std,min,max,median,slope,autocorr1] rows.",
    run: (ctx) => {
      const window = ctx.medianGap > 0n ? ctx.medianGap * 3n : 1n;
      const flat = [...ctx.wasm.rolling_features_series(ctx.timestamps, ctx.values, window)];
      const rows: string[][] = [];
      for (let i = 0; i < Math.min(5, ctx.values.length); i += 1) {
        rows.push(flat.slice(i * 7, i * 7 + 7).map((v) => formatNumber(v)));
      }
      return {
        summary: `${fmtRowsCount(ctx.values.length)} rolling-feature rows × 7 columns`,
        table: {
          head: ["mean", "std", "min", "max", "median", "slope", "ac1"],
          rows,
        },
      };
    },
  },
  {
    name: "dominant_fft_series",
    family: "Features",
    blurb: "Dominant non-DC periodogram bin (Bluestein FFT above 1024).",
    run: (ctx) => ({
      summary: "Largest raw periodogram power over non-DC bins.",
      details: labelledDetails(
        ["period (samples)", "power", "bin index", "frequency"],
        [...ctx.wasm.dominant_fft_series(ctx.timestamps, ctx.values)],
      ),
    }),
  },
  {
    name: "lag_lead_features_series",
    family: "Features",
    blurb: "Non-contiguous lag 3 + explicit lead 1 (lead reads x_{t+1}: leakage-prone, opt-in only).",
    run: (ctx) => {
      if (ctx.values.length < 6) {
        throw new Error(
          `lag/lead features need n > lag 3 + lead 1 (at least 6 samples; got n=${ctx.values.length})`,
        );
      }
      const matrix = [...ctx.wasm.lag_lead_features_series(ctx.timestamps, ctx.values, [3], [1])];
      const rows = ctx.values.length - 4;
      return {
        summary: `${rows} rows × 2 cols (lag3, lead1); first row = ${formatNumber(matrix[0] as number)}, ${formatNumber(matrix[1] as number)} (lead is a future read — leakage-prone)`,
      };
    },
  },
  {
    name: "rolling_features_selected_series",
    family: "Features",
    blurb: "Per-sample selected columns (median,mean) over the trailing time window.",
    run: (ctx) => {
      const window = ctx.medianGap > 0n ? ctx.medianGap * 3n : 1n;
      const flat = [...ctx.wasm.rolling_features_selected_series(ctx.timestamps, ctx.values, window, "median,mean")];
      const rows: string[][] = [];
      for (let i = 0; i < Math.min(5, ctx.values.length); i += 1) {
        rows.push(flat.slice(i * 2, i * 2 + 2).map((v) => formatNumber(v)));
      }
      return {
        summary: `${fmtRowsCount(ctx.values.length)} rolling-feature rows × 2 selected columns`,
        table: { head: ["median", "mean"], rows },
      };
    },
  },
  {
    name: "scale_matrix_series",
    family: "Features",
    blurb: "Standard scaling of the lag matrix, fitted on the first 70% (training) rows only.",
    run: (ctx) => {
      if (ctx.values.length < 5) {
        throw new Error(`scaling needs at least 5 samples for a lag matrix and a fit slice (got n=${ctx.values.length})`);
      }
      const maxLag = Math.min(3, ctx.values.length - 2);
      const matrix = ctx.wasm.lag_features_series(ctx.timestamps, ctx.values, maxLag);
      const rows = ctx.values.length - maxLag;
      const fitRows = Math.max(1, Math.floor(rows * 0.7));
      const scaled = ctx.wasm.scale_matrix_series(
        matrix.slice(0, fitRows * maxLag),
        matrix,
        maxLag,
        "standard",
      );
      return {
        summary: `${summarizeArray("standard-scaled lag matrix (fit first 70%)", [...scaled])}; fit rows ${fitRows} of ${rows}`,
      };
    },
  },
  {
    name: "one_hot_encode_series",
    family: "Features",
    blurb: "One-hot dayofweek against categories fitted on the first half of the series.",
    run: (ctx) => {
      const { value, zone } = tryZones((z) =>
        ctx.wasm.calendar_features_series(ctx.timestamps, "dayofweek", z),
      );
      const fitRows = Math.max(1, Math.floor(ctx.values.length / 2));
      const encoded = ctx.wasm.one_hot_encode_series(
        value.slice(0, fitRows),
        value,
        1,
      );
      const width = ctx.values.length > 0 ? encoded.length / ctx.values.length : 0;
      return {
        summary: `${ctx.values.length} rows × ${width} categories (zone ${zone}; fit first ${fitRows} rows)`,
      };
    },
  },
  {
    name: "dominant_windowed_fft_series",
    family: "Features",
    blurb: "Windowed periodogram dominant bin with phase and normalised power (Hann).",
    run: (ctx) => ({
      summary: "Hann-windowed dominant bin of the centred series.",
      details: labelledDetails(
        ["period (samples)", "power", "bin index", "frequency", "phase (rad)", "normalised power"],
        [...ctx.wasm.dominant_windowed_fft_series(ctx.timestamps, ctx.values, "hann", false)],
      ),
    }),
  },
  {
    name: "welch_psd_series",
    family: "Features",
    blurb: "Welch PSD (Hann, density scaling, fs=1 per observation).",
    run: (ctx) => {
      const nperseg = Math.min(16, ctx.values.length);
      if (nperseg < 2) {
        throw new Error(`Welch PSD needs at least 2 samples (got n=${ctx.values.length})`);
      }
      const flat = [...ctx.wasm.welch_psd_series(ctx.timestamps, ctx.values, 1, "hann", nperseg, Math.floor(nperseg / 2), "density", false)];
      const bins = Math.floor(nperseg / 2) + 1;
      const frequencies = flat.slice(0, bins);
      const psd = flat.slice(bins);
      let peak = 0;
      for (let i = 1; i < psd.length; i += 1) {
        if ((psd[i] as number) > (psd[peak] as number)) peak = i;
      }
      return {
        summary: `peak PSD ${formatNumber(psd[peak] as number)} at frequency ${formatNumber(frequencies[peak] as number)} cycles/observation (nperseg ${nperseg})`,
        series: [series("Welch PSD (density)", psd)],
      };
    },
  },
  {
    name: "spectrogram_series",
    family: "Features",
    blurb: "Spectrogram (Hann, density, fs=1); first segment spectrum charted.",
    run: (ctx) => {
      const nperseg = Math.min(16, ctx.values.length);
      if (nperseg < 2) {
        throw new Error(`spectrogram needs at least 2 samples (got n=${ctx.values.length})`);
      }
      const flat = [...ctx.wasm.spectrogram_series(ctx.timestamps, ctx.values, 1, "hann", nperseg, Math.floor(nperseg / 2), "density", false)];
      const bins = Math.floor(nperseg / 2) + 1;
      const step = nperseg - Math.floor(nperseg / 2);
      const segments = 1 + Math.floor((ctx.values.length - nperseg) / step);
      const firstSegment: number[] = [];
      for (let k = 0; k < bins; k += 1) {
        firstSegment.push(flat[bins + segments + k * segments] as number);
      }
      return {
        summary: `${bins} bins × ${segments} segments (nperseg ${nperseg}); first segment charted`,
        series: [series("spectrogram segment 0 (density)", firstSegment)],
      };
    },
  },
  {
    name: "feature_selection_series",
    family: "Features",
    blurb: "Pearson ranking of the lag columns (lag 1 up to lag 12, capped by series length) against their target.",
    run: (ctx) => {
      const maxLag = featureMaxLagForLength(ctx.values.length, "pearson");
      const matrix = ctx.wasm.lag_features_series(ctx.timestamps, ctx.values, maxLag);
      const raw = [...ctx.wasm.feature_selection_series(matrix, ctx.values.slice(maxLag), maxLag, "pearson")];
      const scores = raw.slice(0, maxLag);
      const ranking = raw.slice(maxLag);
      return {
        summary: `best lag = ${formatNumber((ranking[0] as number) + 1, 0)} (score ${formatNumber(scores[ranking[0] as number] as number)})`,
        series: [
          // scores[0] is lag 1: offset the bare index axis by one so
          // the chart labels read 1, 2, 3, … (the lag), not 0, 1, 2, …
          series(
            "Pearson score by lag",
            scores,
            undefined,
            1,
          ),
        ],
        table: {
          head: ["Rank", "Feature", "Score"],
          rows: ranking.slice(0, 5).map((featureIndex, i) => [
            String(i + 1),
            `lag ${featureIndex + 1}`,
            formatNumber(scores[featureIndex] as number),
          ]),
        },
      };
    },
  },

  {
    name: "multi_series_feature_selection_series",
    family: "Features",
    blurb: "Pearson ranking of every other cleaned column (a lag-1 copy when the CSV has one column) against the selected column.",
    run: (ctx) => {
      const columns = cleanColumnOptions(ctx.clean);
      const selectedName = "value";
      const target = columns[ctx.clean.selectedColumnIndex] ?? {
        name: selectedName,
        values: ctx.values,
      };
      const others = columns.filter((_, i) => i !== ctx.clean.selectedColumnIndex);
      const lagged = Float64Array.from(ctx.values, (value, i) =>
        i === 0 ? value : (ctx.values[i - 1] as number),
      );
      const entries = [
        { name: target.name, values: target.values },
        ...(others.length > 0
          ? others
          : [{ name: "lag-1 copy of the selected column", values: lagged }]),
      ];
      const flat: number[] = [];
      for (let row = 0; row < entries[0]?.values.length; row += 1) {
        for (const entry of entries) {
          flat.push(entry.values[row] as number);
        }
      }
      const raw = [
        ...ctx.wasm.multi_series_feature_selection_series(
          Float64Array.from(flat),
          entries.length,
          0,
          "pearson",
        ),
      ];
      const candidateCount = entries.length - 1;
      const scores = raw.slice(0, candidateCount);
      const ranking = raw.slice(candidateCount);
      const bestIndex = ranking[0] as number;
      const best = entries[bestIndex];
      return {
        summary: `best correlate of "${target.name}": ${best?.name ?? "?"} (score ${formatNumber(scores[bestIndex - 1] as number)})`,
        table: {
          head: ["Rank", "Entry", "Score"],
          rows: ranking.slice(0, 5).map((matrixIndex, i) => [
            String(i + 1),
            entries[matrixIndex]?.name ?? `column ${matrixIndex}`,
            formatNumber(scores[matrixIndex - 1] as number),
          ]),
        },
      };
    },
  },

  // --- Forecasts -------------------------------------------------------------
  {
    name: "seasonal_naive_forecast_series",
    family: "Forecasts",
    blurb: "Seasonal-naive 12-step forecast fitted on the 80% train slice.",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.seasonal_naive_forecast_series(slice.trainTimestamps, vals, effectivePeriod(ctx), slice.horizon),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: `${forecastSummary(flat)}; seasonal-naive period${periodNote(ctx)}` };
    },
  },
  {
    name: "simple_exponential_smoothing_forecast_series",
    family: "Forecasts",
    blurb: "SES 12-step forecast fitted on the 80% train slice (constant final level by definition; the varying one-step fitted path is drawn on the main chart when SES is the selected model).",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.simple_exponential_smoothing_forecast_series(slice.trainTimestamps, vals, slice.horizon),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: forecastSummary(flat) };
    },
  },
  {
    name: "holt_forecast_series",
    family: "Forecasts",
    blurb: "Holt linear-trend 12-step forecast on the train slice.",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_forecast_series(slice.trainTimestamps, vals, slice.horizon),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: forecastSummary(flat) };
    },
  },
  {
    name: "holt_winters_forecast_series",
    family: "Forecasts",
    blurb: "Holt-Winters additive 12-step forecast on the train slice.",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_winters_forecast_series(slice.trainTimestamps, vals, effectivePeriod(ctx), slice.horizon, "additive"),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: `${forecastSummary(flat)}; Holt-Winters period${periodNote(ctx)}` };
    },
  },
  {
    name: "ar_forecast_series",
    family: "Forecasts",
    blurb: "AR(p≤3) by conditional OLS, 12-step forecast on the train slice.",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      let fittedOrder: number | null = null;
      const flat = callForecastWithZeroActualShift(
        (vals) => {
          const fitted = arForecastWithFallback(
            ctx.wasm,
            slice.trainTimestamps,
            vals,
            arOrderForTrainCount(slice.trainValues.length),
            slice.horizon,
          );
          fittedOrder = fitted.order;
          return fitted.raw;
        },
        slice.trainValues,
        slice.horizon,
      );
      return {
        summary: `AR(${fittedOrder}) ${forecastSummary(flat)}`,
      };
    },
  },

  {
    name: "seasonal_naive_forecast_options_series",
    family: "Forecasts",
    blurb: "Seasonal-naive with BIC period search over the effective period, fitted on the 80% train slice (selected period appended).",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.seasonal_naive_forecast_options_series(slice.trainTimestamps, vals, effectivePeriod(ctx), slice.horizon, "BIC", [effectivePeriod(ctx)], "", Number.NaN, "", false, false),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: `${forecastSummary(flat)}; seasonal-naive period${periodNote(ctx)}` };
    },
  },
  {
    name: "simple_exponential_smoothing_forecast_options_series",
    family: "Forecasts",
    blurb: "SES with internal standard scaling fitted on the train slice (expanded multi-start search).",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.simple_exponential_smoothing_forecast_options_series(slice.trainTimestamps, vals, slice.horizon, "", Number.NaN, "standard", false, false, effectivePeriod(ctx)),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: forecastSummary(flat) };
    },
  },
  {
    name: "holt_forecast_options_series",
    family: "Forecasts",
    blurb: "Holt with damped trend (phi optimised in [0.8, 0.995]) on the train slice.",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_forecast_options_series(slice.trainTimestamps, vals, slice.horizon, true, "", Number.NaN, "", false, false, effectivePeriod(ctx)),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: forecastSummary(flat) };
    },
  },
  {
    name: "holt_winters_forecast_options_series",
    family: "Forecasts",
    blurb: "Holt-Winters additive with damped trend on the train slice (selected period appended).",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.holt_winters_forecast_options_series(slice.trainTimestamps, vals, effectivePeriod(ctx), slice.horizon, "additive", true, "", [], "", Number.NaN, "", false, false),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: `${forecastSummary(flat)}; Holt-Winters period${periodNote(ctx)}` };
    },
  },
  {
    name: "ar_forecast_options_series",
    family: "Forecasts",
    blurb: "AR with AIC order search up to order 3 on the train slice (selected order appended).",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.ar_forecast_options_series(slice.trainTimestamps, vals, 1, slice.horizon, "AIC", 3, "", Number.NaN, "", false, false, effectivePeriod(ctx)),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: forecastSummary(flat) };
    },
  },
  {
    name: "arima_forecast_series",
    family: "Forecasts",
    blurb: "Airline-form ARIMA(0,1,1)(0,1,1) by conditional sum of squares on the train slice (AIC/BIC and selected orders appended).",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.arima_forecast_series(slice.trainTimestamps, vals, 0, 1, 1, 0, 1, 1, effectivePeriod(ctx), slice.horizon, "", 0, new Float64Array(0), new Float64Array(0), 0, 0),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: `${forecastSummary(flat)}; ARIMA period${periodNote(ctx)}` };
    },
  },
  {
    name: "ar_exog_forecast_series",
    family: "Forecasts",
    blurb: "Recursive AR(2) with a sine exogenous regressor (known future rows supplied) on the train slice.",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const n = slice.trainValues.length;
      const exog = Float64Array.from({ length: n }, (_, i) => Math.sin(i / 5));
      const futureExog = Float64Array.from({ length: slice.horizon }, (_, i) => Math.sin((n + i) / 5));
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.ar_exog_forecast_series(slice.trainTimestamps, vals, 2, slice.horizon, exog, 1, futureExog, 0),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: forecastSummary(flat) };
    },
  },
  {
    name: "ar_direct_forecast_series",
    family: "Forecasts",
    blurb: "Direct multi-step AR(2): one OLS model per forecast step (no recursive feeding) on the train slice.",
    run: (ctx) => {
      const slice = forecastSlice(ctx);
      const flat = callForecastWithZeroActualShift(
        (vals) => ctx.wasm.ar_direct_forecast_series(slice.trainTimestamps, vals, 2, slice.horizon, new Float64Array(0), 0, new Float64Array(0), 0),
        slice.trainValues,
        slice.horizon,
      );
      return { summary: forecastSummary(flat) };
    },
  },
  {
    name: "residual_diagnostics_series",
    family: "Forecasts",
    blurb: "Ljung-Box portmanteau test (lags 1..10, model_df=2) on first-difference residuals of the loaded series.",
    run: (ctx) => {
      const residuals = Float64Array.from(
        { length: Math.max(0, ctx.values.length - 1) },
        (_, i) => ctx.values[i + 1] - ctx.values[i],
      );
      const out = ctx.wasm.residual_diagnostics_series(
        ctx.timestamps.slice(1),
        residuals,
        10,
        2,
      );
      const q = out[out.length - 3];
      const pValue = out[out.length - 2];
      const df = out[out.length - 1];
      return {
        summary: `Ljung-Box Q=${formatNumber(q)}, p=${formatNumber(pValue)} (df=${formatNumber(df)})`,
      };
    },
  },

  // --- Calendar & frequency --------------------------------------------------
  {
    name: "infer_frequency_series",
    family: "Calendar & frequency",
    blurb: "pandas-style frequency label, or an IRREGULAR_FREQUENCY error.",
    run: (ctx) => {
      const { value, zone } = tryZones((z) => ctx.wasm.infer_frequency_series(ctx.timestamps, z));
      return { summary: `frequency "${value}" (zone ${zone})` };
    },
  },
  {
    name: "has_regular_grid_series",
    family: "Calendar & frequency",
    blurb: "The regular-grid gate over the observation-order exports.",
    run: (ctx) => {
      const { value, zone } = hasRegularGridInAnyZone(ctx.wasm, ctx.timestamps);
      return { summary: `regular grid in ${zone}: ${value}` };
    },
  },
  {
    name: "iso_timestamp_to_epoch_ms",
    family: "Calendar & frequency",
    blurb: "ISO text of the first sample parsed back to epoch-ms.",
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const text = new Date(Number(first)).toISOString();
      const parsed = ctx.wasm.iso_timestamp_to_epoch_ms(text);
      return { summary: `"${text}" -> ${String(parsed)}ms (round-trip diff ${String(parsed - first)}ms)` };
    },
  },
  {
    name: "zoned_timestamp_to_epoch_ms",
    family: "Calendar & frequency",
    blurb: "Zone-local wall time (no offset) parsed in UTC.",
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const wall = new Date(Number(first)).toISOString().replace("Z", "");
      const parsed = ctx.wasm.zoned_timestamp_to_epoch_ms(wall, "UTC");
      return { summary: `"${wall}" in UTC -> ${String(parsed)}ms (diff ${String(parsed - first)}ms)` };
    },
  },
  {
    name: "epoch_ms_to_iso_timestamp",
    family: "Calendar & frequency",
    blurb: "First sample formatted as ISO in an explicit zone.",
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const { value, zone } = tryZones((z) => ctx.wasm.epoch_ms_to_iso_timestamp(first, z));
      return { summary: `${String(first)}ms -> "${value}" (zone ${zone})` };
    },
  },
  {
    name: "business_day_grid_series",
    family: "Calendar & frequency",
    blurb: "Mon–Fri midnights in the 31 days after the first sample (UTC).",
    run: (ctx) => {
      const first = ctx.timestamps[0] as bigint;
      const grid = ctx.wasm.business_day_grid_series(first, first + 31n * 86_400_000n, "UTC");
      return {
        summary: `${grid.length} business-day midnight(s); first ${grid.length ? formatDateMs(grid[0] as bigint) : "—"}, last ${grid.length ? formatDateMs(grid[grid.length - 1] as bigint) : "—"}`,
      };
    },
  },
  {
    name: "resample_onto_inferred_grid_series",
    family: "Calendar & frequency",
    blurb: "Aggregate onto the lattice inferred from the axis itself.",
    run: (ctx) => {
      const { value, zone } = tryZones((z) =>
        ctx.wasm.resample_onto_inferred_grid_series(ctx.timestamps, ctx.values, z, "aggregate", "mean", 0n),
      );
      return {
        // This export returns values only (its timestamps are the
        // inferred lattice points, not a returned axis), so the chart
        // x-axis is the lattice-step index — unlike the upsample
        // runners above, whose grid we chose and can date exactly.
        summary: `${summarizeArray("inferred-grid aggregates", [...value])} (zone ${zone}; x-axis is lattice index)`,
        series: [series("inferred-grid resample", [...value])],
      };
    },
  },

  {
    name: "calendar_sine_series",
    family: "Calendar & frequency",
    blurb: "sin(pi*f) over the zone-local day/week/month/year of each timestamp — the date candidates for multi-entry feature selection.",
    run: (ctx) => {
      // All four periods, not just year: each is a separate date
      // candidate, and a period can be constant on a given axis
      // (monthly midnights under "day") while another varies.
      const { value, zone } = tryZones((z) =>
        CALENDAR_SINE_PERIODS.map((period) => ({
          period,
          values: [...ctx.wasm.calendar_sine_series(ctx.timestamps, period, z)],
        })),
      );
      const varying = value
        .filter(({ values }) => values.some((sine) => sine !== values[0]))
        .map(({ period }) => period);
      return {
        summary: `day/week/month/year sines (zone ${zone}); varying on this axis: ${varying.length > 0 ? varying.join(", ") : "none"}`,
        series: value.map(({ period, values }) =>
          series(`${period} sine`, values, [...ctx.timestamps]),
        ),
        table: {
          head: ["Period", "Sine values"],
          rows: value.map(({ period, values }) => [
            period,
            summarizeArray(period, values),
          ]),
        },
      };
    },
  },

  {
    name: "calendar_features_series",
    family: "Calendar & frequency",
    blurb: "Zone-local hour/dayofweek/hour_sin per timestamp (explicit zone).",
    run: (ctx) => {
      const { value, zone } = tryZones((z) =>
        ctx.wasm.calendar_features_series(ctx.timestamps, "hour,dayofweek,hour_sin", z),
      );
      const hours: number[] = [];
      for (let i = 0; i + 3 <= value.length; i += 3) {
        hours.push(value[i] as number);
      }
      return {
        summary: `hour/dayofweek/hour_sin in ${zone}: ${summarizeArray("hour values", hours)}`,
        series: [series("local hour", hours, [...ctx.timestamps])],
      };
    },
  },

  // --- Multi-series ------------------------------------------------------------
  {
    name: "sort_series",
    family: "Multi-series",
    blurb: "Stable ascending sort of a reversed 60-sample slice.",
    run: (ctx) => {
      const count = Math.min(ctx.values.length, 60);
      const reversedTs = BigInt64Array.from([...ctx.timestamps.slice(0, count)].reverse());
      const reversedValues = Float64Array.from([...ctx.values.slice(0, count)].reverse());
      const sorted = ctx.wasm.sort_series(reversedTs, reversedValues, "ascending");
      const matches = [...sorted].every((v, i) => v === ctx.values[i]);
      return { summary: `ascending sort of the reversed slice reproduces the original order: ${matches}` };
    },
  },
  {
    name: "deduplicate_series",
    family: "Multi-series",
    blurb: "Mean-collapse a slice with one injected duplicate timestamp.",
    run: (ctx) => {
      const count = Math.min(ctx.values.length, 60);
      const ts = ctx.timestamps.slice(0, count);
      const vals = ctx.values.slice(0, count);
      const dupTs = BigInt64Array.from([ts[0] as bigint, ...ts]);
      const dupVals = Float64Array.from([(vals[0] as number) + 2, ...vals]);
      const out = ctx.wasm.deduplicate_series(dupTs, dupVals, "mean");
      return {
        summary: `${dupTs.length} inputs -> ${out.length} unique timestamps; first collapsed value=${formatNumber(out[0] as number)} (mean of ${formatNumber(vals[0] as number)} and ${formatNumber((vals[0] as number) + 2)})`,
      };
    },
  },
  {
    name: "concat_series",
    family: "Multi-series",
    blurb: "Stack the two halves back into one flat partition.",
    run: (ctx) => {
      const half = Math.floor(ctx.values.length / 2);
      const out = ctx.wasm.concat_series(ctx.timestamps, ctx.values, [half, ctx.values.length - half]);
      const matches = [...out].every((v, i) => v === ctx.values[i]);
      return { summary: `concat of halves [${half}, ${ctx.values.length - half}] reproduces the series: ${matches}` };
    },
  },
  {
    name: "merge_series",
    family: "Multi-series",
    blurb: "Inner join of two series on timestamps (row-major output).",
    run: (ctx) => {
      const two = twoSeries(ctx);
      const out = [...ctx.wasm.merge_series(two.timestamps, two.values, two.lengths, "inner", "drop_row")];
      const rows = out.length / 2;
      return {
        summary: `${rows} joined row(s) from ${two.description}; first row = ${formatNumber(out[0] as number)}, ${formatNumber(out[1] as number)}`,
      };
    },
  },
  {
    name: "align_series",
    family: "Multi-series",
    blurb: "Exact-match alignment of two series onto an explicit grid.",
    run: (ctx) => {
      const two = twoSeries(ctx);
      const out = [...ctx.wasm.align_series(two.timestamps, two.values, two.lengths, two.grid, "drop_row")];
      const rows = out.length / 2;
      return {
        summary: `${rows} aligned row(s) on the explicit grid from ${two.description}`,
      };
    },
  },
  {
    name: "align_series_onto_inferred_grid",
    family: "Multi-series",
    blurb: "Alignment onto the pooled inferred lattice (drop_row).",
    run: (ctx) => {
      const two = twoSeries(ctx);
      const { value, zone } = tryZones((z) =>
        ctx.wasm.align_series_onto_inferred_grid(two.timestamps, two.values, two.lengths, z, "drop_row"),
      );
      return {
        summary: `${value.length / 2} aligned row(s) (zone ${zone}) from ${two.description}`,
      };
    },
  },
];

function fmtRowsCount(n: number): string {
  return n.toLocaleString("en-GB");
}

/** Run every showcase entry, converting throws into error results. */
export function runShowcase(ctx: ShowcaseContext): ShowcaseResult[] {
  return SHOWCASE.map((entry) => {
    try {
      const output = entry.run(ctx);
      return {
        name: entry.name,
        family: entry.family,
        blurb: entry.blurb,
        status: "ok" as const,
        summary: output.summary,
        code: null,
        details: output.details,
        series: output.series,
        table: output.table,
      };
    } catch (error) {
      const message = errorMessage(error);
      return {
        name: entry.name,
        family: entry.family,
        blurb: entry.blurb,
        status: "error" as const,
        summary: message,
        code: extractErrorCode(message),
      };
    }
  });
}

/** Build the context the showcase runners execute against. */
export function makeShowcaseContext(
  wasm: TimeSeriesWasm,
  clean: CleanSeries,
): ShowcaseContext {
  const trainCount = forecastTrainCount(clean.values.length);
  return {
    wasm,
    timestamps: clean.timestamps,
    values: clean.values,
    clean,
    period: estimatePeriod(wasm, clean.timestamps, clean.values, trainCount),
    medianGap: medianGapMs([...clean.timestamps]),
  };
}
