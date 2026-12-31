import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { beforeAll, describe, expect, it } from "vitest";

import { rawWasmManifests } from "./ffi-catalog";
import { createLocalExecutor, rawOutput } from "./executors";
import type { GraphNode, NodeManifest } from "./types";
import type { TimeSeriesWasm } from "../wasm";

const here = path.dirname(fileURLToPath(import.meta.url));
const wasmCandidates = [
  ...(process.env.TS_WASM_WEB_DIR ? [process.env.TS_WASM_WEB_DIR] : []),
  path.join(here, "../../../public/wasm"),
  path.join(here, "../../../dist/wasm"),
  "/tmp/tswasm-web",
];
function findWasmDir(): string | null {
  for (const dir of wasmCandidates) {
    if (existsSync(path.join(dir, "time_series_wasm_v3.js")) && existsSync(path.join(dir, "time_series_wasm_v3_bg.wasm"))) {
      return dir;
    }
  }
  return null;
}
const wasmDir = findWasmDir();
const wasmGluePath = path.join((wasmDir ?? wasmCandidates[0]), "time_series_wasm_v3.js");
const wasmBytesPath = path.join((wasmDir ?? wasmCandidates[0]), "time_series_wasm_v3_bg.wasm");
const hasRealWasm = wasmDir !== null;

function isArrayRustType(rustType: string): boolean {
  const c = rustType.replace(/\s+/g, "");
  return ["&[i64]", "Vec<i64>", "&[f64]", "Vec<f64>", "&[u32]", "Vec<u32>", "&[bool]", "Vec<bool>"].includes(c);
}

function isScalarRustType(rustType: string): boolean {
  return !isArrayRustType(rustType);
}

function sampleScalar(name: string, rustType: string, manifestName = ""): unknown {
  const c = rustType.replace(/\s+/g, "");
  const n = name.toLowerCase();
  const mn = manifestName;
  if (mn === "iso_timestamp_to_epoch_ms" && n === "text") return "2024-01-01T00:00:00Z";
  if (mn === "zoned_timestamp_to_epoch_ms" && n === "text") return "2024-01-01 00:00:00";
  if (mn === "zoned_timestamp_to_epoch_ms" && n === "zone") return "UTC";
  if (mn === "epoch_ms_to_iso_timestamp" && n === "timestamp_ms") return 0n;
  if (mn === "epoch_ms_to_iso_timestamp" && n === "zone") return "UTC";
  if (mn === "business_day_grid_series" && n === "start_ms") return 0n;
  if (mn === "business_day_grid_series" && n === "end_ms") return 86400000n * 5n;
  if (mn === "business_day_grid_series" && n === "zone") return "UTC";
  if ((mn === "calendar_sine_series" || mn === "calendar_features_series") && n === "zone") return "UTC";
  if (mn === "calendar_sine_series" && n === "period") return "day";
  if (mn === "calendar_features_series" && n === "features") return "hour,minute";
  if (mn === "infer_frequency_series" && n === "zone") return "UTC";
  if (mn === "has_regular_grid_series" && n === "zone") return "UTC";
  if (mn === "align_series_onto_inferred_grid" && n === "zone") return "UTC";
  if (mn === "resample_onto_inferred_grid_series" && n === "zone") return "UTC";
  if (mn === "resample_onto_inferred_grid_series" && n === "mode") return "aggregate";
  if (mn === "resample_onto_inferred_grid_series" && n === "aggregation") return "mean";
  if (mn === "resample_onto_inferred_grid_series" && n === "max_gap_ms") return 10_000n;
  if (mn === "sort_series" && n === "direction") return "ascending";
  if (mn === "deduplicate_series" && n === "policy") return "first";
  if (mn === "merge_series" && n === "join_mode") return "inner";
  if (mn === "merge_series" && n === "missing_policy") return "error";
  if (mn === "align_series" && n === "missing_policy") return "error";
  if (mn === "align_series_onto_inferred_grid" && n === "missing_policy") return "error";
  if (n === "kind" && mn.includes("rolling_") && mn.includes("_window_")) return "trailing_count";
  if (n === "window" && c === "&str") return "hann";
  if (n === "mode" && mn.startsWith("ewma")) return "span";
  if (n === "parameter" && mn.startsWith("ewma")) return 2.0;
  if (n === "adjust") return false;
  if (n === "scaling") return "density";
  if (n === "fs") return 1.0;
  if (n === "nperseg") return 4;
  if (n === "noverlap") return 2;
  if (n === "frequency_start") return 0.1;
  if (n === "frequency_end") return 2.0;
  if (n === "frequency_step") return 0.1;
  if (n === "normalised") return false;
  if (n === "include_peak") return true;
  if (n === "method" && mn === "feature_selection_series") return "f_test";
  if (n === "method" && mn === "multi_series_feature_selection_series") return "pearson";
  if (n === "method" && mn === "scale_matrix_series") return "standard";
  if (n === "method" && mn === "forecast_backtest_series") return "seasonal_naive";
  if (n === "model" && mn === "forecast_backtest_series") return "seasonal_naive";
  if (n === "model" && mn === "unobserved_components_forecast_series") return "local level";
  if (n === "model" && mn === "holt_winters_forecast_series") return "additive";
  if (n === "criterion") return "AIC";
  if (n === "transform") return "none";
  if (n === "scale") return "none";
  if (n === "detrend") return false;
  if (n === "deseasonalise" || n === "deseasonalize") return false;
  if (n === "damped_trend") return false;
  if (n === "mode" && mn === "forecast_backtest_series") return "expanding";
  if (n === "threshold_mode") return "at_least";

  if ((mn === "augmented_dickey_fuller_series" || mn === "zivot_andrews_test_series") && (n === "autolag" || n === "autolag_method")) return "AIC";
  if (mn === "kpss_test_series" && n === "nlags_mode") return "auto";
  if (mn === "phillips_perron_series" && n === "lags_mode") return "auto";
  if (mn === "seasonal_decompose_series" && n === "zone") return "UTC";
  if (mn === "seasonal_decompose_series" && (n === "period" || n === "period_ms")) return 2;
  if (mn === "ar_forecast_options_series" && n === "order") return 1;
  if (mn === "ar_forecast_options_series" && n === "maxlags") return 1;
  if (n === "mutual_info_mode") return "continuous";
  if (n === "max_lag") return 2;
  if (n === "model_df") return 0;
  if (n === "boxcox_lambda") return 1.0;
  if (n === "alpha") return 0.05;
  if (mn === "vecm_fit_series" && n === "deterministic") return "co";
  if (mn === "vecm_forecast_series" && n === "deterministic") return "co";
  if (n === "deterministic") return "c";
  if (n === "trend" && (c === "&str" || c === "String")) return "c";
  if (mn === 'stl_decompose_series' || mn === 'mstl_decompose_series') {
    if (n === 'period') return 2;
    if (n === 'seasonal' && c !== '&[u32]' && c !== 'Vec<u32>') return 5;
    if (n === 'trend' && c !== '&str' && c !== 'String') return 5;
    if (n === 'low_pass') return 5;
    if (n === 'inner_iter') return 1;
    if (n === 'outer_iter') return 0;
    if (n === 'iterate') return 1;
  }

  if (mn === "impute_series" && n === "method") return "forward_fill";
  if ((mn === "interpolate_series" || mn === "upsample_series") && n === "kind") return "linear";
  if (mn === "partial_autocorrelation_series" && n === "method") return "ywadjusted";
  if (mn === "augmented_dickey_fuller_series" && n === "regression") return "c";
  if (mn === "kpss_test_series" && n === "regression") return "c";
  if (mn === "phillips_perron_series" && n === "regression") return "c";
  if (mn === "zivot_andrews_test_series" && n === "regression") return "c";
  if (mn === "seasonal_decompose_series" && n === "extrapolate_trend") return "0";
  if (mn === "upsample_series_linear" && n === "max_gap_ms") return 100000n;
  if (mn === "upsample_series" && n === "max_gap_ms") return 100000n;
  if (mn === "downsample_series" && (n === "window_ms" || n === "bucket_ms")) return 2000n;
  if (mn === "downsample_series" && n === "method") return "mean";
  if (mn === "downsample_series" && n === "start_ms") return 0n;
  if (mn === "downsample_series" && n === "end_ms") return 6000n;
  if (mn === "granger_causality_series" && n === "max_lag") return 1;
  if (mn === "lag_lead_features_series" && (n === "max_lag" || n === "max_lead")) return 1;
  if ((mn === "garch_volatility_series" || mn === "gjr_garch_volatility_series" || mn === "egarch_volatility_series") && n === "horizon") return 1;
  if (n === "max_order" || n === "maxlags") return 2;
  if (n === "p" || n === "q" || n === "d" || n === "big_p" || n === "big_d" || n === "big_q") return 0;
  if (n === "ar_order" || n === "ma_order") return 1;
  if (n === "k_ar_diff") return 1;
  if (n === "coint_rank") return 1;
  if (n === "n_series") return 2;
  if (n === "n_exog") return 0;
  if (n === "n_features") return 2;
  if (n === "steps" || n === "horizon") return 2;
  if (n === "k") return 1;
  if (n === "target_index") return 0;
  if (n === "seasonal_period") return 2;
  if (n === "initial_train") return 4;
  if (n === "step") return 1;
  if (n === "det_order") return 0;
  if (n === "periods") return 2;
  if (n === "threshold") return 0.0;
  if (n === "period" && (c === "u32" || c === "usize" || c === "i32" || c === "i64")) return 2;
  if (n === "order" && (c === "u32" || c === "usize" || c === "i32" || c === "i64")) return 1;
  if (n === "window" && (c === "u32" || c === "usize" || c === "i32" || c === "i64")) return 2;
  if (n === "min_periods") return 1;
  if (n === "horizon" && (c === "u32" || c === "usize" || c === "i32" || c === "i64")) return 2;
  if (n === "lag" || n === "lags") return 1;
  switch (c) {
    case "i64":
    case "u64":
      if (n.includes("window") || n.includes("step") || n.includes("bucket")) return 2n;
      if (n.includes("horizon")) return 2n;
      if (n.includes("start")) return 0n;
      if (n.includes("end")) return 10_000n;
      return 2n;
    case "i32":
    case "u32":
    case "usize":
      if (n.includes("ddof")) return 0;
      if (n.includes("order") || n.includes("lag") || n.includes("window")) return 2;
      if (n.includes("horizon")) return 2;
      return 1;
    case "f64":
      if (n.includes("alpha") || n.includes("level")) return 0.05;
      if (n.includes("threshold")) return 1;
      return 1;
    case "bool":
      return true;
    case "&str":
    case "String":
      if (n.includes("method")) return "linear";
      if (n.includes("aggregation") || n.includes("agg")) return "mean";
      if (n.includes("strategy") || n.includes("fill")) return "forward";
      if (n.includes("type") || n.includes("kind") || n.includes("mode") || n.includes("model")) return "additive";
      if (n.includes("freq")) return "1s";
      return "mean";
    case "JsValue":
      return { seed: 1 };
    default:
      return 1;
  }
}

function sampleArray(name: string, rustType: string, manifestName = ""): unknown {
  const c = rustType.replace(/\s+/g, "");
  const n = name.toLowerCase();
  const mn = manifestName;
  if (mn === "feature_selection_series") {
    if (n === "features") return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === "target") return Float64Array.from([1,2,3,4,5,6]);
  }
  if (mn === "scale_matrix_series") {
    if (n === "fit_features") return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === "features") return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
  }
  if (mn === "one_hot_encode_series") {
    if (n === "fit_values") return Float64Array.from([0,1,0,1,0,1]);
    if (n === "values") return Float64Array.from([0,1,0,1,0,1]);
  }
  if (mn === "multi_series_feature_selection_series") {
    if (n === "values") return Float64Array.from([1,2,3,4,5, 2,3,4,5,6]);
  }
  if (mn === "rfe_series") {
    if (n === "features") return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === "target") return Float64Array.from([1,2,3,4,5,6]);
  }
  if (mn === "concat_series" || mn === "merge_series" || mn === "align_series") {
    if (n === "timestamps_ms") return BigInt64Array.from([0n,1000n,2000n, 0n,1000n,2000n]);
    if (n === "values") return Float64Array.from([1,2,3,4,5,6]);
    if (n === "series_lengths") return Uint32Array.from([3,3]);
    if (n === "grid_timestamps_ms") return BigInt64Array.from([0n,1000n,2000n]);
  }
  if (mn === "align_series_onto_inferred_grid") {
    if (n === "timestamps_ms") return BigInt64Array.from([0n,1000n,2000n, 0n,1000n,2000n]);
    if (n === "values") return Float64Array.from([1,2,3,4,5,6]);
    if (n === "series_lengths") return Uint32Array.from([3,3]);
  }
  if (mn === "var_fit_series" || mn === "var_select_order_series" || mn === "var_irf_fevd_series") {
    if (n === "endog") return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === "exog") return Float64Array.from([]);
  }
  if (mn === "var_forecast_series") {
    if (n === "endog") return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === "exog") return Float64Array.from([]);
    if (n === "exog_future") return Float64Array.from([]);
  }
  if (mn === "johansen_cointegration_series") {
    if (n === "endog") return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
  }
  if (mn === "vecm_fit_series") {
    if (n === "endog") return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === "exog") return Float64Array.from([]);
  }
  if (mn === "vecm_forecast_series") {
    if (n === "endog") return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === "exog") return Float64Array.from([]);
    if (n === "exog_future") return Float64Array.from([]);
  }
  if (mn === "varmax_fit_series") {
    if (n === "endog") return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === "exog") return Float64Array.from([]);
  }
  if (mn === "varmax_forecast_series") {
    if (n === "endog") return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === "exog") return Float64Array.from([]);
    if (n === "exog_future") return Float64Array.from([]);
  }
  if (mn === "arima_forecast_series") { if (n === "exog") return Float64Array.from([]); if (n === "future_exog") return Float64Array.from([]); }
  if (mn === "ar_exog_forecast_series" || mn === "ar_direct_forecast_series") { if (n === "exog") return Float64Array.from([]); if (n === "future_exog") return Float64Array.from([]); }
  if ((mn === "seasonal_naive_forecast_options_series" || mn === "holt_winters_forecast_options_series") && n === "period_candidates") return Uint32Array.from([2]);
  if (mn === "mstl_decompose_series") {
    if (n === "periods") return Uint32Array.from([2]);
    if (n === "seasonal") return Uint32Array.from([5]);
  }
  if (mn === "lomb_scargle_series" && n === "frequencies") return Float64Array.from([0.1, 0.2, 0.5, 1.0]);
  if (n === "timestamps_ms" || n === "timestamps" || n === "time" || n === "ts") return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n, 5000n]);
  if (n === "values" || n === "series" || n === "residuals" || n === "target") return Float64Array.from([1, 2, 3, 4, 5, 6]);
  switch (c) {
    case "&[i64]": case "Vec<i64>": return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n, 5000n]);
    case "&[f64]": case "Vec<f64>": return Float64Array.from([1, 2, 3, 4, 5, 6]);
    case "&[u32]": case "Vec<u32>": return Uint32Array.from([1, 2, 3, 4, 5, 6]);
    case "&[bool]": case "Vec<bool>": return [true, false, true, false, true, false];
    default: return [1, 2, 3];
  }
}

function buildDirectArgs(manifest: NodeManifest): unknown[] {
  const raw = manifest.raw!;
  return raw.params.map((p) => (isArrayRustType(p.rustType) ? sampleArray(p.name, p.rustType, manifest.name) : sampleScalar(p.name, p.rustType, manifest.name)));
}

function buildNodeInputsAndParams(manifest: NodeManifest): { inputs: Record<string, unknown>; params: Record<string, unknown> } {
  const inputs: Record<string, unknown> = {};
  const params: Record<string, unknown> = {};
  const raw = manifest.raw!;
  // wire inputs for array ports using raw type info (important for i64 non-timestamp arrays)
  for (const p of raw.params) {
    if (!isArrayRustType(p.rustType)) continue;
    const compact = p.rustType.replace(/\s+/g, "");
    const isI64 = compact === "&[i64]" || compact === "Vec<i64]";
    const isU32 = compact === "&[u32]" || compact === "Vec<u32]";
    const isBool = compact === "&[bool]" || compact === "Vec<bool]";
    const timeLike = /^(timestamps?_ms|time|timestamp|ts|date)$/i.test(p.name) || /time|timestamp|date/i.test(p.name);
    const arr = sampleArray(p.name, p.rustType, manifest.name) as any;
    const vals = Array.from(arr as ArrayLike<unknown>);
    if (isI64) {
      if (timeLike) {
        inputs[p.name] = { kind: "TimeSeriesSet", series: [{ name: "s", timestamps_ms: vals, values: Array.from({ length: vals.length }, (_, i) => i + 1) }] };
        params[`${p.name}Column`] = "time";
      } else {
        inputs[p.name] = { kind: "Table", row_count: vals.length, columns: [{ name: p.name, type: "Int64", values: vals }, { name: "time", type: "Int64", values: Array.from({ length: vals.length }, (_, i) => i * 1000) }], metadata: {} };
        params[`${p.name}Column`] = p.name;
      }
    } else if (isU32 || isBool) {
      inputs[p.name] = { kind: "Table", row_count: vals.length, columns: [{ name: p.name, type: isBool ? "Boolean" : "UInt32", values: vals }], metadata: {} };
      params[`${p.name}Column`] = p.name;
    } else {
      inputs[p.name] = { kind: "TimeSeriesSet", series: [{ name: "s", timestamps_ms: Array.from({ length: vals.length }, (_, i) => BigInt(i * 1000)), values: vals }] };
      params[`${p.name}Column`] = "value";
    }
  }
  // fill scalar params
  for (const p of raw.params) {
    if (isScalarRustType(p.rustType)) {
      params[p.name] = sampleScalar(p.name, p.rustType, manifest.name);
    }
  }
  // column selector params get defaults from manifest (do not override explicit choices above)
  for (const p of manifest.params) {
    if (params[p.name] === undefined && p.default !== undefined) params[p.name] = p.default;
    if (params[p.name] === undefined && p.type === "String") params[p.name] = p.name.includes("timestamp") ? "time" : "value";
  }
  return { inputs, params };
}

function jsonSafe(value: unknown): unknown {
  return JSON.parse(JSON.stringify(value, (_k, v) => (typeof v === "bigint" ? Number(v) : v)));
}

describe("golden raw WASM node definitions (per export)", () => {
  const manifests = rawWasmManifests();

  it("generates one manifest per WASM export with stable contract fields", () => {
    expect(manifests.length).toBeGreaterThanOrEqual(88);
    const names = new Set<string>();
    for (const m of manifests) {
      expect(m.category).toBe("Advanced");
      expect(m.source.kind).toBe("RawWasm");
      if (m.source.kind === "RawWasm") expect(m.source.export).toBe(m.name);
      expect(m.name.trim()).not.toBe("");
      expect(names.has(m.name)).toBe(false);
      names.add(m.name);
      expect(m.description).toContain("Signature:");
      expect(m.raw).toBeDefined();
      expect(Array.isArray(m.raw?.params)).toBe(true);
      // Required contract: every raw node includes work budget + cancellation metadata.
      expect(m.workBudget && typeof m.workBudget === "object").toBe(true);
      expect(typeof (m.workBudget as any).kind).toBe("string");
      expect(m.cancellation && typeof m.cancellation === "object").toBe(true);
      expect(typeof (m.cancellation as any).kind).toBe("string");
      // Array args map to column selector params; scalar args map to node params.
      const rawParams = m.raw!.params;
      for (const rp of rawParams) {
        if (isArrayRustType(rp.rustType)) {
          // has an input port for wiring
          expect(m.inputs.some((i) => i.name === rp.name)).toBe(true);
          // has a column selector param
          expect(m.params.some((p) => p.name === `${rp.name}Column`)).toBe(true);
        } else {
          // scalar mapped to node param
          expect(m.params.some((p) => p.name === rp.name)).toBe(true);
        }
      }
      // outputs typed (unsupported -> JSON by mapping, but we always emit a typed port)
      for (const out of m.outputs) {
        expect(out.name).toBe("output");
        expect(typeof out.type).toBe("string");
      }
    }
  });

  it("raw node outputs are JSON-safe for preview/download", () => {
    // Every raw node must produce JSON-safe preview/download payloads.
    // This asserts the mapping contract without requiring the WASM build.
    const jsonSafe = (v: unknown) =>
      JSON.parse(
        JSON.stringify(v, (_k, val) => {
          if (typeof val === "bigint") return Number(val);
          if (val instanceof Float64Array || val instanceof BigInt64Array || val instanceof Int32Array || val instanceof Uint32Array) {
            return Array.from(val as unknown as ArrayLike<unknown>).map((x) => (typeof x === "bigint" ? Number(x) : x));
          }
          if (typeof val === "number" && !Number.isFinite(val)) return null;
          return val;
        }),
      );
    for (const m of manifests) {
      const outType = m.outputs?.[0]?.type ?? "JSON";
      // Representative result shapes: typed array, plain array, object, scalar.
      const samples: unknown[] = [
        new Float64Array([1, 2, 3]),
        [1, 2, 3],
        { kind: outType, value: 1, nested: [1n, 2n] },
        42,
        "ok",
      ];
      for (const sample of samples) {
        const mapped = rawOutput(outType, m.raw?.returnType ?? null, sample);
        // Must be JSON-serializable (JSON-safe preview/download contract).
        expect(() => jsonSafe(mapped)).not.toThrow();
        const safe = jsonSafe(mapped);
        expect(safe).toBeTypeOf("object");
      }
    }
  });
});

const wasmOptOut = process.env.TS_WASM_SKIP === "1";
const describeGolden = (hasRealWasm || !wasmOptOut) ? describe : describe.skip;

describeGolden("golden raw WASM node execution vs direct WASM (per export)", () => {
  let wasm: TimeSeriesWasm;
  const manifests = rawWasmManifests();

  beforeAll(async () => {
    if (!hasRealWasm) {
      throw new Error(
        `Real WASM build is required for golden execution tests but was not found. Searched: ${wasmCandidates.join(", ")}. ` +
        `Build with: wasm-pack build --target web --out-dir /tmp/tswasm-web --dev (or unset TS_WASM_REQUIRE to skip).`
      );
    }
    const glueUrl = pathToFileURL(wasmGluePath).href;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const glue: any = await import(/* @vite-ignore */ glueUrl);
    await glue.default({ module_or_path: readFileSync(wasmBytesPath) });
    wasm = glue as unknown as TimeSeriesWasm;
  }, 120_000);

  it("every export has a matching WASM function", () => {
    for (const m of manifests) {
      const fn = (wasm as any)[m.name];
      expect(typeof fn, `missing wasm export ${m.name}`).toBe("function");
    }
  });

  for (const m of rawWasmManifests()) {
    it(`golden: ${m.name}`, async () => {
      const exec = createLocalExecutor({ wasm });
      const { inputs, params } = buildNodeInputsAndParams(m);
      const node: GraphNode = { id: `n_${m.name}`, kind: m.name, params: params as any, position: { x: 0, y: 0 } };
      const ctx = { manifest: m, signal: new AbortController().signal, log: () => {} };

      const directArgs = buildDirectArgs(m);
      const directFn = (wasm as any)[m.name] as (...args: unknown[]) => unknown;

      let directResult: unknown;
      let directError: unknown;
      try {
        directResult = directFn.apply(wasm, directArgs);
      } catch (e) {
        directError = e;
      }

      let nodeResult: Record<string, unknown> | undefined;
      let nodeError: unknown;
      try {
        nodeResult = await exec(node, inputs, ctx);
      } catch (e) {
        nodeError = e;
      }

      if (directError) {
        // Error propagation parity: node must error with coded/structured error preserving direct error context.
        const directMsg = String((directError as any)?.message ?? directError);
        expect(nodeError, `node should error when direct WASM errors for ${m.name}: ${directMsg}`).toBeTruthy();
        const ne: any = nodeError;
        expect(ne?.name).toBe("NodeExecutionError");
        expect(typeof ne?.code).toBe("string");
        expect(String(ne.code).length).toBeGreaterThan(0);
        const nodeMsg = String(ne?.message ?? ne);
        expect(nodeMsg.includes(directMsg) || nodeMsg.includes(m.name)).toBe(true);
        expect(() => JSON.stringify({ name: ne.name, code: ne.code, message: nodeMsg })).not.toThrow();
        return;
      }

      expect(nodeError, `node errored unexpectedly for ${m.name}: ${String(nodeError)}`).toBeFalsy();
      expect(nodeResult).toBeDefined();

      // Compare to direct WASM output (normalized through rawOutput for shape parity).
      const expected = rawOutput(m.outputs[0]?.type ?? "JSON", m.raw?.returnType ?? null, directResult);
      // JSON-safe preview/download: result must be JSON-serializable.
      expect(() => JSON.stringify(nodeResult)).not.toThrow();
      expect(() => JSON.stringify(expected)).not.toThrow();

      const normNode = jsonSafe(nodeResult);
      const normExpected = jsonSafe(expected);
      expect(normNode).toEqual(normExpected);
    });
  }
});

describe("raw WASM node error propagation (per export)", () => {
  const manifests = rawWasmManifests();
  it("surfaces WASM_EXPORT_NOT_FOUND as a coded node error for every export", async () => {
    const exec = createLocalExecutor({ wasm: {} as any });
    for (const m of manifests) {
      const node: GraphNode = { id: `n_${m.name}`, kind: m.name, params: {}, position: { x: 0, y: 0 } };
      const { inputs } = buildNodeInputsAndParams(m);
      await expect(
        exec(node, inputs, { manifest: m, signal: new AbortController().signal, log: () => {} })
      ).rejects.toMatchObject({ name: "NodeExecutionError", code: "WASM_EXPORT_NOT_FOUND" });
    }
  });

  it("surfaces missing WASM module as a coded error (not crash) for every export", async () => {
    const exec = createLocalExecutor({ wasm: null });
    for (const m of manifests) {
      const node: GraphNode = { id: "n1", kind: m.name, params: {}, position: { x: 0, y: 0 } };
      const { inputs, params } = buildNodeInputsAndParams(m);
      node.params = params as any;
      const err = await exec(node, inputs, { manifest: m, signal: new AbortController().signal, log: () => {} }).then(
        () => null,
        (e) => e,
      );
      expect(err, `${m.name} should fail when wasm module is missing`).toBeTruthy();
      expect((err as any).name).toBe("NodeExecutionError");
      expect((err as any).code).toBe("WASM_EXPORT_NOT_FOUND");
      expect(String((err as any).message)).toContain("WASM module is not loaded");
    }
  });
});
