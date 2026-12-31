import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';

import {
  parseFfiNodes,
  rawWasmManifests,
  executeRawWasmNode,
  buildRawWasmRegistry,
  rawOutput,
  rawArgument,
} from '../src/nodes/raw-wasm.js';
import { getNodeManifest, getRegistry, listNodes, setRawWasmModule, getExecutor } from '../src/registry.js';
import { createEngine } from '../src/engine/engine.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const ffiPath = path.resolve(here, '../../src/ffi.rs');
const ffiSource = readFileSync(ffiPath, 'utf8');

function isArrayRustType(rustType) {
  const c = String(rustType).replace(/\s+/g, '');
  return ['&[i64]', 'Vec<i64>', '&[f64]', 'Vec<f64>', '&[u32]', 'Vec<u32>', '&[bool]', 'Vec<bool>'].includes(c);
}

function isScalarRustType(rustType) { return !isArrayRustType(rustType); }

function sampleScalar(name, rustType) {
  const c = String(rustType).replace(/\s+/g, '');
  const n = name.toLowerCase();
  switch (c) {
    case 'i64': case 'u64':
      if (n.includes('window') || n.includes('step') || n.includes('bucket') || n.includes('horizon') || n.includes('lag') || n.includes('order') || n.includes('period') || n.includes('q') || n.includes('k')) return 2n;
      if (n.includes('start')) return 0n;
      if (n.includes('end')) return 10_000n;
      if (n.includes('min') || n.includes('count') || n.includes('n') || n.includes('ddof')) return 1n;
      return 2n;
    case 'i32': case 'u32': case 'usize':
      if (n.includes('ddof')) return 0;
      if (n.includes('min') || n.includes('count')) return 1;
      if (n.includes('order') || n.includes('lag') || n.includes('window') || n.includes('horizon') || n.includes('period') || n.includes('q') || n.includes('k')) return 2;
      return 2;
    case 'f64':
      if (n.includes('alpha') || n.includes('level') || n.includes('beta') || n.includes('gamma')) return 0.3;
      if (n.includes('threshold') || n.includes('tol') || n.includes('epsilon')) return 1.0;
      if (n.includes('quantile') || n.includes('p')) return 0.5;
      return 1.0;
    case 'bool': return true;
    case '&str': case 'String':
      if (n.includes('method')) return 'linear';
      if (n.includes('agg') || n.includes('stat')) return 'mean';
      if (n.includes('strategy') || n.includes('fill')) return 'forward';
      if (n.includes('type') || n.includes('kind') || n.includes('mode') || n.includes('model')) return 'additive';
      if (n.includes('freq')) return '1s';
      return 'mean';
    case 'JsValue': return { seed: 1 };
    default: return 1;
  }
}

function sampleScalarFor(name, rustType, manifestName) {
  const n = name.toLowerCase();
  const c = String(rustType).replace(/\s+/g, '');
  const mn = String(manifestName);
  // Export-specific overrides for valid execution parity.
  if (mn === 'iso_timestamp_to_epoch_ms' && n === 'text') return '2024-01-01T00:00:00Z';
  if (mn === 'zoned_timestamp_to_epoch_ms' && n === 'text') return '2024-01-01 00:00:00';
  if (mn === 'zoned_timestamp_to_epoch_ms' && n === 'zone') return 'UTC';
  if (mn === 'epoch_ms_to_iso_timestamp' && n === 'timestamp_ms') return 0n;
  if (mn === 'epoch_ms_to_iso_timestamp' && n === 'zone') return 'UTC';
  if (mn === 'business_day_grid_series' && n === 'start_ms') return 0n;
  if (mn === 'business_day_grid_series' && n === 'end_ms') return 86400000n * 5n;
  if (mn === 'business_day_grid_series' && n === 'zone') return 'UTC';
  if ((mn === 'calendar_sine_series' || mn === 'calendar_features_series') && n === 'zone') return 'UTC';
  if (mn === 'calendar_sine_series' && n === 'period') return 'day';
  if (mn === 'calendar_features_series' && n === 'features') return 'hour,minute';
  if (mn === 'infer_frequency_series' && n === 'zone') return 'UTC';
  if (mn === 'has_regular_grid_series' && n === 'zone') return 'UTC';
  if (mn === 'align_series_onto_inferred_grid' && n === 'zone') return 'UTC';
  if (mn === 'resample_onto_inferred_grid_series' && n === 'zone') return 'UTC';
  if (mn === 'resample_onto_inferred_grid_series' && n === 'mode') return 'aggregate';
  if (mn === 'resample_onto_inferred_grid_series' && n === 'aggregation') return 'mean';
  if (mn === 'resample_onto_inferred_grid_series' && n === 'max_gap_ms') return 10_000n;
  if (mn === 'sort_series' && n === 'direction') return 'ascending';
  if (mn === 'deduplicate_series' && n === 'policy') return 'first';
  if (mn === 'merge_series' && n === 'join_mode') return 'inner';
  if (mn === 'merge_series' && n === 'missing_policy') return 'error';
  if (mn === 'align_series' && n === 'missing_policy') return 'error';
  if (mn === 'align_series_onto_inferred_grid' && n === 'missing_policy') return 'error';
  if (n === 'kind' && mn.includes('rolling_') && mn.includes('_window_')) return 'trailing_count';
  if (n === 'window' && c === '&str') return 'hann';
  if (n === 'mode' && mn.startsWith('ewma')) return 'span';
  if (n === 'parameter' && mn.startsWith('ewma')) return 2.0;
  if (n === 'adjust') return false;
  if (n === 'scaling') return 'density';
  if (n === 'fs') return 1.0;
  if (n === 'nperseg') return 4;
  if (n === 'noverlap') return 2;
  if (n === 'frequency_start') return 0.1;
  if (n === 'frequency_end') return 2.0;
  if (n === 'frequency_step') return 0.1;
  if (n === 'normalised') return false;
  if (n === 'include_peak') return true;
  if (n === 'method' && mn === 'feature_selection_series') return 'f_test';
  if (n === 'method' && mn === 'multi_series_feature_selection_series') return 'pearson';
  if (n === 'method' && mn === 'scale_matrix_series') return 'standard';
  if (n === 'method' && mn === 'forecast_backtest_series') return 'seasonal_naive';
  if (n === 'method' && mn === 'holt_winters_forecast_series') return 'additive';
  if (n === 'method' && mn === 'holt_winters_forecast_options_series') return 'additive';
  if (n === 'model' && mn === 'forecast_backtest_series') return 'seasonal_naive';
  if (n === 'model' && mn === 'unobserved_components_forecast_series') return 'local level';
  if (n === 'model' && mn === 'holt_winters_forecast_series') return 'additive';
  if (n === 'criterion') return 'AIC';
  if (n === 'transform') return 'none';
  if (n === 'scale') return 'none';
  if (n === 'detrend') return false;
  if (n === 'deseasonalise' || n === 'deseasonalize') return false;
  if (n === 'damped_trend') return false;
  if (n === 'mode' && mn === 'forecast_backtest_series') return 'expanding';
  if (n === 'threshold_mode') return 'at_least';

  if ((mn === 'augmented_dickey_fuller_series' || mn === 'zivot_andrews_test_series') && (n === 'autolag' || n === 'autolag_method')) return 'AIC';
  if (mn === 'kpss_test_series' && n === 'nlags_mode') return 'auto';
  if (mn === 'phillips_perron_series' && n === 'lags_mode') return 'auto';
  if (mn === 'seasonal_decompose_series' && n === 'zone') return 'UTC';
  if (mn === 'seasonal_decompose_series' && (n === 'period' || n === 'period_ms')) return 2;
  if (mn === 'ar_forecast_options_series' && n === 'order') return 1;
  if (mn === 'ar_forecast_options_series' && n === 'maxlags') return 1;
  if (n === 'mutual_info_mode') return 'continuous';
  if (mn === 'granger_causality_series' && n === 'max_lag') return 1;
  if (mn === 'lag_lead_features_series' && (n === 'max_lag' || n === 'max_lead')) return 1;
  if (n === 'max_lag') return 2;
  if (n === 'model_df') return 0;
  if (n === 'boxcox_lambda') return 1.0;
  if (n === 'alpha') return 0.05;
  if (mn === 'vecm_fit_series' && n === 'deterministic') return 'co';
  if (mn === 'vecm_forecast_series' && n === 'deterministic') return 'co';
  if (n === 'deterministic') return 'c';
  if (n === 'trend' && (c === '&str' || c === 'String')) return 'c';
  if (mn === 'stl_decompose_series' || mn === 'mstl_decompose_series') {
    if (n === 'period') return 2;
    if (n === 'seasonal' && c !== '&[u32]' && c !== 'Vec<u32>') return 5;
    if (n === 'trend' && c !== '&str' && c !== 'String') return 5;
    if (n === 'low_pass') return 5;
    if (n === 'inner_iter') return 1;
    if (n === 'outer_iter') return 0;
    if (n === 'iterate') return 1;
  }

  if (mn === 'impute_series' && n === 'method') return 'forward_fill';
  if ((mn === 'interpolate_series' || mn === 'upsample_series') && n === 'kind') return 'linear';
  if (mn === 'partial_autocorrelation_series' && n === 'method') return 'ywadjusted';
  if (mn === 'augmented_dickey_fuller_series' && n === 'regression') return 'c';
  if (mn === 'kpss_test_series' && n === 'regression') return 'c';
  if (mn === 'phillips_perron_series' && n === 'regression') return 'c';
  if (mn === 'zivot_andrews_test_series' && n === 'regression') return 'c';
  if (mn === 'seasonal_decompose_series' && n === 'extrapolate_trend') return '0';
  if (mn === 'upsample_series_linear' && n === 'max_gap_ms') return 100000n;
  if (mn === 'upsample_series' && n === 'max_gap_ms') return 100000n;
  if (mn === 'downsample_series' && (n === 'window_ms' || n === 'bucket_ms')) return 2000n;
  if (mn === 'downsample_series' && n === 'method') return 'mean';
  if (mn === 'downsample_series' && n === 'start_ms') return 0n;
  if (mn === 'downsample_series' && n === 'end_ms') return 6000n;
  if ((mn === 'garch_volatility_series' || mn === 'gjr_garch_volatility_series' || mn === 'egarch_volatility_series') && n === 'horizon') return 1;
  if (n === 'max_order' || n === 'maxlags') return 2;
  if (n === 'p' || n === 'q' || n === 'd' || n === 'big_p' || n === 'big_d' || n === 'big_q') return 0;
  if (n === 'ar_order' || n === 'ma_order') return 1;
  if (n === 'k_ar_diff') return 1;
  if (n === 'coint_rank') return 1;
  if (n === 'n_series') return 2;
  if (n === 'n_exog') return 0;
  if (n === 'n_features') return 2;
  if (n === 'steps' || n === 'horizon') return 2;
  if (n === 'k') return 1;
  if (n === 'target_index') return 0;
  if (n === 'seasonal_period') return 2;
  if (n === 'initial_train') return 4;
  if (n === 'step') return 1;
  if (n === 'det_order') return 0;
  if (n === 'periods') return 2;
  if (n === 'threshold') return 0.0;
  if (n === 'period' && (c === 'u32' || c === 'usize' || c === 'i32' || c === 'i64')) return 2;
  if (n === 'order' && (c === 'u32' || c === 'usize' || c === 'i32' || c === 'i64')) return 1;
  if (n === 'window' && (c === 'u32' || c === 'usize' || c === 'i32' || c === 'i64')) return 2;
  if (n === 'min_periods') return 1;
  if (n === 'horizon' && (c === 'u32' || c === 'usize' || c === 'i32' || c === 'i64')) return 2;
  if (n === 'lag' || n === 'lags') return 1;
  return sampleScalar(name, rustType);
}

function sampleArrayFor(name, rustType, manifestName) {
  const c = String(rustType).replace(/\s+/g, '');
  const n = name.toLowerCase();
  const mn = String(manifestName);
  // Matrix/structured inputs for specific exports.
  if (mn === 'feature_selection_series') {
    if (n === 'features') return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]); // 6 rows * 2 features
    if (n === 'target') return Float64Array.from([1,2,3,4,5,6]);
  }
  if (mn === 'scale_matrix_series') {
    if (n === 'fit_features') return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === 'features') return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
  }
  if (mn === 'one_hot_encode_series') {
    if (n === 'fit_values') return Float64Array.from([0,1,0,1,0,1]);
    if (n === 'values') return Float64Array.from([0,1,0,1,0,1]);
  }
  if (mn === 'multi_series_feature_selection_series') {
    if (n === 'values') return Float64Array.from([1,2,3,4,5, 2,3,4,5,6]); // 2 series * 5
  }
  if (mn === 'rfe_series') {
    if (n === 'features') return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === 'target') return Float64Array.from([1,2,3,4,5,6]);
  }
  if (mn === 'concat_series' || mn === 'merge_series' || mn === 'align_series') {
    if (n === 'timestamps_ms') return BigInt64Array.from([0n,1000n,2000n, 0n,1000n,2000n]);
    if (n === 'values') return Float64Array.from([1,2,3,4,5,6]);
    if (n === 'series_lengths') return Uint32Array.from([3,3]);
    if (n === 'grid_timestamps_ms') return BigInt64Array.from([0n,1000n,2000n]);
  }
  if (mn === 'align_series_onto_inferred_grid') {
    if (n === 'timestamps_ms') return BigInt64Array.from([0n,1000n,2000n, 0n,1000n,2000n]);
    if (n === 'values') return Float64Array.from([1,2,3,4,5,6]);
    if (n === 'series_lengths') return Uint32Array.from([3,3]);
  }
  if (mn === 'var_fit_series' || mn === 'var_select_order_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]); // 6 obs * 2 series? depends; 2 series x 6
    if (n === 'exog') return Float64Array.from([]);
  }
  if (mn === 'var_forecast_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === 'exog') return Float64Array.from([]);
    if (n === 'exog_future') return Float64Array.from([]);
  }
  if (mn === 'var_irf_fevd_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 6,5,4,3,2,1]);
    if (n === 'exog') return Float64Array.from([]);
  }
  if (mn === 'johansen_cointegration_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]); // 2 series * 6
  }
  if (mn === 'vecm_fit_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === 'exog') return Float64Array.from([]);
  }
  if (mn === 'vecm_forecast_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === 'exog') return Float64Array.from([]);
    if (n === 'exog_future') return Float64Array.from([]);
  }
  if (mn === 'varmax_fit_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === 'exog') return Float64Array.from([]);
  }
  if (mn === 'varmax_forecast_series') {
    if (n === 'endog') return Float64Array.from([1,2,3,4,5,6, 2,3,4,5,6,7]);
    if (n === 'exog') return Float64Array.from([]);
    if (n === 'exog_future') return Float64Array.from([]);
  }
  if (mn === 'arima_forecast_series') {
    if (n === 'exog') return Float64Array.from([]);
    if (n === 'future_exog') return Float64Array.from([]);
  }
  if (mn === 'ar_exog_forecast_series' || mn === 'ar_direct_forecast_series') {
    if (n === 'exog') return Float64Array.from([]);
    if (n === 'future_exog') return Float64Array.from([]);
  }
  if (mn === 'seasonal_naive_forecast_options_series' || mn === 'holt_winters_forecast_options_series') {
    if (n === 'period_candidates') return Uint32Array.from([2]);
  }
  if (mn === 'mstl_decompose_series') {
    if (n === 'periods') return Uint32Array.from([2]);
    if (n === 'seasonal') return Uint32Array.from([5]);
  }
  if (mn === 'lomb_scargle_series' && n === 'frequencies') return Float64Array.from([0.1, 0.2, 0.5, 1.0]);
  if (n === 'timestamps_ms') return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n, 5000n]);
  if (n === 'timestamps' || n === 'time' || n === 'ts') return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n, 5000n]);
  if (n === 'values' || n === 'series' || n === 'residuals' || n === 'target') return Float64Array.from([1, 2, 3, 4, 5, 6]);
  if (c === '&[i64]' || c === 'Vec<i64]') return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n, 5000n]);
  if (c === '&[f64]' || c === 'Vec<f64]') return Float64Array.from([1, 2, 3, 4, 5, 6]);
  if (c === '&[u32]' || c === 'Vec<u32]') return Uint32Array.from([1, 2, 3, 4, 5, 6]);
  if (c === '&[bool]' || c === 'Vec<bool]') return [true, false, true, false, true, false];
  return sampleArray(rustType);
}


function sampleArray(rustType) {
  const c = String(rustType).replace(/\s+/g, '');
  switch (c) {
    case '&[i64]': case 'Vec<i64>': return BigInt64Array.from([0n, 1000n, 2000n, 3000n, 4000n]);
    case '&[f64]': case 'Vec<f64>': return Float64Array.from([1, 2, 3, 4, 5]);
    case '&[u32]': case 'Vec<u32>': return Uint32Array.from([1, 2, 3, 4, 5]);
    case '&[bool]': case 'Vec<bool>': return [true, false, true, false, true];
    default: return [1, 2, 3];
  }
}

function jsonSafe(value) {
  return JSON.parse(JSON.stringify(value, (_k, v) => {
    if (typeof v === 'bigint') {
      const n = Number(v);
      return Number.isSafeInteger(n) ? n : v.toString();
    }
    if (v instanceof BigInt64Array) return Array.from(v, (x) => { const n = Number(x); return Number.isSafeInteger(n) ? n : x.toString(); });
    if (v instanceof Float64Array || v instanceof Uint32Array || v instanceof Int32Array || v instanceof Uint8Array) return Array.from(v);
    if (typeof v === 'number' && !Number.isFinite(v)) return null;
    return v;
  }));
}

function findNodeWasm() {
  const candidates = [
    process.env.TS_WASM_NODE_PKG,
    path.resolve(here, '../wasm-pkg/time_series_wasm_v3.js'),
    '/tmp/tswasm-node/time_series_wasm_v3.js',
  ].filter(Boolean);
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  return null;
}

const wasmPkgPath = findNodeWasm();
let wasm = null;
let wasmLoadError = null;
if (wasmPkgPath) {
  try {
    const require = createRequire(import.meta.url);
    wasm = require(wasmPkgPath);
  } catch (e) {
    wasmLoadError = e;
  }
} else {
  wasmLoadError = new Error('No nodejs wasm build found. Build with: wasm-pack build --target nodejs --out-dir /tmp/tswasm-node --dev');
}

const manifests = rawWasmManifests(ffiSource);
const registry = buildRawWasmRegistry(ffiSource);
const parsed = parseFfiNodes(ffiSource);

test('raw WASM generator covers every ffi export', () => {
  assert.equal(parsed.length, 91, 'should discover all 91 wasm exports from ffi.rs');
  assert.equal(manifests.length, parsed.length);
  const names = new Set();
  for (const m of manifests) {
    assert.ok(m.name, 'manifest name');
    assert.equal(names.has(m.name), false, `duplicate raw manifest ${m.name}`);
    names.add(m.name);
  }
});

for (const manifest of manifests) {
  test(`raw node manifest contract: ${manifest.name}`, () => {
    assert.equal(manifest.category, 'Advanced');
    assert.deepEqual(manifest.source, { kind: 'RawWasm', export: manifest.name });
    assert.equal(manifest.version, 1);
    assert.ok(manifest.work_budget && typeof manifest.work_budget === 'object');
    assert.equal(typeof manifest.work_budget.kind, 'string');
    assert.ok(manifest.cancellation && typeof manifest.cancellation === 'object');
    assert.equal(typeof manifest.cancellation.kind, 'string');
    assert.ok(manifest.description.includes('Signature:'), 'description includes signature');
    assert.ok(manifest.raw && Array.isArray(manifest.raw.params));

    for (const rawParam of manifest.raw.params) {
      if (isArrayRustType(rawParam.rustType)) {
        const selector = manifest.params.find((p) => p.name === `${rawParam.name}Column`);
        assert.ok(selector, `${manifest.name} missing column selector for ${rawParam.name}`);
        const input = manifest.inputs.find((p) => p.name === rawParam.name);
        assert.ok(input, `${manifest.name} missing input port for array arg ${rawParam.name}`);
        assert.equal(input.type === 'TimeSeriesSet' || input.type === 'Table', true);
      } else {
        const param = manifest.params.find((p) => p.name === rawParam.name);
        assert.ok(param, `${manifest.name} missing scalar param ${rawParam.name}`);
      }
    }

    if (manifest.raw.returnType === null || String(manifest.raw.returnType).trim() === '()') {
      assert.equal(manifest.outputs.length, 0);
    } else {
      assert.equal(manifest.outputs.length, 1);
      assert.equal(manifest.outputs[0].name, 'output');
      assert.equal(typeof manifest.outputs[0].type, 'string');
    }
  });
}

const wasmOptOut = process.env.TS_WASM_SKIP === '1';
const wasmSkipReason = wasm
  ? false
  : (wasmOptOut
      ? `WASM build not available (${wasmLoadError?.message ?? 'missing'}). Skipped because TS_WASM_SKIP=1.`
      : false);

test('real WASM module is available for golden comparison', { skip: wasmSkipReason }, () => {
  assert.equal(wasmLoadError, null, `WASM load failed: ${wasmLoadError?.message ?? wasmLoadError}`);
  assert.ok(wasm, `WASM module must be loaded for golden tests. Build with: wasm-pack build --target nodejs --out-dir /tmp/tswasm-node --dev or set TS_WASM_NODE_PKG. (${wasmLoadError?.message ?? 'missing'})`);
});

function buildGoldenCase(manifest) {
  const node = { id: 'n1', kind: manifest.name, params: {}, position: { x: 0, y: 0 } };
  const inputs = {};
  const directArgs = [];
  for (const rawParam of manifest.raw.params) {
    if (isArrayRustType(rawParam.rustType)) {
      const arr = sampleArrayFor(rawParam.name, rawParam.rustType, manifest.name);
      directArgs.push(arr);
      const compact = String(rawParam.rustType).replace(/\s+/g, '');
      const isI64 = compact === '&[i64]' || compact === 'Vec<i64]';
      const isU32 = compact === '&[u32]' || compact === 'Vec<u32]';
      const isBool = compact === '&[bool]' || compact === 'Vec<bool]';
      const timeLike = /^(timestamps?_ms|time|timestamp|ts|date)$/i.test(rawParam.name) || /time|timestamp|date/i.test(rawParam.name);
      if (isI64) {
        if (timeLike) {
          inputs[rawParam.name] = { kind: 'TimeSeriesSet', series: [{ timestamps_ms: Array.from(arr), values: Array.from({ length: arr.length }, (_, i) => i + 1) }] };
          node.params[`${rawParam.name}Column`] = 'time';
        } else {
          inputs[rawParam.name] = {
            kind: 'Table',
            row_count: arr.length,
            columns: [
              { name: rawParam.name, type: 'Int64', values: Array.from(arr) },
              { name: 'time', type: 'Int64', values: Array.from({ length: arr.length }, (_, i) => i * 1000) },
            ],
            metadata: {},
          };
          node.params[`${rawParam.name}Column`] = rawParam.name;
        }
      } else if (isU32) {
        inputs[rawParam.name] = {
          kind: 'Table',
          row_count: arr.length,
          columns: [{ name: rawParam.name, type: 'UInt32', values: Array.from(arr) }],
          metadata: {},
        };
        node.params[`${rawParam.name}Column`] = rawParam.name;
      } else if (isBool) {
        const vals = Array.from(arr);
        inputs[rawParam.name] = {
          kind: 'Table',
          row_count: vals.length,
          columns: [{ name: rawParam.name, type: 'Boolean', values: vals }],
          metadata: {},
        };
        node.params[`${rawParam.name}Column`] = rawParam.name;
      } else {
        const vals = Array.from(arr);
        inputs[rawParam.name] = { kind: 'TimeSeriesSet', series: [{ timestamps_ms: Array.from({ length: vals.length }, (_, i) => i * 1000), values: vals }] };
        node.params[`${rawParam.name}Column`] = 'value';
      }
    } else {
      const v = sampleScalarFor(rawParam.name, rawParam.rustType, manifest.name);
      directArgs.push(v);
      node.params[rawParam.name] = v;
    }
  }
  return { node, inputs, directArgs };
}

for (const manifest of manifests) {
  test(`raw node golden (direct WASM) execution: ${manifest.name}`, { skip: wasmSkipReason }, () => {
    assert.ok(wasm, `WASM module required: ${wasmLoadError?.message ?? 'missing'}. Build with: wasm-pack build --target nodejs --out-dir /tmp/tswasm-node --dev`);
    const directFn = wasm[manifest.name];
    assert.equal(typeof directFn, 'function', `missing wasm export ${manifest.name}`);

    const { node, inputs, directArgs } = buildGoldenCase(manifest);

    let directResult;
    let directError;
    try {
      directResult = directFn.apply(wasm, directArgs);
    } catch (e) {
      directError = e;
    }

    let nodeResult;
    let nodeError;
    try {
      nodeResult = executeRawWasmNode(manifest, node, inputs, wasm);
    } catch (e) {
      nodeError = e;
    }

    if (directError) {
      // Error-path parity: direct WASM domain error must propagate as a coded node error preserving message.
      const directMsg = String((directError && (directError.message ?? directError)) || directError);
      assert.ok(nodeError, `node should propagate direct WASM error for ${manifest.name}: ${directMsg}`);
      assert.equal(typeof nodeError.code, 'string', `propagated error must be coded for ${manifest.name}`);
      assert.ok(String(nodeError.message || '').includes(directMsg) || String(nodeError.message || '').includes(manifest.name),
        `propagated error message should preserve direct error context for ${manifest.name}: ${String(nodeError.message)}`);
      // Also verify the error is JSON-safe/structured enough for preview surfaces.
      assert.equal(typeof nodeError.code, 'string');
      return;
    }

    assert.ifError(nodeError);
    const outType = manifest.outputs?.[0]?.type ?? 'JSON';
    const expected = rawOutput(outType, manifest.raw.returnType, directResult);
    assert.deepEqual(jsonSafe(nodeResult), jsonSafe(expected));

    // JSON-safe preview/download contract for every successful export result.
    const json = JSON.stringify(nodeResult);
    assert.equal(typeof json, 'string');
    assert.equal(/-?Infinity|NaN/.test(json), false);
  });
}

for (const manifest of manifests) {
  test(`raw node execution reports WASM_EXPORT_NOT_FOUND: ${manifest.name}`, () => {
    assert.throws(
      () => executeRawWasmNode(manifest, { id: 'n1', kind: manifest.name, params: {} }, {}, {}),
      (err) => err && err.code === 'WASM_EXPORT_NOT_FOUND' && String(err.message).includes(manifest.name),
    );
  });
}

for (const manifest of manifests) {
  test(`raw node execution propagates wasm errors: ${manifest.name}`, () => {
    const mock = { [manifest.name]: () => { throw new Error('boom'); } };
    const node = { id: 'n1', kind: manifest.name, params: {} };
    const inputs = {};
    for (const rawParam of manifest.raw.params) {
      if (isArrayRustType(rawParam.rustType)) {
        const c = String(rawParam.rustType).replace(/\s+/g,'');
        const isI64 = c === '&[i64]' || c === 'Vec[i64]';
        const timeLike = /^(timestamps?_ms|time|timestamp|ts|date)$/i.test(rawParam.name) || /time|timestamp|date/i.test(rawParam.name);
        if (isI64 && !timeLike) {
          inputs[rawParam.name] = { kind: 'Table', row_count: 2, columns: [{ name: rawParam.name, type: 'Int64', values: [0,1000] }, { name: 'time', type: 'Int64', values: [0,1000] }], metadata: {} };
          node.params[`${rawParam.name}Column`] = rawParam.name;
        } else {
          inputs[rawParam.name] = { kind: 'TimeSeriesSet', series: [{ timestamps_ms: [0n, 1000n], values: [1, 2] }] };
          node.params[`${rawParam.name}Column`] = (isI64 && timeLike) ? 'time' : 'value';
        }
      } else {
        node.params[rawParam.name] = sampleScalarFor(rawParam.name, rawParam.rustType, manifest.name);
      }
    }
    assert.throws(
      () => executeRawWasmNode(manifest, node, inputs, mock),
      (err) => err && err.code === 'NODE_FAILED' && /boom/.test(err.message) && String(err.message).includes(manifest.name),
    );
  });
}

test('raw node registry lookup works', () => {
  const first = manifests[0];
  assert.equal(registry.get(first.name).name, first.name);
  assert.equal(registry.get('nope'), undefined);
  assert.equal(registry.list().length, manifests.length);
});

// Sanity: curated analysis nodes still present (no regression)
test('curated analysis/output nodes remain registered', () => {
  for (const name of ['analyze.stats', 'evaluate.backtest', 'transform.decompose', 'transform.anomaly', 'output.chart', 'output.download', 'meta.assert']) {
    assert.ok(getNodeManifest(name), name);
  }
});

// ---------------------------------------------------------------------------
// Registry/engine integration: raw WASM nodes must be resolvable and callable
// through the Node runtime registry, not only through the helper module.
// ---------------------------------------------------------------------------

test('raw WASM manifests are registered in the Node registry (every export)', () => {
  const reg = getRegistry();
  const listed = listNodes({ category: 'Advanced' });
  assert.equal(listed.length, manifests.length);
  for (const m of manifests) {
    const found = reg.get(m.name);
    assert.ok(found, `registry missing raw node ${m.name}`);
    assert.equal(found.source?.kind, 'RawWasm');
    assert.equal(found.work_budget?.kind, 'CrateLimits');
    assert.equal(found.cancellation?.kind, 'Unsupported');
  }
});

for (const manifest of manifests) {
  test(`raw WASM node engine/registry integration golden: ${manifest.name}`, { skip: wasmSkipReason }, async () => {
    assert.ok(wasm, `WASM module required: ${wasmLoadError?.message ?? 'missing'}. Build with: wasm-pack build --target nodejs --out-dir /tmp/tswasm-node --dev`);
    const regManifest = getNodeManifest(manifest.name);
    assert.ok(regManifest, `registry manifest missing for ${manifest.name}`);
    assert.equal(regManifest.source?.kind, 'RawWasm');

    const directFn = wasm[manifest.name];
    assert.equal(typeof directFn, 'function', `missing wasm export ${manifest.name}`);

    const { node, inputs, directArgs } = buildGoldenCase(regManifest);

    let directResult;
    let directError;
    try {
      directResult = directFn.apply(wasm, directArgs);
    } catch (e) {
      directError = e;
    }

    setRawWasmModule(wasm);
    try {
      const executor = getExecutor(manifest.name, 1);
      assert.equal(typeof executor, 'function', `registry executor missing for ${manifest.name}`);
      let nodeResult;
      let nodeError;
      try {
        nodeResult = executor({ node, inputs, params: node.params || {}, context: {} });
      } catch (e) {
        nodeError = e;
      }

      if (directError) {
        const directMsg = String((directError && (directError.message ?? directError)) || directError);
        assert.ok(nodeError, `engine/registry execution should propagate direct WASM error for ${manifest.name}: ${directMsg}`);
        assert.equal(typeof nodeError.code, 'string');
        assert.ok(String(nodeError.message || '').includes(directMsg) || String(nodeError.message || '').includes(manifest.name));
        return;
      }

      assert.ifError(nodeError);
      const outType = regManifest.outputs?.[0]?.type ?? 'JSON';
      const expected = rawOutput(outType, regManifest.raw.returnType, directResult);
      assert.deepEqual(jsonSafe(nodeResult), jsonSafe(expected));
      const json = JSON.stringify(nodeResult);
      assert.equal(typeof json, 'string');
    } finally {
      setRawWasmModule(wasm);
    }
  });
}


test('rawArgument preserves missingness for numeric arrays (no null/undefined -> 0/0n)', () => {
  const f = rawArgument('&[f64]', [1, null, undefined, 2], 'values', false, 'value', true);
  assert.ok(f instanceof Float64Array);
  assert.equal(f.length, 4);
  assert.equal(f[0], 1);
  assert.ok(Number.isNaN(f[1]), 'null should become NaN for f64');
  assert.ok(Number.isNaN(f[2]), 'undefined should become NaN for f64');
  assert.equal(f[3], 2);

  assert.throws(
    () => rawArgument('&[i64]', [1n, null, 2n], 'timestamps_ms', false, 'time', true),
    /missing/i,
    'null must not be coerced to 0n for i64 arrays',
  );
  assert.throws(
    () => rawArgument('&[i64]', [1n, undefined, 2n], 'timestamps_ms', false, 'time', true),
    /missing/i,
    'undefined must not be coerced to 0n for i64 arrays',
  );
  assert.throws(
    () => rawArgument('&[u32]', [1, null, 2], 'ids', false, 'value', true),
    /missing/i,
    'null must not be coerced to 0 for u32 arrays',
  );
});

test('rawOutput maps BigInt64Array TimeSeriesSet without duplicating timestamps/values', () => {
  const out = rawOutput('TimeSeriesSet', 'Vec<i64>', BigInt64Array.from([1000n, 2000n, 3000n]));
  assert.deepEqual(out, {
    output: {
      kind: 'TimeSeriesSet',
      series: [{ timestamps_ms: [1000, 2000, 3000], values: [0, 1, 2] }],
    },
  });
});
