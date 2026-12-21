// Typed view of the wasm-pack `--target web` package built by
// site/build.sh into `site/public/wasm/` (and copied verbatim into the
// Vite build output at `wasm/`). The signatures mirror the generated
// `time_series_wasm_v3.d.ts` exactly: i64 timestamps cross as
// BigInt64Array/bigint, f64 values as Float64Array/number[], and every
// fallible export throws a catchable `[CODE] message` string.
//
// Keep this interface in sync with src/ffi.rs: the pre-commit
// `site-wasm-coverage` hook (site/scripts/check-wasm-coverage.mjs)
// fails the commit if any export stops being called from site/src.

export type Timestamps = BigInt64Array | readonly bigint[];
export type Values = Float64Array | readonly number[];

export interface TimeSeriesWasm {
  crate_version(): string;
  placeholder_summary(
    timestampsMs: Timestamps,
    values: Values,
    options: string,
  ): string;
  placeholder_mean(values: Values): number;
  placeholder_count_in_window(
    timestampsMs: Timestamps,
    startMs: bigint,
    endMs: bigint,
  ): number;
  largest_gap_ms(timestampsMs: Timestamps): bigint;
  count_gaps_over_ms(timestampsMs: Timestamps, thresholdMs: bigint): number;
  rolling_mean_series(
    timestampsMs: Timestamps,
    values: Values,
    windowMs: bigint,
  ): Float64Array;
  downsample_series(
    timestampsMs: Timestamps,
    values: Values,
    startMs: bigint,
    endMs: bigint,
    bucketMs: bigint,
    aggregation: string,
  ): Float64Array;
  upsample_series_linear(
    timestampsMs: Timestamps,
    values: Values,
    gridStartMs: bigint,
    gridEndMs: bigint,
    gridStepMs: bigint,
    maxGapMs: bigint,
  ): Float64Array;
  descriptive_stats_series(
    timestampsMs: Timestamps,
    values: Values,
    ddof: number,
    biasCorrected: boolean,
  ): Float64Array;
  rolling_std_series(
    timestampsMs: Timestamps,
    values: Values,
    windowMs: bigint,
  ): Float64Array;
  autocorrelation_series(
    timestampsMs: Timestamps,
    values: Values,
    maxLag: number,
    adjusted: boolean,
    fft: boolean,
    alpha: number,
    bartlettConfint: boolean,
  ): Float64Array;
  partial_autocorrelation_series(
    timestampsMs: Timestamps,
    values: Values,
    maxLag: number,
    method: string,
    alpha: number,
  ): Float64Array;
  augmented_dickey_fuller_series(
    timestampsMs: Timestamps,
    values: Values,
    maxLag: number,
    regression: string,
    autolag: string,
    exog: Values,
    nExog: number,
  ): Float64Array;
  kpss_test_series(
    timestampsMs: Timestamps,
    values: Values,
    regression: string,
    nlagsMode: string,
    nlags: number,
  ): Float64Array;
  phillips_perron_series(
    timestampsMs: Timestamps,
    values: Values,
    regression: string,
    lagsMode: string,
    lags: number,
  ): Float64Array;
  zivot_andrews_test_series(
    timestampsMs: Timestamps,
    values: Values,
    maxLag: number,
    regression: string,
    autolag: string,
    trim: number,
  ): Float64Array;
  arch_lm_test_series(
    timestampsMs: Timestamps,
    values: Values,
    lags: number,
  ): Float64Array;
  garch_volatility_series(
    timestampsMs: Timestamps,
    values: Values,
    horizon: number,
  ): Float64Array;
  gjr_garch_volatility_series(
    timestampsMs: Timestamps,
    values: Values,
    horizon: number,
  ): Float64Array;
  egarch_volatility_series(
    timestampsMs: Timestamps,
    values: Values,
    horizon: number,
  ): Float64Array;
  granger_causality_series(
    timestampsMs: Timestamps,
    y: Values,
    x: Values,
    maxLag: number,
  ): Float64Array;
  var_fit_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    order: number,
  ): Float64Array;
  var_select_order_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    maxlags: number,
  ): Float64Array;
  var_forecast_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    order: number,
    steps: number,
    exogFuture: Values,
  ): Float64Array;
  var_irf_fevd_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    order: number,
    periods: number,
  ): Float64Array;
  johansen_cointegration_series(
    endog: Values,
    nSeries: number,
    kArDiff: number,
    detOrder: number,
  ): Float64Array;
  vecm_fit_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    kArDiff: number,
    cointRank: number,
    deterministic: string,
  ): Float64Array;
  vecm_forecast_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    kArDiff: number,
    cointRank: number,
    deterministic: string,
    steps: number,
    exogFuture: Values,
  ): Float64Array;
  varmax_fit_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    arOrder: number,
    maOrder: number,
    trend: string,
  ): Float64Array;
  varmax_forecast_series(
    endog: Values,
    nSeries: number,
    exog: Values,
    nExog: number,
    arOrder: number,
    maOrder: number,
    trend: string,
    steps: number,
    exogFuture: Values,
    alpha: number,
  ): Float64Array;
  seasonal_decompose_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    model: string,
    twoSided: boolean,
    extrapolateTrend: string,
    zone: string,
  ): Float64Array;
  stl_decompose_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    seasonal: number,
    trend: number,
    lowPass: number,
    robust: boolean,
    innerIter: number,
    outerIter: number,
  ): Float64Array;
  mstl_decompose_series(
    timestampsMs: Timestamps,
    values: Values,
    periods: Uint32Array | number[],
    seasonal: Uint32Array | number[],
    trend: number,
    lowPass: number,
    iterate: number,
    innerIter: number,
    outerIter: number,
  ): Float64Array;
  lag_features_series(
    timestampsMs: Timestamps,
    values: Values,
    maxLag: number,
  ): Float64Array;
  lag_lead_features_series(
    timestampsMs: Timestamps,
    values: Values,
    lags: readonly number[],
    leads: readonly number[],
  ): Float64Array;
  calendar_features_series(
    timestampsMs: Timestamps,
    features: string,
    zone: string,
  ): Float64Array;
  scale_matrix_series(
    fitFeatures: Values,
    features: Values,
    nFeatures: number,
    method: string,
  ): Float64Array;
  one_hot_encode_series(
    fitValues: Values,
    values: Values,
    nFeatures: number,
  ): Float64Array;
  rolling_features_selected_series(
    timestampsMs: Timestamps,
    values: Values,
    windowMs: bigint,
    columns: string,
  ): Float64Array;
  rolling_features_window_selected_series(
    timestampsMs: Timestamps,
    values: Values,
    kind: string,
    window: number,
    minPeriods: number,
    columns: string,
  ): Float64Array;
  welch_psd_series(
    timestampsMs: Timestamps,
    values: Values,
    fs: number,
    window: string,
    nperseg: number,
    noverlap: number,
    scaling: string,
    normalised: boolean,
  ): Float64Array;
  spectrogram_series(
    timestampsMs: Timestamps,
    values: Values,
    fs: number,
    window: string,
    nperseg: number,
    noverlap: number,
    scaling: string,
    normalised: boolean,
  ): Float64Array;
  dominant_windowed_fft_series(
    timestampsMs: Timestamps,
    values: Values,
    window: string,
    normalised: boolean,
  ): Float64Array;
  lomb_scargle_series(
    timestampsMs: Timestamps,
    values: Values,
    frequencies: Values,
    frequencyStart: number,
    frequencyEnd: number,
    frequencyStep: number,
    normalised: boolean,
    includePeak: boolean,
  ): Float64Array;
  differenced_series(
    timestampsMs: Timestamps,
    values: Values,
    lag: number,
  ): Float64Array;
  rolling_features_series(
    timestampsMs: Timestamps,
    values: Values,
    windowMs: bigint,
  ): Float64Array;
  rolling_mean_window_series(
    timestampsMs: Timestamps,
    values: Values,
    kind: string,
    window: number,
    minPeriods: number,
  ): Float64Array;
  rolling_std_window_series(
    timestampsMs: Timestamps,
    values: Values,
    kind: string,
    window: number,
    minPeriods: number,
  ): Float64Array;
  rolling_features_window_series(
    timestampsMs: Timestamps,
    values: Values,
    kind: string,
    window: number,
    minPeriods: number,
  ): Float64Array;
  ewma_series(
    timestampsMs: Timestamps,
    values: Values,
    mode: string,
    parameter: number,
    adjust: boolean,
  ): Float64Array;
  ewma_std_series(
    timestampsMs: Timestamps,
    values: Values,
    mode: string,
    parameter: number,
    adjust: boolean,
  ): Float64Array;
  dominant_fft_series(
    timestampsMs: Timestamps,
    values: Values,
  ): Float64Array;
  feature_selection_series(
    features: Values,
    target: Values,
    nFeatures: number,
    method: string,
    k?: number,
    threshold?: number,
    thresholdMode?: string,
    mutualInfoMode?: string,
  ): Float64Array;
  multi_series_feature_selection_series(
    values: Values,
    nSeries: number,
    targetIndex: number,
    method: string,
  ): Float64Array;
  rfe_series(
    features: Values,
    target: Values,
    nFeatures: number,
    k?: number,
  ): Float64Array;
  calendar_sine_series(
    timestampsMs: Timestamps,
    period: string,
    zone: string,
  ): Float64Array;
  seasonal_naive_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    horizon: number,
  ): Float64Array;
  simple_exponential_smoothing_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    horizon: number,
  ): Float64Array;
  holt_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    horizon: number,
  ): Float64Array;
  holt_winters_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    horizon: number,
    model: string,
  ): Float64Array;
  ar_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    order: number,
    horizon: number,
  ): Float64Array;
  theta_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    horizon: number,
    deseasonalize: boolean,
  ): Float64Array;
  forecast_backtest_series(
    timestampsMs: Timestamps,
    values: Values,
    model: string,
    horizon: number,
    mode: string,
    initialTrain: number,
    step: number,
    period: number,
    order: number,
  ): Float64Array;
  ets_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    horizon: number,
    criterion: string,
    alpha: number,
  ): Float64Array;
  unobserved_components_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    model: string,
    seasonalPeriod: number,
    cycle: boolean,
    arOrder: number,
    horizon: number,
    alpha: number,
  ): Float64Array;
  seasonal_naive_forecast_options_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    horizon: number,
    criterion: string,
    periodCandidates: readonly number[],
    transform: string,
    boxcoxLambda: number,
    scale: string,
    detrend: boolean,
    deseasonalise: boolean,
  ): Float64Array;
  simple_exponential_smoothing_forecast_options_series(
    timestampsMs: Timestamps,
    values: Values,
    horizon: number,
    transform: string,
    boxcoxLambda: number,
    scale: string,
    detrend: boolean,
    deseasonalise: boolean,
    seasonalPeriod: number,
  ): Float64Array;
  holt_forecast_options_series(
    timestampsMs: Timestamps,
    values: Values,
    horizon: number,
    dampedTrend: boolean,
    transform: string,
    boxcoxLambda: number,
    scale: string,
    detrend: boolean,
    deseasonalise: boolean,
    seasonalPeriod: number,
  ): Float64Array;
  holt_winters_forecast_options_series(
    timestampsMs: Timestamps,
    values: Values,
    period: number,
    horizon: number,
    model: string,
    dampedTrend: boolean,
    criterion: string,
    periodCandidates: readonly number[],
    transform: string,
    boxcoxLambda: number,
    scale: string,
    detrend: boolean,
    deseasonalise: boolean,
  ): Float64Array;
  ar_forecast_options_series(
    timestampsMs: Timestamps,
    values: Values,
    order: number,
    horizon: number,
    criterion: string,
    maxOrder: number,
    transform: string,
    boxcoxLambda: number,
    scale: string,
    detrend: boolean,
    deseasonalise: boolean,
    seasonalPeriod: number,
  ): Float64Array;
  arima_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    p: number,
    d: number,
    q: number,
    bigP: number,
    bigD: number,
    bigQ: number,
    seasonalPeriod: number,
    horizon: number,
    criterion: string,
    maxOrder: number,
    exog: Values,
    futureExog: Values,
    nExog: number,
    alpha: number,
  ): Float64Array;
  ar_exog_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    order: number,
    horizon: number,
    exog: Values,
    nExog: number,
    futureExog: Values,
    alpha: number,
  ): Float64Array;
  ar_direct_forecast_series(
    timestampsMs: Timestamps,
    values: Values,
    order: number,
    horizon: number,
    exog: Values,
    nExog: number,
    futureExog: Values,
    alpha: number,
  ): Float64Array;
  residual_diagnostics_series(
    timestampsMs: Timestamps,
    residuals: Values,
    maxLag: number,
    modelDf: number,
  ): Float64Array;
  infer_frequency_series(timestampsMs: Timestamps, zone: string): string;
  has_regular_grid_series(timestampsMs: Timestamps, zone: string): boolean;
  iso_timestamp_to_epoch_ms(text: string): bigint;
  zoned_timestamp_to_epoch_ms(text: string, zone: string): bigint;
  epoch_ms_to_iso_timestamp(timestampMs: bigint, zone: string): string;
  business_day_grid_series(
    startMs: bigint,
    endMs: bigint,
    zone: string,
  ): BigInt64Array;
  resample_onto_inferred_grid_series(
    timestampsMs: Timestamps,
    values: Values,
    zone: string,
    mode: string,
    aggregation: string,
    maxGapMs: bigint,
  ): Float64Array;
  sort_series(
    timestampsMs: Timestamps,
    values: Values,
    direction: string,
  ): Float64Array;
  deduplicate_series(
    timestampsMs: Timestamps,
    values: Values,
    policy: string,
  ): Float64Array;
  concat_series(
    timestampsMs: Timestamps,
    values: Values,
    seriesLengths: readonly number[],
  ): Float64Array;
  merge_series(
    timestampsMs: Timestamps,
    values: Values,
    seriesLengths: readonly number[],
    joinMode: string,
    missingPolicy: string,
  ): Float64Array;
  align_series(
    timestampsMs: Timestamps,
    values: Values,
    seriesLengths: readonly number[],
    gridTimestampsMs: Timestamps,
    missingPolicy: string,
  ): Float64Array;
  align_series_onto_inferred_grid(
    timestampsMs: Timestamps,
    values: Values,
    seriesLengths: readonly number[],
    zone: string,
    missingPolicy: string,
  ): Float64Array;
  impute_series(
    timestampsMs: Timestamps,
    values: Values,
    method: string,
  ): Float64Array;
  interpolate_series(
    timestampsMs: Timestamps,
    values: Values,
    kind: string,
    maxGapMs: bigint,
  ): Float64Array;
  upsample_series(
    timestampsMs: Timestamps,
    values: Values,
    gridStartMs: bigint,
    gridEndMs: bigint,
    gridStepMs: bigint,
    maxGapMs: bigint,
    kind: string,
  ): Float64Array;
}

export interface LoadedWasm {
  wasm: TimeSeriesWasm;
  wasmBytes: ArrayBuffer;
}

/**
 * Wrap an async loader so concurrent callers share one in-flight
 * load and later callers reuse a successful result — but a rejection
 * is never cached. The next call after a failure invokes the loader
 * again, which is what makes "choose/drop a file to retry the WASM
 * load" work instead of failing every later attempt forever.
 */
export function createLoadOnce<T>(load: () => Promise<T>): () => Promise<T> {
  let cached: Promise<T> | null = null;
  return () => {
    if (!cached) {
      let promise: Promise<T>;
      try {
        promise = Promise.resolve(load());
      } catch (error: unknown) {
        promise = Promise.reject(error);
      }
      promise = promise.catch((error: unknown) => {
        // Clear only our own rejection: a retry may already have
        // replaced the cache by the time a late awaiter resumes.
        if (cached === promise) {
          cached = null;
        }
        throw error;
      });
      cached = promise;
    }
    return cached;
  };
}

/**
 * Load the wasm-pack web package from explicit URLs. Shared by the page
 * (relative to document.baseURI) and the compute worker (URLs handed over
 * by the page), so both resolve assets the same sub-path-safe way.
 */
export async function loadWasmAt(
  wasmBytesUrl: string,
  glueUrl: string,
): Promise<LoadedWasm> {
  const wasmBytesResponse = await fetch(wasmBytesUrl);
  if (!wasmBytesResponse.ok) {
    throw new Error(
      `failed to load ${wasmBytesUrl}: HTTP ${wasmBytesResponse.status} ` +
        `(run site/build.sh first — it builds the WASM package into site/public/wasm)`,
    );
  }
  const wasmBytes = await wasmBytesResponse.arrayBuffer();
  const glue: { default: (args: { module_or_path: ArrayBuffer }) => Promise<unknown> } =
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    await import(/* @vite-ignore */ glueUrl);
  await glue.default({ module_or_path: wasmBytes });
  return { wasm: glue as unknown as TimeSeriesWasm, wasmBytes };
}

/**
 * Load the wasm-pack web package sitting next to the built page
 * (`./wasm/time_series_wasm_v3.js` + `./wasm/time_series_wasm_v3_bg.wasm`,
 * produced by site/build.sh). Relative paths keep the page working from a
 * GitHub Pages repository sub-path as well as a domain root. The `.wasm`
 * bytes are fetched explicitly so the page can display their measured
 * size/SHA-256, exactly like the demo/ page does.
 */
export async function loadWasm(): Promise<LoadedWasm> {
  return loadWasmAt(
    new URL("./wasm/time_series_wasm_v3_bg.wasm", document.baseURI).href,
    new URL("./wasm/time_series_wasm_v3.js", document.baseURI).href,
  );
}
