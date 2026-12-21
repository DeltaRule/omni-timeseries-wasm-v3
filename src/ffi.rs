//! The `#[wasm_bindgen]` boundary: 91 exported wrappers over flat
//! JS-friendly inputs. Every fallible wrapper maps the internal
//! `SeriesError` through `to_js_value`; no wrapper can panic.

use wasm_bindgen::prelude::*;

use crate::arima::{
    compute_ar_direct_forecast, compute_ar_exog_forecast, compute_arima_forecast,
    compute_residual_diagnostics,
};
use crate::calendar::{
    compute_business_day_grid, compute_calendar_features, compute_calendar_sine,
    compute_epoch_ms_to_iso_timestamp, compute_has_regular_grid, compute_infer_frequency,
    compute_iso_timestamp_to_epoch_ms, compute_resample_onto_inferred_grid,
    compute_zoned_timestamp_to_epoch_ms,
};
use crate::error::{to_js_value, SeriesError};
use crate::ets::compute_ets_forecast;
use crate::features::{
    compute_differenced, compute_dominant_fft, compute_dominant_windowed_fft,
    compute_feature_selection_options, compute_lag_features, compute_lag_lead_features,
    compute_lomb_scargle, compute_multi_feature_selection, compute_one_hot_encode,
    compute_recursive_feature_elimination, compute_rolling_features,
    compute_rolling_features_selected, compute_scale_matrix, compute_spectrogram,
    compute_welch_psd,
};
use crate::forecast::{
    compute_ar_forecast, compute_ar_forecast_options, compute_forecast_backtest,
    compute_holt_forecast, compute_holt_forecast_options, compute_holt_winters_forecast,
    compute_holt_winters_forecast_options, compute_seasonal_naive_forecast,
    compute_seasonal_naive_forecast_options, compute_simple_exponential_smoothing_forecast,
    compute_simple_exponential_smoothing_forecast_options, compute_theta_forecast,
};
use crate::garch::{
    compute_arch_lm, compute_egarch_volatility, compute_garch_volatility,
    compute_gjr_garch_volatility,
};
use crate::johansen::compute_johansen_cointegration;
use crate::missing::{compute_impute_series, compute_interpolate_series, compute_upsample_series};
use crate::multiseries::{
    compute_aligned_onto_inferred_grid, compute_aligned_series, compute_concatenated_series,
    compute_deduplicated_series, compute_merged_series, compute_sorted_series,
};
use crate::resampling::{
    compute_downsample, compute_gap_count_over, compute_largest_gap_ms, compute_rolling_mean,
    compute_summary, compute_upsample_linear, count_in_window,
};
use crate::rolling::{
    compute_ewma, compute_ewma_std, compute_rolling_features_window,
    compute_rolling_features_window_selected, compute_rolling_mean_window,
    compute_rolling_std_window,
};
use crate::stats::{
    compute_augmented_dickey_fuller_options, compute_autocorrelation, compute_descriptive_stats,
    compute_granger_causality, compute_kpss_test, compute_mstl_decomposition,
    compute_partial_autocorrelation, compute_phillips_perron, compute_rolling_std,
    compute_seasonal_decomposition_options, compute_stl_decomposition, compute_zivot_andrews,
    MstlOptions, StlOptions,
};
use crate::uc::compute_uc_forecast;
use crate::validation::{compute_mean, parse_summary_mode, SummaryMode};
use crate::var::{
    compute_var_fit, compute_var_forecast, compute_var_irf_fevd, compute_var_select_order,
};
use crate::varmax::{compute_varmax_fit, compute_varmax_forecast};
use crate::vecm::{compute_vecm_fit, compute_vecm_forecast};
/// Return the crate version (`CARGO_PKG_VERSION`).
///
/// Exported alongside the time-series functions to prove the
/// WebAssembly build pipeline. No Python equivalent (§3 of
/// `docs/api-reference.md`); asserted exactly by the native
/// `crate_version` test.
#[must_use]
#[wasm_bindgen]
pub fn crate_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Placeholder end-to-end summary over a flat `(timestamps, values)` series.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` (UTC epoch-ms),
/// `values: Float64Array | number[]`, and `options: string` (`""` /
/// `"summary"` for the full summary, `"mean"` for the mean only).
///
/// Returns `Err` (thrown in JS) instead of panicking/aborting for:
/// unknown options, empty or length-mismatched inputs, timestamps that
/// are not strictly increasing, and non-finite values/results.
/// Note `end_ms` in the full summary is the last observed sample
/// (inclusive), not an exclusive window bound. Python reference
/// (verification harness): `NumPy` reductions for count/min/max/mean.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or length-mismatched series, non-strictly-increasing
/// timestamps, non-finite values or an overflowing sum, or an unknown
/// `options` value. It never panics.
#[wasm_bindgen]
pub fn placeholder_summary(
    timestamps_ms: &[i64],
    values: &[f64],
    options: &str,
) -> Result<String, JsValue> {
    // Series validation before option parsing (contract order, §3).
    let summary = compute_summary(timestamps_ms, values).map_err(to_js_value)?;
    let mode = parse_summary_mode(options).map_err(to_js_value)?;
    Ok(match mode {
        SummaryMode::Summary => format!(
            "count={};start_ms={};end_ms={};mean={:.6};min={:.6};max={:.6}",
            summary.count, summary.start_ms, summary.end_ms, summary.mean, summary.min, summary.max
        ),
        SummaryMode::Mean => format!("mean={:.6}", summary.mean),
    })
}

/// Placeholder mean of an owned flat `Vec<f64>` (`Float64Array` / `number[]`
/// in JS), demonstrating the owned-input shape at the boundary.
///
/// Returns `Err` for an empty input, a non-finite value, or a sum that
/// overflows to a non-finite result. Python reference (verification
/// harness): `numpy.mean`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty input, a non-finite value, or a sum that overflows to a
/// non-finite result. It never panics.
#[allow(
    clippy::needless_pass_by_value,
    reason = "wasm-bindgen boundary signature: the owned Vec<f64> is the documented JS Float64Array input shape (README Exported API table); &[f64] would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn placeholder_mean(values: Vec<f64>) -> Result<f64, JsValue> {
    compute_mean(&values).map_err(to_js_value)
}

/// Placeholder count of timestamps in the half-open window
/// `[start_ms, end_ms)`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` and scalar
/// `start_ms`/`end_ms: bigint` UTC epoch-ms bounds. A timestamp at
/// exactly `end_ms` is excluded. Returns `Err` for an empty or
/// non-strictly-increasing axis, or when `start_ms >= end_ms`.
/// Python reference (verification harness): `NumPy` count over
/// `[start_ms, end_ms)` (exact integer comparison).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or non-strictly-increasing timestamp axis, `start_ms >=
/// end_ms`, or a count that does not fit in `u32`. It never panics.
#[wasm_bindgen]
pub fn placeholder_count_in_window(
    timestamps_ms: &[i64],
    start_ms: i64,
    end_ms: i64,
) -> Result<u32, JsValue> {
    let count = count_in_window(timestamps_ms, start_ms, end_ms).map_err(to_js_value)?;
    u32::try_from(count).map_err(|_| to_js_value(SeriesError::CountOutOfRange { count }))
}

/// Largest gap between consecutive timestamps, in UTC epoch milliseconds.
///
/// JS input: `timestamps_ms: BigInt64Array | bigint[]`. Returns `0` for
/// a single-point series (no inter-sample interval exists), errors for
/// an empty/duplicate/unsorted axis, and errors if the largest gap
/// does not fit in `i64`. Python reference: `numpy.diff` maximum
/// (exact integer comparison).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or non-strictly-increasing timestamp axis, or a gap wider than
/// `i64` can represent. It never panics.
#[wasm_bindgen]
pub fn largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, JsValue> {
    compute_largest_gap_ms(timestamps_ms).map_err(to_js_value)
}

/// Count inter-sample gaps strictly greater than `threshold_ms`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` and scalar
/// `threshold_ms: bigint` (must be >= 0). Gaps equal to the threshold
/// are not counted. A single-point series has `0` such gaps. Python
/// reference: strict-threshold count over `numpy.diff` (exact).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or non-strictly-increasing timestamp axis, a negative
/// `threshold_ms`, or a count that does not fit in `u32`. It never
/// panics.
#[wasm_bindgen]
pub fn count_gaps_over_ms(timestamps_ms: &[i64], threshold_ms: i64) -> Result<u32, JsValue> {
    let count = compute_gap_count_over(timestamps_ms, threshold_ms).map_err(to_js_value)?;
    u32::try_from(count).map_err(|_| to_js_value(SeriesError::CountOutOfRange { count }))
}

/// Trailing rolling mean aligned with the input timestamps.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`, `window_ms: bigint` (must be
/// > 0). Output `i` is the mean over `(t_i - window_ms, t_i]`; the
/// output array has the same length as the input. Errors for an
/// invalid series, a non-positive window, a window sum that
/// overflows to a non-finite result, or total window samples over
/// 16,000,000 (`TooMuchWork`, checked before any window is summed).
/// Python reference (verification
/// harness): NumPy searchsorted trailing windows (generator) and
/// pandas time-based `rolling(window=Timedelta, min_periods=1)`
/// (independent pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a non-positive window, a non-finite window sum, or
/// total window samples over 16,000,000 (`TooMuchWork`). It never
/// panics.
#[wasm_bindgen]
pub fn rolling_mean_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_mean(timestamps_ms, values, window_ms).map_err(to_js_value)
}

/// Downsample by aggregating per half-open bucket `[start, end)`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`, scalar `start_ms`/`end_ms`/
/// `bucket_ms: bigint` (`bucket_ms > 0`), and `aggregation: string`
/// (trimmed, case-sensitive, no empty default: `"mean"`, `"sum"`,
/// `"min"`, `"max"` or `"count"`). Returns one aggregate per bucket in
/// bucket order; bucket `k` covers `[start_ms + k*bucket_ms,
/// min(start_ms + (k+1)*bucket_ms, end_ms))` and is labelled by its
/// start. Errors if any bucket in range is empty — downsampling never
/// interpolates and never emits NaN or invented values. Python
/// reference: explicit per-bucket `NumPy` aggregation (generator) and
/// pandas `resample(closed="left", label="left", origin=start)`
/// restricted to `[start_ms, end_ms)` (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series or aggregation, an invalid range or non-positive
/// `bucket_ms`, an empty bucket, or too many buckets (`TooManyPoints`).
/// It never panics.
#[wasm_bindgen]
pub fn downsample_series(
    timestamps_ms: &[i64],
    values: &[f64],
    start_ms: i64,
    end_ms: i64,
    bucket_ms: i64,
    aggregation: &str,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_downsample(
        timestamps_ms,
        values,
        start_ms,
        end_ms,
        bucket_ms,
        aggregation,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

/// Upsample by explicit linear interpolation onto a half-open grid.
///
/// Calling this function is the explicit request to interpolate; no
/// other export invents samples. JS inputs: as `downsample_series`,
/// plus `grid_step_ms: bigint` (> 0) and `max_gap_ms: bigint` (>= 0).
/// Grid points are `grid_start_ms + k*grid_step_ms < grid_end_ms`.
/// Errors (with no partial output) for grid points outside the
/// observed range (no extrapolation), for a bracketing gap larger
/// than `max_gap_ms`, or for any invalid series/parameter. Python
/// reference: `numpy.interp` (generator) / `SciPy`
/// `interp1d(kind="linear")` (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series or parameter, a grid point outside the observed
/// range, a bracketing gap over `max_gap_ms`, a non-finite interpolated
/// value, or too many grid points (`TooManyPoints`). It never panics.
#[wasm_bindgen]
pub fn upsample_series_linear(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_upsample_linear(
        timestamps_ms,
        values,
        grid_start_ms,
        grid_end_ms,
        grid_step_ms,
        max_gap_ms,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

/// Impute NaN (missing) samples in place under an explicit fill
/// method — the only exports treating NaN as a missing marker;
/// every pre-existing export still errors on NaN.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` (strictly
/// increasing, as everywhere), `values: Float64Array | number[]`
/// with NaN marking missing samples (`+inf`/`-inf` still error),
/// and `method: string` (trimmed, case-sensitive, no empty
/// default: `"forward_fill"`, `"back_fill"` or `"zero_fill"`).
/// Returns one finite value per input sample, aligned with the
/// input timestamps. `forward_fill` errors on a leading missing
/// run, `back_fill` on a trailing run (`UnresolvedMissing`), both
/// error `AllMissing` when nothing is observed, and `zero_fill`
/// fills every missing sample with `0.0` (including all-missing).
/// No gap gate applies to fills (see `docs/data-contract.md`
/// §10.6). Python reference: pandas `fillna(method=...)` /
/// `fillna(0)` on the masked series, with the leading/trailing
/// NaN pandas leaves behind reported as errors here.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series (length, order/duplicates, ±inf), an unknown
/// method, an all-missing series under forward/back fill, or an
/// unresolved leading/trailing run. It never panics.
#[wasm_bindgen]
pub fn impute_series(
    timestamps_ms: &[i64],
    values: &[f64],
    method: &str,
) -> Result<Vec<f64>, JsValue> {
    compute_impute_series(timestamps_ms, values, method).map_err(to_js_value)
}

/// Interpolate NaN (missing) samples in place on the dense axis.
///
/// JS inputs: series as `impute_series` (NaN = missing), `kind:
/// string` (trimmed, case-sensitive, no empty default:
/// `"linear"`, `"nearest"`, `"previous"`, `"next"` or
/// `"cubic_spline"`), and `max_gap_ms: bigint` (>= 0). Returns one
/// finite value per input sample. Only missing runs *between*
/// observed samples fill (time-weighted linear; nearest by time
/// distance with ties to the earlier sample; previous/next steps;
/// `SciPy` `CubicSpline` default not-a-knot spline over the
/// observed samples): leading/trailing runs error
/// (`UnresolvedMissing`, never extrapolated), an all-missing
/// series errors (`AllMissing`), and a run whose bracketing
/// observed gap exceeds `max_gap_ms` errors (`GapTooLarge`, the
/// `upsample_series_linear` gate). Python reference: `SciPy`
/// `interp1d` kinds / `CubicSpline` over the observed samples
/// (pandas `interpolate` is positional, not time-weighted — the
/// documented deviation in §10.6).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an unknown kind, a negative `max_gap_ms`,
/// an all-missing series, an unresolved leading/trailing run, a
/// bracketing gap over `max_gap_ms`, or a non-finite interpolated
/// value. It never panics.
#[wasm_bindgen]
pub fn interpolate_series(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    max_gap_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_interpolate_series(timestamps_ms, values, kind, max_gap_ms).map_err(to_js_value)
}

/// Upsample onto a half-open grid in any interpolation kind,
/// treating NaN input values as missing.
///
/// JS inputs: as `interpolate_series` (kind, `max_gap_ms >= 0`),
/// plus the `upsample_series_linear` grid arguments
/// (`grid_start_ms`, `grid_end_ms`, `grid_step_ms > 0`). NaN rows
/// are dropped before interpolation, so they widen bracketing
/// gaps (and shrink the no-extrapolation range at the edges);
/// finite-only input is accepted too and, for kind `"linear"`,
/// matches `upsample_series_linear` exactly. Grid points outside
/// `[first observed, last observed]` error; exact observed points
/// return their values and are exempt from the gap gate; other
/// points refuse bracketing gaps over `max_gap_ms`. Python
/// reference: `SciPy` `interp1d` kinds / `CubicSpline` over the
/// observed samples.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, grid, `max_gap_ms` or kind, an all-missing
/// series, a grid point outside the observed range, a bracketing
/// gap over `max_gap_ms`, a non-finite value, or too many grid
/// points (`TooManyPoints`). It never panics.
#[wasm_bindgen]
pub fn upsample_series(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
    kind: &str,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_upsample_series(
        timestamps_ms,
        values,
        grid_start_ms,
        grid_end_ms,
        grid_step_ms,
        max_gap_ms,
        kind,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

/// Descriptive statistics over a validated series, under explicit
/// `SciPy` moment options.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`, `ddof: number` (`0` =
/// population standard deviation, the default-preserving value, or
/// `1` = sample standard deviation as in `numpy.std(ddof=1)`), and
/// `bias_corrected: boolean` (`false` = `SciPy`'s `bias=True`
/// defaults, `true` = `bias=False` for skew/kurtosis). Returns a
/// flat array in the documented order `[count, sum, min, max, mean,
/// std, skew, kurtosis_excess]` (kurtosis is Fisher excess, so a
/// uniform distribution gives -1.2, not 1.8, under the defaults).
/// With `bias_corrected`, `SciPy`'s small-sample gates apply:
/// skewness corrects only for `n > 2` and kurtosis only for
/// `n > 3`, keeping the biased value below them. Errors for an
/// invalid series, an overflowing sum, a `ddof` other than 0/1, a
/// single sample under `ddof=1` (`InsufficientSamples` — never a
/// NaN std), or a constant/single-point series (skewness and
/// kurtosis are undefined there; `SciPy` returns NaN, this contract
/// errors instead of emitting non-finite values).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an invalid `ddof`, an overflowing sum, too few
/// samples for `ddof=1`, or a constant or single-point series
/// (`ZeroVariance`, where skewness/kurtosis are undefined). It
/// never panics.
#[wasm_bindgen]
pub fn descriptive_stats_series(
    timestamps_ms: &[i64],
    values: &[f64],
    ddof: u32,
    bias_corrected: bool,
) -> Result<Vec<f64>, JsValue> {
    let stats = compute_descriptive_stats(timestamps_ms, values, ddof, bias_corrected)
        .map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = stats.count as f64;
    Ok(vec![
        count,
        stats.sum,
        stats.min,
        stats.max,
        stats.mean,
        stats.std,
        stats.skew,
        stats.kurtosis_excess,
    ])
}

/// Trailing rolling population standard deviation aligned with the
/// input timestamps.
///
/// JS inputs as `rolling_mean_series`. Output `i` is the population
/// (`ddof=0`) standard deviation over `(t_i - window_ms, t_i]`; a
/// window holding only its anchor yields `0.0`. (pandas' rolling
/// `std` defaults to the sample `ddof=1`, undefined for such windows —
/// a documented deviation, see `docs/data-contract.md`.) Errors for
/// an invalid series, a non-positive window, or total window samples
/// over 16,000,000 (`TooMuchWork`, checked before any window is
/// evaluated).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a non-positive window, a non-finite window
/// statistic, or total window samples over 16,000,000 (`TooMuchWork`).
/// It never panics.
#[wasm_bindgen]
pub fn rolling_std_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_std(timestamps_ms, values, window_ms).map_err(to_js_value)
}

/// Sample autocorrelation at observation lags `0..=max_lag` under
/// the explicit statsmodels `acf` options (lag 0 is `1.0`).
///
/// JS inputs: series as above plus `max_lag: number`, `adjusted:
/// boolean` (`false` = the historical `n` denominators, `true` =
/// per-lag `n - k` denominators), `fft: boolean` (`true` forces the
/// FFT autocovariance sums within the FFT cap, `false` keeps the
/// budget-driven direct/FFT selection), `alpha: number` (`0` = no
/// confidence bands, the default-preserving value; a finite
/// `0 < alpha < 1` appends 95%-style bands at level `1 - alpha`),
/// and `bartlett_confint: boolean` (statsmodels' Bartlett variance
/// formula when `true`, the white-noise `1/n` variance when
/// `false`; consulted only when `alpha > 0`). Without bands the
/// output is the ACF at lags `0..=max_lag` (length `max_lag + 1`);
/// with bands it is the flat concatenation `[acf (max_lag+1), lower
/// (max_lag+1), upper (max_lag+1)]`, bands centred on the ACF
/// values and aligned lag-for-lag. Lags count observations, not
/// milliseconds — timestamps are validated but their spacing is
/// never converted into a lag. `max_lag = 0` returns `[1.0]` (plus
/// its length-1 bands when `alpha > 0`); otherwise `max_lag` must
/// be `< n` and the series non-constant. Autocovariance work is
/// budgeted as before (direct up to 40,000,000 pair visits,
/// FFT-based above that for `n <= 1,000,000` under `fft=false`);
/// longer series over the visit budget error with `TooMuchWork`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `max_lag` outside its domain, an invalid
/// `alpha`, a constant series (`ZeroVariance`), or an over-budget
/// series too large for the FFT path (`TooMuchWork`). It never
/// panics.
#[wasm_bindgen]
pub fn autocorrelation_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    adjusted: bool,
    fft: bool,
    alpha: f64,
    bartlett_confint: bool,
) -> Result<Vec<f64>, JsValue> {
    compute_autocorrelation(
        timestamps_ms,
        values,
        max_lag,
        adjusted,
        fft,
        alpha,
        bartlett_confint,
    )
    .map_err(to_js_value)
}

/// Partial autocorrelation at observation lags `0..=max_lag` under
/// the explicit statsmodels `pacf(method=...)` options (lag 0 is
/// `1.0`).
///
/// JS inputs as `autocorrelation_series`, plus `method: string`
/// (trimmed, case-sensitive: `"ywadjusted"` — also `""`, the
/// default-preserving spelling — for Levinson-Durbin on the
/// adjusted autocovariances matching statsmodels' Yule-Walker
/// solver, `"ld"` for statsmodels' adjusted Levinson-Durbin (the
/// same values to rounding), or `"ols"` for per-lag OLS regressions
/// of `x_t` on a constant and lags `1..=k`), and `alpha: number`
/// (`0` = no bands; a finite `0 < alpha < 1` appends bands at level
/// `1 - alpha` with variance `1/n` at lags `>= 1` and a degenerate
/// `[1.0, 1.0]` lag-0 band). Without bands the output is the PACF
/// at lags `0..=max_lag` (length `max_lag + 1`); with bands it is
/// the flat concatenation `[pacf (max_lag+1), lower (max_lag+1),
/// upper (max_lag+1)]`, aligned lag-for-lag. `max_lag = 0` returns
/// `[1.0]` (plus its length-1 bands when `alpha > 0`); otherwise
/// `max_lag <= n / 2` (statsmodels' domain) and a non-constant
/// series are required, and `"ols"` additionally requires
/// `n - max_lag >= max_lag + 1` rows-vs-parameters. The
/// Levinson-Durbin recursion is budgeted (`max_lag * (max_lag - 1)`
/// visits `<= 40,000,000`) and the autocovariances follow the ACF
/// direct/FFT selection; `"ols"` fits are budgeted by total QR
/// work and design entries; over-budget calls error with
/// `TooMuchWork`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an unknown method, an invalid `alpha`, a
/// `max_lag` over `n / 2`, too few OLS rows, a constant series, a
/// singular system, or over-budget work (`TooMuchWork`). It never
/// panics.
#[wasm_bindgen]
pub fn partial_autocorrelation_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    method: &str,
    alpha: f64,
) -> Result<Vec<f64>, JsValue> {
    compute_partial_autocorrelation(timestamps_ms, values, max_lag, method, alpha)
        .map_err(to_js_value)
}

/// Augmented Dickey-Fuller unit-root test with explicit lag or
/// automatic lag selection, regression type, and optional exogenous
/// regressors (statsmodels `adfuller(..., autolag=...)` plus the
/// documented exog extension; see `docs/data-contract.md` §10.9).
///
/// JS inputs: series as above, `max_lag: number`, `regression:
/// string` (trimmed, case-sensitive: `"c"` constant — the
/// statsmodels default, `"ct"` constant+trend, `"ctt"`
/// constant+linear+quadratic trend, `"n"` none), `autolag: string`
/// (trimmed, case-sensitive: `""`/`"none"` = no search, the exact
/// `max_lag` is used — the pre-autolag behaviour; `"AIC"`/`"BIC"` =
/// smallest information criterion over lags `0..=max_lag` on the
/// common search sample; `"t-stat"` = largest lag whose last-lag
/// coefficient is significant at 5%; in an autolag mode
/// `max_lag = 0` selects statsmodels' inferred cap
/// `ceil(12 * (n/100)^(1/4))` bounded by the lag domain),
/// `exog: Float64Array | number[]` (flat row-major `n x n_exog`,
/// one row per series sample, empty when `n_exog = 0`), and
/// `n_exog: number`. Returns the flat array `[statistic, p_value,
/// critical_1pct, critical_5pct, critical_10pct, used_lag]`: the
/// sixth element is the lag actually used (the explicit `max_lag`,
/// or the autolag-selected lag after statsmodels' rerun on that
/// lag's own sample). Statsmodels 0.15 `adfuller` has no `exog`
/// parameter, so exog is an extension: the `MacKinnon` p-value and
/// critical values are the regression-only response surfaces at the
/// final sample size, unadjusted for exog/autolag (exactly as
/// statsmodels applies them after its autolag search), hence nominal
/// when exog is present. The null hypothesis is a unit root:
/// `p_value` above the chosen level means the null cannot be
/// rejected. QR work is budgeted (`TooMuchWork`, 40,000,000 units:
/// the single fit in explicit mode; all search fits plus the final
/// fit allowance in autolag mode) on top of the 1,000,000
/// design-entry cap.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an unknown regression or autolag method, a
/// malformed/non-finite exog matrix, a lag outside its domain, too
/// few observations, a constant series, a singular or perfect-fit
/// regression (including a singular search candidate), an exceeded
/// design/work budget, or a non-finite result. It never panics.
#[wasm_bindgen]
pub fn augmented_dickey_fuller_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
    autolag: &str,
    exog: &[f64],
    n_exog: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_augmented_dickey_fuller_options(
        timestamps_ms,
        values,
        max_lag,
        regression,
        autolag,
        exog,
        n_exog,
    )
    .map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "used lag is a count derived from the u32 max_lag / inferred cap, far below 2^53"
    )]
    let used_lag = result.used_lag as f64;
    Ok(vec![
        result.statistic,
        result.p_value,
        result.critical_1pct,
        result.critical_5pct,
        result.critical_10pct,
        used_lag,
    ])
}

/// KPSS stationarity test (statsmodels `kpss`): the null is level
/// or trend stationarity (the reverse null of the ADF test).
///
/// JS inputs: series as above, `regression: string` (trimmed,
/// case-sensitive: `"c"` = level stationarity about a constant,
/// `"ct"` = trend stationarity about a linear trend), `nlags_mode:
/// string` (trimmed, case-sensitive: `""`/`"auto"` = Hobijn et al.
/// data-dependent truncation lag, the statsmodels default;
/// `"legacy"` = Schwert `ceil(12 * (n/100)^(1/4))`; `"explicit"` =
/// the `nlags` argument), and `nlags: number` (the explicit
/// truncation lag, `< n`; consulted only in `"explicit"` mode).
/// Returns the flat array `[statistic, p_value, lags,
/// critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]`;
/// `lags` is the resolved truncation lag. The p-value is
/// statsmodels' piecewise-linear interpolation in the Kwiatkowski
/// et al. (1992) Table 1 critical values, clamped to `[0.01, 0.10]`
/// outside the table (statsmodels warns and returns the same
/// boundary). Autocovariance pair visits for the automatic-lag scan
/// and the long-run-variance estimator are each budgeted at
/// 40,000,000 (`TooMuchWork`).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an unknown regression or lags mode, an explicit
/// `nlags >= n`, a constant series (or an exactly affine series
/// under `"ct"`), a degenerate long-run-variance estimate,
/// over-budget pair visits, or a non-finite result. It never panics.
#[wasm_bindgen]
pub fn kpss_test_series(
    timestamps_ms: &[i64],
    values: &[f64],
    regression: &str,
    nlags_mode: &str,
    nlags: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_kpss_test(timestamps_ms, values, regression, nlags_mode, nlags)
        .map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "resolved lag is bounded by the series length, far below 2^53"
    )]
    let lags = result.lags as f64;
    Ok(vec![
        result.statistic,
        result.p_value,
        lags,
        result.critical_values[0],
        result.critical_values[1],
        result.critical_values[2],
        result.critical_values[3],
    ])
}

/// Phillips-Perron unit-root test (arch `PhillipsPerron`, default
/// `test_type="tau"`): the null is a unit root (the ADF null), with
/// the serial correlation of the test regression absorbed by a
/// Newey-West long-run-variance correction instead of lagged
/// differences.
///
/// JS inputs: series as above, `regression: string` (trimmed,
/// case-sensitive: `"c"` = constant, the arch default; `"ct"` =
/// constant and linear trend), `lags_mode: string` (trimmed,
/// case-sensitive: `""`/`"auto"` = data-dependent Andrews/Newey-West
/// bandwidth on the regression residuals, the KPSS-style
/// data-dependent default; `"legacy"` = Schwert
/// `ceil(12 * (n/100)^(1/4))`, arch's PP default; `"explicit"` = the
/// `lags` argument), and `lags: number` (the explicit Newey-West
/// truncation lag, `< n`; consulted only in `"explicit"` mode).
/// Returns the flat array `[statistic, p_value, lags,
/// critical_10pct, critical_5pct, critical_2p5pct, critical_1pct]`;
/// `lags` is the resolved truncation lag, the statistic is arch's
/// Z-tau correction, and the p-value/critical values are arch's
/// `MacKinnon` ADF-t response surfaces (the 2.5% value is the 0.025
/// crossing of the same p-value surface, since arch publishes only
/// 1/5/10% critical-value surfaces). Autocovariance pair visits for
/// the automatic-bandwidth scan and the long-run-variance estimator
/// are each budgeted at 40,000,000 (`TooMuchWork`).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an unknown regression or lags mode, an explicit
/// `lags >= n`, too few observations, a constant series (or an
/// exactly affine series under `"ct"`), a singular regression, a
/// degenerate residual/long-run-variance estimate, over-budget pair
/// visits, or a non-finite result. It never panics.
#[wasm_bindgen]
pub fn phillips_perron_series(
    timestamps_ms: &[i64],
    values: &[f64],
    regression: &str,
    lags_mode: &str,
    lags: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_phillips_perron(timestamps_ms, values, regression, lags_mode, lags)
        .map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "resolved lag is bounded by the series length, far below 2^53"
    )]
    let lags = result.lags as f64;
    Ok(vec![
        result.statistic,
        result.p_value,
        lags,
        result.critical_values[0],
        result.critical_values[1],
        result.critical_values[2],
        result.critical_values[3],
    ])
}

/// Zivot-Andrews structural-break unit-root test (statsmodels
/// `zivot_andrews`, contract §10.9): the null is a unit root with a
/// single structural break, against a stationary alternative with one
/// break in the intercept, the trend, or both.
///
/// JS inputs: series as above, `max_lag: number` (observations; reused
/// by the ADF lag-selection machinery: with `autolag` set it is the ADF
/// search cap, `0` the inferred-cap sentinel (the flat boundary has no
/// `None`; statsmodels' explicit `maxlag=0` searches only lag 0);
/// without a search it is the fixed base lag, `0` selecting
/// statsmodels' `int(12 * (n/100)^(1/4))` rule), `regression: string`
/// (trimmed, case-sensitive break surface: `"c"` intercept break, `"t"`
/// trend break, `"ct"` both), `autolag: string` (trimmed,
/// case-sensitive: `""`/`"none"` = no search; `"AIC"`/`"BIC"`/`"t-stat"`
/// = the ADF search on the constant+trend model, exactly statsmodels'
/// single up-front lag selection), and `trim: number` (finite, in
/// `[0, 1/3]`; the fraction excluded at each end, default 0.15).
/// Returns the flat array `[statistic, p_value, critical_1pct,
/// critical_5pct, critical_10pct, used_lag, break_index]`: the smallest
/// unit-root t-statistic over the candidate breaks, its interpolated
/// p-value, the 1/5/10% simulated critical values, the lag used in every
/// break regression, and the selected break index in the series
/// (statsmodels' `bpidx`). The p-value and critical values are
/// piecewise-linear interpolations of the Zivot-Andrews (1992)
/// simulated quantile tables, so the p-value is a table interpolation,
/// not an exact tail probability.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series (including non-finite values), an unknown regression
/// or autolag method, a non-finite or out-of-range `trim`, a lag outside
/// its domain, too few regression observations, no admissible break,
/// a constant series, a singular or perfect-fit regression, an exceeded
/// design/work budget, or a non-finite result. It never panics.
#[wasm_bindgen]
pub fn zivot_andrews_test_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
    autolag: &str,
    trim: f64,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_zivot_andrews(timestamps_ms, values, max_lag, regression, autolag, trim)
        .map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "lag and break index are slice-derived counts far below 2^53"
    )]
    let used_lag = result.used_lag as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "lag and break index are slice-derived counts far below 2^53"
    )]
    let break_index = result.break_index as f64;
    Ok(vec![
        result.statistic,
        result.p_value,
        result.critical_1pct,
        result.critical_5pct,
        result.critical_10pct,
        used_lag,
        break_index,
    ])
}

/// Engle's ARCH-LM test for conditional heteroskedasticity
/// (statsmodels `het_arch`, contract §10.17): the null is no ARCH
/// effects.
///
/// JS inputs: series as above and `lags: number` (the highest squared
/// lag in the auxiliary regression; `0` selects statsmodels' default
/// `min(10, n // 5)`). Returns the flat array `[lm_statistic,
/// lm_p_value, f_statistic, f_p_value, lags]`: the LM statistic is
/// `rows * R^2` from regressing the squared series on a constant and
/// its `lags` squared lags, with chi-square (`lags` degrees of freedom)
/// and auxiliary F p-values.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, `lags >= n`, too few complete rows for the
/// regression, a constant series, a collinear design, over-budget QR
/// work, or a non-finite result. It never panics.
#[wasm_bindgen]
pub fn arch_lm_test_series(
    timestamps_ms: &[i64],
    values: &[f64],
    lags: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_arch_lm(timestamps_ms, values, lags).map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "resolved lag is bounded by the series length, far below 2^53"
    )]
    let lags = result.lags as f64;
    Ok(vec![
        result.statistic,
        result.p_value,
        result.f_statistic,
        result.f_p_value,
        lags,
    ])
}

/// GARCH(1,1) volatility fit and forecast with a constant mean
/// (arch `arch_model(y, mean="Constant", vol="GARCH", p=1, q=1)`,
/// contract §10.17): Gaussian maximum likelihood over
/// `sigma2_t = omega + alpha eps_{t-1}^2 + beta sigma2_{t-1}`, with
/// `alpha + beta < 1` enforced by the optimiser's parameterisation.
///
/// JS inputs: series as above and `horizon: number` (forecast steps,
/// `>= 1`). Returns the flat array `[mu, omega, alpha, beta,
/// persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts
/// (horizon)]`, where `persistence = alpha + beta`, `sigma2` is the
/// in-sample conditional-variance path and the forecasts are the
/// `1..=horizon` step variance expectations. `AIC`/`BIC` use the four
/// fitted parameters, arch's convention. The fit is deterministic
/// multi-start Nelder-Mead via the existing bounded optimiser; parameter
/// and likelihood parity with arch is documented per-case (2% relative)
/// and variance forecasts at 5% relative (contract §10.17).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series or horizon, fewer than ten observations, a constant
/// series, over-budget fit work, a non-positive conditional variance,
/// or a failed/non-converged optimisation. It never panics.
#[wasm_bindgen]
pub fn garch_volatility_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_garch_volatility(timestamps_ms, values, horizon).map_err(to_js_value)?;
    let mut output =
        Vec::with_capacity(8 + result.conditional_variance.len() + result.forecasts.len());
    output.push(result.mu);
    output.push(result.omega);
    output.push(result.alpha);
    output.push(result.beta);
    output.push(result.persistence);
    output.push(result.log_likelihood);
    output.push(result.aic);
    output.push(result.bic);
    output.extend(result.conditional_variance);
    output.extend(result.forecasts);
    Ok(output)
}

/// GJR-GARCH(1,1) volatility fit and forecast with a constant mean
/// (arch `arch_model(y, mean="Constant", vol="GARCH", p=1, o=1, q=1)`,
/// contract §10.17): Gaussian quasi-maximum likelihood over
/// `sigma2_t = omega + (alpha + gamma I(eps_{t-1} < 0)) eps_{t-1}^2 +
/// beta sigma2_{t-1}`, with arch's effective `p = o = 1` constraints
/// (`alpha + gamma >= 0`, persistence `alpha + beta + gamma/2 < 1`)
/// enforced by the optimiser's parameterisation.
///
/// JS inputs: series as above and `horizon: number` (forecast steps,
/// `>= 1`). Returns the flat array `[mu, omega, alpha, gamma, beta,
/// persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts
/// (horizon)]`, where `persistence = alpha + beta + gamma/2`, `sigma2`
/// is the in-sample conditional-variance path and the forecasts are the
/// `1..=horizon` step variance expectations. `AIC`/`BIC` use the five
/// fitted parameters, arch's convention. The fit is deterministic
/// multi-start Nelder-Mead via the existing bounded optimiser; parameter
/// and likelihood parity with arch is documented per-case (2% relative)
/// and variance path/forecasts at 5% relative (contract §10.17).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series or horizon, fewer than ten observations, a constant
/// series, over-budget fit work, a non-positive conditional variance,
/// or a failed/non-converged optimisation. It never panics.
#[wasm_bindgen]
pub fn gjr_garch_volatility_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result =
        compute_gjr_garch_volatility(timestamps_ms, values, horizon).map_err(to_js_value)?;
    let mut output =
        Vec::with_capacity(9 + result.conditional_variance.len() + result.forecasts.len());
    output.push(result.mu);
    output.push(result.omega);
    output.push(result.alpha);
    output.push(result.gamma);
    output.push(result.beta);
    output.push(result.persistence);
    output.push(result.log_likelihood);
    output.push(result.aic);
    output.push(result.bic);
    output.extend(result.conditional_variance);
    output.extend(result.forecasts);
    Ok(output)
}

/// EGARCH(1,1) volatility fit and forecast with a constant mean
/// (arch `arch_model(y, mean="Constant", vol="EGARCH", p=1, o=1, q=1)`,
/// contract §10.17): Gaussian maximum likelihood over
/// `ln sigma2_t = omega + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1} +
/// beta ln sigma2_{t-1}` with `z_t = eps_t / sigma_t` and
/// `E|z| = sqrt(2/pi)`, with `0 <= beta < 1` (arch's stationarity
/// constraint) enforced by the optimiser's bounds; the variance is
/// `exp(ln sigma2)`, positive by construction.
///
/// JS inputs: series as above and `horizon: number` (forecast steps,
/// `>= 1`). Returns the flat array `[mu, omega, alpha, gamma, beta,
/// persistence, log_likelihood, aic, bic, sigma2 (n), variance_forecasts
/// (horizon)]`, where `persistence = beta`, `sigma2` is the in-sample
/// conditional-variance path and the forecasts are `E[sigma2_{T+h}]`
/// (the first step exact, later steps the exact normal expectation of
/// the log-variance recursion). `AIC`/`BIC` use the five fitted
/// parameters, arch's convention. The fit is deterministic multi-start
/// Nelder-Mead via the existing bounded optimiser; parameter and
/// likelihood parity with arch is documented per-case (2% relative)
/// and variance path/forecasts at 5% relative (contract §10.17).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series or horizon, fewer than ten observations, a constant
/// series, over-budget fit work, a non-positive conditional variance,
/// or a failed/non-converged optimisation. It never panics.
#[wasm_bindgen]
pub fn egarch_volatility_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_egarch_volatility(timestamps_ms, values, horizon).map_err(to_js_value)?;
    let mut output =
        Vec::with_capacity(9 + result.conditional_variance.len() + result.forecasts.len());
    output.push(result.mu);
    output.push(result.omega);
    output.push(result.alpha);
    output.push(result.gamma);
    output.push(result.beta);
    output.push(result.persistence);
    output.push(result.log_likelihood);
    output.push(result.aic);
    output.push(result.bic);
    output.extend(result.conditional_variance);
    output.extend(result.forecasts);
    Ok(output)
}

/// Classical seasonal decomposition (statsmodels
/// `seasonal_decompose`), additive or multiplicative, with the
/// centred or one-sided trend filter, optional trend extrapolation,
/// and optional period inference from the inferred frequency.
///
/// JS inputs: series as above, `period: number` (observations per
/// cycle, >= 2, at least two complete cycles required; `0` infers
/// the period from the axis frequency in `zone` — statsmodels'
/// `period=None` on a frequency-bearing index, via the §10.4
/// inference and its `freq_to_period` table), `model: string`
/// (trimmed, case-sensitive, no empty default: `"additive"` or
/// `"multiplicative"`; multiplicative requires strictly positive
/// values), `two_sided: boolean` (`true` = centred filter, the
/// default-preserving value; `false` = past-only one-sided filter),
/// `extrapolate_trend: string` (trimmed, case-sensitive: `""`/`"0"`
/// = no extrapolation, the default-preserving value; a positive
/// decimal count `k` = least-squares extrapolation from the `k + 1`
/// closest defined trend points; `"period"`/`"freq"` = from
/// `period` closest points, `"freq"` being statsmodels 0.15's
/// deprecated alias), and `zone: string` (a supported zone; always
/// validated, consulted only when `period = 0`). Returns the flat
/// concatenation `[seasonal (n), trend (m), resid (m)]` where
/// `filter_len` is `period + 1` for even periods and `period` for
/// odd ones. Without extrapolation `m = n - filter_len + 1` and
/// trend/resid start at index `filter_len / 2` (two-sided) or
/// `filter_len - 1` (one-sided) — statsmodels reports those edges
/// as NaN; this contract omits them so every returned value is
/// finite. With extrapolation `m = n` (trend/resid start at 0,
/// filled by the least-squares edge lines, and the seasonal means
/// run over the full series). The trend filter is budgeted
/// (`trend_count * filter_len` weighted visits `<= 40,000,000`,
/// `TooMuchWork` above). Reconstruction at covered indices:
/// `observed[i] = trend[i] + seasonal[i] + resid[i]` (additive) or
/// `trend[i] * seasonal[i] * resid[i]` (multiplicative).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an unknown model, zone, or `extrapolate_trend`
/// value, an irregular/unmappable inferred frequency
/// (`period = 0`), an invalid period (under two, or fewer than two
/// cycles present — including an inferred yearly period of 1), a
/// non-positive value under the multiplicative model, over-budget
/// filter work (`TooMuchWork`), a zero extrapolated trend under the
/// multiplicative model, or a non-finite component. It never panics.
#[wasm_bindgen]
pub fn seasonal_decompose_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    model: &str,
    two_sided: bool,
    extrapolate_trend: &str,
    zone: &str,
) -> Result<Vec<f64>, JsValue> {
    let decomposition = compute_seasonal_decomposition_options(
        timestamps_ms,
        values,
        period,
        model,
        two_sided,
        extrapolate_trend,
        zone,
    )
    .map_err(to_js_value)?;
    let mut output =
        Vec::with_capacity(decomposition.seasonal.len() + 2 * decomposition.trend.len());
    output.extend(&decomposition.seasonal);
    output.extend(&decomposition.trend);
    output.extend(&decomposition.resid);
    Ok(output)
}

/// STL seasonal-trend decomposition using LOESS (statsmodels `STL`),
/// with configurable seasonal/trend/low-pass windows, robust fitting,
/// and inner/outer iteration counts.
///
/// JS inputs: series as above, `period: number` (observations per
/// cycle, >= 2, at least two complete cycles required),
/// `seasonal: number` (seasonal smoother length; `0` selects the
/// statsmodels default 7, otherwise odd and >= 3),
/// `trend: number` (trend smoother length; `0` selects statsmodels'
/// default `ceil(1.5 * period / (1 - 1.5 / seasonal))` rounded up to
/// odd, otherwise odd, >= 3 and `> period`),
/// `low_pass: number` (low-pass smoother length; `0` selects the
/// smallest odd integer `> period`, otherwise odd, >= 3 and
/// `> period`), `robust: boolean` (outlier-downweighting outer loop),
/// `inner_iter: number` (`0` selects 2 when `robust`, else 5) and
/// `outer_iter: number` (`0` selects 15 when `robust`, else 0).
/// Returns the flat concatenation
/// `[seasonal (n), trend (n), resid (n)]`; unlike the classical
/// decomposition every index is defined, and
/// `observed[i] = seasonal[i] + trend[i] + resid[i]`.
///
/// LOESS degrees are fixed at statsmodels' default 1 and the jump
/// parameters at 1. The deterministic work budget
/// `(outer_iter + 1) * inner_iter * ((n + 2 * period) * (seasonal + 3) + n * (trend + low_pass))`
/// is checked before any smoothing (`TooMuchWork` above 400,000,000).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a period under 2 or fewer than two cycles, an
/// out-of-domain smoother window (`INVALID_STL_WINDOW`), over-budget
/// LOESS work (`TooMuchWork`), or a non-finite component. It never
/// panics.
#[allow(
    clippy::too_many_arguments,
    reason = "the export takes the series plus the seven STL options, mirroring statsmodels' constructor and fit arguments"
)]
#[wasm_bindgen]
pub fn stl_decompose_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    seasonal: u32,
    trend: u32,
    low_pass: u32,
    robust: bool,
    inner_iter: u32,
    outer_iter: u32,
) -> Result<Vec<f64>, JsValue> {
    let decomposition = compute_stl_decomposition(
        timestamps_ms,
        values,
        StlOptions {
            period,
            seasonal,
            trend,
            low_pass,
            robust,
            inner_iter,
            outer_iter,
        },
    )
    .map_err(to_js_value)?;
    let mut output = Vec::with_capacity(3 * decomposition.seasonal.len());
    output.extend(&decomposition.seasonal);
    output.extend(&decomposition.trend);
    output.extend(&decomposition.resid);
    Ok(output)
}

/// MSTL multiple seasonal-trend decomposition using LOESS (statsmodels
/// `MSTL`), for series with more than one seasonal period (hourly: day
/// and week; energy: day and year).
///
/// JS inputs: series as above, `periods: Uint32Array | number[]`
/// (seasonal periods in observations, each >= 2, strictly increasing and
/// unique, with `n > 2 * max(periods)`), `seasonal: Uint32Array |
/// number[]` (per-period seasonal smoother lengths: empty for the
/// statsmodels MSTL defaults `7 + 4 * (i + 1)`, or one entry per period
/// where `0` selects that default; otherwise odd and >= 3), `trend:
/// number` and `low_pass: number` (shared smoother windows; `0` selects
/// each STL fit's statsmodels default, otherwise odd, >= 3 and greater
/// than every period), `iterate: number` (`0` selects 2; statsmodels
/// forces one iteration for a single period), `inner_iter: number` (`0`
/// selects 5) and `outer_iter: number` (`0` selects 0).
///
/// Returns the flat concatenation
/// `[trend (n), seasonal_1 (n), ..., seasonal_k (n), resid (n)]` where
/// `k = periods.length` and the seasonal blocks follow the caller's
/// period order. Every component is full-length and
/// `observed[i] = trend[i] + seasonal_1[i] + ... + seasonal_k[i] +
/// resid[i]`.
///
/// The deterministic work budget is the sum over every per-period STL
/// fit of `(outer_iter + 1) * inner_iter * ((n + 2 * period) *
/// (seasonal + 3) + n * (trend + low_pass))`, checked before any
/// smoothing (`TooMuchWork` above 400,000,000).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, no periods or a period under 2, unsorted/duplicate
/// periods, `n <= 2 * max(period)`, a seasonal-window count mismatch, an
/// out-of-domain smoother window (`INVALID_STL_WINDOW`), over-budget
/// LOESS work (`TooMuchWork`), or a non-finite component. It never
/// panics.
#[allow(
    clippy::too_many_arguments,
    reason = "the export takes the series plus the MSTL period list and the shared STL options, mirroring statsmodels' MSTL constructor and fit arguments"
)]
#[wasm_bindgen]
pub fn mstl_decompose_series(
    timestamps_ms: &[i64],
    values: &[f64],
    periods: &[u32],
    seasonal: &[u32],
    trend: u32,
    low_pass: u32,
    iterate: u32,
    inner_iter: u32,
    outer_iter: u32,
) -> Result<Vec<f64>, JsValue> {
    let decomposition = compute_mstl_decomposition(
        timestamps_ms,
        values,
        MstlOptions {
            periods: periods.to_vec(),
            seasonal: seasonal.to_vec(),
            trend,
            low_pass,
            iterate,
            inner_iter,
            outer_iter,
        },
    )
    .map_err(to_js_value)?;
    let mut output =
        Vec::with_capacity(decomposition.trend.len() * (decomposition.seasonal.len() + 2));
    output.extend(&decomposition.trend);
    for component in &decomposition.seasonal {
        output.extend(component);
    }
    output.extend(&decomposition.resid);
    Ok(output)
}

/// Lag-wise bivariate Granger causality test (statsmodels
/// `grangercausalitytests` with `addconst=True`), for screening a
/// candidate leading indicator `x` before feature selection.
///
/// JS inputs: one timestamp axis `timestamps_ms` (UTC epoch-ms) shared
/// by both series, the target `y: Float64Array | number[]` (the series
/// being predicted) and the candidate cause `x: Float64Array |
/// number[]` (same length, finite), and `max_lag: number` (>= 1, with
/// `n > 3 * max_lag + 1`). For each lag `L = 1..=max_lag` the test
/// regresses `y_t` on `y_{t-1}..y_{t-L}` plus a constant (restricted)
/// and adds `x_{t-1}..x_{t-L}` (joint) over rows `t = L..n-1`, exactly
/// statsmodels' `lagmat2ds(..., trim="both")` alignment.
///
/// Returns a flat lag-major array, 9 values per lag:
/// `[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p, params_f,
/// params_f_p]` for `L = 1..=max_lag` in order. The four tests are
/// statsmodels' keys: `ssr_ftest` (F with `L` and `n - 3L - 1` degrees
/// of freedom), `ssr_chi2test` (chi-square with `L`), `lrtest`
/// (likelihood ratio, chi-square with `L`), and `params_ftest` (Wald F
/// of the zero restriction on the candidate lags, numerically the same
/// nested-restriction F). Small p-values favour `x` Granger-causing
/// `y`.
///
/// QR work `sum_L (n-L) * ((2L+1)^2 + (L+1)^2)` is budgeted at
/// 40,000,000 units (`TooMuchWork`) and the joint design at 1,000,000
/// entries (`DesignTooLarge`), both checked before any design is
/// allocated.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `y`/`x` length mismatch
/// (`GRANGER_LENGTH_MISMATCH`), a non-finite `x` value, a `max_lag`
/// outside its domain (`INVALID_GRANGER_LAG`: zero or `n <= 3*max_lag+1`),
/// a constant `y` or `x` (`ZERO_VARIANCE`), a singular design
/// (`SINGULAR_DESIGN`), a perfect fit (`ZERO_RESIDUAL_VARIANCE`), an
/// exceeded design/work budget, or a non-finite result. It never
/// panics.
#[wasm_bindgen]
pub fn granger_causality_series(
    timestamps_ms: &[i64],
    y: &[f64],
    x: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, JsValue> {
    let results = compute_granger_causality(timestamps_ms, y, x, max_lag).map_err(to_js_value)?;
    let mut output = Vec::with_capacity(9 * results.len());
    for result in &results {
        output.extend(result.flat());
    }
    Ok(output)
}

/// Past-only lag feature matrix, flattened row-major.
///
/// JS inputs: series as above plus `max_lag: number` (>= 1, `< n`).
/// Output has `(n - max_lag) * max_lag` entries: row for target index
/// `t` is `[x_{t-1}, ..., x_{t-max_lag}]` and aligns to target `x_t`.
/// Strictly past-only: no entry reads `x_t` or the future, so the
/// matrix is leak-free for predicting `x_t`; overlapping rows still
/// share samples across rows, so train/test splits must be by time,
/// never shuffled (see `docs/data-contract.md` §10.2). Lags count
/// observations. Python reference: explicit `NumPy` lag walks
/// (generator) / column-sliced shifted frames (pytest).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `max_lag` of zero or at least the observation
/// count, or a feature matrix over the entry cap (`TooManyFeatures`).
/// It never panics.
#[wasm_bindgen]
pub fn lag_features_series(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_lag_features(timestamps_ms, values, max_lag).map_err(to_js_value)
}

/// Lag/lead feature matrix with non-contiguous offsets (§10.11).
///
/// JS inputs: series as above, `lags: Uint32Array | number[]` (past
/// offsets, at least 1 each) and `leads: Uint32Array | number[]`
/// (future offsets, at least 1 each), either of which may be empty
/// but not both. Columns are the caller's lags in order, then the
/// caller's leads in order: row for target `t` is
/// `[x_{t-lag} for lag in lags] ++ [x_{t+lead} for lead in leads]`,
/// rows `t = max_lag..n-max_lead` (observation offsets). **Lead
/// columns read samples after the target and are leakage-prone by
/// construction** — they exist only in this explicit export, never
/// in the default past-only `lag_features_series` (see
/// `docs/data-contract.md` §10.11); pair lead rows only with targets
/// strictly after every referenced lead, or for reconstruction /
/// multi-horizon labelling where the future is the label side.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an empty lag+lead selection, a zero or
/// duplicated lag/lead, a selection leaving no complete row, or a
/// feature matrix over the entry cap (`TooManyFeatures`). It never
/// panics.
#[wasm_bindgen]
pub fn lag_lead_features_series(
    timestamps_ms: &[i64],
    values: &[f64],
    lags: &[u32],
    leads: &[u32],
) -> Result<Vec<f64>, JsValue> {
    compute_lag_lead_features(timestamps_ms, values, lags, leads).map_err(to_js_value)
}

/// Lagged first differences, `x_t - x_{t-lag}` for `t = lag..n-1`.
///
/// JS inputs: series as above plus `lag: number` (>= 1, `< n`).
/// Output length is `n - lag`, in target-index order. Each term uses
/// the current sample `x_t`, so differenced features align to a
/// target strictly after `t` (leakage rules in §10.2). Lags count
/// observations. Python reference: `NumPy` lag subtraction (generator)
/// / pandas `diff` (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a `lag` of zero or at least the observation count,
/// or a difference that overflows to a non-finite result. It never
/// panics.
#[wasm_bindgen]
pub fn differenced_series(
    timestamps_ms: &[i64],
    values: &[f64],
    lag: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_differenced(timestamps_ms, values, lag).map_err(to_js_value)
}

/// Rolling feature rows over the trailing `(t-window_ms, t]` window,
/// flattened row-major (one row per sample, seven columns).
///
/// JS inputs as `rolling_mean_series`. Row `i` is
/// `[mean, std, min, max, median, slope, autocorr_lag1]` over the
/// window anchored at sample `i`: population std (`ddof=0`), median
/// (mean of the two middles when even), OLS slope of value on
/// timestamp-ms (0 for one-sample/constant windows), and lag-1
/// `adjusted=False` autocorrelation of the window in observation
/// order (0 for < 2 samples or constant windows). Features use the
/// anchor sample, so they target a strictly later sample (§10.2).
/// Work budget: total window samples over all anchors must be at
/// most 16,000,000, checked before any window is evaluated.
/// Python reference: explicit `NumPy` rolling rows (generator) /
/// pandas rolling aggregates + `numpy.polyfit` slopes + per-window
/// statsmodels ACF (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a non-positive window, a non-finite window
/// statistic, or total window samples over 16,000,000 (`TooMuchWork`).
/// It never panics.
#[wasm_bindgen]
pub fn rolling_features_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_features(timestamps_ms, values, window_ms).map_err(to_js_value)
}

/// Rolling feature rows over the trailing `(t-window_ms, t]` window
/// with a caller-chosen column subset/order (§10.11).
///
/// JS inputs as `rolling_features_series`, plus `columns: string`
/// (trimmed, case-sensitive: a comma-separated list drawn from
/// `"mean"`, `"std"`, `"min"`, `"max"`, `"median"`, `"slope"`,
/// `"autocorr_lag1"` — at least one, no repeats; output columns
/// follow the caller's order). Each value is the corresponding
/// `rolling_features_series` column for the same window. Work
/// budget: total window samples over 16,000,000 is `TooMuchWork`,
/// checked before any window is evaluated.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, a non-positive window, an unknown/duplicate/
/// empty column list, a non-finite window statistic, or over-budget
/// work. It never panics.
#[wasm_bindgen]
pub fn rolling_features_selected_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
    columns: &str,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_features_selected(timestamps_ms, values, window_ms, columns)
        .map_err(to_js_value)
}

/// Count-based rolling mean over observation windows (§10.7).
///
/// JS inputs: series as `rolling_mean_series`, `kind: string`
/// (trimmed, case-sensitive: `"trailing_count"`, `"centred"`/
/// `"centered"`, or `"forward"`), `window: number` (observations,
/// >= 1) and `min_periods: number` (`1 <= min_periods <= window`).
/// Windows count observations in series order, never milliseconds
/// (irregular spacing is irrelevant), with nominal ranges
/// `[i-window+1, i]`, the pandas `center=True` range
/// `[i-window/2, i-window/2+window)`, and `[i, i+window)`
/// respectively, clipped to the series. One mean is emitted per
/// anchor whose clipped window holds at least `min_periods`
/// samples, in anchor order; anchors below that are *omitted*
/// (with `min_periods == window` only full windows emit) — never
/// NaN-padded, so reconstruct emitted anchors by applying the same
/// nominal/clip/minimum rule. The trailing-time
/// `rolling_mean_series` stays the default. Work budget: emitted
/// window samples over 16,000,000 (`TooMuchWork`, from an
/// allocation-free pre-scan checked before allocating or
/// evaluating any window).
/// Python reference: pandas `rolling(window, min_periods,
/// center=...)` means (forward is the reversed trailing rolling),
/// NaN edges dropped the same way.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an unknown kind, a `window`/`min_periods`
/// outside its domain, fewer samples than `min_periods`, a
/// non-finite window sum, or over-budget work. It never panics.
#[wasm_bindgen]
pub fn rolling_mean_window_series(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_mean_window(timestamps_ms, values, kind, window, min_periods)
        .map_err(to_js_value)
}

/// Count-based rolling population standard deviation (§10.7).
///
/// JS inputs and window/emission rules as
/// `rolling_mean_window_series`. The statistic is the population
/// (`ddof=0`) standard deviation over each emitted window — pandas
/// `rolling(...).std(ddof=1)` is *not* the default; a one-sample
/// emitted window yields `0.0`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an unknown kind, a `window`/`min_periods`
/// outside its domain, fewer samples than `min_periods`, a
/// non-finite window statistic, or over-budget work. It never
/// panics.
#[wasm_bindgen]
pub fn rolling_std_window_series(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_std_window(timestamps_ms, values, kind, window, min_periods)
        .map_err(to_js_value)
}

/// Rolling feature rows over count-based windows (§10.7).
///
/// JS inputs as `rolling_mean_window_series`. Returns flat
/// row-major `[mean, std, min, max, median, slope, autocorr_lag1]`
/// rows — one per *emitted* anchor, with the §10.2 column
/// definitions over the emitted clipped window (population std;
/// OLS slope of value on timestamp-ms; window lag-1
/// autocorrelation in observation order). The mean/std columns
/// equal `rolling_mean_window_series`/`rolling_std_window_series`
/// for the same arguments. Centred/forward rows read samples
/// after the anchor, so they leak if paired with the anchor as
/// target (§10.2). EWMA defines no finite window slice and has no
/// feature rows.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an unknown kind, a `window`/`min_periods`
/// outside its domain, too few samples, a feature matrix over the
/// entry cap, a non-finite window statistic, or over-budget work.
/// It never panics.
#[wasm_bindgen]
pub fn rolling_features_window_series(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_features_window(timestamps_ms, values, kind, window, min_periods)
        .map_err(to_js_value)
}

/// Rolling feature rows over count windows with a caller-chosen
/// column subset/order (§10.11, composing with §10.7).
///
/// JS inputs as `rolling_features_window_series`, plus `columns:
/// string` (the `rolling_features_selected_series` list; output
/// columns follow the caller's order over the emitted anchors).
/// `rolling_features_window_series` is this export with all seven
/// columns in canonical order. EWMA defines no finite window slice,
/// so there is no exponentially-weighted selected variant.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an unknown kind, a `window`/`min_periods`
/// outside its domain, an unknown/duplicate/empty column list, too
/// few samples, a feature matrix over the entry cap, a non-finite
/// window statistic, or over-budget work. It never panics.
#[wasm_bindgen]
pub fn rolling_features_window_selected_series(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
    columns: &str,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_features_window_selected(
        timestamps_ms,
        values,
        kind,
        window,
        min_periods,
        columns,
    )
    .map_err(to_js_value)
}

/// Exponentially-weighted moving average, one output per
/// observation (§10.7; pandas `ewm(...).mean()`).
///
/// JS inputs: series as above, `mode: string` (trimmed,
/// case-sensitive: `"alpha"`, `"span"`, or `"halflife"`),
/// `parameter: number` (alpha in `(0, 1]`, span `>= 1` giving
/// `alpha = 2/(span+1)`, or halflife `> 0` giving
/// `alpha = 1 - 0.5^(1/halflife)`), and `adjust: boolean`.
/// `adjust=false` is the recursion `y_0 = x_0`,
/// `y_t = (1-alpha) y_{t-1} + alpha x_t`; `adjust=true` (the
/// pandas default) is the normalised weighted average
/// `sum_j (1-alpha)^(t-j) x_j / sum_j (1-alpha)^(t-j)` over
/// `j <= t`. Observation order only; no cadence is inferred.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an unknown mode, a non-finite or
/// out-of-domain parameter (including a resolved alpha of `0`),
/// or a non-finite result. It never panics.
#[wasm_bindgen]
pub fn ewma_series(
    timestamps_ms: &[i64],
    values: &[f64],
    mode: &str,
    parameter: f64,
    adjust: bool,
) -> Result<Vec<f64>, JsValue> {
    compute_ewma(timestamps_ms, values, mode, parameter, adjust).map_err(to_js_value)
}

/// Exponentially-weighted standard deviation, one output per
/// observation (§10.7; pandas `ewm(...).std()`).
///
/// JS inputs as `ewma_series`, except the resolved alpha must be
/// strictly below `1` (at `alpha = 1` the bias correction divides
/// by zero at every step and pandas reports NaN throughout). The
/// statistic is pandas' bias-corrected weighted standard
/// deviation, `sqrt(var_pop / (1 - sum w^2))` around the EWMA mean
/// with the matching adjust weights — a sample-style estimator,
/// unlike the population (`ddof=0`) count-window standard
/// deviations. Evaluated by a one-pass incremental (West)
/// recurrence, so the bias correction stays accurate as
/// `alpha -> 1` under both adjust rules (the direct
/// `1 - sum w^2` denominator cancels there). The first output is
/// `0.0` where pandas reports NaN (one effective sample);
/// constant series yield all zeros. Work budget: the retained
/// admission ceiling `n * (n + 1)` over 16,000,000
/// (`TooMuchWork`, checked before the scaled copy or any
/// statistic runs).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, an unknown mode, a non-finite or
/// out-of-domain parameter, a resolved alpha of `1`, a non-finite
/// result, or over-budget work. It never panics.
#[wasm_bindgen]
pub fn ewma_std_series(
    timestamps_ms: &[i64],
    values: &[f64],
    mode: &str,
    parameter: f64,
    adjust: bool,
) -> Result<Vec<f64>, JsValue> {
    compute_ewma_std(timestamps_ms, values, mode, parameter, adjust).map_err(to_js_value)
}

/// Dominant FFT period/power of the centred series.
///
/// JS inputs: series as above (at least two samples, non-constant).
/// Returns `[period_samples, power, bin_index, frequency]`: the
/// largest raw periodogram power over non-DC bins `1..=floor(n/2)`
/// (ties to the smallest bin), its period `n/bin` in observations,
/// and its frequency `bin/n` cycles per observation. Periods count
/// observations; no cadence is inferred from timestamps. Above
/// 1,024 samples the DFT is a Bluestein FFT (same scaling and
/// tie-break); inputs over 1,000,000 samples error before
/// allocating. Python
/// reference: `numpy.fft.rfft` raw power (generator) / `scipy.fft.rfft`
/// (pytest recomputation).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two samples, a constant series,
/// inputs over the 1,000,000-sample cap, or a non-finite power. It
/// never panics.
#[wasm_bindgen]
pub fn dominant_fft_series(timestamps_ms: &[i64], values: &[f64]) -> Result<Vec<f64>, JsValue> {
    let dominant = compute_dominant_fft(timestamps_ms, values).map_err(to_js_value)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "bin index of an in-memory series is far below 2^53, so f64 is exact here"
    )]
    let bin = dominant.bin_index as f64;
    Ok(vec![
        dominant.period_samples,
        dominant.power,
        bin,
        dominant.frequency,
    ])
}

/// Dominant bin of the windowed periodogram, with phase and
/// normalised power (§10.11).
///
/// JS inputs: series as above (at least two samples, non-constant),
/// `window: string` (trimmed, case-sensitive: `"boxcar"`, `"hann"`,
/// `"hamming"`, `"blackman"`, `"bartlett"` or `"flattop"` — the
/// periodic `SciPy` `get_window` definitions) and `normalised:
/// boolean`. The centred series is tapered by the window and its
/// raw (unnormalised) periodogram bins `1..=floor(n/2)` searched
/// exactly as `dominant_fft_series` (ties to the smallest bin).
/// Returns `[period_samples, power, bin_index, frequency, phase,
/// normalised_power]`: `phase` is `arg(X_k)` in `(-π, π]` at the
/// dominant bin, `normalised_power` is its share of the summed
/// non-DC power, and `power` is the raw power — or the normalised
/// share when `normalised` is `true`. Periods count observations.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series with fewer than two samples, an unknown
/// window, a constant series (or zero windowed power), inputs over
/// the 1,000,000-sample cap, or a non-finite power. It never panics.
#[wasm_bindgen]
pub fn dominant_windowed_fft_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window: &str,
    normalised: bool,
) -> Result<Vec<f64>, JsValue> {
    compute_dominant_windowed_fft(timestamps_ms, values, window, normalised).map_err(to_js_value)
}

/// Lomb-Scargle periodogram for unevenly sampled series (§10.11;
/// `SciPy` `signal.lombscargle` at its default `precenter=False`,
/// `floating_mean=False` and uniform weights).
///
/// JS inputs: series as above (at least two samples, strictly
/// increasing timestamps), the frequency grid either as
/// `frequencies: Float64Array | number[]` (non-empty: every entry
/// finite and positive, at least two distinct values; the range
/// arguments are then ignored, so pass `0` for all three) or as a
/// range `frequency_start: number` / `frequency_end: number` /
/// `frequency_step: number` with empty `frequencies` (finite
/// `start > 0`, `end > start`, `step > 0`; the grid is
/// `start + k*step < end`, and must hold at least two distinct values
/// after f64 rounding), `normalised: boolean` (`SciPy`'s
/// `normalize`: raw power scaled by `n/4`, or `2/Σy²` times the
/// unnormalised power (`YY = Σy²/n`); `include_peak: boolean` (append the
/// first maximum in caller order). The epoch-ms axis maps to
/// `SciPy`'s `x` as seconds since the first sample
/// (`(t_i - t_0)/1000`), so frequencies are angular frequencies in
/// radians per second. Values are used as given (no mean is
/// subtracted; centre the series yourself when it has an offset).
/// Returns `[frequencies (m), powers (m)]`, plus
/// `[peak_frequency, peak_power]` when `include_peak` is true.
/// Point-frequency work over 40,000,000 visits is `TooMuchWork`,
/// checked before evaluating any frequency.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series (fewer than two samples, all-equal timestamps,
/// non-finite values), an invalid or too-short frequency grid, a
/// zero-power series under `normalised`, a non-finite result, or
/// over-budget work. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "wasm-bindgen boundary signature: the documented Lomb-Scargle inputs (grid or range, normalisation, peak); grouping them would change the generated JS call shape"
)]
#[wasm_bindgen]
pub fn lomb_scargle_series(
    timestamps_ms: &[i64],
    values: &[f64],
    frequencies: &[f64],
    frequency_start: f64,
    frequency_end: f64,
    frequency_step: f64,
    normalised: bool,
    include_peak: bool,
) -> Result<Vec<f64>, JsValue> {
    compute_lomb_scargle(
        timestamps_ms,
        values,
        frequencies,
        frequency_start,
        frequency_end,
        frequency_step,
        normalised,
        include_peak,
    )
    .map_err(to_js_value)
}

/// Welch power spectral density (§10.11; `SciPy` `signal.welch`).
///
/// JS inputs: series as above, `fs: number` (sampling frequency,
/// finite and positive; pass `1` for cycles per observation —
/// timestamps are validated, their spacing never converts),
/// `window: string` (the `dominant_windowed_fft_series` set),
/// `nperseg: number` (segment length, at least 2 and at most the
/// observation count), `noverlap: number` (less than `nperseg`),
/// `scaling: string` (`"density"` — `|DFT|²/(fs·Σw²)`, power per
/// unit frequency, `SciPy`'s default — or `"spectrum"` —
/// `|DFT|²/(Σw)²`; the convention is pinned in
/// `docs/data-contract.md` §10.11 and never inferred), and
/// `normalised: boolean` (divide by the summed one-sided power so
/// the bins sum to `1`). Segments are constant-detrended, windowed,
/// and averaged (`nfft = nperseg`). Returns the flat concatenation
/// `[frequencies (nperseg/2+1), psd (nperseg/2+1)]`. Direct-DFT
/// work over 40,000,000 visits is `TooMuchWork`, checked before any
/// segment runs.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, `fs`, window or scaling, a segment shape
/// outside its domain, a zero-power series under `normalised`, a
/// non-finite result, or over-budget work. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "wasm-bindgen boundary signature: the documented flat spectral options (fs/window/segment/scaling/normalised); grouping them would change the generated JS call shape"
)]
#[wasm_bindgen]
pub fn welch_psd_series(
    timestamps_ms: &[i64],
    values: &[f64],
    fs: f64,
    window: &str,
    nperseg: u32,
    noverlap: u32,
    scaling: &str,
    normalised: bool,
) -> Result<Vec<f64>, JsValue> {
    compute_welch_psd(
        timestamps_ms,
        values,
        fs,
        window,
        nperseg,
        noverlap,
        scaling,
        normalised,
    )
    .map_err(to_js_value)
}

/// Spectrogram (§10.11; `SciPy` `signal.spectrogram`).
///
/// JS inputs as `welch_psd_series` (same pinned `density` /
/// `spectrum` scaling, windows, segment rules and work budget; no
/// averaging across segments, and `normalised` normalises each
/// segment separately). Returns the flat concatenation
/// `[frequencies (bins), segment_centres (segments), sxx
/// (bins × segments)]` with `sxx` in `SciPy`'s freq-major order and
/// segment centre `(start + nperseg/2)/fs` (`SciPy`'s `t` grid).
/// Total output entries (frequencies + centres + `sxx`) over the
/// 1,000,000-entry feature cap are `TooManyFeatures`, checked
/// before allocating.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, `fs`, window or scaling, a segment shape
/// outside its domain, a zero-power segment under `normalised`, a
/// non-finite result, or over-budget work/output. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "wasm-bindgen boundary signature: the documented flat spectral options (fs/window/segment/scaling/normalised); grouping them would change the generated JS call shape"
)]
#[wasm_bindgen]
pub fn spectrogram_series(
    timestamps_ms: &[i64],
    values: &[f64],
    fs: f64,
    window: &str,
    nperseg: u32,
    noverlap: u32,
    scaling: &str,
    normalised: bool,
) -> Result<Vec<f64>, JsValue> {
    compute_spectrogram(
        timestamps_ms,
        values,
        fs,
        window,
        nperseg,
        noverlap,
        scaling,
        normalised,
    )
    .map_err(to_js_value)
}

/// Univariate feature-selection scores and ranking over a flat
/// row-major feature matrix, with optional SelectKBest-style and
/// discreteness options.
///
/// JS inputs: `features: Float64Array | number[]` with
/// `rows * n_features` entries (`n_features: number`, rows =
/// `target.length`), `target: Float64Array | number[]` (aligned
/// samples — the caller built the matrix, e.g. from
/// `lag_features_series`), and `method: string` (trimmed,
/// case-sensitive: `"pearson"`/`"spearman"` `SciPy` correlations,
/// `"f_regression"` scikit-learn F-statistics, `"mutual_info"`
/// scikit-learn MI with `n_neighbors=3`, `random_state=42`).
/// Returns `[scores (n_features), ranking (n_features, as numbers)]`:
/// scores in feature order (signed for correlations), ranking
/// best-first by descending criterion (absolute correlation, else
/// the score) with exact ties broken by the lower feature index.
///
/// Optional trailing arguments (pass `undefined`/omit for the
/// historical output):
/// - `k?: number` — `SelectKBest` top-k support. `k = 0` keeps nothing;
///   `k > n_features` keeps everything (clamped, exactly the ranking
///   prefix `ranking[..min(k, n_features)]`).
/// - `threshold?: number` (finite) — keep features whose ranking
///   criterion is `>= threshold`.
/// - `threshold_mode?: string` — `"at_least"` (default) or
///   `"at_most"` (`<= threshold`); consulted only with `threshold`.
/// - `mutual_info_mode?: string` for `"mutual_info"` only:
///   `"continuous"` (default; Kraskov), `"discrete_features"`
///   (`mutual_info_regression(discrete_features=True)`),
///   `"discrete_target"` or `"discrete"`
///   (`mutual_info_classif`, the latter with
///   `discrete_features=True`).
///
/// When `k` or `threshold` is supplied, the flat result appends a
/// support mask of `n_features` entries (`0`/`1` in feature order):
/// `scores[support == 1]` is the selected score subset and the
/// ranking entries with support form its best-first order. Threshold
/// filtering precedes the `k` prefix, so the mask is never
/// inconsistent with `ranking`. The `"mutual_info"` method is
/// budgeted at 40,000,000 pair visits (`n_features * rows^2`),
/// checked before scoring, in every MI mode.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for a
/// shape-mismatched or too-small feature matrix, non-finite entries, an
/// unknown method or MI/threshold mode, a non-finite threshold, a
/// constant column or target (`ZeroVariance`), a perfect-correlation F
/// statistic, a discrete continuous-MI column without a repeated label,
/// or mutual-information work over budget (`TooMuchWork`). It never
/// panics.
#[allow(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "the flat boundary's explicit optional selection options (k/threshold/modes) over the existing matrix/target/method; wasm-bindgen cannot take an options struct by value, and the optional JS strings cross the boundary owned"
)]
#[wasm_bindgen]
pub fn feature_selection_series(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    method: &str,
    k: Option<u32>,
    threshold: Option<f64>,
    threshold_mode: Option<String>,
    mutual_info_mode: Option<String>,
) -> Result<Vec<f64>, JsValue> {
    let selection = compute_feature_selection_options(
        features,
        target,
        n_features,
        method,
        k,
        threshold,
        threshold_mode.as_deref(),
        mutual_info_mode.as_deref(),
    )
    .map_err(to_js_value)?;
    let mut output = selection.scores;
    for index in selection.ranking {
        #[allow(
            clippy::cast_precision_loss,
            reason = "feature index of an in-memory matrix is far below 2^53, so f64 is exact here"
        )]
        let value = index as f64;
        output.push(value);
    }
    if let Some(support) = selection.support {
        for selected in support {
            output.push(if selected { 1.0 } else { 0.0 });
        }
    }
    Ok(output)
}

/// Scale a flat row-major feature matrix with parameters fitted on
/// a separate fit matrix (§10.11; scikit-learn `StandardScaler` /
/// `MinMaxScaler` defaults).
///
/// JS inputs: `fit_features: Float64Array | number[]` (the flat
/// row-major `fit_rows × n_features` matrix the scaler is fitted
/// on), `features: Float64Array | number[]` (the flat row-major
/// `rows × n_features` matrix to transform), `n_features: number`,
/// and `method: string` (trimmed, case-sensitive: `"standard"` —
/// `(x-mean)/scale` with population std, zero-variance columns
/// scaled by `1` — or `"minmax"` — `(x-min)/(max-min)` into the fit
/// range's `[0, 1]`, zero-range columns scaled by `1`, values
/// outside the fit range extrapolating linearly, never clipped).
/// Returns the transformed matrix, same shape as `features`.
/// **Fit-on-train rule:** pass the *training slice only* as
/// `fit_features` — fitting on the full matrix leaks the held-out
/// tail's mean/range into every row (see
/// `docs/data-contract.md` §10.11); the parameters are not returned,
/// so re-pass the same fit matrix to transform further slices.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an empty or shape-mismatched fit/transform matrix, non-finite
/// entries, an unknown method, a non-finite transformed value, or
/// an output over the entry cap. It never panics.
#[wasm_bindgen]
pub fn scale_matrix_series(
    fit_features: &[f64],
    features: &[f64],
    n_features: u32,
    method: &str,
) -> Result<Vec<f64>, JsValue> {
    compute_scale_matrix(fit_features, features, n_features, method).map_err(to_js_value)
}

/// One-hot encode a flat row-major matrix against a separate fit
/// matrix's categories (§10.11; scikit-learn `OneHotEncoder`,
/// `handle_unknown="error"`, dense).
///
/// JS inputs: `fit_values` / `values` as the two row-major
/// `× n_features` matrices of `scale_matrix_series`. Per column the
/// categories are the fit column's distinct values ascending
/// (`-0.0`/`0.0` are the single zero category, as in scikit-learn);
/// the output is flat row-major `rows × Σcategories` with one `1`
/// per input column and `0` elsewhere. A value absent from its column's
/// fit categories is an `UNKNOWN_CATEGORY` error — never an
/// all-zero row — so fit on the training slice only when the
/// encoding feeds a train/test split.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an empty or shape-mismatched fit/transform matrix, non-finite
/// entries, an unseen category, or an output over the entry cap.
/// It never panics.
#[wasm_bindgen]
pub fn one_hot_encode_series(
    fit_values: &[f64],
    values: &[f64],
    n_features: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_one_hot_encode(fit_values, values, n_features).map_err(to_js_value)
}

/// Multi-entry feature-selection scores and ranking over a flat
/// row-major multi-series matrix, against one chosen entry.
///
/// JS inputs: `values: Float64Array | number[]` with
/// `rows * n_series` entries (one row per aligned sample, as a
/// multi-column CSV cleans to), `n_series: number` (>= 2),
/// `target_index: number` (the main entry to correlate against,
/// `0 <= target_index < n_series`), and `method: string` (the
/// `feature_selection_series` set). Every other entry is a
/// candidate feature — extra columns of the same CSV and/or
/// `calendar_sine_series` columns appended to the matrix, so date
/// relevance ranks in the same table. Returns
/// `[scores (n_series - 1), ranking (n_series - 1, as numbers)]`:
/// scores in candidate order (ascending column index, target
/// skipped; signed for correlations), ranking best-first by the
/// same criterion as `feature_selection_series`, encoded as
/// *original series column indices* (never the target). The
/// `"mutual_info"` method is budgeted at 40,000,000 pair visits
/// (`(n_series - 1) * rows^2`), checked before scoring.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// fewer than two series, an empty or shape-mismatched matrix,
/// non-finite entries, an out-of-range target index, an unknown
/// method, too few rows, a constant candidate or target
/// (`ZeroVariance`), a perfect-correlation F statistic, or
/// mutual-information work over budget (`TooMuchWork`). It never
/// panics.
#[wasm_bindgen]
pub fn multi_series_feature_selection_series(
    values: &[f64],
    n_series: u32,
    target_index: u32,
    method: &str,
) -> Result<Vec<f64>, JsValue> {
    let selection = compute_multi_feature_selection(values, n_series, target_index, method)
        .map_err(to_js_value)?;
    let mut output = selection.scores;
    for index in selection.ranking {
        #[allow(
            clippy::cast_precision_loss,
            reason = "series index of an in-memory matrix is far below 2^53, so f64 is exact here"
        )]
        let value = index as f64;
        output.push(value);
    }
    Ok(output)
}

/// Recursive feature elimination (RFE) with an OLS base estimator,
/// matching scikit-learn's `RFE(estimator=LinearRegression(),
/// step=1)`.
///
/// JS inputs: `features: Float64Array | number[]` with
/// `rows * n_features` entries (flat row-major, `rows =
/// target.length`), `target: Float64Array | number[]` (the aligned
/// response), `n_features: number`, and `k?: number` (the requested
/// feature count, optional).
///
/// Each iteration fits least squares of the target on an intercept
/// plus the remaining features and eliminates one feature: the
/// smallest absolute fitted coefficient (raw OLS `coef_` magnitude;
/// `LinearRegression` does not standardise). Exact ties eliminate the
/// lower feature index. Elimination repeats until `k` features remain
/// (`k` is clamped to `0..=n_features`: `0` eliminates everything,
/// `>= n_features` keeps everything). Without `k` it runs to one
/// feature.
///
/// Returns `[ranking (n_features, as numbers)]`, scikit-learn's
/// `ranking_` in feature order (`1` = kept, larger = eliminated
/// earlier; without `k`, the complete order for
/// `n_features_to_select = 1`: `n_features` = first eliminated, ...,
/// `2` = last eliminated, `1` = survivor). When `k` is supplied the
/// flat result appends the `0/1` support mask (`n_features`, feature
/// order, `1` exactly for `ranking == 1`), i.e. `[ranking, support]`
/// exactly scikit-learn's `ranking_`/`support_` for that count.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for a
/// zero-feature or shape-mismatched matrix, an empty target,
/// non-finite entries, fewer rows than the intercept-plus-features
/// design needs (`rows <= n_features`), a constant column or target
/// (`ZeroVariance`), a singular design, an over-cap matrix, or QR
/// work over budget (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn rfe_series(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    k: Option<u32>,
) -> Result<Vec<f64>, JsValue> {
    let elimination = compute_recursive_feature_elimination(features, target, n_features, k)
        .map_err(to_js_value)?;
    let mut output = Vec::with_capacity(
        elimination.ranking.len() + elimination.support.as_ref().map_or(0, Vec::len),
    );
    for rank in elimination.ranking {
        #[allow(
            clippy::cast_precision_loss,
            reason = "rank of an in-memory feature set is far below 2^53, so f64 is exact here"
        )]
        let value = rank as f64;
        output.push(value);
    }
    if let Some(support) = elimination.support {
        for selected in support {
            output.push(if selected { 1.0 } else { 0.0 });
        }
    }
    Ok(output)
}

/// Seasonal-naive point forecasts plus training metrics.
///
/// JS inputs: series as above, `period: number` (observations per
/// seasonal cycle, at least 1 and less than the observation count)
/// and `horizon: number` (forecast steps, at least 1). Returns the
/// flat array `[forecasts (horizon), mae, rmse, mape]`: step `h`
/// repeats `y_{n-period+((h-1) mod period)}`, and the metrics are
/// over the fitted window `t = period..n-1` against `y_{t-period}`
/// (MAPE in percent; a zero actual in the window is an error).
/// Periods/horizons count observations/steps, never milliseconds;
/// fit the model on the training slice only (see
/// `docs/data-contract.md` §10.3 for the leakage rules). Python
/// reference: explicit last-cycle repeat / shifted series in the
/// verification harness (exact formula, global tolerance).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a period of zero or at least the observation count,
/// a zero or over-cap horizon, or a zero actual in the metric window
/// (MAPE undefined). It never panics.
#[wasm_bindgen]
pub fn seasonal_naive_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_seasonal_naive_forecast(timestamps_ms, values, period, horizon)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Simple exponential smoothing point forecasts plus training
/// metrics, with the smoothing level optimised for training SSE.
///
/// JS inputs: series as above (at least 2 observations) and
/// `horizon: number`. Returns `[forecasts (horizon), mae, rmse,
/// mape]`: the forecast is the final smoothed level at every step,
/// and the metrics cover `t = 1..n-1` (see `seasonal_naive_forecast_series`
/// for the flat layout and leakage rules; §10.3 documents the
/// optimisation/initialisation differences from statsmodels).
/// Fit-work budget: at most 26,666 observations (3 starts × 500
/// evaluations × n <= 40,000,000), checked before optimising.
/// Python reference: statsmodels
/// `ExponentialSmoothing(initialization_method="heuristic").fit(optimized=True)`,
/// compared at per-case 6% (forecasts) / 15% (metrics) relative tolerances.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two observations, a zero or over-cap
/// horizon, a zero actual in the metric window, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn simple_exponential_smoothing_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_simple_exponential_smoothing_forecast(timestamps_ms, values, horizon)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Holt linear-trend point forecasts plus training metrics, with
/// the level/trend smoothing parameters optimised for training SSE.
///
/// JS inputs: series as above (at least 2 observations) and
/// `horizon: number`. Returns `[forecasts (horizon), mae, rmse,
/// mape]`: step `h` is `level + h * trend` (undamped), and the
/// metrics cover `t = 1..n-1` (§10.3 documents the initialisation
/// and optimisation differences from statsmodels). Fit-work budget:
/// at most 10,000 observations (4 starts × 1,000 evaluations × n <=
/// 40,000,000), checked before optimising. Python reference:
/// statsmodels `ExponentialSmoothing` with heuristic initialisation
/// (per-case 6% / 15% relative tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two observations, a zero or over-cap
/// horizon, a zero actual in the metric window, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn holt_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_holt_forecast(timestamps_ms, values, horizon).map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Holt-Winters point forecasts plus training metrics (additive
/// trend; additive or multiplicative seasonal), with level/trend/
/// seasonal smoothing parameters optimised for training SSE.
///
/// JS inputs: series as above, `period: number` (observations per
/// cycle, at least 2, at least two full cycles required), `horizon:
/// number`, and `model: string` (trimmed, case-sensitive:
/// `"additive"` or `"multiplicative"`; multiplicative requires
/// strictly positive values). Returns `[forecasts (horizon), mae,
/// rmse, mape]` with metrics over all training observations
/// (`t = 0..n-1`; §10.3 documents the differences from statsmodels).
/// Fit-work budget: at most 5,000 observations (4 starts × 2,000
/// evaluations × n <= 40,000,000), checked before optimising.
/// Python reference: statsmodels `ExponentialSmoothing` with
/// heuristic initialisation (per-case 6% / 15% relative tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an invalid period, a zero or over-cap horizon, an
/// unknown model, non-positive values under the multiplicative model, a
/// zero actual in the metric window, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn holt_winters_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    model: &str,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_holt_winters_forecast(timestamps_ms, values, period, horizon, model)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Autoregressive AR(p) point forecasts plus training metrics by
/// conditional OLS (`order` selectable), forecast recursively.
///
/// JS inputs: series as above, `order: number` (AR lag order
/// `p >= 1`; more regression observations than the `p + 1`
/// parameters are required) and `horizon: number`. Returns
/// `[forecasts (horizon), mae, rmse, mape]` with metrics over the
/// regression window `t = p..n-1` (§10.3 documents how conditional
/// OLS differs from statsmodels ARIMA(p, 0, 0) maximum likelihood).
/// Total work (`observations * parameters^2` QR units plus
/// `(observations + horizon) * p` prediction visits) is budgeted at
/// 40,000,000 (`TooMuchWork`) on top of the design-entry and
/// forecast-point caps. Python reference: `NumPy` `lstsq` conditional OLS (generator) /
/// statsmodels `AutoReg(trend="c")` (pytest recomputation), at a
/// per-case 1e-6 pure relative tolerance.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an order of zero, too few regression observations, a
/// singular design, a zero or over-cap horizon, a zero actual in the
/// metric window, or design/work over budget. It never panics.
#[wasm_bindgen]
pub fn ar_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_ar_forecast(timestamps_ms, values, order, horizon).map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Theta-method point forecasts plus training metrics (§10.3): the
/// classical seasonal decomposition at `period` (when
/// `deseasonalize`), an OLS linear trend and a simple exponential
/// smoothing level with `alpha` optimised deterministically, combined
/// with the Theta(2) weights (1/2 trend, 1/2 SES) and re-seasonalised.
///
/// JS inputs: series as above, `period: number` (observations per
/// cycle; consulted only when `deseasonalize` is `true`, and then
/// `period >= 2` with at least two complete cycles), `horizon:
/// number`, and `deseasonalize: boolean` (`period` is ignored when
/// false). Returns `[forecasts (horizon), mae, rmse, mape]` with
/// metrics over `t = 1..n-1` on the raw scale. Python reference:
/// statsmodels `ThetaModel(period=..., deseasonalize=..., use_test=False)`
/// (generator) at documented per-case relative tolerances.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a zero or over-cap horizon, fewer than two
/// observations, a constant series (`ZERO_VARIANCE`: the smoothing
/// parameter is unidentifiable), an invalid period/series domain when
/// deseasonalising, a non-positive multiplicative value, over-budget
/// work, a zero actual in the metric window, or a non-finite result.
/// It never panics.
#[wasm_bindgen]
pub fn theta_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    deseasonalize: bool,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_theta_forecast(timestamps_ms, values, period, horizon, deseasonalize)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Rolling-origin forecast backtest (§10.14): refits `model` at every
/// origin of a deterministic fold grid and scores the held-out one-step
/// and `horizon`-step targets.
///
/// JS inputs: series as above, `model: string` (`"seasonal_naive"`,
/// `"ses"`, `"holt"`, `"holt_winters_additive"`,
/// `"holt_winters_multiplicative"`, `"ar"` or `"theta"`; trimmed,
/// case-sensitive), `horizon: number` (test-block length, at least 1),
/// `mode: string` (`"expanding"`: train `[0, origin)`, or `"sliding"`:
/// train `[origin - initial_train, origin)`), `initial_train: number`
/// (minimum training length and sliding window length), `step: number`
/// (origin spacing, at least 1), `period: number` (observations per
/// cycle for the seasonal models and Theta) and `order: number` (AR
/// order).
///
/// Fold grid: every fold has a complete test block
/// `[origin, origin + horizon)` inside the series, so origins run from
/// `n - horizon` backwards by `step` while `initial_train` training
/// samples remain (ascending in the output). A trailing origin without
/// a complete block is not a fold, so non-dividing steps are usable
/// (`step = 1` with `horizon > 1` yields every full origin); a
/// too-short series (`n < initial_train + horizon`) is
/// `INSUFFICIENT_SAMPLES` and `step = 0` is `INVALID_FOLD_STEP`. The
/// grid is computed in 64-bit integers, so it is identical on 32-bit
/// wasm and 64-bit native hosts (a huge `step` yields one fold, a huge
/// `initial_train` is a too-short series). With `step == horizon` this
/// is exactly `sklearn.model_selection.TimeSeriesSplit` (with
/// `max_train_size = initial_train` for sliding mode) for every tail,
/// not only an evenly dividing one.
///
/// Returns the flat array `[fold blocks..., mae, rmse, mape]`, one
/// fold block per origin: `[origin, one_step_forecast, one_step_error,
/// h_step_forecast, h_step_error]`; errors are `actual - forecast` and
/// the aggregates are over the pooled one-step and h-step pairs (MAPE
/// in percent; when a scored actual is zero MAPE is undefined and that
/// slot is `NaN`, while MAE/RMSE still score - a zero-safe alternative
/// such as sMAPE can be derived from the fold blocks). Each fold trains
/// only on samples strictly before its origin (no leakage). Python
/// reference: each model's §10.3 statsmodels/OLS reference refit per
/// training slice.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, a zero or over-cap horizon, an unknown model/mode, a
/// zero `initial_train` (`INSUFFICIENT_SAMPLES`) or `step`
/// (`INVALID_FOLD_STEP`), a too-short series for one complete fold
/// (`INSUFFICIENT_SAMPLES`), a model parameter/sample domain
/// error (period, order, positivity), over-budget work
/// (`TOO_MUCH_WORK`), or a non-finite fold result. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "wasm-bindgen boundary signature: each of the nine flat JS inputs is documented in the export contract (README Exported API table); grouping them would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn forecast_backtest_series(
    timestamps_ms: &[i64],
    values: &[f64],
    model: &str,
    horizon: u32,
    mode: &str,
    initial_train: u32,
    step: u32,
    period: u32,
    order: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_forecast_backtest(
        timestamps_ms,
        values,
        model,
        horizon,
        mode,
        initial_train,
        step,
        period,
        order,
    )
    .map_err(to_js_value)
}

/// ETS model selection with prediction intervals (§10.13): fits the
/// documented candidate grid (error additive/multiplicative, trend
/// none/additive, seasonal none/additive/multiplicative), scores each
/// by AIC/AICc/BIC and returns the selected model's flat output.
///
/// JS inputs: series as above, `period: number` (observations per
/// cycle; `period >= 2` enables the seasonal candidates and then needs
/// at least `max(2*period, 10 + 2*(period/2))` observations; below 2
/// the seasonal candidates are not part of the grid), `horizon: number`,
/// `criterion: string` (trimmed, case-sensitive: `""`/`"none"`/`"AIC"`
/// default to AIC, `"AICc"` and `"BIC"` are explicit), and
/// `alpha: number` (significance level for the `1 - alpha` prediction
/// intervals; `0` selects the documented default `0.05`, otherwise
/// `0 < alpha < 1`).
///
/// Returns flat `[forecasts (horizon), lower (horizon), upper (horizon),
/// selected_code, aic, bic]`. `selected_code` is
/// `error*6 + trend*3 + seasonal` with `error` 0 = additive / 1 =
/// multiplicative, `trend` 0 = none / 1 = additive and `seasonal`
/// 0 = none / 1 = additive / 2 = multiplicative (so e.g. `4` = `AAA`
/// and `11` = `MAM`). `aic`/`bic` are the selected model's criteria.
/// Python reference:
/// `statsmodels.tsa.exponential_smoothing.ets.ETSModel` with
/// `initialization_method="heuristic"`, multi-start `fit` per candidate
/// (see `docs/data-contract.md` §10.13 for the documented optimiser
/// deviation and per-case tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series (including non-finite values), a zero or over-cap
/// horizon, fewer than ten observations, a constant series
/// (`ZERO_VARIANCE`), an invalid criterion, an invalid `alpha`, a
/// seasonal period with too few observations, over-budget work, or a
/// non-finite / singular fit. It never panics and never returns NaN.
#[wasm_bindgen]
pub fn ets_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    criterion: &str,
    alpha: f64,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_ets_forecast(timestamps_ms, values, period, horizon, criterion, alpha)
        .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Unobserved-components (structural) model fit and forecast (§10.16):
/// maximum likelihood over the diffuse Kalman filter, with a documented
/// model menu, parameter constraints and deterministic multi-start
/// optimisation.
///
/// JS inputs: series as above, `model: string` (one of
/// `"irregular"`, `"local level"`, `"local linear trend"`,
/// `"smooth trend"`; see `docs/data-contract.md` §10.16),
/// `seasonal_period: number` (`0` = none, otherwise `>= 2` with at least
/// two complete cycles), `cycle: boolean` (adds a stochastic damped
/// cycle), `ar_order: number` (`0` = none, `1..=3` adds a stationary
/// autoregressive component), `horizon: number` (`>= 1`) and
/// `alpha: number` (significance for the `1 - alpha` prediction
/// intervals; `0` selects the documented default `0.05`, otherwise
/// `0 < alpha < 1`).
///
/// Returns flat `[forecasts (horizon), lower (horizon), upper (horizon),
/// log_likelihood, aic, bic, parameters...]`. The parameter vector is,
/// in order and only for included components: `sigma2.irregular`,
/// `sigma2.level`, `sigma2.trend`, `sigma2.seasonal`,
/// `sigma2.cycle`, `sigma2.ar`, `frequency.cycle`, `damping.cycle`,
/// `ar.L1..ar.Lp`. Python reference:
/// `statsmodels.tsa.statespace.structural.UnobservedComponents` with
/// `use_exact_diffuse=True` (see `docs/data-contract.md` §10.16 for the
/// documented per-case tolerances and the criteria convention).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series (including non-finite values), a zero or over-cap
/// horizon, fewer than ten observations, a constant series
/// (`ZERO_VARIANCE`), an unknown `model` name (`UNKNOWN_UC_MODEL`), a
/// seasonal period of one or fewer than two cycles
/// (`INVALID_PERIOD`), an AR order above three (`INVALID_UC_AR_ORDER`),
/// an invalid `alpha`, over-budget work (`TOO_MUCH_WORK`), an unresolved
/// diffuse block or a non-converging fit (`NON_FINITE_RESULT`). It never
/// panics and never returns NaN.
#[allow(
    clippy::too_many_arguments,
    reason = "the documented flat boundary signature: series, model menu, three component options, horizon and interval level"
)]
#[wasm_bindgen]
pub fn unobserved_components_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    model: &str,
    seasonal_period: u32,
    cycle: bool,
    ar_order: u32,
    horizon: u32,
    alpha: f64,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_uc_forecast(
        timestamps_ms,
        values,
        model,
        seasonal_period,
        cycle,
        ar_order,
        horizon,
        alpha,
    )
    .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Seasonal-naive forecasts with §10.12 auto-selection and internal
/// preprocessing options (the legacy `seasonal_naive_forecast_series`
/// keeps its exact behaviour; see `docs/data-contract.md` §10.12).
///
/// JS inputs: series as above, `period`/`horizon` as
/// `seasonal_naive_forecast_series`, plus `criterion: string`
/// (trimmed, case-sensitive: `""`/`"none"` = no search, the explicit
/// `period`; `"AIC"`/`"BIC"` = smallest information criterion over
/// `period_candidates: Uint32Array | number[]` on the common window
/// `t = max(candidates)..n-1` on the common pre-scale scale
/// (scaled SSE multiplied by the candidate's scale divisor
/// squared, so candidates stay comparable when deseasonalising
/// makes the scale candidate-dependent)),
/// `transform: string` (`""`/`"none"`, `"log"`, or `"boxcox"`),
/// `boxcox_lambda: number` (consulted only for `"boxcox"`: finite =
/// caller-supplied `lambda`, `NaN` = estimated by Box-Cox normal
/// maximum likelihood on the training series), `scale: string`
/// (`""`/`"none"`, `"standard"`, or `"minmax"`, fit on the given
/// training series only), `detrend: boolean` (subtract the OLS
/// linear trend on observation index, re-added to forecasts), and
/// `deseasonalise: boolean` (subtract centred phase means at
/// `period`, re-added to forecasts; the period must then be at
/// least 2 with at least two full cycles, in addition to the
/// seasonal-naive `1 <= period < n` model domain). Returns
/// `[forecasts (horizon), mae, rmse, mape, selected_period]` with
/// metrics on the raw scale over the fitted window
/// `t = period..n-1` (selected period). Observation order only:
/// gaps neither error nor create steps (§10.12 gap rule).
/// Fit-work note: the search charges `candidates * n` visits plus
/// one `horizon` term for the winner's forecasts (losing
/// candidates generate no horizon forecasts), and a Box-Cox
/// estimate charges 301 visits per observation, against the
/// 40,000,000 visit budget.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, horizon, period or candidate (empty/duplicate/
/// out-of-domain), an unknown criterion/transform/scale, an infinite
/// `boxcox_lambda`, a non-positive value under a transform, a zero
/// actual in the metric window, or a constant series under scaling.
/// It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options (selection, transform, preprocessing) mirror the documented JS signature; grouping them would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn seasonal_naive_forecast_options_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    criterion: &str,
    period_candidates: &[u32],
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_seasonal_naive_forecast_options(
        timestamps_ms,
        values,
        period,
        horizon,
        criterion,
        period_candidates,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
    )
    .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Simple exponential smoothing with §10.12 transform/preprocessing
/// options and the expanded multi-start smoothing search (see
/// `docs/data-contract.md` §10.12; the legacy export is unchanged).
///
/// JS inputs: series as above (at least 2 observations), `horizon:
/// number`, `transform`/`boxcox_lambda`/`scale`/`detrend` as
/// `seasonal_naive_forecast_options_series`, `deseasonalise:
/// boolean`, and `seasonal_period: number` (the deseasonalising
/// period in observations, at least 2 with at least two cycles;
/// consulted only when `deseasonalise` is true). Returns
/// `[forecasts (horizon), mae, rmse, mape]` on the raw scale (the
/// expanded search: 7 starts x 500 evaluations x n visits plus any
/// Box-Cox estimate visits `<= 40,000,000`, checked before fitting).
/// Python reference: statsmodels `ExponentialSmoothing` on the
/// identically preprocessed training series, inverse-mapped
/// (per-case 6% forecasts / 15% metrics relative tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two observations, a zero or
/// over-cap horizon, an unknown transform/scale, an infinite
/// `boxcox_lambda`, a non-positive value under a transform, an
/// invalid deseasonalising period, a zero actual in the metric
/// window, a constant series under scaling, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the documented JS signature; grouping them would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn simple_exponential_smoothing_forecast_options_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
    seasonal_period: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_simple_exponential_smoothing_forecast_options(
        timestamps_ms,
        values,
        horizon,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
        seasonal_period,
    )
    .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Holt linear trend with the §10.12 damped-trend option,
/// transform/preprocessing, and the expanded multi-start search
/// (see `docs/data-contract.md` §10.12; the legacy export is
/// unchanged and undamped).
///
/// JS inputs: series as above (at least 2 observations), `horizon:
/// number`, `damped_trend: boolean` (`false` = undamped
/// `level + h * trend`; `true` = statsmodels
/// `ExponentialSmoothing(damped_trend=True)`: the trend is damped
/// by `phi` each step with `phi` optimised in `[0.8, 0.995]`, and
/// step `h` is `level + (phi + ... + phi^h) * trend`),
/// `transform`/`boxcox_lambda`/`scale`/`detrend` as
/// `seasonal_naive_forecast_options_series`, `deseasonalise:
/// boolean`, and `seasonal_period: number` (consulted only when
/// `deseasonalise` is true). Returns `[forecasts (horizon), mae,
/// rmse, mape]` on the raw scale (expanded search: 8 starts x 1,000
/// evaluations x n visits plus any Box-Cox estimate visits
/// `<= 40,000,000`). Python reference: statsmodels
/// `ExponentialSmoothing` heuristic-init fits, damped where
/// requested, on the identically preprocessed series (per-case 6% /
/// 15% relative tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series with fewer than two observations, a zero or
/// over-cap horizon, an unknown transform/scale, an infinite
/// `boxcox_lambda`, a non-positive value under a transform, an
/// invalid deseasonalising period, a zero actual in the metric
/// window, a constant series under scaling, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the documented JS signature; grouping them would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn holt_forecast_options_series(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
    damped_trend: bool,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
    seasonal_period: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_holt_forecast_options(
        timestamps_ms,
        values,
        horizon,
        damped_trend,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
        seasonal_period,
    )
    .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// Holt-Winters with the §10.12 damped-trend option, seasonal-period
/// auto-selection, and transform/preprocessing (see
/// `docs/data-contract.md` §10.12; the legacy export is unchanged).
///
/// JS inputs: series as above, `period`/`horizon`/`model` as
/// `holt_winters_forecast_series`, `damped_trend: boolean`
/// (statsmodels damped trend as in `holt_forecast_options_series`),
/// `criterion: string` (`""`/`"none"` = explicit `period`;
/// `"AIC"`/`"BIC"` = smallest criterion over `period_candidates`
/// with the statsmodels count `k = period + 4 + (damped ? 1 : 0)`
/// over all observations on the common pre-scale scale, as in
/// `seasonal_naive_forecast_options_series`),
/// `period_candidates: Uint32Array | number[]`, and
/// `transform`/`boxcox_lambda`/`scale`/`detrend`/`deseasonalise` as
/// `seasonal_naive_forecast_options_series` (deseasonalising uses
/// each candidate's period). Returns `[forecasts (horizon), mae,
/// rmse, mape, selected_period]` on the raw scale (expanded search:
/// 6 starts x 2,000 evaluations x candidates x n visits plus one
/// `horizon` term for the winner's forecasts — losing candidates
/// generate no horizon forecasts — plus any Box-Cox estimate
/// visits `<= 40,000,000`). Multiplicative seasonal requires the
/// preprocessed core series to be strictly positive.
/// Python reference: statsmodels `ExponentialSmoothing`
/// heuristic-init fits (per-case 6% / 15% relative tolerances).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, period or candidate (empty/duplicate/
/// out-of-domain), horizon, unknown model/criterion/transform/
/// scale, an infinite `boxcox_lambda`, a non-positive value under a
/// transform or under multiplicative seasonal, an invalid
/// deseasonalising period, a zero actual in the metric window, a
/// constant series under scaling, or fit work over budget
/// (`TooMuchWork`). It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the documented JS signature; grouping them would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn holt_winters_forecast_options_series(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    model: &str,
    damped_trend: bool,
    criterion: &str,
    period_candidates: &[u32],
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_holt_winters_forecast_options(
        timestamps_ms,
        values,
        period,
        horizon,
        model,
        damped_trend,
        criterion,
        period_candidates,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
    )
    .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// AR(p) with §10.12 order auto-selection by `AIC`/`BIC` and
/// transform/preprocessing (see `docs/data-contract.md` §10.12; the
/// legacy export is unchanged).
///
/// JS inputs: series as above, `order`/`horizon` as
/// `ar_forecast_series`, `criterion: string` (`""`/`"none"` =
/// explicit `order`, `max_order` ignored; `"AIC"`/`"BIC"` = search
/// orders `1..=min(max_order, feasible_max)` where feasible means
/// `n - p > p + 1`, scored by the statsmodels `AutoReg` information
/// criteria over each order's conditional-OLS window with the SSR
/// expressed on the common pre-scale scale first, so internal
/// scaling cannot change the selected order — `order` is
/// then ignored), `max_order: number` (at least 1 when searching),
/// `transform`/`boxcox_lambda`/`scale`/`detrend` as
/// `seasonal_naive_forecast_options_series`, `deseasonalise:
/// boolean`, and `seasonal_period: number` (consulted only when
/// `deseasonalise` is true). Returns `[forecasts (horizon), mae,
/// rmse, mape, selected_order]` on the raw scale (search work: the
/// sum over candidates of QR + prediction units plus any Box-Cox
/// estimate visits `<= 40,000,000`; the winner's search fit is
/// retained and its horizon forecasts generated once — no refit).
/// Selection criteria use the
/// training slice only, never held-out data (§10.3 leakage rules).
/// Python reference: statsmodels `AutoReg(trend="c")` `AIC`/`BIC`
/// search recomputed in the harness (selected order exact; forecasts
/// at a per-case 1e-6 pure relative tolerance).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid series, an explicit order of zero or with too few
/// regression observations, a `max_order` of zero or a search with
/// no feasible order, an unknown criterion/transform/scale, an
/// infinite `boxcox_lambda`, a non-positive value under a transform,
/// an invalid deseasonalising period, a singular design (including
/// a singular search candidate), a zero actual in the metric
/// window, a constant series under scaling, or design/work over
/// budget. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the documented JS signature; grouping them would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn ar_forecast_options_series(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    criterion: &str,
    max_order: u32,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
    seasonal_period: u32,
) -> Result<Vec<f64>, JsValue> {
    let result = compute_ar_forecast_options(
        timestamps_ms,
        values,
        order,
        horizon,
        criterion,
        max_order,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
        seasonal_period,
    )
    .map_err(to_js_value)?;
    Ok(result.into_flat())
}

/// ARIMA-family forecast (§10.13): `ARIMA(p,d,q)(P,D,Q,s)` fitted
/// by conditional sum of squares on the differenced series with a
/// deterministic bounded optimiser (multi-start Nelder-Mead over
/// partial-autocorrelation coordinates; the intercept/exog
/// coefficients are profiled out by least squares at every
/// evaluation), verified against statsmodels `SARIMAX`/`ARIMA`
/// maximum likelihood within the per-case tolerances of §10.13 —
/// CSS is a documented deviation from the statespace MLE, not
/// exact parity. MA/ARMA are the `d = D = 0` cases.
///
/// JS inputs: series as above, orders `p`/`d`/`q` and seasonal
/// `P`/`D`/`Q`/`s` (`number`, observation counts; a seasonal term
/// requires `s >= 2`), `horizon: number`,
/// `criterion: string` (`""`/`"none"` = the explicit orders;
/// `"AIC"`/`"BIC"` = search `p, q in 0..=min(max_order, 10)` and
/// seasonal `P, Q in 0..=1` when `s >= 2`, differencing/exog
/// caller-fixed, scored on a common CSS window), `max_order:
/// number` (search only), `exog: Float64Array | number[]` (flat
/// row-major `n x n_exog` training regressors, `[]` when
/// `n_exog = 0`), `future_exog` (flat row-major
/// `horizon x n_exog`; required whenever `n_exog > 0` — one known
/// future row per forecast step), `n_exog: number`, and
/// `alpha: number` (`0` = no intervals; a finite `0 < alpha < 1`
/// appends psi-weight prediction intervals at level `1 - alpha`).
/// Returns `[forecasts (horizon), lower?, upper?, mae, rmse, mape,
/// aic, bic, p, q, P, Q]` (selected orders appended last, the
/// explicit ones without a search), metrics on the raw scale over
/// the documented one-step fitted window. Differencing/integration
/// happen inside the export. The legacy recursive OLS
/// `ar_forecast_series` is unchanged.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series/horizon/criterion/alpha, a seasonal term with
/// `s < 2`, malformed or non-finite exog/future exog, differencing
/// or orders leaving too few observations, a perfect fit
/// (`ZeroResidualVariance`), a singular profiled design at every
/// start (`NonFiniteResult`), over-budget fit work
/// (`TooMuchWork`), a zero training actual in the metric window,
/// or a non-finite forecast/interval. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary signature mirrors the documented JS inputs (orders, differencing, horizon, criterion, exog pair, alpha); grouping them would change the generated .d.ts"
)]
#[wasm_bindgen]
pub fn arima_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    p: u32,
    d: u32,
    q: u32,
    big_p: u32,
    big_d: u32,
    big_q: u32,
    seasonal_period: u32,
    horizon: u32,
    criterion: &str,
    max_order: u32,
    exog: &[f64],
    future_exog: &[f64],
    n_exog: u32,
    alpha: f64,
) -> Result<Vec<f64>, JsValue> {
    compute_arima_forecast(
        timestamps_ms,
        values,
        p,
        d,
        q,
        big_p,
        big_d,
        big_q,
        seasonal_period,
        horizon,
        criterion,
        max_order,
        exog,
        future_exog,
        n_exog,
        alpha,
    )
    .map_err(to_js_value)
}

/// OLS AR(p) with exogenous regressors (§10.13): `y_t` on
/// `[1, y_{t-1}, .., y_{t-p}, X_t]` by Householder QR (the
/// statsmodels `AutoReg(exog=...)` alignment), forecast
/// recursively; future exog rows are required when `n_exog > 0`.
///
/// JS inputs as `arima_forecast_series` (`order`, `horizon`,
/// `exog`, `future_exog`, `n_exog`, `alpha`). Returns
/// `[forecasts (horizon), lower?, upper?, mae, rmse, mape]` with
/// psi-weight prediction intervals when `alpha > 0` (unbiased
/// residual variance; parameter uncertainty excluded, §10.13);
/// metrics over `t = order..n-1`. Without exog (`n_exog = 0`) this
/// is the legacy `ar_forecast_series` fit plus optional intervals.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series/horizon/alpha/order, malformed or non-finite
/// exog/future exog, too few regression observations, a singular
/// design, over-budget QR work, a zero training actual, or a
/// non-finite forecast/interval. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary signature mirrors the documented JS inputs (order, horizon, exog pair, alpha)"
)]
#[wasm_bindgen]
pub fn ar_exog_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    exog: &[f64],
    n_exog: u32,
    future_exog: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, JsValue> {
    compute_ar_exog_forecast(
        timestamps_ms,
        values,
        order,
        horizon,
        exog,
        n_exog,
        future_exog,
        alpha,
    )
    .map_err(to_js_value)
}

/// Direct multi-step AR forecast (§10.13): the explicit
/// non-recursive strategy. For each step `h` a separate OLS model
/// `y_t ~ [1, y_{t-h}, .., y_{t-h-p+1}, X_t]` is fitted on its
/// maximal sample and applied at the last observation — forecasts
/// never feed predictions back as lags (contrast the recursive
/// `ar_forecast_series` / `ar_exog_forecast_series`).
///
/// JS inputs as `ar_exog_forecast_series`. Returns
/// `[forecasts (horizon), lower?, upper?, mae, rmse, mape]`; when
/// `alpha > 0` each step's interval is
/// `forecast ± z_{1-alpha/2} * sigma_h` with `sigma_h` that step
/// model's residual sd (no leverage term, §10.13). Metrics are the
/// `h = 1` model's over `t = order..n-1`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series/horizon/alpha/order, malformed or non-finite
/// exog/future exog, too few rows for some step, a singular
/// per-step design, over-budget QR work, a zero training actual,
/// or a non-finite forecast/interval. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary signature mirrors the documented JS inputs (order, horizon, exog pair, alpha)"
)]
#[wasm_bindgen]
pub fn ar_direct_forecast_series(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    exog: &[f64],
    n_exog: u32,
    future_exog: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, JsValue> {
    compute_ar_direct_forecast(
        timestamps_ms,
        values,
        order,
        horizon,
        exog,
        n_exog,
        future_exog,
        alpha,
    )
    .map_err(to_js_value)
}

/// Residual diagnostics (§10.13): residual ACF at lags
/// `1..=max_lag` plus the Ljung-Box portmanteau statistic and its
/// chi-square p-value (statsmodels `acorr_ljungbox` conventions).
///
/// JS inputs: timestamps as above, `residuals: Float64Array |
/// number[]` (a residual series, e.g. one-step residuals from a
/// fitted model — this export validates it as a series),
/// `max_lag: number` (`1 <= max_lag < n`) and `model_df: number`
/// (degrees of freedom consumed by the fitted model; the test uses
/// `df = max_lag - model_df`, which must be positive). Returns
/// `[acf_1, .., acf_max_lag, lb_statistic, lb_p_value, df]` where
/// the ACF is the `adjusted=False` (full-sample denominator)
/// autocorrelation of the demeaned residuals and
/// `Q = n(n+2) * sum_k rho_k^2/(n-k)`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, `max_lag = 0` or `>= n`, `model_df >=
/// max_lag`, constant residuals (`ZeroVariance`), or pair-visit
/// work over budget (`TooMuchWork`). It never panics.
#[wasm_bindgen]
pub fn residual_diagnostics_series(
    timestamps_ms: &[i64],
    residuals: &[f64],
    max_lag: u32,
    model_df: u32,
) -> Result<Vec<f64>, JsValue> {
    compute_residual_diagnostics(timestamps_ms, residuals, max_lag, model_df).map_err(to_js_value)
}

/// Infer the frequency (cadence) of a timestamp axis in a zone.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` and
/// `zone: string` (trimmed, case-sensitive: `"UTC"`, a fixed offset
/// such as `"+05:30"`, `"America/New_York"`, or `"Europe/London"`).
/// Returns a deterministic pandas-style label (`"MS"`, `"YS-JAN"`,
/// `"B"`, `"D"`, `"W-SUN"`, `"h"`, `"15min"`, ...). At least three
/// timestamps are required, and every consecutive pair must be
/// exactly one lattice step apart: an irregular or gappy axis is an
/// `IRREGULAR_FREQUENCY` error, never a guessed label (see
/// `docs/data-contract.md` §10.4 for the candidate precedence).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid axis, an unknown zone, fewer than three timestamps
/// (`InsufficientSamples`), or an axis that is not one complete
/// regular pattern (`IrregularFrequency`). It never panics.
#[wasm_bindgen]
pub fn infer_frequency_series(timestamps_ms: &[i64], zone: &str) -> Result<String, JsValue> {
    compute_infer_frequency(timestamps_ms, zone).map_err(to_js_value)
}

/// Whether a timestamp axis is a complete regular grid in a zone.
///
/// JS inputs as `infer_frequency_series`. Returns `true` exactly
/// when `infer_frequency_series` would succeed. This is the
/// explicit gate for the observation-order statistics that assume
/// one row per lattice step: check it (or resample onto the
/// inferred grid) before feeding an axis to lag/period/forecast
/// exports. Irregular or shorter-than-three axes return `false`;
/// only structural axis errors and unknown zones are `Err`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty, duplicate, or unsorted axis, or an unknown zone. It never
/// panics.
#[wasm_bindgen]
pub fn has_regular_grid_series(timestamps_ms: &[i64], zone: &str) -> Result<bool, JsValue> {
    compute_has_regular_grid(timestamps_ms, zone).map_err(to_js_value)
}

/// Parse an ISO date-time string to UTC epoch milliseconds.
///
/// JS input: `text: string` in the documented subset
/// `YYYY-MM-DD[THH:MM[:SS[.fff]][Z|±HH:MM]]` (a space may replace
/// `T`). Text without an offset designator is read as UTC. Seconds
/// are 0-59: a leap second (`:60`) is rejected rather than smeared,
/// because the POSIX epoch-ms axis has no distinct value for it
/// (pandas rejects it too). Returns `bigint` epoch-ms.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for a
/// malformed or out-of-range date-time, including leap seconds and
/// fractional seconds beyond millisecond resolution. It never
/// panics.
#[wasm_bindgen]
pub fn iso_timestamp_to_epoch_ms(text: &str) -> Result<i64, JsValue> {
    compute_iso_timestamp_to_epoch_ms(text).map_err(to_js_value)
}

/// Parse an ISO local wall time in a named/fixed zone to epoch-ms.
///
/// JS inputs: `text: string` (local time with *no* offset
/// designator) and `zone: string` as in `infer_frequency_series`.
/// A wall time in the spring-forward skipped hour is a
/// `NONEXISTENT_LOCAL_TIME` error and one in the fall-back repeated
/// hour is an `AMBIGUOUS_LOCAL_TIME` error — neither is ever
/// resolved by guessing a transition side. Returns `bigint`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an unknown zone, an invalid date-time, an offset-bearing text,
/// a nonexistent or ambiguous local time, or a year outside the
/// supported DST era. It never panics.
#[wasm_bindgen]
pub fn zoned_timestamp_to_epoch_ms(text: &str, zone: &str) -> Result<i64, JsValue> {
    compute_zoned_timestamp_to_epoch_ms(text, zone).map_err(to_js_value)
}

/// Format a UTC epoch-ms instant as ISO 8601 in a zone.
///
/// JS inputs: `timestamp_ms: bigint` and `zone: string` as above.
/// Output is `YYYY-MM-DDTHH:MM:SS[.sss]` plus `Z` for UTC or the
/// numeric offset in effect at that instant (`-04:00` daylight vs
/// `-05:00` standard), so DST transitions are visible in the text.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an unknown zone or an instant whose year is outside the
/// supported DST era. It never panics.
#[wasm_bindgen]
pub fn epoch_ms_to_iso_timestamp(timestamp_ms: i64, zone: &str) -> Result<String, JsValue> {
    compute_epoch_ms_to_iso_timestamp(timestamp_ms, zone).map_err(to_js_value)
}

/// Business-day grid: zone-local midnights (Monday-Friday) inside
/// the half-open range `[start_ms, end_ms)`.
///
/// JS inputs: `start_ms`/`end_ms: bigint` and `zone: string` as
/// above. Returns `BigInt64Array` of epoch-ms midnights in
/// chronological order; across a DST transition weekend the
/// epoch-ms spacing is 23h or 25h while the calendar dates stay
/// Monday-Friday. Holidays are not modelled (the weekmask is
/// Monday-Friday only). A range with no business midnight returns
/// an empty array. Ranges spanning over 1,000,000 candidate days
/// error before generating (`TooManyPoints`).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an unknown zone, an invalid window, a year outside the
/// supported DST era, or an over-cap range. It never panics.
#[wasm_bindgen]
pub fn business_day_grid_series(
    start_ms: i64,
    end_ms: i64,
    zone: &str,
) -> Result<Vec<i64>, JsValue> {
    compute_business_day_grid(start_ms, end_ms, zone).map_err(to_js_value)
}

/// Calendar sine: each timestamp mapped into its local calendar
/// period and scored `sin(pi * fraction)`, fraction = elapsed
/// epoch-ms since the zone-local period start over the period's
/// total epoch-ms length.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `period: string` (trimmed, case-sensitive, no empty default:
/// `"day"`, `"week"` — Monday-start — `"month"`, or `"year"`), and
/// `zone: string` (a supported zone as above; always consulted,
/// because the period boundaries are zone-local). Returns one
/// finite value per timestamp, aligned with the input axis: `0`
/// at each local period start, peaking at `1` mid-period, back
/// toward `0` at the period end (00:00–23:59 map to
/// `sin(0)`–`sin(pi)` for `"day"`); a DST day/week is its true
/// 23h/25h (167h/169h) epoch length, and leap years are included
/// for `"year"`. The series is a candidate feature for
/// `feature_selection_series` /
/// `multi_series_feature_selection_series`: append it as a column
/// to test whether the time of day/week/month/year is relevant to
/// a target (sampling exactly on period starts yields a
/// constant-zero series, which selection then rejects as constant
/// like any other).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an empty/duplicate/unsorted axis, an unknown period or zone, or
/// a year outside a DST zone's supported era. It never panics.
#[wasm_bindgen]
pub fn calendar_sine_series(
    timestamps_ms: &[i64],
    period: &str,
    zone: &str,
) -> Result<Vec<f64>, JsValue> {
    compute_calendar_sine(timestamps_ms, period, zone).map_err(to_js_value)
}

/// Calendar/time features of each timestamp in an explicit zone
/// (§10.11).
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `features: string` (trimmed, case-sensitive: a comma-separated
/// list drawn from `"hour"`, `"minute"`, `"second"`,
/// `"millisecond"`, `"day"`, `"month"`, `"year"`, `"dayofyear"`,
/// `"dayofweek"` (Monday = 0), `"quarter"`, `"weekend"`, and the
/// cyclic `"hour_sin"`/`"hour_cos"`, `"dayofweek_sin"` /
/// `"dayofweek_cos"`, `"month_sin"`/`"month_cos"`,
/// `"dayofyear_sin"`/`"dayofyear_cos"` encodings — at least one, no
/// repeats), and `zone: string` (the §10.4 supported set; always
/// consulted — every field is zone-local, DST-aware). Returns the
/// flat row-major `n × features` matrix, one row per timestamp,
/// in caller order (`n × features` entries capped at the
/// 1,000,000-entry feature cap, checked before allocating).
/// Cyclic encodings use the integer field values
/// (sub-unit remainders are not interpolated; see
/// `docs/data-contract.md` §10.11). One-hot encoding a categorical
/// column (e.g. `dayofweek`) composes via `one_hot_encode_series`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an empty/duplicate/unsorted axis, an unknown zone, an
/// unknown/duplicate/empty feature list, an output over the entry
/// cap, or a year outside a DST zone's supported era. It never
/// panics.
#[wasm_bindgen]
pub fn calendar_features_series(
    timestamps_ms: &[i64],
    features: &str,
    zone: &str,
) -> Result<Vec<f64>, JsValue> {
    compute_calendar_features(timestamps_ms, features, zone).map_err(to_js_value)
}

/// Resample onto the lattice inferred from the axis itself.
///
/// JS inputs: a series as above, `zone: string`, `mode: string`
/// (`"aggregate"` or `"interpolate"`, trimmed, case-sensitive),
/// `aggregation: string` (the `downsample_series` set; validated in
/// both modes, used only by `"aggregate"`), and `max_gap_ms: bigint`
/// (used only by `"interpolate"`). The inferred lattice may contain
/// missing points: `"aggregate"` then fails atomically with
/// `EMPTY_BUCKET` exactly like `downsample_series`, and
/// `"interpolate"` refuses to bridge a bracketing sample gap over
/// `max_gap_ms` exactly like `upsample_series_linear`. Output
/// timestamps are not returned: they are the lattice points (or
/// bucket starts) counting from the first sample, reconstructible
/// from the inferred frequency. See `docs/data-contract.md` §10.4.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// an invalid series, zone, mode, aggregation, or `max_gap_ms`, an
/// axis on no lattice (`IrregularFrequency`), an empty aggregate
/// bucket, a too-large interpolation gap, or too many points. It
/// never panics.
#[wasm_bindgen]
pub fn resample_onto_inferred_grid_series(
    timestamps_ms: &[i64],
    values: &[f64],
    zone: &str,
    mode: &str,
    aggregation: &str,
    max_gap_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_resample_onto_inferred_grid(
        timestamps_ms,
        values,
        zone,
        mode,
        aggregation,
        max_gap_ms,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

/// Explicit stable sort of a series by timestamp.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` (any order,
/// duplicates allowed), `values: Float64Array | number[]`, and
/// `direction: string` (trimmed, case-sensitive, no empty default:
/// `"ascending"` or `"descending"`). Returns the values in sorted
/// order, aligned to the correspondingly sorted timestamps (the
/// caller reconstructs that axis by stable-sorting the input axis
/// in the same direction). **Stability rule:** samples with equal
/// timestamps keep their original relative order in *both*
/// directions (descending reverses the comparison, never the list),
/// matching pandas `sort_values(kind="stable")`. Unlike every
/// pre-existing series export this one accepts unsorted/duplicated
/// input — it is the explicit opt-in to reorder; the strict exports
/// still reject unsorted input unchanged. Python reference: pandas
/// `Series.sort_index(kind="stable")`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or length-mismatched series, a non-finite value, or an
/// unknown direction. It never panics.
#[wasm_bindgen]
pub fn sort_series(
    timestamps_ms: &[i64],
    values: &[f64],
    direction: &str,
) -> Result<Vec<f64>, JsValue> {
    let sorted = compute_sorted_series(timestamps_ms, values, direction).map_err(to_js_value)?;
    Ok(sorted.values)
}

/// Deduplicate a series on timestamps under an explicit policy.
///
/// JS inputs: series as `sort_series` (any order) plus `policy:
/// string` (trimmed, case-sensitive, no empty default): `"error"`,
/// `"first"`, `"last"`, `"mean"`, `"sum"`, `"min"`, `"max"` or
/// `"count"`. The series is stable-sorted ascending first, so the
/// output timestamps are strictly increasing (reconstructible as the
/// sorted unique input timestamps) and the result feeds the strict
/// exports directly: `"first"`/`"last"` keep the group's first/last
/// sample in original relative order, the aggregation policies
/// collapse groups (pandas `groupby(level=0).agg(...)` on the sorted
/// index), and `"error"` errors on the first duplicated timestamp.
/// Python reference: pandas stable `sort_index` +
/// `groupby(level=0)` aggregation.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or length-mismatched series, a non-finite value, an unknown
/// policy, a duplicate under `"error"`, or an overflowing group
/// aggregate. It never panics.
#[wasm_bindgen]
pub fn deduplicate_series(
    timestamps_ms: &[i64],
    values: &[f64],
    policy: &str,
) -> Result<Vec<f64>, JsValue> {
    let deduped =
        compute_deduplicated_series(timestamps_ms, values, policy).map_err(to_js_value)?;
    Ok(deduped.values)
}

/// Concatenate several series from one flat partition, in order.
///
/// JS inputs: `timestamps_ms`/`values` holding every sub-series
/// back-to-back, and `series_lengths: Uint32Array | number[]` naming
/// each sub-series' sample count in order. Each sub-series must
/// itself be a valid strict series; the stacked result is *not*
/// sorted or deduplicated across the seams (pandas
/// `concat(axis=0)`), so resolve overlaps afterwards with
/// `sort_series` + `deduplicate_series`. Returns the stacked values
/// (aligned to the concatenated input timestamps). Python
/// reference: pandas `concat` of the sub-series.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// empty or length-mismatched flat input, an invalid partition
/// (empty/zero-length entries or a sum mismatch), or an invalid
/// sub-series. It never panics.
#[wasm_bindgen]
pub fn concat_series(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
) -> Result<Vec<f64>, JsValue> {
    let concatenated =
        compute_concatenated_series(timestamps_ms, values, series_lengths).map_err(to_js_value)?;
    Ok(concatenated.values)
}

/// Merge/join several series on timestamps (N-way, pandas
/// `merge`/`join` on the index).
///
/// JS inputs: flat partition as `concat_series` (each sub-series
/// strict — sort/deduplicate upstream first), `join_mode: string`
/// (`"inner"` timestamps in every series, `"outer"` in any,
/// `"left"` in the first series) and `missing_policy: string`
/// (`"error"` or `"drop_row"`, both trimmed/case-sensitive, no empty
/// defaults). Returns flat **row-major** values (`rows x series`,
/// series in partition order): row timestamps are the join set in
/// ascending order (reconstructible as the set operation over the
/// input axes). A row missing any series errors (`"error"`, first
/// missing sample reported) or is omitted (`"drop_row"` — the
/// pandas merge-then-`dropna` result); gaps are never filled
/// silently. Output entries are capped at 1,000,000 before
/// allocating. Python reference: pandas `merge(how=...)` on indexes
/// + `dropna` for `"drop_row"`.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid partition/sub-series, an unknown join mode or missing
/// policy, a missing sample under `"error"`, an empty result, or too
/// many entries. It never panics.
#[wasm_bindgen]
pub fn merge_series(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
    join_mode: &str,
    missing_policy: &str,
) -> Result<Vec<f64>, JsValue> {
    let merged = compute_merged_series(
        timestamps_ms,
        values,
        series_lengths,
        join_mode,
        missing_policy,
    )
    .map_err(to_js_value)?;
    Ok(merged.values)
}

/// Align several series onto an explicit common grid (pandas
/// `reindex(grid)` semantics: exact matches only, no interpolation).
///
/// JS inputs: flat partition as `concat_series` (each sub-series
/// strict), `grid_timestamps_ms: BigInt64Array | bigint[]` (a valid
/// strict axis naming the common grid), and `missing_policy: string`
/// (`"error"`/`"drop_row"`). Returns flat row-major values
/// (`rows x series`) whose row timestamps are the grid points where
/// every series observed that exact timestamp (the full grid under
/// `"error"` success; the surviving subset under `"drop_row"`). To
/// align interpolated values, interpolate each series explicitly
/// (`upsample_series_linear`) onto the same grid first — alignment
/// itself never invents samples. Python reference: pandas
/// `DataFrame.reindex(grid)` (+ `dropna` for `"drop_row"`).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid partition/sub-series/grid, an unknown missing policy, a
/// missing sample under `"error"`, an empty result, or too many
/// entries. It never panics.
#[wasm_bindgen]
pub fn align_series(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
    grid_timestamps_ms: &[i64],
    missing_policy: &str,
) -> Result<Vec<f64>, JsValue> {
    let aligned = compute_aligned_series(
        timestamps_ms,
        values,
        series_lengths,
        grid_timestamps_ms,
        missing_policy,
    )
    .map_err(to_js_value)?;
    Ok(aligned.values)
}

/// Align several series onto their common inferred lattice.
///
/// JS inputs: flat partition as `concat_series` (each sub-series
/// strict), `zone: string` (the §10.4 supported set) and
/// `missing_policy: string` (`"error"`/`"drop_row"`). The common
/// grid is the lattice inferred from the pooled timestamps in
/// `zone` (missing points allowed, §10.4 precedence) from the
/// earliest to the latest pooled sample inclusive; rows/values then
/// follow `align_series` exactly (row timestamps reconstructible as
/// the lattice points counting from the earliest pooled sample).
/// With `"error"` every series must cover the whole lattice — gappy
/// series are imputed/interpolated explicitly upstream first, never
/// filled here. Python reference: pandas `date_range` on the pooled
/// index's inferred frequency + `reindex` (+ `dropna`).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid partition/sub-series/zone/missing policy, pooled
/// timestamps on no lattice (`IrregularFrequency`), a missing
/// sample under `"error"`, an empty result, or too many points/
/// entries. It never panics.
#[wasm_bindgen]
pub fn align_series_onto_inferred_grid(
    timestamps_ms: &[i64],
    values: &[f64],
    series_lengths: &[u32],
    zone: &str,
    missing_policy: &str,
) -> Result<Vec<f64>, JsValue> {
    let aligned = compute_aligned_onto_inferred_grid(
        timestamps_ms,
        values,
        series_lengths,
        zone,
        missing_policy,
    )
    .map_err(to_js_value)?;
    Ok(aligned.values)
}

/// Fit a VAR(p) over a flat multi-column matrix by equation-wise OLS
/// (contract §10.15; statsmodels `VAR(endog, exog).fit(p)` with the
/// default `trend="c"` intercept).
///
/// JS inputs: `endog: Float64Array | number[]` is the flat row-major
/// `rows x n_series` matrix (the `feature_selection_series` matrix
/// convention, one row per observation), `n_series: number` its column
/// count (`>= 1`), `exog: Float64Array | number[]` an optional flat
/// row-major `rows x n_exog` matrix (`n_exog = 0` means no exogenous
/// columns and `exog` must be empty), and `order: number` the lag order
/// `p >= 1`.
///
/// Returns a flat array:
/// 1. `params`: `(1 + n_exog + n_series * order) * n_series`
///    coefficients, regressor-major (statsmodels `params` layout:
///    intercept row, `n_exog` exogenous rows, then lag `1..=order`, each
///    lag with `n_series` rows, each row holding the `n_series`
///    equation coefficients);
/// 2. `residuals`: `(rows - order) * n_series`, time-major;
/// 3. `sigma_u`: `n_series * n_series` unbiased residual covariance,
///    row-major;
/// 4. `aic, bic, hqic, fpe` at the fitted order.
///
/// Validation order: matrix shape (`n_series >= 1`, non-empty,
/// `endog.len()` divisible by `n_series`), finite `endog` entries,
/// `exog` shape/finiteness, `order >= 1`, then at least one observation
/// beyond the parameters (`rows - order > 1 + n_exog + n_series *
/// order`, so `df_resid >= 1`), then the design/work budgets. The QR
/// work `n_series * nobs * params^2` is budgeted at 40,000,000 units
/// (`TooMuchWork`), the design at 1,000,000 entries (`DesignTooLarge`),
/// and the returned array at 1,000,000 entries (`TooManyEntries`), all
/// checked before the heavy computation.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape (`INVALID_VAR_SHAPE`), an empty matrix, a
/// non-finite input, an invalid `exog` shape, `order = 0`
/// (`INVALID_VAR_ORDER`), insufficient observations (`INSUFFICIENT_OBSERVATIONS`),
/// a singular design (`SINGULAR_DESIGN`), a singular residual covariance
/// (`SINGULAR_RESIDUAL_COVARIANCE`), an exceeded design/work/output cap,
/// or a non-finite result. It never panics.
#[wasm_bindgen]
pub fn var_fit_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    order: u32,
) -> Result<Vec<f64>, JsValue> {
    let fit = compute_var_fit(endog, n_series, exog, n_exog, order).map_err(to_js_value)?;
    let mut output = fit.params;
    output.extend(fit.residuals);
    output.extend(fit.sigma_u);
    output.extend([fit.aic, fit.bic, fit.hqic, fit.fpe]);
    Ok(output)
}

/// Select the VAR lag order over `p = 1..=maxlags` by AIC, BIC, HQIC
/// and FPE (contract §10.15; statsmodels `VAR.select_order`).
///
/// JS inputs: as [`var_fit_series`] (flat row-major `endog` matrix,
/// `n_series`, optional flat `exog` matrix, `n_exog`) plus
/// `maxlags: number` (`>= 1`).
///
/// Every candidate order is fitted on the same target window
/// `maxlags..rows` (statsmodels' `offset = maxlags - p`), so the
/// criteria are comparable. Returns `maxlags * 4 + 4` entries: for
/// `p = 1..=maxlags` in ascending order `[aic, bic, hqic, fpe]`, then the
/// selected order per criterion in the same order (exact integers as
/// `f64`). statsmodels also considers `p = 0` when a trend or exogenous
/// term is present; this contract starts at `1` because every fitted VAR
/// here has order `>= 1` (a documented deviation, contract §11).
///
/// Validation order: matrix shape/finiteness as in [`var_fit_series`],
/// `maxlags >= 1`, then at least one observation beyond the parameters
/// of the largest candidate (`rows - maxlags > 1 + n_exog + n_series *
/// maxlags`), then the QR work budget `sum_p n_series * nobs * params_p^2`
/// at 40,000,000 units (`TooMuchWork`).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape or non-finite input, `maxlags = 0`
/// (`INVALID_MAX_ORDER`), insufficient observations, a singular design,
/// a singular residual covariance, or exceeded work/output caps. It
/// never panics.
#[wasm_bindgen]
pub fn var_select_order_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    maxlags: u32,
) -> Result<Vec<f64>, JsValue> {
    let selection =
        compute_var_select_order(endog, n_series, exog, n_exog, maxlags).map_err(to_js_value)?;
    let mut output = Vec::with_capacity(4 * selection.criteria.len() + 4);
    for row in &selection.criteria {
        output.extend_from_slice(row);
    }
    for selected in selection.selected {
        #[allow(
            clippy::cast_precision_loss,
            reason = "a selected lag order is at most maxlags (u32), exactly representable in f64"
        )]
        output.push(selected as f64);
    }
    Ok(output)
}

/// Multi-step VAR(p) forecasts (contract §10.15; statsmodels
/// `VARResults.forecast`).
///
/// JS inputs: as [`var_fit_series`] plus `steps: number` (`>= 1`) and
/// `exog_future: Float64Array | number[]`, the flat row-major
/// `steps x n_exog` future exogenous matrix (one row per forecast step;
/// required when `n_exog > 0` and must be empty otherwise).
///
/// Returns `steps * n_series` forecasts, step-major (step `h` then
/// series `0..n_series`), for steps `1..=steps` after the last observed
/// row. The recursion uses the fitted intercept/exog coefficients and
/// `A_i` lag matrices exactly like statsmodels (`forecast(y[-p:],
/// steps, exog_future)`), so the future exogenous path is caller
/// supplied, never extrapolated.
///
/// Validation order: matrix shape/finiteness, `order >= 1`, `steps >= 1`,
/// observation sufficiency, `steps * n_series <= 1,000,000` forecast
/// points (`TooManyForecasts`), future-exog shape/finiteness, then the
/// prediction work `steps * n_series * (1 + n_exog + order * n_series)` at
/// 40,000,000 units (`TooMuchWork`) and the fit's own QR budget.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape or non-finite input, `order = 0`, `steps = 0`
/// (`INVALID_HORIZON`), insufficient observations, an invalid future-exog
/// shape (`INVALID_FUTURE_EXOG_SHAPE`), a singular design or residual
/// covariance, or exceeded forecast/work budgets. It never panics.
#[wasm_bindgen]
pub fn var_forecast_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    order: u32,
    steps: u32,
    exog_future: &[f64],
) -> Result<Vec<f64>, JsValue> {
    compute_var_forecast(endog, n_series, exog, n_exog, order, steps, exog_future)
        .map_err(to_js_value)
}

/// Orthogonalised impulse responses and forecast-error variance
/// decompositions of a VAR(p) (contract §10.15; statsmodels
/// `VARResults.irf` / `VARResults.fevd`).
///
/// JS inputs: as [`var_fit_series`] plus `periods: number` (`>= 1`),
/// the number of horizons.
///
/// Returns a flat array:
/// 1. orthogonalised IRFs, `(periods + 1) * n_series * n_series`,
///    horizon-major (`h = 0..=periods`), then response equation, then
///    shock: entry `(response, shock)` is the response of `response` to
///    a one-standard-deviation shock in `shock`, using the lower
///    Cholesky factor of `sigma_u` in the given variable order (no
///    reordering);
/// 2. FEVD, `n_series * periods * n_series`, response-major, then
///    horizon (`h = 0..periods-1`), then shock: the share of the
///    `h`-step forecast-error variance of `response` attributable to
///    `shock` (each `(response, horizon)` row sums to 1).
///
/// Validation order: matrix shape/finiteness, `order >= 1`,
/// `periods >= 1` (`INVALID_PERIODS`), observation sufficiency, then the
/// MA/orthogonalisation work budget at 40,000,000 matrix multiply-add
/// terms (`TooMuchWork`), the output entry cap, and the fit's own QR
/// budget. A singular `sigma_u` (perfect fit / collinear residuals) is
/// an error, never a NaN factor.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape or non-finite input, `order = 0`,
/// `periods = 0`, insufficient observations, a singular design or
/// residual covariance, an overflowed MA coefficient, or exceeded
/// work/output caps. It never panics.
#[wasm_bindgen]
pub fn var_irf_fevd_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    order: u32,
    periods: u32,
) -> Result<Vec<f64>, JsValue> {
    let irfs =
        compute_var_irf_fevd(endog, n_series, exog, n_exog, order, periods).map_err(to_js_value)?;
    let mut output = irfs.irfs;
    output.extend(irfs.fevd);
    Ok(output)
}

/// Johansen cointegration rank test of a flat multivariate matrix
/// (contract §10.18; statsmodels
/// `tsa.vector_ar.vecm.coint_johansen(endog, det_order, k_ar_diff)`).
///
/// JS inputs: `endog: Float64Array | number[]`, the flat row-major
/// `rows x n_series` observation matrix (the §10.15 matrix
/// convention: observation order, no timestamp axis); `n_series:
/// number` (`1..=12`, the critical-value tables' range);
/// `k_ar_diff: number` (`>= 0`, the number of lagged differences in
/// the auxiliary VAR); and `det_order: number`, the deterministic-term
/// selector (`-1` none, `0` constant, `1` linear trend).
///
/// Runs the VAR(`k_ar_diff`) auxiliary regressions by Householder QR,
/// forms `S00/S01/S11/S10` from the residual moment matrices
/// (divisor `T`), and solves the generalized eigenproblem
/// `|lambda S11 - S10 S00^-1 S01| = 0` through its symmetric
/// reduction. Returns `n_series^2 + 9 * n_series` flat entries:
/// 1. `eig`, `n_series` eigenvalues in decreasing order;
/// 2. `evec`, `n_series x n_series` row-major: column `j` is the
///    `j`-th eigenvector (cointegrating relation), normalised
///    `d' S11 d = I` as statsmodels and sign-pinned so each column's
///    first non-zero entry is positive (statsmodels flips only the
///    whole matrix, leaving LAPACK's per-column signs arbitrary);
/// 3. `trace_stat`, `n_series` trace statistics by rank
///    `0..n_series-1` (`-T * sum_{j>=r} ln(1 - lambda_j)`);
/// 4. `max_eig_stat`, `n_series` maximum-eigenvalue statistics
///    (`-T * ln(1 - lambda_r)`);
/// 5. `trace_crit`, `n_series x 3` rank-major 90/95/99% critical
///    values of the trace statistic;
/// 6. `max_eig_crit`, `n_series x 3` rank-major 90/95/99% critical
///    values of the maximum-eigenvalue statistic.
///
/// Validation order: matrix shape (`n_series >= 1`, non-empty,
/// `endog.len()` divisible by `n_series`), finite `endog` entries,
/// `det_order` in `-1..=1` (`INVALID_DET_ORDER`), `n_series <= 12`
/// (`UNSUPPORTED_SERIES_COUNT`), observation sufficiency
/// (`rows = nobs - k_ar_diff - 1 > k_ar_diff * n_series + det`,
/// where `det = 1` when `det_order >= 0`), the deterministic work
/// budget at 40,000,000 units (`TooMuchWork`), the auxiliary design
/// at 1,000,000 entries (`DesignTooLarge`) and the flat output at
/// 1,000,000 entries (`TooManyEntries`).
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape (`INVALID_VAR_SHAPE`), an empty matrix, a
/// non-finite input (`NON_FINITE_VALUE`), an invalid `det_order`
/// (`INVALID_DET_ORDER`), more than 12 series
/// (`UNSUPPORTED_SERIES_COUNT`), insufficient observations
/// (`INSUFFICIENT_OBSERVATIONS`), a singular auxiliary design
/// (`SINGULAR_DESIGN`), a singular moment matrix
/// (`SINGULAR_RESIDUAL_COVARIANCE`), an exceeded work/design/output
/// cap, or a non-finite result (an eigenvalue at or above 1). It
/// never panics.
#[wasm_bindgen]
pub fn johansen_cointegration_series(
    endog: &[f64],
    n_series: u32,
    k_ar_diff: u32,
    det_order: i32,
) -> Result<Vec<f64>, JsValue> {
    compute_johansen_cointegration(endog, n_series, k_ar_diff, det_order).map_err(to_js_value)
}

/// Fit a VECM over a flat multi-column matrix by the two-step
/// reduced-rank maximum-likelihood estimator (contract §10.19;
/// statsmodels `VECM(endog, exog, k_ar_diff=...,
/// coint_rank=..., deterministic=...).fit()`).
///
/// JS inputs: `endog: Float64Array | number[]`, the flat row-major
/// `rows x n_series` observation matrix (the §10.15 matrix convention:
/// observation order, no timestamp axis); `n_series: number` (`>= 1`);
/// `exog: Float64Array | number[]`, an optional flat row-major
/// `rows x n_exog` matrix (`n_exog = 0` means no exogenous columns and
/// `exog` must be empty); `k_ar_diff: number` (`>= 0`), the number of
/// lagged differences (`k_ar = k_ar_diff + 1` lags in levels);
/// `coint_rank: number` (`0..=n_series`), the rank of the
/// cointegration matrix `Pi = alpha beta'`; and `deterministic:
/// string`, the statsmodels `VECM` deterministic-term spelling
/// (trimmed, case-sensitive): `""`/`"n"`/`"nc"` none, `"co"` constant
/// outside the cointegration relation, `"ci"` constant inside it,
/// `"lo"` linear trend outside, `"li"` linear trend inside, and the
/// combinations `"coli"`, `"cili"`, `"colo"`, `"cilo"`.
///
/// Returns a flat array, in order:
/// 1. `beta`: `n_series * coint_rank`, row-major `n_series x r`,
///    normalised so its first `r` rows are the identity (statsmodels
///    `beta`);
/// 2. `det_coef_coint`: `d * coint_rank`, row-major `d x r`, the
///    deterministic coefficients inside the relation (`d` is 1 for a
///    `"ci"` constant and/or 1 for an `"li"` trend; statsmodels
///    `det_coef_coint`);
/// 3. `alpha`: `n_series * coint_rank`, row-major (statsmodels
///    `alpha`);
/// 4. `gamma`: `n_series * n_series * k_ar_diff`, row-major
///    `n_series x (n_series * k_ar_diff)`, lag-major columns within each
///    equation (statsmodels `gamma`);
/// 5. `det_coef`: `n_series * d_out`, row-major, the coefficients on the
///    deterministic terms outside the relation (`d_out` is 1 for a
///    `"co"` constant and/or 1 for a `"lo"` trend, constant first;
///    statsmodels `det_coef`);
/// 6. `exog_coefs`: `n_series * n_exog`, row-major (statsmodels
///    `exog_coefs`);
/// 7. `sigma_u`: `n_series * n_series`, row-major maximum-likelihood
///    residual covariance (divisor `T`; statsmodels `sigma_u`);
/// 8. `aic, bic, hqic`: the information criteria
///    `ln|sigma_u| + c * m / T` with `c = 2`, `ln T` and
///    `2 ln(ln T)`, and the VECM free-parameter count
///    `m = k_ar_diff*K^2 + K*(d_out + n_exog) + 2*K*r - r^2 + d*r`.
///
/// Validation order: matrix shape (`n_series >= 1`, non-empty,
/// `endog.len()` divisible by `n_series`), finite `endog` entries,
/// `exog` shape/finiteness, the deterministic string, `coint_rank <=
/// n_series` (`INVALID_COINT_RANK`), observation sufficiency
/// (`T = rows - k_ar > k_ar_diff * n_series + d_out + n_exog`), then the
/// work budget, the design cap and the output cap. The deterministic
/// work is budgeted at 40,000,000 units (`TooMuchWork`), the aggregate
/// QR work also at 40,000,000 (`MAX_QR_WORK`), the augmented design at
/// 1,000,000 entries (`DesignTooLarge`) and the flat output at
/// 1,000,000 entries (`TooManyEntries`), all checked before the heavy
/// computation.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape (`INVALID_VAR_SHAPE`), an empty matrix, a
/// non-finite input (`NON_FINITE_VALUE`), an invalid `exog` shape
/// (`INVALID_EXOG_SHAPE`), an unknown deterministic string
/// (`UNKNOWN_DETERMINISTIC`), a rank above `n_series`
/// (`INVALID_COINT_RANK`), insufficient observations
/// (`INSUFFICIENT_OBSERVATIONS`), a singular auxiliary design
/// (`SINGULAR_DESIGN`), a singular moment matrix or residual
/// covariance (`SINGULAR_RESIDUAL_COVARIANCE`), an exceeded
/// work/design/output cap, or a non-finite result. It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "the export mirrors the ticket's flat VECM signature (matrix, exog matrix, lag order, rank, deterministic terms)"
)]
#[wasm_bindgen]
pub fn vecm_fit_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    k_ar_diff: u32,
    coint_rank: u32,
    deterministic: &str,
) -> Result<Vec<f64>, JsValue> {
    let fit = compute_vecm_fit(
        endog,
        n_series,
        exog,
        n_exog,
        k_ar_diff,
        coint_rank,
        deterministic,
    )
    .map_err(to_js_value)?;
    Ok(fit.into_flat())
}

/// Multi-step level forecasts of a VECM (contract §10.19;
/// statsmodels `VECM(...).fit().predict(steps, exog_fc=...)`).
///
/// JS inputs: as [`vecm_fit_series`] plus `steps: number` (`>= 1`) and
/// `exog_future: Float64Array | number[]`, the flat row-major
/// `steps x n_exog` future exogenous matrix (required when `n_exog > 0`
/// and empty otherwise).
///
/// Returns `steps * n_series` forecasts, step-major (step `h` then
/// series `0..n_series`) for steps `1..=steps` after the last observed
/// row. The fitted VECM is converted to its level VAR(`k_ar`)
/// representation and iterated from the last `k_ar` observed rows:
/// `y_{T+h} = sum_i A_i y_{T+h-i} + deterministic_h`, with the
/// deterministic terms continued exactly as statsmodels does - the
/// outside constant, the inside constant through `alpha`, the continued
/// linear trend for `"lo"`/`"li"` (`n_obs + 1 + h` / `n_obs + h` with
/// `h` zero-based) and the caller's future exogenous path - never
/// extrapolated silently.
///
/// Validation order: as [`vecm_fit_series`], then `steps >= 1`,
/// observation sufficiency, `steps * n_series <= 1,000,000` forecast
/// points (`TooManyForecasts`), future-exog shape/finiteness, the
/// prediction work at 40,000,000 units (`TooMuchWork`), and the fit's
/// own work/design budget.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape or non-finite input, an unknown deterministic
/// string, an invalid rank, `steps = 0` (`INVALID_HORIZON`),
/// insufficient observations, an invalid future-exog shape
/// (`INVALID_FUTURE_EXOG_SHAPE`), a singular design or moment matrix, an
/// exceeded work/design/forecast cap, or a non-finite forecast. It
/// never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "the export mirrors the ticket's flat VECM forecast signature (the fit arguments plus the horizon and future exog path)"
)]
#[wasm_bindgen]
pub fn vecm_forecast_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    k_ar_diff: u32,
    coint_rank: u32,
    deterministic: &str,
    steps: u32,
    exog_future: &[f64],
) -> Result<Vec<f64>, JsValue> {
    compute_vecm_forecast(
        endog,
        n_series,
        exog,
        n_exog,
        k_ar_diff,
        coint_rank,
        deterministic,
        steps,
        exog_future,
    )
    .map_err(to_js_value)
}

/// Fit a stationary VARMAX(p, q) over a flat multi-column matrix by
/// multivariate Kalman-filter maximum likelihood (contract §10.20;
/// statsmodels `tsa.statespace.varmax.VARMAX(endog, exog, order=(p, q),
/// trend=...).fit()` with the default unstructured error covariance,
/// no measurement error, and stationarity/invertibility enforced).
///
/// JS inputs: `endog: Float64Array | number[]` is the flat row-major
/// `rows x n_series` matrix (the `feature_selection_series` matrix
/// convention, one row per observation), `n_series: number` its column
/// count (`>= 1`), `exog: Float64Array | number[]` an optional flat
/// row-major `rows x n_exog` matrix (`n_exog = 0` means no exogenous
/// columns and `exog` must be empty), `ar_order: number` the AR order
/// `p >= 1`, `ma_order: number` the MA order `q >= 0`, and `trend:
/// string` the statsmodels `VARMAX` trend spelling (trimmed,
/// case-sensitive): `""`/`"n"` none, `"c"` constant, `"t"` linear
/// trend, `"ct"`/`"tc"` both (the trend row of observation `t` is
/// `(t + 1)^power`, `trend_offset = 1`).
///
/// Returns a flat array:
/// 1. `params`: `m = n_series*d + p*n_series^2 + q*n_series^2 +
///    n_exog*n_series + n_series*(n_series+1)/2` entries in the
///    statsmodels order `[trend, ar, ma, exog, chol]`:
///    `trend` equation-major with the trend powers inner (constant
///    before linear), `ar` and `ma` equation-major then lag then source
///    series (`ar[j, i, l]` on `y_{t-i-1, l}` in equation `j`), `exog`
///    equation-major then exogenous column, and `chol` the row-major
///    lower triangle of the Cholesky factor `L` of the innovation
///    covariance (`Sigma = L L'`, positive diagonal);
/// 2. `bse`: `m` standard errors (square roots of the inverse observed
///    information diagonal; statsmodels' default `bse` is the
///    outer-product-of-gradients estimator);
/// 3. `log_likelihood, aic, bic, hqic`: the Gaussian likelihood and
///    `AIC = -2 l + 2 m`, `BIC = -2 l + m log n`,
///    `HQIC = -2 l + 2 log(log n) m` over `n` rows.
///
/// Validation order: matrix shape (`n_series >= 1`, non-empty,
/// `endog.len()` divisible by `n_series`), finite `endog` entries,
/// `exog` shape/finiteness, the trend string, `p >= 1`
/// (`INVALID_VARMAX_ORDER`), then observation sufficiency
/// (`rows > max(p, 1) + q` and `rows * n_series > m`), then the output
/// cap and the fit work budget. One fit is bounded by
/// `MAX_VARMAX_FIT_VISITS` (400,000,000 units of multivariate Kalman
/// work) checked before optimisation.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for an
/// invalid matrix shape (`INVALID_VAR_SHAPE`), an empty matrix, a
/// non-finite input, an invalid `exog` shape, an unknown trend
/// (`UNKNOWN_TREND`), `p = 0` (`INVALID_VARMAX_ORDER`), insufficient
/// observations, a singular starting residual covariance
/// (`SINGULAR_RESIDUAL_COVARIANCE`), an exceeded work/output cap, a
/// non-finite likelihood (`NON_FINITE_RESULT`), or an estimate on the
/// stationarity boundary (`NON_STATIONARY_SYSTEM`). It never panics.
#[allow(
    clippy::too_many_arguments,
    reason = "the export mirrors the ticket's flat VARMAX signature (matrix, exog matrix, orders, trend)"
)]
#[wasm_bindgen]
pub fn varmax_fit_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    ar_order: u32,
    ma_order: u32,
    trend: &str,
) -> Result<Vec<f64>, JsValue> {
    compute_varmax_fit(endog, n_series, exog, n_exog, ar_order, ma_order, trend)
        .map_err(to_js_value)
}

/// Multi-step forecasts of a stationary VARMAX(p, q) (contract §10.20;
/// statsmodels `VARMAX(...).fit().get_forecast(steps, exog=...).conf_int()`).
///
/// JS inputs: as [`varmax_fit_series`] plus `steps: number` (`>= 1`),
/// `exog_future: Float64Array | number[]`, the flat row-major
/// `steps x n_exog` future exogenous matrix (one row per forecast step;
/// required when `n_exog > 0` and must be empty otherwise), and
/// `alpha: number` (`0` = no intervals; a finite `0 < alpha < 1`
/// appends prediction intervals at level `1 - alpha`).
///
/// Returns `steps * n_series` forecasts, step-major (step `h` then
/// series `0..n_series`), for steps `1..=steps` after the last observed
/// row, propagated from the filtered state at the end of the sample with
/// the caller's future exogenous path and the trend continued as
/// `(n + h)^power`. When `0 < alpha < 1` the flat array is
/// `[forecasts, lower, upper]` (`3 * steps * n_series` entries): each
/// half-width is `z_{1-alpha/2} * sqrt(diag(Z P_h Z'))` from the exact
/// Gaussian forecast-error covariance (no observation noise in this
/// model).
///
/// Validation order: as [`varmax_fit_series`], then `steps >= 1`,
/// `steps * n_series <= 1,000,000` forecast points, future-exog
/// shape/finiteness, `alpha` (`0` or in `(0, 1)`), the interval output
/// cap (`3 * steps * n_series <= 1,000,000` entries when intervals are
/// requested), then the fit and forecast work budget.
///
/// # Errors
///
/// Returns `Err` (thrown in JS as a `[CODE] <message>` string) for
/// every [`varmax_fit_series`] error, `steps = 0` (`INVALID_HORIZON`),
/// an invalid future-exog shape (`INVALID_FUTURE_EXOG_SHAPE`), an
/// invalid `alpha` (`INVALID_CONFINT_ALPHA`), an exceeded forecast or
/// interval-output cap, or a non-finite forecast/interval. It never
/// panics.
#[allow(
    clippy::too_many_arguments,
    reason = "the export mirrors the ticket's flat VARMAX forecast signature (the fit arguments plus the horizon, future exog path and interval level)"
)]
#[wasm_bindgen]
pub fn varmax_forecast_series(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    ar_order: u32,
    ma_order: u32,
    trend: &str,
    steps: u32,
    exog_future: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, JsValue> {
    compute_varmax_forecast(
        endog,
        n_series,
        exog,
        n_exog,
        ar_order,
        ma_order,
        trend,
        steps,
        exog_future,
        alpha,
    )
    .map_err(to_js_value)
}
