//! Deterministic property-style boundary sweep for the
//! never-panic / finite-or-error contract across all 91 exports.
//!
//! The crate's headline promise is that every fallible export returns
//! `Ok` with documented-shape finite output or a catchable `Err` —
//! never a panic/abort (which in WASM would kill the JS context
//! uncatchably). Hand-picked unit tests and one static grep test
//! cannot prove that across the many indexing/arithmetic invariants
//! the compute layer relies on, so this module sweeps adversarial
//! inputs through every export:
//!
//! * series shapes: lengths 0/1/2 and boundary lengths,
//!   length mismatches, duplicate/unsorted/all-equal timestamps,
//!   timestamps anchored at `i64::MIN`/`i64::MAX` and spanning the
//!   full `i64` range;
//! * values: NaN, `+inf`/`-inf`, `-0.0`, `+0.0`, `±1e308`,
//!   subnormals, constants, zeros, perfect-linear series;
//! * scalar parameters: lag/period/order/horizon at `0`, `1`,
//!   `n - 1`, `n`, `MAX_FORECAST_POINTS + 1` and `u32::MAX`;
//!   window/step/threshold/bounds at `i64::MIN`/`i64::MAX +- 1`,
//!   `-1`, `0`, `1`;
//! * string parameters: every documented value plus empty,
//!   case-mismatched, whitespace-padded and unknown spellings.
//!
//! Inputs come from a fixed table plus a seeded xorshift64*
//! generator (test code only, no new dependency), so the sweep is
//! fully deterministic: same seed, same cases, every run, on every
//! platform. Each call is asserted to return `Ok` with exactly the
//! documented output length and all-finite entries (plus cheap
//! documented invariants such as ADF `p in [0, 1]`, a ranking
//! permutation, or non-negative forecast metrics), or a catchable
//! `Err` with a non-empty message. A coverage ledger then asserts
//! the sweep was not vacuous: every fallible export produced both
//! `Ok` and `Err` outcomes.
//!
//! The same driver runs natively and under `wasm-pack test --node`.
//! Native cannot call the exported wrappers on their error paths
//! (`JsValue::from_str` is a WASM extern), so the driver is generic
//! over [`SweepApi`]: the native impl calls the internal `compute_*`
//! layer and mirrors the wrappers' flat-output assembly, while the
//! WASM impl calls the real exported functions. The generated cases
//! and assertions are identical in both runs.

use std::collections::BTreeMap;

use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

use super::*;
use crate::arima::*;
use crate::calendar::*;
use crate::error::*;
#[allow(unused_imports)]
use crate::ets::*;
use crate::features::*;
#[allow(unused_imports)]
use crate::forecast::*;
use crate::garch::*;
use crate::johansen::*;
use crate::limits::*;
use crate::missing::*;
use crate::multiseries::*;
use crate::resampling::*;
use crate::rolling::*;
use crate::stats::*;
#[allow(unused_imports)]
use crate::uc::*;
use crate::validation::*;
use crate::var::*;
use crate::varmax::*;
use crate::vecm::*;

/// Fixed seed for the sweep generator (non-zero, as xorshift
/// requires). Changing it changes the seeded cases; the systematic
/// table is seed-independent.
const SWEEP_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Seeded random cases per export, on top of the systematic
/// table x parameter-pool cross-product.
const SEEDED_ITERATIONS: usize = 40;

/// Every fallible export, by name, for the coverage ledger.
const FALLIBLE_EXPORTS: [&str; 88] = [
    "placeholder_summary",
    "placeholder_mean",
    "placeholder_count_in_window",
    "largest_gap_ms",
    "count_gaps_over_ms",
    "rolling_mean_series",
    "downsample_series",
    "upsample_series_linear",
    "impute_series",
    "interpolate_series",
    "upsample_series",
    "descriptive_stats_series",
    "rolling_std_series",
    "autocorrelation_series",
    "partial_autocorrelation_series",
    "augmented_dickey_fuller_series",
    "granger_causality_series",
    "seasonal_decompose_series",
    "stl_decompose_series",
    "mstl_decompose_series",
    "lag_features_series",
    "differenced_series",
    "rolling_features_series",
    "dominant_fft_series",
    "feature_selection_series",
    "rfe_series",
    "seasonal_naive_forecast_series",
    "simple_exponential_smoothing_forecast_series",
    "holt_forecast_series",
    "holt_winters_forecast_series",
    "ar_forecast_series",
    "theta_forecast_series",
    "forecast_backtest_series",
    "ets_forecast_series",
    "unobserved_components_forecast_series",
    "seasonal_naive_forecast_options_series",
    "simple_exponential_smoothing_forecast_options_series",
    "holt_forecast_options_series",
    "holt_winters_forecast_options_series",
    "ar_forecast_options_series",
    "arima_forecast_series",
    "ar_exog_forecast_series",
    "ar_direct_forecast_series",
    "residual_diagnostics_series",
    "infer_frequency_series",
    "has_regular_grid_series",
    "iso_timestamp_to_epoch_ms",
    "zoned_timestamp_to_epoch_ms",
    "epoch_ms_to_iso_timestamp",
    "business_day_grid_series",
    "resample_onto_inferred_grid_series",
    "sort_series",
    "deduplicate_series",
    "concat_series",
    "merge_series",
    "align_series",
    "align_series_onto_inferred_grid",
    "rolling_mean_window_series",
    "rolling_std_window_series",
    "rolling_features_window_series",
    "ewma_series",
    "ewma_std_series",
    "calendar_sine_series",
    "multi_series_feature_selection_series",
    "lag_lead_features_series",
    "calendar_features_series",
    "scale_matrix_series",
    "one_hot_encode_series",
    "rolling_features_selected_series",
    "rolling_features_window_selected_series",
    "welch_psd_series",
    "spectrogram_series",
    "dominant_windowed_fft_series",
    "lomb_scargle_series",
    "johansen_cointegration_series",
    "var_fit_series",
    "var_select_order_series",
    "var_forecast_series",
    "var_irf_fevd_series",
    "vecm_fit_series",
    "vecm_forecast_series",
    "varmax_fit_series",
    "varmax_forecast_series",
    "arch_lm_test_series",
    "garch_volatility_series",
    "gjr_garch_volatility_series",
    "egarch_volatility_series",
    "zivot_andrews_test_series",
];

/// `i64` scalar parameters (windows, bounds, thresholds, steps) at
/// both range ends and around zero.
const WINDOW_POOL: [i64; 12] = [
    i64::MIN,
    i64::MIN + 1,
    -1_000,
    -1,
    0,
    1,
    2,
    10,
    1_000,
    2_000,
    i64::MAX - 1,
    i64::MAX,
];

/// Systematic half-open bound pairs for `placeholder_count_in_window`.
const WINDOW_BOUND_PAIRS: [(i64, i64); 14] = [
    (i64::MIN, i64::MAX),
    (i64::MIN, i64::MIN + 1),
    (i64::MAX - 1, i64::MAX),
    (i64::MAX, i64::MAX),
    (0, 0),
    (0, 1),
    (-1, 0),
    (1_000, 1_000),
    (2_000, 1_000),
    (0, 3_000),
    (1_000, 3_000),
    (i64::MIN, 0),
    (0, i64::MAX),
    (-1_000, 1_000),
];

/// Systematic `(start_ms, end_ms, bucket_ms)` triples for downsampling.
const DOWNSAMPLE_TUPLES: [(i64, i64, i64); 16] = [
    (0, 3_000, 1_000),
    (0, 3_000, 1),
    (0, 3_000, 0),
    (0, 3_000, -1),
    (3_000, 0, 1_000),
    (0, 0, 1_000),
    (i64::MIN, i64::MAX, 1),
    (i64::MIN, i64::MAX, i64::MAX),
    (i64::MIN, i64::MIN + 1, 1),
    (i64::MAX - 1, i64::MAX, 1),
    (i64::MAX, i64::MAX, 1),
    (0, 1, i64::MAX),
    (-1_000, 1_000, 1_000),
    (0, 2_000, 999),
    (0, 3_000, 3_000),
    (0, 3_000, 3_001),
];

/// Systematic `(grid_start_ms, grid_end_ms, grid_step_ms, max_gap_ms)`
/// tuples for upsampling.
const UPSAMPLE_TUPLES: [(i64, i64, i64, i64); 16] = [
    (0, 2_001, 1_000, 2_000),
    (0, 3_000, 1, i64::MAX),
    (0, 3_000, 0, 0),
    (0, 3_000, -1, 0),
    (0, 3_000, 1_000, -1),
    (0, 3_000, 1_000, 0),
    (3_000, 0, 1_000, 0),
    (0, 0, 1, 0),
    (i64::MIN, i64::MAX, i64::MAX, 0),
    (i64::MIN, i64::MAX, 1, i64::MAX),
    (i64::MIN, i64::MIN + 1, 1, 0),
    (i64::MAX - 1, i64::MAX, 1, 5),
    (i64::MAX, i64::MAX, 1, 0),
    (-1_000, 1_000, 500, 2_000),
    (0, 1, 1, 0),
    (0, 3_001, 1_000, 999),
];

const SUMMARY_OPTIONS: [&str; 10] = [
    "",
    "summary",
    "mean",
    " mean ",
    " summary ",
    "SUMMARY",
    "Mean",
    "median",
    "mean;summary",
    " ",
];

const AGGREGATIONS_ALL: [&str; 8] = ["mean", "sum", "min", "max", "count", "", "MEAN", "median"];

const IMPUTE_METHODS_ALL: [&str; 6] = [
    "forward_fill",
    "back_fill",
    "zero_fill",
    "",
    "FORWARD_FILL",
    "ffill",
];

const INTERPOLATION_KINDS_ALL: [&str; 7] = [
    "linear",
    "nearest",
    "previous",
    "next",
    "cubic_spline",
    "",
    "quadratic",
];

const REGRESSIONS_ALL: [&str; 8] = ["c", "ct", "ctt", "n", "", "C", "cttt", "constant"];

const SEASONAL_MODELS_ALL: [&str; 5] = ["additive", "multiplicative", "", "Additive", "geometric"];

const SELECTION_METHODS_ALL: [&str; 8] = [
    "pearson",
    "spearman",
    "f_regression",
    "mutual_info",
    "",
    "PEARSON",
    "kendall",
    " pearson ",
];

const CONSTANT_POOL: [f64; 8] = [0.0, -0.0, 1.0, 5.0, -3.25, 1e308, -1e308, 1e-300];

const ROLLING_KINDS_ALL: [&str; 7] = [
    "trailing_count",
    "centred",
    "centered",
    "forward",
    "",
    "CENTRED",
    "trailing",
];

const COUNT_WINDOWS_ALL: [(u32, u32); 13] = [
    (1, 1),
    (2, 1),
    (2, 2),
    (3, 2),
    (3, 3),
    (4, 4),
    (5, 3),
    (0, 1),
    (3, 0),
    (3, 4),
    (10, 7),
    (u32::MAX, 1),
    (u32::MAX, u32::MAX),
];

const EWMA_MODES_ALL: [&str; 6] = ["alpha", "span", "halflife", "", "ALPHA", "decay"];

const EWMA_PARAMETERS_ALL: [f64; 9] = [
    0.5,
    1.0,
    0.0,
    -1.0,
    2.0,
    11.0,
    1e308,
    f64::NAN,
    f64::INFINITY,
];

/// Deterministic xorshift64* generator (test code only). The
/// modulo reduction in [`XorShift64Star::below`] is biased, which
/// is irrelevant for case generation; determinism is what matters.
struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    fn new(seed: u64) -> Self {
        assert!(seed != 0, "xorshift state must be non-zero");
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "below(0) has no valid result");
        let bound64 = u64::try_from(bound).unwrap_or(u64::MAX);
        usize::try_from(self.next_u64() % bound64).unwrap_or(0)
    }

    fn coin(&mut self) -> bool {
        self.below(2) == 0
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        assert!(!items.is_empty(), "cannot pick from an empty pool");
        let index = self.below(items.len());
        items
            .get(index)
            .unwrap_or_else(|| items.first().expect("non-empty checked above"))
    }
}

/// Small exact-enough integer-to-float conversion for generated
/// counts/values (all magnitudes here are far below 2^53).
#[allow(
    clippy::cast_precision_loss,
    reason = "sweep counts and drawn integers are tiny relative to 2^53"
)]
fn f64_of_usize(value: usize) -> f64 {
    value as f64
}

fn len128(value: usize) -> u128 {
    u128::try_from(value).unwrap_or(u128::MAX)
}

/// Per-export ok/err ledger proving the sweep exercised both
/// outcomes for every fallible export.
#[derive(Default)]
struct Coverage {
    ok: BTreeMap<&'static str, usize>,
    err: BTreeMap<&'static str, usize>,
}

impl Coverage {
    fn record(&mut self, export: &'static str, ok: bool) {
        let slot = if ok {
            self.ok.entry(export).or_insert(0)
        } else {
            self.err.entry(export).or_insert(0)
        };
        *slot += 1;
    }

    fn assert_non_vacuous(&self) {
        let mut total = 0_usize;
        for name in FALLIBLE_EXPORTS {
            let ok = self.ok.get(name).copied().unwrap_or(0);
            let err = self.err.get(name).copied().unwrap_or(0);
            total += ok + err;
            assert!(
                ok >= 3 && err >= 3,
                "boundary sweep coverage for {name}: {ok} ok, {err} err \
                 (need at least 3 of each so the sweep cannot pass vacuously)"
            );
        }
        let version_ok = self.ok.get("crate_version").copied().unwrap_or(0);
        assert!(version_ok >= 1, "crate_version was never swept");
        assert!(
            total >= 1_000,
            "boundary sweep made only {total} fallible-export calls"
        );
        eprintln!(
            "boundary sweep: {total} fallible calls; ok={:?} err={:?}",
            self.ok, self.err
        );
    }
}

/// Assert the finite-or-error contract for a `Vec<f64>`-returning
/// call: `Ok` must have exactly `expected_len` entries (when given)
/// and every entry finite; `Err` must carry a non-empty message.
/// Returns the output for further documented-invariant checks.
fn check_vec(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<Vec<f64>, String>,
    expected_len: Option<u128>,
) -> Option<Vec<f64>> {
    match result {
        Ok(values) => {
            coverage.record(export, true);
            if let Some(expected) = expected_len {
                assert_eq!(
                    len128(values.len()),
                    expected,
                    "{context}: {export} returned {} entries, expected {expected}",
                    values.len()
                );
            }
            assert!(
                values.iter().all(|value| value.is_finite()),
                "{context}: {export} returned a non-finite entry in {values:?}"
            );
            Some(values)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

/// Backtest variant of [`check_vec`]: fold blocks and the MAE/RMSE
/// aggregates must be finite, but the final MAPE slot may be the
/// documented unavailable marker `NaN` (a zero scored actual makes
/// MAPE undefined). A NaN MAPE is accepted only when some fold's
/// recovered actual (`forecast + error`) really is zero, so the
/// sentinel can never hide an unrelated non-finite result.
fn check_backtest_vec(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<Vec<f64>, String>,
) -> Option<Vec<f64>> {
    match result {
        Ok(values) => {
            coverage.record(export, true);
            assert!(
                values.len() >= 5 + 3,
                "{context}: at least one fold block plus aggregates"
            );
            assert_eq!(
                (values.len() - 3) % 5,
                0,
                "{context}: flat layout is fold blocks followed by 3 aggregates"
            );
            let (folds, aggregates) = values.split_at(values.len() - 3);
            assert!(
                folds.iter().all(|value| value.is_finite()),
                "{context}: a fold entry is not finite: {folds:?}"
            );
            assert!(
                aggregates[0].is_finite() && aggregates[1].is_finite(),
                "{context}: MAE/RMSE must stay finite: {aggregates:?}"
            );
            if aggregates[2].is_nan() {
                let has_zero_actual = folds
                    .as_chunks::<5>()
                    .0
                    .iter()
                    .any(|fold| (fold[1] + fold[2] == 0.0) || (fold[3] + fold[4] == 0.0));
                assert!(
                    has_zero_actual,
                    "{context}: MAPE is NaN but no scored actual is zero"
                );
            } else {
                assert!(
                    aggregates[2].is_finite(),
                    "{context}: MAPE must be finite or the unavailable marker NaN"
                );
            }
            Some(values)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

fn check_f64(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<f64, String>,
) -> Option<f64> {
    match result {
        Ok(value) => {
            coverage.record(export, true);
            assert!(
                value.is_finite(),
                "{context}: {export} returned non-finite {value}"
            );
            Some(value)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

fn check_i64(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<i64, String>,
) -> Option<i64> {
    match result {
        Ok(value) => {
            coverage.record(export, true);
            Some(value)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

fn check_u32(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<u32, String>,
) -> Option<u32> {
    match result {
        Ok(value) => {
            coverage.record(export, true);
            Some(value)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

fn check_string(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<String, String>,
) -> Option<String> {
    match result {
        Ok(value) => {
            coverage.record(export, true);
            Some(value)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

fn check_bool(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<bool, String>,
) -> Option<bool> {
    match result {
        Ok(value) => {
            coverage.record(export, true);
            Some(value)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

fn check_i64_vec(
    coverage: &mut Coverage,
    export: &'static str,
    context: &str,
    result: Result<Vec<i64>, String>,
) -> Option<Vec<i64>> {
    match result {
        Ok(values) => {
            coverage.record(export, true);
            assert!(
                values.windows(2).all(|pair| match pair {
                    [previous, current] => current > previous,
                    _ => true,
                }),
                "{context}: {export} grid is not strictly increasing: {values:?}"
            );
            Some(values)
        }
        Err(error) => {
            coverage.record(export, false);
            assert!(
                !error.is_empty(),
                "{context}: {export} returned an empty error message"
            );
            None
        }
    }
}

/// Normalized boundary used by the sweep driver. Each method mirrors
/// one exported function but renders errors as `String`, so one
/// driver serves both the native (`compute_*`) and WASM (exported)
/// runs with identical cases and assertions.
trait SweepApi {
    fn placeholder_summary(
        timestamps_ms: &[i64],
        values: &[f64],
        options: &str,
    ) -> Result<String, String>;
    fn placeholder_mean(values: Vec<f64>) -> Result<f64, String>;
    fn placeholder_count_in_window(
        timestamps_ms: &[i64],
        start_ms: i64,
        end_ms: i64,
    ) -> Result<u32, String>;
    fn largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, String>;
    fn count_gaps_over_ms(timestamps_ms: &[i64], threshold_ms: i64) -> Result<u32, String>;
    fn rolling_mean_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String>;
    fn downsample_series(
        timestamps_ms: &[i64],
        values: &[f64],
        start_ms: i64,
        end_ms: i64,
        bucket_ms: i64,
        aggregation: &str,
    ) -> Result<Vec<f64>, String>;
    fn upsample_series_linear(
        timestamps_ms: &[i64],
        values: &[f64],
        grid_start_ms: i64,
        grid_end_ms: i64,
        grid_step_ms: i64,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String>;
    fn impute_series(
        timestamps_ms: &[i64],
        values: &[f64],
        method: &str,
    ) -> Result<Vec<f64>, String>;
    fn interpolate_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String>;
    fn upsample_series(
        timestamps_ms: &[i64],
        values: &[f64],
        grid_start_ms: i64,
        grid_end_ms: i64,
        grid_step_ms: i64,
        max_gap_ms: i64,
        kind: &str,
    ) -> Result<Vec<f64>, String>;
    fn descriptive_stats_series(
        timestamps_ms: &[i64],
        values: &[f64],
        ddof: u32,
        bias_corrected: bool,
    ) -> Result<Vec<f64>, String>;
    fn rolling_std_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String>;
    fn autocorrelation_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        adjusted: bool,
        fft: bool,
        alpha: f64,
        bartlett_confint: bool,
    ) -> Result<Vec<f64>, String>;
    fn partial_autocorrelation_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        method: &str,
        alpha: f64,
    ) -> Result<Vec<f64>, String>;
    fn augmented_dickey_fuller_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        regression: &str,
        autolag: &str,
        exog: &[f64],
        n_exog: u32,
    ) -> Result<Vec<f64>, String>;
    fn kpss_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        regression: &str,
        nlags_mode: &str,
        nlags: u32,
    ) -> Result<Vec<f64>, String>;
    fn phillips_perron_series(
        timestamps_ms: &[i64],
        values: &[f64],
        regression: &str,
        lags_mode: &str,
        lags: u32,
    ) -> Result<Vec<f64>, String>;
    fn zivot_andrews_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        regression: &str,
        autolag: &str,
        trim: f64,
    ) -> Result<Vec<f64>, String>;
    fn arch_lm_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lags: u32,
    ) -> Result<Vec<f64>, String>;
    fn garch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String>;
    fn gjr_garch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String>;
    fn egarch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String>;
    fn granger_causality_series(
        timestamps_ms: &[i64],
        y: &[f64],
        x: &[f64],
        max_lag: u32,
    ) -> Result<Vec<f64>, String>;
    fn seasonal_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        model: &str,
        two_sided: bool,
        extrapolate_trend: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the exported STL signature (series plus seven scalar options)"
    )]
    fn stl_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        seasonal: u32,
        trend: u32,
        low_pass: u32,
        robust: bool,
        inner_iter: u32,
        outer_iter: u32,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the exported MSTL signature (series, period list, window list and five scalar options)"
    )]
    fn mstl_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        periods: &[u32],
        seasonal: &[u32],
        trend: u32,
        low_pass: u32,
        iterate: u32,
        inner_iter: u32,
        outer_iter: u32,
    ) -> Result<Vec<f64>, String>;
    fn lag_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
    ) -> Result<Vec<f64>, String>;
    fn differenced_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lag: u32,
    ) -> Result<Vec<f64>, String>;
    fn rolling_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String>;
    fn rolling_mean_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String>;
    fn rolling_std_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String>;
    fn rolling_features_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String>;
    fn ewma_series(
        timestamps_ms: &[i64],
        values: &[f64],
        mode: &str,
        parameter: f64,
        adjust: bool,
    ) -> Result<Vec<f64>, String>;
    fn ewma_std_series(
        timestamps_ms: &[i64],
        values: &[f64],
        mode: &str,
        parameter: f64,
        adjust: bool,
    ) -> Result<Vec<f64>, String>;
    fn dominant_fft_series(timestamps_ms: &[i64], values: &[f64]) -> Result<Vec<f64>, String>;
    fn feature_selection_series(
        features: &[f64],
        target: &[f64],
        n_features: u32,
        method: &str,
    ) -> Result<Vec<f64>, String>;
    fn multi_series_feature_selection_series(
        values: &[f64],
        n_series: u32,
        target_index: u32,
        method: &str,
    ) -> Result<Vec<f64>, String>;
    fn rfe_series(
        features: &[f64],
        target: &[f64],
        n_features: u32,
        k: Option<u32>,
    ) -> Result<Vec<f64>, String>;
    fn calendar_sine_series(
        timestamps_ms: &[i64],
        period: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String>;
    fn lag_lead_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lags: &[u32],
        leads: &[u32],
    ) -> Result<Vec<f64>, String>;
    fn calendar_features_series(
        timestamps_ms: &[i64],
        features: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String>;
    fn scale_matrix_series(
        fit_features: &[f64],
        features: &[f64],
        n_features: u32,
        method: &str,
    ) -> Result<Vec<f64>, String>;
    fn one_hot_encode_series(
        fit_values: &[f64],
        values: &[f64],
        n_features: u32,
    ) -> Result<Vec<f64>, String>;
    fn rolling_features_selected_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
        columns: &str,
    ) -> Result<Vec<f64>, String>;
    fn rolling_features_window_selected_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
        columns: &str,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the 8-parameter spectral boundary signatures"
    )]
    fn welch_psd_series(
        timestamps_ms: &[i64],
        values: &[f64],
        fs: f64,
        window: &str,
        nperseg: u32,
        noverlap: u32,
        scaling: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the 8-parameter spectral boundary signatures"
    )]
    fn spectrogram_series(
        timestamps_ms: &[i64],
        values: &[f64],
        fs: f64,
        window: &str,
        nperseg: u32,
        noverlap: u32,
        scaling: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String>;
    fn dominant_windowed_fft_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the 8-parameter Lomb-Scargle boundary signature"
    )]
    fn lomb_scargle_series(
        timestamps_ms: &[i64],
        values: &[f64],
        frequencies: &[f64],
        frequency_start: f64,
        frequency_end: f64,
        frequency_step: f64,
        normalised: bool,
        include_peak: bool,
    ) -> Result<Vec<f64>, String>;
    fn seasonal_naive_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
    ) -> Result<Vec<f64>, String>;
    fn simple_exponential_smoothing_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String>;
    fn holt_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String>;
    fn holt_winters_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        model: &str,
    ) -> Result<Vec<f64>, String>;
    fn ar_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
    ) -> Result<Vec<f64>, String>;
    fn theta_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        deseasonalize: bool,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn forecast_backtest_series(
        timestamps_ms: &[i64],
        values: &[f64],
        model: &str,
        horizon: u32,
        mode: &str,
        initial_train: u32,
        step: u32,
        period: u32,
        order: u32,
    ) -> Result<Vec<f64>, String>;
    fn ets_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        criterion: &str,
        alpha: f64,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn unobserved_components_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        model: &str,
        seasonal_period: u32,
        cycle: bool,
        ar_order: u32,
        horizon: u32,
        alpha: f64,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn seasonal_naive_forecast_options_series(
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
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn simple_exponential_smoothing_forecast_options_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
        transform: &str,
        boxcox_lambda: f64,
        scale: &str,
        detrend: bool,
        deseasonalise: bool,
        seasonal_period: u32,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn holt_forecast_options_series(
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
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn holt_winters_forecast_options_series(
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
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn ar_forecast_options_series(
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
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn arima_forecast_series(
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
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn ar_exog_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
        exog: &[f64],
        n_exog: u32,
        future_exog: &[f64],
        alpha: f64,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep trait mirroring the boundary signature"
    )]
    fn ar_direct_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
        exog: &[f64],
        n_exog: u32,
        future_exog: &[f64],
        alpha: f64,
    ) -> Result<Vec<f64>, String>;
    fn residual_diagnostics_series(
        timestamps_ms: &[i64],
        residuals: &[f64],
        max_lag: u32,
        model_df: u32,
    ) -> Result<Vec<f64>, String>;
    fn infer_frequency_series(timestamps_ms: &[i64], zone: &str) -> Result<String, String>;
    fn has_regular_grid_series(timestamps_ms: &[i64], zone: &str) -> Result<bool, String>;
    fn iso_timestamp_to_epoch_ms(text: &str) -> Result<i64, String>;
    fn zoned_timestamp_to_epoch_ms(text: &str, zone: &str) -> Result<i64, String>;
    fn epoch_ms_to_iso_timestamp(timestamp_ms: i64, zone: &str) -> Result<String, String>;
    fn business_day_grid_series(start_ms: i64, end_ms: i64, zone: &str)
        -> Result<Vec<i64>, String>;
    fn resample_onto_inferred_grid_series(
        timestamps_ms: &[i64],
        values: &[f64],
        zone: &str,
        mode: &str,
        aggregation: &str,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String>;
    fn sort_series(
        timestamps_ms: &[i64],
        values: &[f64],
        direction: &str,
    ) -> Result<Vec<f64>, String>;
    fn deduplicate_series(
        timestamps_ms: &[i64],
        values: &[f64],
        policy: &str,
    ) -> Result<Vec<f64>, String>;
    fn concat_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
    ) -> Result<Vec<f64>, String>;
    fn merge_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        join_mode: &str,
        missing_policy: &str,
    ) -> Result<Vec<f64>, String>;
    fn align_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        grid_timestamps_ms: &[i64],
        missing_policy: &str,
    ) -> Result<Vec<f64>, String>;
    fn align_series_onto_inferred_grid(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        zone: &str,
        missing_policy: &str,
    ) -> Result<Vec<f64>, String>;
    fn var_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
    ) -> Result<Vec<f64>, String>;
    fn var_select_order_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        maxlags: u32,
    ) -> Result<Vec<f64>, String>;
    fn var_forecast_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
        steps: u32,
        exog_future: &[f64],
    ) -> Result<Vec<f64>, String>;
    fn var_irf_fevd_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
        periods: u32,
    ) -> Result<Vec<f64>, String>;
    fn johansen_cointegration_series(
        endog: &[f64],
        n_series: u32,
        k_ar_diff: u32,
        det_order: i32,
    ) -> Result<Vec<f64>, String>;
    fn vecm_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        k_ar_diff: u32,
        coint_rank: u32,
        deterministic: &str,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "the sweep mirrors the export's flat VECM signature (matrix, exog matrix, lag order, rank, deterministic terms, horizon and future exog path)"
    )]
    fn vecm_forecast_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        k_ar_diff: u32,
        coint_rank: u32,
        deterministic: &str,
        steps: u32,
        exog_future: &[f64],
    ) -> Result<Vec<f64>, String>;
    fn varmax_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        ar_order: u32,
        ma_order: u32,
        trend: &str,
    ) -> Result<Vec<f64>, String>;
    #[allow(
        clippy::too_many_arguments,
        reason = "the sweep mirrors the export's flat VARMAX forecast signature (matrix, exog matrix, orders, trend, horizon, future exog path and interval level)"
    )]
    fn varmax_forecast_series(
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
    ) -> Result<Vec<f64>, String>;
}

/// Native API: the internal `compute_*` layer plus the same
/// flat-output assembly the exported wrappers perform. (The
/// exported wrappers themselves cannot run natively: their error
/// path constructs a `JsValue` via a WASM extern.)
struct NativeSweep;

impl SweepApi for NativeSweep {
    fn placeholder_summary(
        timestamps_ms: &[i64],
        values: &[f64],
        options: &str,
    ) -> Result<String, String> {
        // Mirrors the exported wrapper's formatting exactly.
        let summary =
            compute_summary(timestamps_ms, values).map_err(|error| error.boundary_message())?;
        let mode = parse_summary_mode(options).map_err(|error| error.boundary_message())?;
        Ok(match mode {
            SummaryMode::Summary => format!(
                "count={};start_ms={};end_ms={};mean={:.6};min={:.6};max={:.6}",
                summary.count,
                summary.start_ms,
                summary.end_ms,
                summary.mean,
                summary.min,
                summary.max
            ),
            SummaryMode::Mean => format!("mean={:.6}", summary.mean),
        })
    }

    fn placeholder_mean(values: Vec<f64>) -> Result<f64, String> {
        compute_mean(&values).map_err(|error| error.boundary_message())
    }

    fn placeholder_count_in_window(
        timestamps_ms: &[i64],
        start_ms: i64,
        end_ms: i64,
    ) -> Result<u32, String> {
        let count =
            count_in_window(timestamps_ms, start_ms, end_ms).map_err(|e| e.boundary_message())?;
        u32::try_from(count).map_err(|_| SeriesError::CountOutOfRange { count }.boundary_message())
    }

    fn largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, String> {
        compute_largest_gap_ms(timestamps_ms).map_err(|error| error.boundary_message())
    }

    fn count_gaps_over_ms(timestamps_ms: &[i64], threshold_ms: i64) -> Result<u32, String> {
        let count = compute_gap_count_over(timestamps_ms, threshold_ms)
            .map_err(|e| e.boundary_message())?;
        u32::try_from(count).map_err(|_| SeriesError::CountOutOfRange { count }.boundary_message())
    }

    fn rolling_mean_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_mean(timestamps_ms, values, window_ms)
            .map_err(|error| error.boundary_message())
    }

    fn downsample_series(
        timestamps_ms: &[i64],
        values: &[f64],
        start_ms: i64,
        end_ms: i64,
        bucket_ms: i64,
        aggregation: &str,
    ) -> Result<Vec<f64>, String> {
        compute_downsample(
            timestamps_ms,
            values,
            start_ms,
            end_ms,
            bucket_ms,
            aggregation,
        )
        .map(|resampled| resampled.values)
        .map_err(|error| error.boundary_message())
    }

    fn upsample_series_linear(
        timestamps_ms: &[i64],
        values: &[f64],
        grid_start_ms: i64,
        grid_end_ms: i64,
        grid_step_ms: i64,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String> {
        compute_upsample_linear(
            timestamps_ms,
            values,
            grid_start_ms,
            grid_end_ms,
            grid_step_ms,
            max_gap_ms,
        )
        .map(|resampled| resampled.values)
        .map_err(|error| error.boundary_message())
    }

    fn impute_series(
        timestamps_ms: &[i64],
        values: &[f64],
        method: &str,
    ) -> Result<Vec<f64>, String> {
        compute_impute_series(timestamps_ms, values, method)
            .map_err(|error| error.boundary_message())
    }

    fn interpolate_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String> {
        compute_interpolate_series(timestamps_ms, values, kind, max_gap_ms)
            .map_err(|error| error.boundary_message())
    }

    fn upsample_series(
        timestamps_ms: &[i64],
        values: &[f64],
        grid_start_ms: i64,
        grid_end_ms: i64,
        grid_step_ms: i64,
        max_gap_ms: i64,
        kind: &str,
    ) -> Result<Vec<f64>, String> {
        compute_upsample_series(
            timestamps_ms,
            values,
            grid_start_ms,
            grid_end_ms,
            grid_step_ms,
            max_gap_ms,
            kind,
        )
        .map(|resampled| resampled.values)
        .map_err(|error| error.boundary_message())
    }

    fn descriptive_stats_series(
        timestamps_ms: &[i64],
        values: &[f64],
        ddof: u32,
        bias_corrected: bool,
    ) -> Result<Vec<f64>, String> {
        let stats = compute_descriptive_stats(timestamps_ms, values, ddof, bias_corrected)
            .map_err(|e| e.boundary_message())?;
        Ok(vec![
            f64_of_usize(stats.count),
            stats.sum,
            stats.min,
            stats.max,
            stats.mean,
            stats.std,
            stats.skew,
            stats.kurtosis_excess,
        ])
    }

    fn rolling_std_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_std(timestamps_ms, values, window_ms)
            .map_err(|error| error.boundary_message())
    }

    fn autocorrelation_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        adjusted: bool,
        fft: bool,
        alpha: f64,
        bartlett_confint: bool,
    ) -> Result<Vec<f64>, String> {
        compute_autocorrelation(
            timestamps_ms,
            values,
            max_lag,
            adjusted,
            fft,
            alpha,
            bartlett_confint,
        )
        .map_err(|error| error.boundary_message())
    }

    fn partial_autocorrelation_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        method: &str,
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        compute_partial_autocorrelation(timestamps_ms, values, max_lag, method, alpha)
            .map_err(|error| error.boundary_message())
    }

    fn augmented_dickey_fuller_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        regression: &str,
        autolag: &str,
        exog: &[f64],
        n_exog: u32,
    ) -> Result<Vec<f64>, String> {
        let result = compute_augmented_dickey_fuller_options(
            timestamps_ms,
            values,
            max_lag,
            regression,
            autolag,
            exog,
            n_exog,
        )
        .map_err(|error| error.boundary_message())?;
        Ok(vec![
            result.statistic,
            result.p_value,
            result.critical_1pct,
            result.critical_5pct,
            result.critical_10pct,
            result.used_lag as f64,
        ])
    }

    fn kpss_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        regression: &str,
        nlags_mode: &str,
        nlags: u32,
    ) -> Result<Vec<f64>, String> {
        let result = compute_kpss_test(timestamps_ms, values, regression, nlags_mode, nlags)
            .map_err(|error| error.boundary_message())?;
        Ok(vec![
            result.statistic,
            result.p_value,
            result.lags as f64,
            result.critical_values[0],
            result.critical_values[1],
            result.critical_values[2],
            result.critical_values[3],
        ])
    }

    fn phillips_perron_series(
        timestamps_ms: &[i64],
        values: &[f64],
        regression: &str,
        lags_mode: &str,
        lags: u32,
    ) -> Result<Vec<f64>, String> {
        let result = compute_phillips_perron(timestamps_ms, values, regression, lags_mode, lags)
            .map_err(|error| error.boundary_message())?;
        Ok(vec![
            result.statistic,
            result.p_value,
            result.lags as f64,
            result.critical_values[0],
            result.critical_values[1],
            result.critical_values[2],
            result.critical_values[3],
        ])
    }

    fn zivot_andrews_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        regression: &str,
        autolag: &str,
        trim: f64,
    ) -> Result<Vec<f64>, String> {
        let result =
            compute_zivot_andrews(timestamps_ms, values, max_lag, regression, autolag, trim)
                .map_err(|error| error.boundary_message())?;
        Ok(vec![
            result.statistic,
            result.p_value,
            result.critical_1pct,
            result.critical_5pct,
            result.critical_10pct,
            result.used_lag as f64,
            result.break_index as f64,
        ])
    }

    fn arch_lm_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lags: u32,
    ) -> Result<Vec<f64>, String> {
        let result = compute_arch_lm(timestamps_ms, values, lags)
            .map_err(|error| error.boundary_message())?;
        Ok(vec![
            result.statistic,
            result.p_value,
            result.f_statistic,
            result.f_p_value,
            result.lags as f64,
        ])
    }

    fn garch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        let result = compute_garch_volatility(timestamps_ms, values, horizon)
            .map_err(|error| error.boundary_message())?;
        let mut output = vec![
            result.mu,
            result.omega,
            result.alpha,
            result.beta,
            result.persistence,
            result.log_likelihood,
            result.aic,
            result.bic,
        ];
        output.extend(result.conditional_variance);
        output.extend(result.forecasts);
        Ok(output)
    }

    fn gjr_garch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        let result = compute_gjr_garch_volatility(timestamps_ms, values, horizon)
            .map_err(|error| error.boundary_message())?;
        let mut output = vec![
            result.mu,
            result.omega,
            result.alpha,
            result.gamma,
            result.beta,
            result.persistence,
            result.log_likelihood,
            result.aic,
            result.bic,
        ];
        output.extend(result.conditional_variance);
        output.extend(result.forecasts);
        Ok(output)
    }

    fn egarch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        let result = compute_egarch_volatility(timestamps_ms, values, horizon)
            .map_err(|error| error.boundary_message())?;
        let mut output = vec![
            result.mu,
            result.omega,
            result.alpha,
            result.gamma,
            result.beta,
            result.persistence,
            result.log_likelihood,
            result.aic,
            result.bic,
        ];
        output.extend(result.conditional_variance);
        output.extend(result.forecasts);
        Ok(output)
    }

    fn granger_causality_series(
        timestamps_ms: &[i64],
        y: &[f64],
        x: &[f64],
        max_lag: u32,
    ) -> Result<Vec<f64>, String> {
        compute_granger_causality(timestamps_ms, y, x, max_lag)
            .map(|results| results.iter().flat_map(GrangerLagResult::flat).collect())
            .map_err(|error| error.boundary_message())
    }

    fn seasonal_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        model: &str,
        two_sided: bool,
        extrapolate_trend: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String> {
        let decomposition = compute_seasonal_decomposition_options(
            timestamps_ms,
            values,
            period,
            model,
            two_sided,
            extrapolate_trend,
            zone,
        )
        .map_err(|error| error.boundary_message())?;
        let mut output =
            Vec::with_capacity(decomposition.seasonal.len() + 2 * decomposition.trend.len());
        output.extend(&decomposition.seasonal);
        output.extend(&decomposition.trend);
        output.extend(&decomposition.resid);
        Ok(output)
    }

    fn stl_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        seasonal: u32,
        trend: u32,
        low_pass: u32,
        robust: bool,
        inner_iter: u32,
        outer_iter: u32,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())?;
        let mut output = Vec::with_capacity(3 * decomposition.seasonal.len());
        output.extend(&decomposition.seasonal);
        output.extend(&decomposition.trend);
        output.extend(&decomposition.resid);
        Ok(output)
    }

    fn mstl_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        periods: &[u32],
        seasonal: &[u32],
        trend: u32,
        low_pass: u32,
        iterate: u32,
        inner_iter: u32,
        outer_iter: u32,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())?;
        let mut output =
            Vec::with_capacity(decomposition.trend.len() * (decomposition.seasonal.len() + 2));
        output.extend(&decomposition.trend);
        for component in &decomposition.seasonal {
            output.extend(component);
        }
        output.extend(&decomposition.resid);
        Ok(output)
    }

    fn lag_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
    ) -> Result<Vec<f64>, String> {
        compute_lag_features(timestamps_ms, values, max_lag)
            .map_err(|error| error.boundary_message())
    }

    fn differenced_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lag: u32,
    ) -> Result<Vec<f64>, String> {
        compute_differenced(timestamps_ms, values, lag).map_err(|error| error.boundary_message())
    }

    fn rolling_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_features(timestamps_ms, values, window_ms)
            .map_err(|error| error.boundary_message())
    }

    fn rolling_mean_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_mean_window(timestamps_ms, values, kind, window, min_periods)
            .map_err(|error| error.boundary_message())
    }

    fn rolling_std_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_std_window(timestamps_ms, values, kind, window, min_periods)
            .map_err(|error| error.boundary_message())
    }

    fn rolling_features_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_features_window(timestamps_ms, values, kind, window, min_periods)
            .map_err(|error| error.boundary_message())
    }

    fn ewma_series(
        timestamps_ms: &[i64],
        values: &[f64],
        mode: &str,
        parameter: f64,
        adjust: bool,
    ) -> Result<Vec<f64>, String> {
        compute_ewma(timestamps_ms, values, mode, parameter, adjust)
            .map_err(|error| error.boundary_message())
    }

    fn ewma_std_series(
        timestamps_ms: &[i64],
        values: &[f64],
        mode: &str,
        parameter: f64,
        adjust: bool,
    ) -> Result<Vec<f64>, String> {
        compute_ewma_std(timestamps_ms, values, mode, parameter, adjust)
            .map_err(|error| error.boundary_message())
    }

    fn dominant_fft_series(timestamps_ms: &[i64], values: &[f64]) -> Result<Vec<f64>, String> {
        let dominant =
            compute_dominant_fft(timestamps_ms, values).map_err(|e| e.boundary_message())?;
        Ok(vec![
            dominant.period_samples,
            dominant.power,
            f64_of_usize(dominant.bin_index),
            dominant.frequency,
        ])
    }

    fn feature_selection_series(
        features: &[f64],
        target: &[f64],
        n_features: u32,
        method: &str,
    ) -> Result<Vec<f64>, String> {
        let selection = compute_feature_selection(features, target, n_features, method)
            .map_err(|error| error.boundary_message())?;
        let mut output = selection.scores;
        for index in selection.ranking {
            output.push(f64_of_usize(index));
        }
        Ok(output)
    }

    fn multi_series_feature_selection_series(
        values: &[f64],
        n_series: u32,
        target_index: u32,
        method: &str,
    ) -> Result<Vec<f64>, String> {
        let selection = compute_multi_feature_selection(values, n_series, target_index, method)
            .map_err(|error| error.boundary_message())?;
        let mut output = selection.scores;
        for index in selection.ranking {
            output.push(f64_of_usize(index));
        }
        Ok(output)
    }

    fn rfe_series(
        features: &[f64],
        target: &[f64],
        n_features: u32,
        k: Option<u32>,
    ) -> Result<Vec<f64>, String> {
        let elimination = compute_recursive_feature_elimination(features, target, n_features, k)
            .map_err(|error| error.boundary_message())?;
        let mut output: Vec<f64> = elimination.ranking.into_iter().map(f64_of_usize).collect();
        if let Some(support) = elimination.support {
            output.extend(
                support
                    .into_iter()
                    .map(|selected| if selected { 1.0 } else { 0.0 }),
            );
        }
        Ok(output)
    }

    fn seasonal_naive_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        compute_seasonal_naive_forecast(timestamps_ms, values, period, horizon)
            .map(|result| result.into_flat())
            .map_err(|error| error.boundary_message())
    }

    fn simple_exponential_smoothing_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        compute_simple_exponential_smoothing_forecast(timestamps_ms, values, horizon)
            .map(|result| result.into_flat())
            .map_err(|error| error.boundary_message())
    }

    fn holt_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        compute_holt_forecast(timestamps_ms, values, horizon)
            .map(|result| result.into_flat())
            .map_err(|error| error.boundary_message())
    }

    fn holt_winters_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        model: &str,
    ) -> Result<Vec<f64>, String> {
        compute_holt_winters_forecast(timestamps_ms, values, period, horizon, model)
            .map(|result| result.into_flat())
            .map_err(|error| error.boundary_message())
    }

    fn ar_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        compute_ar_forecast(timestamps_ms, values, order, horizon)
            .map(|result| result.into_flat())
            .map_err(|error| error.boundary_message())
    }

    fn theta_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        deseasonalize: bool,
    ) -> Result<Vec<f64>, String> {
        compute_theta_forecast(timestamps_ms, values, period, horizon, deseasonalize)
            .map(|result| result.into_flat())
            .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn forecast_backtest_series(
        timestamps_ms: &[i64],
        values: &[f64],
        model: &str,
        horizon: u32,
        mode: &str,
        initial_train: u32,
        step: u32,
        period: u32,
        order: u32,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())
    }
    fn ets_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        criterion: &str,
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        compute_ets_forecast(timestamps_ms, values, period, horizon, criterion, alpha)
            .map(|result| result.into_flat())
            .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn unobserved_components_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        model: &str,
        seasonal_period: u32,
        cycle: bool,
        ar_order: u32,
        horizon: u32,
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        compute_uc_forecast(
            timestamps_ms,
            values,
            model,
            seasonal_period,
            cycle,
            ar_order,
            horizon,
            alpha,
        )
        .map(|result| result.into_flat())
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn seasonal_naive_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        compute_seasonal_naive_forecast_options(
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
        .map(|result| result.into_flat())
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn simple_exponential_smoothing_forecast_options_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
        transform: &str,
        boxcox_lambda: f64,
        scale: &str,
        detrend: bool,
        deseasonalise: bool,
        seasonal_period: u32,
    ) -> Result<Vec<f64>, String> {
        compute_simple_exponential_smoothing_forecast_options(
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
        .map(|result| result.into_flat())
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn holt_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        compute_holt_forecast_options(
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
        .map(|result| result.into_flat())
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn holt_winters_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        compute_holt_winters_forecast_options(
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
        .map(|result| result.into_flat())
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn ar_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        compute_ar_forecast_options(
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
        .map(|result| result.into_flat())
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn arima_forecast_series(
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
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn ar_exog_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
        exog: &[f64],
        n_exog: u32,
        future_exog: &[f64],
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn ar_direct_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
        exog: &[f64],
        n_exog: u32,
        future_exog: &[f64],
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())
    }

    fn residual_diagnostics_series(
        timestamps_ms: &[i64],
        residuals: &[f64],
        max_lag: u32,
        model_df: u32,
    ) -> Result<Vec<f64>, String> {
        compute_residual_diagnostics(timestamps_ms, residuals, max_lag, model_df)
            .map_err(|error| error.boundary_message())
    }

    fn infer_frequency_series(timestamps_ms: &[i64], zone: &str) -> Result<String, String> {
        compute_infer_frequency(timestamps_ms, zone).map_err(|e| e.boundary_message())
    }

    fn calendar_sine_series(
        timestamps_ms: &[i64],
        period: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String> {
        compute_calendar_sine(timestamps_ms, period, zone).map_err(|e| e.boundary_message())
    }

    fn lag_lead_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lags: &[u32],
        leads: &[u32],
    ) -> Result<Vec<f64>, String> {
        compute_lag_lead_features(timestamps_ms, values, lags, leads)
            .map_err(|e| e.boundary_message())
    }

    fn calendar_features_series(
        timestamps_ms: &[i64],
        features: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String> {
        compute_calendar_features(timestamps_ms, features, zone).map_err(|e| e.boundary_message())
    }

    fn scale_matrix_series(
        fit_features: &[f64],
        features: &[f64],
        n_features: u32,
        method: &str,
    ) -> Result<Vec<f64>, String> {
        compute_scale_matrix(fit_features, features, n_features, method)
            .map_err(|e| e.boundary_message())
    }

    fn one_hot_encode_series(
        fit_values: &[f64],
        values: &[f64],
        n_features: u32,
    ) -> Result<Vec<f64>, String> {
        compute_one_hot_encode(fit_values, values, n_features).map_err(|e| e.boundary_message())
    }

    fn rolling_features_selected_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
        columns: &str,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_features_selected(timestamps_ms, values, window_ms, columns)
            .map_err(|e| e.boundary_message())
    }

    fn rolling_features_window_selected_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
        columns: &str,
    ) -> Result<Vec<f64>, String> {
        compute_rolling_features_window_selected(
            timestamps_ms,
            values,
            kind,
            window,
            min_periods,
            columns,
        )
        .map_err(|e| e.boundary_message())
    }

    fn welch_psd_series(
        timestamps_ms: &[i64],
        values: &[f64],
        fs: f64,
        window: &str,
        nperseg: u32,
        noverlap: u32,
        scaling: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|e| e.boundary_message())
    }

    fn spectrogram_series(
        timestamps_ms: &[i64],
        values: &[f64],
        fs: f64,
        window: &str,
        nperseg: u32,
        noverlap: u32,
        scaling: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|e| e.boundary_message())
    }

    fn dominant_windowed_fft_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String> {
        compute_dominant_windowed_fft(timestamps_ms, values, window, normalised)
            .map_err(|e| e.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep impl mirroring the 8-parameter Lomb-Scargle boundary signature"
    )]
    fn lomb_scargle_series(
        timestamps_ms: &[i64],
        values: &[f64],
        frequencies: &[f64],
        frequency_start: f64,
        frequency_end: f64,
        frequency_step: f64,
        normalised: bool,
        include_peak: bool,
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|e| e.boundary_message())
    }

    fn has_regular_grid_series(timestamps_ms: &[i64], zone: &str) -> Result<bool, String> {
        compute_has_regular_grid(timestamps_ms, zone).map_err(|e| e.boundary_message())
    }

    fn iso_timestamp_to_epoch_ms(text: &str) -> Result<i64, String> {
        compute_iso_timestamp_to_epoch_ms(text).map_err(|e| e.boundary_message())
    }

    fn zoned_timestamp_to_epoch_ms(text: &str, zone: &str) -> Result<i64, String> {
        compute_zoned_timestamp_to_epoch_ms(text, zone).map_err(|e| e.boundary_message())
    }

    fn epoch_ms_to_iso_timestamp(timestamp_ms: i64, zone: &str) -> Result<String, String> {
        compute_epoch_ms_to_iso_timestamp(timestamp_ms, zone).map_err(|e| e.boundary_message())
    }

    fn business_day_grid_series(
        start_ms: i64,
        end_ms: i64,
        zone: &str,
    ) -> Result<Vec<i64>, String> {
        compute_business_day_grid(start_ms, end_ms, zone).map_err(|e| e.boundary_message())
    }

    fn resample_onto_inferred_grid_series(
        timestamps_ms: &[i64],
        values: &[f64],
        zone: &str,
        mode: &str,
        aggregation: &str,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String> {
        compute_resample_onto_inferred_grid(
            timestamps_ms,
            values,
            zone,
            mode,
            aggregation,
            max_gap_ms,
        )
        .map(|resampled| resampled.values)
        .map_err(|error| error.boundary_message())
    }

    fn sort_series(
        timestamps_ms: &[i64],
        values: &[f64],
        direction: &str,
    ) -> Result<Vec<f64>, String> {
        compute_sorted_series(timestamps_ms, values, direction)
            .map(|sorted| sorted.values)
            .map_err(|error| error.boundary_message())
    }

    fn deduplicate_series(
        timestamps_ms: &[i64],
        values: &[f64],
        policy: &str,
    ) -> Result<Vec<f64>, String> {
        compute_deduplicated_series(timestamps_ms, values, policy)
            .map(|deduped| deduped.values)
            .map_err(|error| error.boundary_message())
    }

    fn concat_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
    ) -> Result<Vec<f64>, String> {
        compute_concatenated_series(timestamps_ms, values, series_lengths)
            .map(|concatenated| concatenated.values)
            .map_err(|error| error.boundary_message())
    }

    fn merge_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        join_mode: &str,
        missing_policy: &str,
    ) -> Result<Vec<f64>, String> {
        compute_merged_series(
            timestamps_ms,
            values,
            series_lengths,
            join_mode,
            missing_policy,
        )
        .map(|merged| merged.values)
        .map_err(|error| error.boundary_message())
    }

    fn align_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        grid_timestamps_ms: &[i64],
        missing_policy: &str,
    ) -> Result<Vec<f64>, String> {
        compute_aligned_series(
            timestamps_ms,
            values,
            series_lengths,
            grid_timestamps_ms,
            missing_policy,
        )
        .map(|aligned| aligned.values)
        .map_err(|error| error.boundary_message())
    }

    fn align_series_onto_inferred_grid(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        zone: &str,
        missing_policy: &str,
    ) -> Result<Vec<f64>, String> {
        compute_aligned_onto_inferred_grid(
            timestamps_ms,
            values,
            series_lengths,
            zone,
            missing_policy,
        )
        .map(|aligned| aligned.values)
        .map_err(|error| error.boundary_message())
    }

    fn var_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
    ) -> Result<Vec<f64>, String> {
        let fit = compute_var_fit(endog, n_series, exog, n_exog, order)
            .map_err(|error| error.boundary_message())?;
        let mut output = fit.params;
        output.extend(fit.residuals);
        output.extend(fit.sigma_u);
        output.extend([fit.aic, fit.bic, fit.hqic, fit.fpe]);
        Ok(output)
    }

    fn var_select_order_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        maxlags: u32,
    ) -> Result<Vec<f64>, String> {
        let selection = compute_var_select_order(endog, n_series, exog, n_exog, maxlags)
            .map_err(|error| error.boundary_message())?;
        let mut output = Vec::new();
        for row in &selection.criteria {
            output.extend_from_slice(row);
        }
        for selected in selection.selected {
            output.push(f64_of_usize(selected));
        }
        Ok(output)
    }

    fn var_forecast_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
        steps: u32,
        exog_future: &[f64],
    ) -> Result<Vec<f64>, String> {
        compute_var_forecast(endog, n_series, exog, n_exog, order, steps, exog_future)
            .map_err(|error| error.boundary_message())
    }

    fn var_irf_fevd_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
        periods: u32,
    ) -> Result<Vec<f64>, String> {
        let irfs = compute_var_irf_fevd(endog, n_series, exog, n_exog, order, periods)
            .map_err(|error| error.boundary_message())?;
        let mut output = irfs.irfs;
        output.extend(irfs.fevd);
        Ok(output)
    }

    fn johansen_cointegration_series(
        endog: &[f64],
        n_series: u32,
        k_ar_diff: u32,
        det_order: i32,
    ) -> Result<Vec<f64>, String> {
        compute_johansen_cointegration(endog, n_series, k_ar_diff, det_order)
            .map_err(|error| error.boundary_message())
    }

    fn vecm_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        k_ar_diff: u32,
        coint_rank: u32,
        deterministic: &str,
    ) -> Result<Vec<f64>, String> {
        compute_vecm_fit(
            endog,
            n_series,
            exog,
            n_exog,
            k_ar_diff,
            coint_rank,
            deterministic,
        )
        .map_err(|error| error.boundary_message())
        .map(VecmFit::into_flat)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the sweep mirrors the export's flat VECM signature (matrix, exog matrix, lag order, rank, deterministic terms, horizon and future exog path)"
    )]
    fn vecm_forecast_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        k_ar_diff: u32,
        coint_rank: u32,
        deterministic: &str,
        steps: u32,
        exog_future: &[f64],
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())
    }

    fn varmax_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        ar_order: u32,
        ma_order: u32,
        trend: &str,
    ) -> Result<Vec<f64>, String> {
        compute_varmax_fit(endog, n_series, exog, n_exog, ar_order, ma_order, trend)
            .map_err(|error| error.boundary_message())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the sweep mirrors the export's flat VARMAX forecast signature (matrix, exog matrix, orders, trend, horizon, future exog path and interval level)"
    )]
    fn varmax_forecast_series(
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
    ) -> Result<Vec<f64>, String> {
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
        .map_err(|error| error.boundary_message())
    }
}

/// WASM API: the real exported functions. Never instantiated on
/// native targets (the `#[wasm_bindgen_test]` entry point calling
/// it is stripped there), hence the conditional dead-code allow.
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
struct ExportedSweep;

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
fn js_error_to_string(error: JsValue) -> String {
    error.as_string().unwrap_or_else(|| format!("{error:?}"))
}

#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
impl SweepApi for ExportedSweep {
    fn placeholder_summary(
        timestamps_ms: &[i64],
        values: &[f64],
        options: &str,
    ) -> Result<String, String> {
        super::placeholder_summary(timestamps_ms, values, options).map_err(js_error_to_string)
    }

    fn placeholder_mean(values: Vec<f64>) -> Result<f64, String> {
        super::placeholder_mean(values).map_err(js_error_to_string)
    }

    fn placeholder_count_in_window(
        timestamps_ms: &[i64],
        start_ms: i64,
        end_ms: i64,
    ) -> Result<u32, String> {
        super::placeholder_count_in_window(timestamps_ms, start_ms, end_ms)
            .map_err(js_error_to_string)
    }

    fn largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, String> {
        super::largest_gap_ms(timestamps_ms).map_err(js_error_to_string)
    }

    fn count_gaps_over_ms(timestamps_ms: &[i64], threshold_ms: i64) -> Result<u32, String> {
        super::count_gaps_over_ms(timestamps_ms, threshold_ms).map_err(js_error_to_string)
    }

    fn rolling_mean_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String> {
        super::rolling_mean_series(timestamps_ms, values, window_ms).map_err(js_error_to_string)
    }

    fn downsample_series(
        timestamps_ms: &[i64],
        values: &[f64],
        start_ms: i64,
        end_ms: i64,
        bucket_ms: i64,
        aggregation: &str,
    ) -> Result<Vec<f64>, String> {
        super::downsample_series(
            timestamps_ms,
            values,
            start_ms,
            end_ms,
            bucket_ms,
            aggregation,
        )
        .map_err(js_error_to_string)
    }

    fn upsample_series_linear(
        timestamps_ms: &[i64],
        values: &[f64],
        grid_start_ms: i64,
        grid_end_ms: i64,
        grid_step_ms: i64,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String> {
        super::upsample_series_linear(
            timestamps_ms,
            values,
            grid_start_ms,
            grid_end_ms,
            grid_step_ms,
            max_gap_ms,
        )
        .map_err(js_error_to_string)
    }

    fn impute_series(
        timestamps_ms: &[i64],
        values: &[f64],
        method: &str,
    ) -> Result<Vec<f64>, String> {
        super::impute_series(timestamps_ms, values, method).map_err(js_error_to_string)
    }

    fn interpolate_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String> {
        super::interpolate_series(timestamps_ms, values, kind, max_gap_ms)
            .map_err(js_error_to_string)
    }

    fn upsample_series(
        timestamps_ms: &[i64],
        values: &[f64],
        grid_start_ms: i64,
        grid_end_ms: i64,
        grid_step_ms: i64,
        max_gap_ms: i64,
        kind: &str,
    ) -> Result<Vec<f64>, String> {
        super::upsample_series(
            timestamps_ms,
            values,
            grid_start_ms,
            grid_end_ms,
            grid_step_ms,
            max_gap_ms,
            kind,
        )
        .map_err(js_error_to_string)
    }

    fn descriptive_stats_series(
        timestamps_ms: &[i64],
        values: &[f64],
        ddof: u32,
        bias_corrected: bool,
    ) -> Result<Vec<f64>, String> {
        super::descriptive_stats_series(timestamps_ms, values, ddof, bias_corrected)
            .map_err(js_error_to_string)
    }

    fn rolling_std_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String> {
        super::rolling_std_series(timestamps_ms, values, window_ms).map_err(js_error_to_string)
    }

    fn autocorrelation_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        adjusted: bool,
        fft: bool,
        alpha: f64,
        bartlett_confint: bool,
    ) -> Result<Vec<f64>, String> {
        super::autocorrelation_series(
            timestamps_ms,
            values,
            max_lag,
            adjusted,
            fft,
            alpha,
            bartlett_confint,
        )
        .map_err(js_error_to_string)
    }

    fn partial_autocorrelation_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        method: &str,
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        super::partial_autocorrelation_series(timestamps_ms, values, max_lag, method, alpha)
            .map_err(js_error_to_string)
    }

    fn augmented_dickey_fuller_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        regression: &str,
        autolag: &str,
        exog: &[f64],
        n_exog: u32,
    ) -> Result<Vec<f64>, String> {
        super::augmented_dickey_fuller_series(
            timestamps_ms,
            values,
            max_lag,
            regression,
            autolag,
            exog,
            n_exog,
        )
        .map_err(js_error_to_string)
    }

    fn kpss_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        regression: &str,
        nlags_mode: &str,
        nlags: u32,
    ) -> Result<Vec<f64>, String> {
        super::kpss_test_series(timestamps_ms, values, regression, nlags_mode, nlags)
            .map_err(js_error_to_string)
    }

    fn phillips_perron_series(
        timestamps_ms: &[i64],
        values: &[f64],
        regression: &str,
        lags_mode: &str,
        lags: u32,
    ) -> Result<Vec<f64>, String> {
        super::phillips_perron_series(timestamps_ms, values, regression, lags_mode, lags)
            .map_err(js_error_to_string)
    }

    fn zivot_andrews_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
        regression: &str,
        autolag: &str,
        trim: f64,
    ) -> Result<Vec<f64>, String> {
        super::zivot_andrews_test_series(timestamps_ms, values, max_lag, regression, autolag, trim)
            .map_err(js_error_to_string)
    }

    fn arch_lm_test_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lags: u32,
    ) -> Result<Vec<f64>, String> {
        super::arch_lm_test_series(timestamps_ms, values, lags).map_err(js_error_to_string)
    }

    fn garch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        super::garch_volatility_series(timestamps_ms, values, horizon).map_err(js_error_to_string)
    }

    fn gjr_garch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        super::gjr_garch_volatility_series(timestamps_ms, values, horizon)
            .map_err(js_error_to_string)
    }

    fn egarch_volatility_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        super::egarch_volatility_series(timestamps_ms, values, horizon).map_err(js_error_to_string)
    }

    fn granger_causality_series(
        timestamps_ms: &[i64],
        y: &[f64],
        x: &[f64],
        max_lag: u32,
    ) -> Result<Vec<f64>, String> {
        super::granger_causality_series(timestamps_ms, y, x, max_lag).map_err(js_error_to_string)
    }

    fn seasonal_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        model: &str,
        two_sided: bool,
        extrapolate_trend: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String> {
        super::seasonal_decompose_series(
            timestamps_ms,
            values,
            period,
            model,
            two_sided,
            extrapolate_trend,
            zone,
        )
        .map_err(js_error_to_string)
    }

    fn stl_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        seasonal: u32,
        trend: u32,
        low_pass: u32,
        robust: bool,
        inner_iter: u32,
        outer_iter: u32,
    ) -> Result<Vec<f64>, String> {
        super::stl_decompose_series(
            timestamps_ms,
            values,
            period,
            seasonal,
            trend,
            low_pass,
            robust,
            inner_iter,
            outer_iter,
        )
        .map_err(js_error_to_string)
    }

    fn mstl_decompose_series(
        timestamps_ms: &[i64],
        values: &[f64],
        periods: &[u32],
        seasonal: &[u32],
        trend: u32,
        low_pass: u32,
        iterate: u32,
        inner_iter: u32,
        outer_iter: u32,
    ) -> Result<Vec<f64>, String> {
        super::mstl_decompose_series(
            timestamps_ms,
            values,
            periods,
            seasonal,
            trend,
            low_pass,
            iterate,
            inner_iter,
            outer_iter,
        )
        .map_err(js_error_to_string)
    }

    fn lag_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        max_lag: u32,
    ) -> Result<Vec<f64>, String> {
        super::lag_features_series(timestamps_ms, values, max_lag).map_err(js_error_to_string)
    }

    fn differenced_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lag: u32,
    ) -> Result<Vec<f64>, String> {
        super::differenced_series(timestamps_ms, values, lag).map_err(js_error_to_string)
    }

    fn rolling_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
    ) -> Result<Vec<f64>, String> {
        super::rolling_features_series(timestamps_ms, values, window_ms).map_err(js_error_to_string)
    }

    fn rolling_mean_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String> {
        super::rolling_mean_window_series(timestamps_ms, values, kind, window, min_periods)
            .map_err(js_error_to_string)
    }

    fn rolling_std_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String> {
        super::rolling_std_window_series(timestamps_ms, values, kind, window, min_periods)
            .map_err(js_error_to_string)
    }

    fn rolling_features_window_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
    ) -> Result<Vec<f64>, String> {
        super::rolling_features_window_series(timestamps_ms, values, kind, window, min_periods)
            .map_err(js_error_to_string)
    }

    fn ewma_series(
        timestamps_ms: &[i64],
        values: &[f64],
        mode: &str,
        parameter: f64,
        adjust: bool,
    ) -> Result<Vec<f64>, String> {
        super::ewma_series(timestamps_ms, values, mode, parameter, adjust)
            .map_err(js_error_to_string)
    }

    fn ewma_std_series(
        timestamps_ms: &[i64],
        values: &[f64],
        mode: &str,
        parameter: f64,
        adjust: bool,
    ) -> Result<Vec<f64>, String> {
        super::ewma_std_series(timestamps_ms, values, mode, parameter, adjust)
            .map_err(js_error_to_string)
    }

    fn dominant_fft_series(timestamps_ms: &[i64], values: &[f64]) -> Result<Vec<f64>, String> {
        super::dominant_fft_series(timestamps_ms, values).map_err(js_error_to_string)
    }

    fn feature_selection_series(
        features: &[f64],
        target: &[f64],
        n_features: u32,
        method: &str,
    ) -> Result<Vec<f64>, String> {
        super::feature_selection_series(
            features, target, n_features, method, None, None, None, None,
        )
        .map_err(js_error_to_string)
    }

    fn multi_series_feature_selection_series(
        values: &[f64],
        n_series: u32,
        target_index: u32,
        method: &str,
    ) -> Result<Vec<f64>, String> {
        super::multi_series_feature_selection_series(values, n_series, target_index, method)
            .map_err(js_error_to_string)
    }

    fn rfe_series(
        features: &[f64],
        target: &[f64],
        n_features: u32,
        k: Option<u32>,
    ) -> Result<Vec<f64>, String> {
        super::rfe_series(features, target, n_features, k).map_err(js_error_to_string)
    }

    fn calendar_sine_series(
        timestamps_ms: &[i64],
        period: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String> {
        super::calendar_sine_series(timestamps_ms, period, zone).map_err(js_error_to_string)
    }

    fn lag_lead_features_series(
        timestamps_ms: &[i64],
        values: &[f64],
        lags: &[u32],
        leads: &[u32],
    ) -> Result<Vec<f64>, String> {
        super::lag_lead_features_series(timestamps_ms, values, lags, leads)
            .map_err(js_error_to_string)
    }

    fn calendar_features_series(
        timestamps_ms: &[i64],
        features: &str,
        zone: &str,
    ) -> Result<Vec<f64>, String> {
        super::calendar_features_series(timestamps_ms, features, zone).map_err(js_error_to_string)
    }

    fn scale_matrix_series(
        fit_features: &[f64],
        features: &[f64],
        n_features: u32,
        method: &str,
    ) -> Result<Vec<f64>, String> {
        super::scale_matrix_series(fit_features, features, n_features, method)
            .map_err(js_error_to_string)
    }

    fn one_hot_encode_series(
        fit_values: &[f64],
        values: &[f64],
        n_features: u32,
    ) -> Result<Vec<f64>, String> {
        super::one_hot_encode_series(fit_values, values, n_features).map_err(js_error_to_string)
    }

    fn rolling_features_selected_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window_ms: i64,
        columns: &str,
    ) -> Result<Vec<f64>, String> {
        super::rolling_features_selected_series(timestamps_ms, values, window_ms, columns)
            .map_err(js_error_to_string)
    }

    fn rolling_features_window_selected_series(
        timestamps_ms: &[i64],
        values: &[f64],
        kind: &str,
        window: u32,
        min_periods: u32,
        columns: &str,
    ) -> Result<Vec<f64>, String> {
        super::rolling_features_window_selected_series(
            timestamps_ms,
            values,
            kind,
            window,
            min_periods,
            columns,
        )
        .map_err(js_error_to_string)
    }

    fn welch_psd_series(
        timestamps_ms: &[i64],
        values: &[f64],
        fs: f64,
        window: &str,
        nperseg: u32,
        noverlap: u32,
        scaling: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String> {
        super::welch_psd_series(
            timestamps_ms,
            values,
            fs,
            window,
            nperseg,
            noverlap,
            scaling,
            normalised,
        )
        .map_err(js_error_to_string)
    }

    fn spectrogram_series(
        timestamps_ms: &[i64],
        values: &[f64],
        fs: f64,
        window: &str,
        nperseg: u32,
        noverlap: u32,
        scaling: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String> {
        super::spectrogram_series(
            timestamps_ms,
            values,
            fs,
            window,
            nperseg,
            noverlap,
            scaling,
            normalised,
        )
        .map_err(js_error_to_string)
    }

    fn dominant_windowed_fft_series(
        timestamps_ms: &[i64],
        values: &[f64],
        window: &str,
        normalised: bool,
    ) -> Result<Vec<f64>, String> {
        super::dominant_windowed_fft_series(timestamps_ms, values, window, normalised)
            .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep impl mirroring the 8-parameter Lomb-Scargle boundary signature"
    )]
    fn lomb_scargle_series(
        timestamps_ms: &[i64],
        values: &[f64],
        frequencies: &[f64],
        frequency_start: f64,
        frequency_end: f64,
        frequency_step: f64,
        normalised: bool,
        include_peak: bool,
    ) -> Result<Vec<f64>, String> {
        super::lomb_scargle_series(
            timestamps_ms,
            values,
            frequencies,
            frequency_start,
            frequency_end,
            frequency_step,
            normalised,
            include_peak,
        )
        .map_err(js_error_to_string)
    }

    fn seasonal_naive_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        super::seasonal_naive_forecast_series(timestamps_ms, values, period, horizon)
            .map_err(js_error_to_string)
    }

    fn simple_exponential_smoothing_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        super::simple_exponential_smoothing_forecast_series(timestamps_ms, values, horizon)
            .map_err(js_error_to_string)
    }

    fn holt_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        super::holt_forecast_series(timestamps_ms, values, horizon).map_err(js_error_to_string)
    }

    fn holt_winters_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        model: &str,
    ) -> Result<Vec<f64>, String> {
        super::holt_winters_forecast_series(timestamps_ms, values, period, horizon, model)
            .map_err(js_error_to_string)
    }

    fn ar_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
    ) -> Result<Vec<f64>, String> {
        super::ar_forecast_series(timestamps_ms, values, order, horizon).map_err(js_error_to_string)
    }

    fn theta_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        deseasonalize: bool,
    ) -> Result<Vec<f64>, String> {
        super::theta_forecast_series(timestamps_ms, values, period, horizon, deseasonalize)
            .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn forecast_backtest_series(
        timestamps_ms: &[i64],
        values: &[f64],
        model: &str,
        horizon: u32,
        mode: &str,
        initial_train: u32,
        step: u32,
        period: u32,
        order: u32,
    ) -> Result<Vec<f64>, String> {
        super::forecast_backtest_series(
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
        .map_err(js_error_to_string)
    }
    fn ets_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        period: u32,
        horizon: u32,
        criterion: &str,
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        super::ets_forecast_series(timestamps_ms, values, period, horizon, criterion, alpha)
            .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn unobserved_components_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        model: &str,
        seasonal_period: u32,
        cycle: bool,
        ar_order: u32,
        horizon: u32,
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        super::unobserved_components_forecast_series(
            timestamps_ms,
            values,
            model,
            seasonal_period,
            cycle,
            ar_order,
            horizon,
            alpha,
        )
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn seasonal_naive_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        super::seasonal_naive_forecast_options_series(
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
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn simple_exponential_smoothing_forecast_options_series(
        timestamps_ms: &[i64],
        values: &[f64],
        horizon: u32,
        transform: &str,
        boxcox_lambda: f64,
        scale: &str,
        detrend: bool,
        deseasonalise: bool,
        seasonal_period: u32,
    ) -> Result<Vec<f64>, String> {
        super::simple_exponential_smoothing_forecast_options_series(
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
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn holt_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        super::holt_forecast_options_series(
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
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn holt_winters_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        super::holt_winters_forecast_options_series(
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
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn ar_forecast_options_series(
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
    ) -> Result<Vec<f64>, String> {
        super::ar_forecast_options_series(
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
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn arima_forecast_series(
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
    ) -> Result<Vec<f64>, String> {
        super::arima_forecast_series(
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
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn ar_exog_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
        exog: &[f64],
        n_exog: u32,
        future_exog: &[f64],
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        super::ar_exog_forecast_series(
            timestamps_ms,
            values,
            order,
            horizon,
            exog,
            n_exog,
            future_exog,
            alpha,
        )
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep mirror of the boundary signature"
    )]
    fn ar_direct_forecast_series(
        timestamps_ms: &[i64],
        values: &[f64],
        order: u32,
        horizon: u32,
        exog: &[f64],
        n_exog: u32,
        future_exog: &[f64],
        alpha: f64,
    ) -> Result<Vec<f64>, String> {
        super::ar_direct_forecast_series(
            timestamps_ms,
            values,
            order,
            horizon,
            exog,
            n_exog,
            future_exog,
            alpha,
        )
        .map_err(js_error_to_string)
    }

    fn residual_diagnostics_series(
        timestamps_ms: &[i64],
        residuals: &[f64],
        max_lag: u32,
        model_df: u32,
    ) -> Result<Vec<f64>, String> {
        super::residual_diagnostics_series(timestamps_ms, residuals, max_lag, model_df)
            .map_err(js_error_to_string)
    }

    fn infer_frequency_series(timestamps_ms: &[i64], zone: &str) -> Result<String, String> {
        super::infer_frequency_series(timestamps_ms, zone).map_err(js_error_to_string)
    }

    fn has_regular_grid_series(timestamps_ms: &[i64], zone: &str) -> Result<bool, String> {
        super::has_regular_grid_series(timestamps_ms, zone).map_err(js_error_to_string)
    }

    fn iso_timestamp_to_epoch_ms(text: &str) -> Result<i64, String> {
        super::iso_timestamp_to_epoch_ms(text).map_err(js_error_to_string)
    }

    fn zoned_timestamp_to_epoch_ms(text: &str, zone: &str) -> Result<i64, String> {
        super::zoned_timestamp_to_epoch_ms(text, zone).map_err(js_error_to_string)
    }

    fn epoch_ms_to_iso_timestamp(timestamp_ms: i64, zone: &str) -> Result<String, String> {
        super::epoch_ms_to_iso_timestamp(timestamp_ms, zone).map_err(js_error_to_string)
    }

    fn business_day_grid_series(
        start_ms: i64,
        end_ms: i64,
        zone: &str,
    ) -> Result<Vec<i64>, String> {
        super::business_day_grid_series(start_ms, end_ms, zone).map_err(js_error_to_string)
    }

    fn resample_onto_inferred_grid_series(
        timestamps_ms: &[i64],
        values: &[f64],
        zone: &str,
        mode: &str,
        aggregation: &str,
        max_gap_ms: i64,
    ) -> Result<Vec<f64>, String> {
        super::resample_onto_inferred_grid_series(
            timestamps_ms,
            values,
            zone,
            mode,
            aggregation,
            max_gap_ms,
        )
        .map_err(js_error_to_string)
    }

    fn sort_series(
        timestamps_ms: &[i64],
        values: &[f64],
        direction: &str,
    ) -> Result<Vec<f64>, String> {
        super::sort_series(timestamps_ms, values, direction).map_err(js_error_to_string)
    }

    fn deduplicate_series(
        timestamps_ms: &[i64],
        values: &[f64],
        policy: &str,
    ) -> Result<Vec<f64>, String> {
        super::deduplicate_series(timestamps_ms, values, policy).map_err(js_error_to_string)
    }

    fn concat_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
    ) -> Result<Vec<f64>, String> {
        super::concat_series(timestamps_ms, values, series_lengths).map_err(js_error_to_string)
    }

    fn merge_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        join_mode: &str,
        missing_policy: &str,
    ) -> Result<Vec<f64>, String> {
        super::merge_series(
            timestamps_ms,
            values,
            series_lengths,
            join_mode,
            missing_policy,
        )
        .map_err(js_error_to_string)
    }

    fn align_series(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        grid_timestamps_ms: &[i64],
        missing_policy: &str,
    ) -> Result<Vec<f64>, String> {
        super::align_series(
            timestamps_ms,
            values,
            series_lengths,
            grid_timestamps_ms,
            missing_policy,
        )
        .map_err(js_error_to_string)
    }

    fn align_series_onto_inferred_grid(
        timestamps_ms: &[i64],
        values: &[f64],
        series_lengths: &[u32],
        zone: &str,
        missing_policy: &str,
    ) -> Result<Vec<f64>, String> {
        super::align_series_onto_inferred_grid(
            timestamps_ms,
            values,
            series_lengths,
            zone,
            missing_policy,
        )
        .map_err(js_error_to_string)
    }

    fn var_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
    ) -> Result<Vec<f64>, String> {
        super::var_fit_series(endog, n_series, exog, n_exog, order).map_err(js_error_to_string)
    }

    fn var_select_order_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        maxlags: u32,
    ) -> Result<Vec<f64>, String> {
        super::var_select_order_series(endog, n_series, exog, n_exog, maxlags)
            .map_err(js_error_to_string)
    }

    fn var_forecast_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
        steps: u32,
        exog_future: &[f64],
    ) -> Result<Vec<f64>, String> {
        super::var_forecast_series(endog, n_series, exog, n_exog, order, steps, exog_future)
            .map_err(js_error_to_string)
    }

    fn var_irf_fevd_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        order: u32,
        periods: u32,
    ) -> Result<Vec<f64>, String> {
        super::var_irf_fevd_series(endog, n_series, exog, n_exog, order, periods)
            .map_err(js_error_to_string)
    }

    fn johansen_cointegration_series(
        endog: &[f64],
        n_series: u32,
        k_ar_diff: u32,
        det_order: i32,
    ) -> Result<Vec<f64>, String> {
        super::johansen_cointegration_series(endog, n_series, k_ar_diff, det_order)
            .map_err(js_error_to_string)
    }

    fn vecm_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        k_ar_diff: u32,
        coint_rank: u32,
        deterministic: &str,
    ) -> Result<Vec<f64>, String> {
        super::vecm_fit_series(
            endog,
            n_series,
            exog,
            n_exog,
            k_ar_diff,
            coint_rank,
            deterministic,
        )
        .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the sweep mirrors the export's flat VECM signature (matrix, exog matrix, lag order, rank, deterministic terms, horizon and future exog path)"
    )]
    fn vecm_forecast_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        k_ar_diff: u32,
        coint_rank: u32,
        deterministic: &str,
        steps: u32,
        exog_future: &[f64],
    ) -> Result<Vec<f64>, String> {
        super::vecm_forecast_series(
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
        .map_err(js_error_to_string)
    }

    fn varmax_fit_series(
        endog: &[f64],
        n_series: u32,
        exog: &[f64],
        n_exog: u32,
        ar_order: u32,
        ma_order: u32,
        trend: &str,
    ) -> Result<Vec<f64>, String> {
        super::varmax_fit_series(endog, n_series, exog, n_exog, ar_order, ma_order, trend)
            .map_err(js_error_to_string)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the sweep mirrors the export's flat VARMAX forecast signature (matrix, exog matrix, orders, trend, horizon, future exog path and interval level)"
    )]
    fn varmax_forecast_series(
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
    ) -> Result<Vec<f64>, String> {
        super::varmax_forecast_series(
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
        .map_err(js_error_to_string)
    }
}

/// One adversarial `(timestamps, values)` case with a short label
/// used in assertion contexts.
#[derive(Clone)]
struct SeriesCase {
    label: String,
    timestamps: Vec<i64>,
    values: Vec<f64>,
}

fn series_case(label: &str, timestamps: Vec<i64>, values: Vec<f64>) -> SeriesCase {
    SeriesCase {
        label: label.to_owned(),
        timestamps,
        values,
    }
}

fn timestamps_every(n: usize, step_ms: i64) -> Vec<i64> {
    (0..n)
        .map(|index| i64::try_from(index).unwrap_or(i64::MAX) * step_ms)
        .collect()
}

/// The systematic adversarial series table.
fn series_pool() -> Vec<SeriesCase> {
    let ts8 = timestamps_every(8, 1_000);
    let ts16 = timestamps_every(16, 1_000);
    vec![
        series_case("empty", vec![], vec![]),
        series_case("single", vec![0], vec![1.5]),
        series_case("single-min-ts", vec![i64::MIN], vec![-1e308]),
        series_case("single-max-ts", vec![i64::MAX], vec![1e308]),
        series_case("mismatch-values-short", vec![0, 1_000], vec![1.0]),
        series_case("mismatch-values-long", vec![0], vec![1.0, 2.0, 3.0]),
        series_case(
            "duplicate-ts",
            vec![0, 1_000, 1_000, 2_000],
            vec![1.0, 2.0, 3.0, 4.0],
        ),
        series_case(
            "unsorted-ts",
            vec![2_000, 1_000, 3_000],
            vec![1.0, 2.0, 3.0],
        ),
        series_case("all-equal-ts", vec![5, 5, 5], vec![1.0, 2.0, 3.0]),
        series_case("two-points", vec![0, 1_000], vec![1.0, 2.0]),
        series_case("two-equal-values", vec![0, 1_000], vec![7.0, 7.0]),
        series_case("three-linear", vec![0, 1_000, 2_000], vec![1.0, 2.0, 3.0]),
        series_case(
            "eight-arithmetic",
            ts8.clone(),
            (1..=8).map(f64_of_usize).collect(),
        ),
        series_case(
            "eight-zigzag",
            ts8.clone(),
            vec![2.0, 3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0],
        ),
        series_case("eight-constant", ts8.clone(), vec![5.0; 8]),
        series_case("eight-zeros", ts8.clone(), vec![0.0; 8]),
        series_case(
            "eight-negzero",
            ts8.clone(),
            vec![-0.0, 0.0, -0.0, 0.0, 1.0, -1.0, 2.0, -2.0],
        ),
        series_case(
            "eight-negative",
            ts8.clone(),
            vec![-8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0],
        ),
        series_case(
            "sixteen-seasonal-positive",
            ts16.clone(),
            vec![
                12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0,
                17.0, 21.0,
            ],
        ),
        series_case(
            "sixteen-with-zero",
            ts16.clone(),
            vec![
                12.0, 15.0, 14.0, 18.0, 13.0, 0.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0,
                17.0, 21.0,
            ],
        ),
        series_case(
            "sixteen-mixed-sign",
            ts16.clone(),
            vec![
                -3.0, -1.0, 1.0, 3.0, -2.0, 0.5, 2.0, 4.0, -1.0, 1.0, 3.0, 5.0, 0.0, 2.0, 4.0, 6.0,
            ],
        ),
        series_case(
            "sixteen-linear",
            ts16.clone(),
            (1..=16).map(f64_of_usize).collect(),
        ),
        series_case(
            "nan-middle",
            ts8.clone(),
            vec![1.0, 2.0, 3.0, f64::NAN, 5.0, 6.0, 7.0, 8.0],
        ),
        series_case(
            "posinf-middle",
            ts8.clone(),
            vec![1.0, 2.0, 3.0, f64::INFINITY, 5.0, 6.0, 7.0, 8.0],
        ),
        series_case(
            "neginf-middle",
            ts8.clone(),
            vec![1.0, 2.0, 3.0, f64::NEG_INFINITY, 5.0, 6.0, 7.0, 8.0],
        ),
        series_case(
            "extremes-alternating",
            ts8.clone(),
            vec![1e308, -1e308, 1e308, -1e308, 1e308, -1e308, 1e308, -1e308],
        ),
        series_case("extremes-same-sign", ts8.clone(), vec![1e308; 8]),
        series_case(
            "tiny-values",
            ts8.clone(),
            vec![5e-324, 1e-300, -1e-300, 0.0, 2.5e-310, -5e-324, 1e-320, 3.0],
        ),
        series_case(
            "irregular-gaps",
            vec![0, 1, 2, 100_000, 100_001, 5_000_000, 5_000_001, 9_000_000],
            vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],
        ),
        series_case(
            "near-min-ts",
            vec![
                i64::MIN,
                i64::MIN + 1,
                i64::MIN + 1_000,
                i64::MIN + 2_000,
                i64::MIN + 3_000,
            ],
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
        ),
        series_case(
            "near-max-ts",
            vec![
                i64::MAX - 3_000,
                i64::MAX - 2_000,
                i64::MAX - 1_000,
                i64::MAX - 1,
                i64::MAX,
            ],
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
        ),
        series_case(
            "full-range-ts",
            vec![i64::MIN, 0, i64::MAX],
            vec![-1e308, 0.0, 1e308],
        ),
        series_case("huge-gap-ts", vec![0, i64::MAX], vec![1.0, 2.0]),
    ]
}

#[allow(
    clippy::cast_precision_loss,
    reason = "drawn integers are bounded by 4001, far below 2^53"
)]
fn random_small(rng: &mut XorShift64Star) -> f64 {
    (rng.below(4_001) as f64 - 2_000.0) / 100.0
}

/// A seeded adversarial series: length 0..=18, timestamp base/step
/// patterns including both `i64` ends (via saturating steps),
/// optional duplicate/unsorted corruption, one of nine value
/// patterns, and an occasional length mismatch.
fn random_series(rng: &mut XorShift64Star) -> SeriesCase {
    let n = rng.below(19);
    let base = *rng.pick(&[
        0_i64,
        -5_000,
        i64::MIN,
        i64::MIN + 2,
        1_700_000_000_000,
        i64::MAX - 100_000,
    ]);
    let mut timestamps = Vec::with_capacity(n);
    let mut current = base;
    for _ in 0..n {
        timestamps.push(current);
        let step = *rng.pick(&[1_i64, 2, 1_000, 999_983, 86_400_000]);
        current = current.saturating_add(step);
    }
    match rng.below(5) {
        1 if n >= 2 => {
            let index = 1 + rng.below(n - 1);
            timestamps[index] = timestamps[index - 1];
        }
        2 if n >= 2 => {
            let index = rng.below(n - 1);
            timestamps.swap(index, index + 1);
        }
        3 if n >= 2 => timestamps.reverse(),
        _ => {}
    }
    let value_label: &'static str;
    let mut values: Vec<f64> = Vec::with_capacity(n);
    match rng.below(9) {
        0 => {
            value_label = "varied";
            for _ in 0..n {
                values.push(random_small(rng));
            }
        }
        1 => {
            value_label = "positive";
            for _ in 0..n {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "drawn integers are bounded by 1000, far below 2^53"
                )]
                let drawn = rng.below(1_001) as f64;
                values.push(0.5 + drawn / 10.0);
            }
        }
        2 => {
            value_label = "constant";
            let constant = *rng.pick(&CONSTANT_POOL);
            values = vec![constant; n];
        }
        3 => {
            value_label = "nan";
            for _ in 0..n {
                values.push(random_small(rng));
            }
            if n > 0 {
                let index = rng.below(n);
                values[index] = f64::NAN;
            }
        }
        4 => {
            value_label = "inf";
            for _ in 0..n {
                values.push(random_small(rng));
            }
            if n > 0 {
                let index = rng.below(n);
                values[index] = if rng.coin() {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
        }
        5 => {
            value_label = "extremes";
            for index in 0..n {
                values.push(if index % 2 == 0 { 1e308 } else { -1e308 });
            }
        }
        6 => {
            value_label = "zeros";
            for _ in 0..n {
                values.push(*rng.pick(&[0.0, -0.0, 0.0, 1.0, -1.0]));
            }
        }
        7 => {
            value_label = "tiny";
            for _ in 0..n {
                values.push(*rng.pick(&[5e-324, 1e-300, -1e-300, 0.0, 2.5e-310]));
            }
        }
        _ => {
            value_label = "linear";
            let start = random_small(rng);
            let step = random_small(rng);
            for index in 0..n {
                values.push(start + f64_of_usize(index) * step);
            }
        }
    }
    let mut label = format!("random-{value_label}-n{n}");
    if rng.below(7) == 0 {
        label.push_str("-len-mismatch");
        if values.is_empty() {
            values.push(1.0);
        } else if rng.coin() {
            values.pop();
        } else {
            values.push(2.0);
        }
    }
    SeriesCase {
        label,
        timestamps,
        values,
    }
}

/// Seeded case source: mostly fresh random series, sometimes a
/// table case (to combine table shapes with random parameters).
fn seeded_case(rng: &mut XorShift64Star, pool: &[SeriesCase]) -> SeriesCase {
    if rng.below(3) == 0 {
        rng.pick(pool).clone()
    } else {
        random_series(rng)
    }
}

fn dedup_u32(candidates: [u32; 13]) -> Vec<u32> {
    let mut output: Vec<u32> = Vec::new();
    for candidate in candidates {
        if !output.contains(&candidate) {
            output.push(candidate);
        }
    }
    output
}

/// Lag/period/order-shaped pool for a series of length `n`:
/// `0, 1, 2, 3, 4, 8, n-1, n, n+1`, the forecast-point cap area,
/// and the top of `u32`. (`n` here is small in every sweep case.)
fn u32_param_pool(n: usize) -> Vec<u32> {
    let n32 = u32::try_from(n).unwrap_or(u32::MAX);
    dedup_u32([
        0,
        1,
        2,
        3,
        4,
        8,
        n32.saturating_sub(1),
        n32,
        n32.saturating_add(1),
        1_000_000,
        1_000_001,
        u32::MAX - 1,
        u32::MAX,
    ])
}

/// Horizon pool: small valid horizons around the series length,
/// just over the forecast-point cap, and `u32::MAX`. The exact cap
/// is exercised separately (one inclusive-boundary `Ok` case per
/// cheap producer) to avoid million-entry outputs throughout.
fn horizon_pool(n: usize) -> Vec<u32> {
    let n32 = u32::try_from(n).unwrap_or(u32::MAX);
    dedup_u32([
        0,
        1,
        2,
        3,
        5,
        n32.saturating_sub(1),
        n32,
        n32.saturating_add(1),
        1_000_001,
        u32::MAX,
        4,
        6,
        7,
    ])
}

fn horizon_over_cap() -> u32 {
    u32::try_from(MAX_FORECAST_POINTS + 1).unwrap_or(u32::MAX)
}

/// Systematic horizons for cross-products: valid small steps plus
/// the first over-cap value and `u32::MAX` (both must error before
/// any allocation sized by the horizon).
fn horizon_systematic() -> [u32; 6] {
    [0, 1, 2, 3, horizon_over_cap(), u32::MAX]
}

fn pick_u32(rng: &mut XorShift64Star, pool: &[u32]) -> u32 {
    *rng.pick(pool)
}

fn pick_i64(rng: &mut XorShift64Star, pool: &[i64]) -> i64 {
    *rng.pick(pool)
}

fn pick_str<'a>(rng: &mut XorShift64Star, pool: &'a [&'a str]) -> &'a str {
    rng.pick(pool)
}

/// Documented bucket/grid point count `ceil((end-start)/step)` in
/// `u128`, for expected-length assertions.
fn point_count128(start_ms: i64, end_ms: i64, step_ms: i64) -> Option<u128> {
    if step_ms <= 0 || start_ms >= end_ms {
        return None;
    }
    let duration = i128::from(end_ms) - i128::from(start_ms);
    let step = i128::from(step_ms);
    let count = (duration + step - 1) / step;
    u128::try_from(count).ok()
}

fn lag_len128(lag: u32) -> u128 {
    u128::from(lag) + 1
}

fn forecast_len128(horizon: u32) -> u128 {
    u128::from(horizon) + 3
}

/// Documented seasonal-decomposition flat length:
/// `n + 2 * (n - filter_len + 1)` with `filter_len = period + 1`
/// for even periods and `period` for odd ones (saturating, since
/// out-of-domain periods must error anyway).
fn seasonal_len128(n: usize, period: u32) -> u128 {
    let period128 = u128::from(period);
    let filter_len = if period128 % 2 == 0 {
        period128 + 1
    } else {
        period128
    };
    let trend = len128(n).saturating_add(1).saturating_sub(filter_len);
    len128(n) + 2 * trend
}

fn diff_len128(n: usize, lag: u32) -> u128 {
    len128(n).saturating_sub(u128::from(lag))
}

/// Documented MSTL flat length `n * (k + 2)` (`trend`, `k` seasonal
/// components and `resid`), only for a period list the export accepts:
/// non-empty, each `>= 2`, strictly increasing, and
/// `n > 2 * max(period)`.
fn mstl_len128(n: usize, periods: &[u32]) -> Option<u128> {
    let (&max_period, _) = periods.split_last()?;
    let mut previous = 0_u32;
    for (index, &period) in periods.iter().enumerate() {
        if period < 2 || (index > 0 && period <= previous) {
            return None;
        }
        previous = period;
    }
    if len128(n) <= 2 * u128::from(max_period) {
        return None;
    }
    let components = u128::try_from(periods.len()).ok()?.checked_add(2)?;
    len128(n).checked_mul(components)
}

fn assert_forecast_metrics(export: &str, context: &str, output: &[f64]) {
    assert!(output.len() >= 3, "{context}: {export} output too short");
    for metric in output.iter().rev().take(3) {
        assert!(
            *metric >= 0.0,
            "{context}: {export} training metric {metric} must be >= 0 (mae/rmse/mape)"
        );
    }
}

fn sweep_crate_version(coverage: &mut Coverage) {
    for _ in 0..3 {
        let version = crate_version();
        assert_eq!(version, env!("CARGO_PKG_VERSION"));
        assert!(!version.is_empty());
        coverage.record("crate_version", true);
    }
}

fn sweep_placeholder_summary<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "placeholder_summary";
    let check = |case: &SeriesCase, options: &str, coverage: &mut Coverage| {
        let context = format!("{export} case={} options={options:?}", case.label);
        let output = check_string(
            coverage,
            export,
            &context,
            A::placeholder_summary(&case.timestamps, &case.values, options),
        );
        if let Some(summary) = output {
            let trimmed = options.trim();
            if trimmed == "mean" {
                assert!(
                    summary.starts_with("mean="),
                    "{context}: mean-only summary must start with mean=, got {summary:?}"
                );
            } else {
                assert!(
                    matches!(trimmed, "" | "summary"),
                    "{context}: unexpected Ok for undocumented option {options:?}"
                );
                assert!(
                    summary.starts_with(&format!("count={};", case.values.len())),
                    "{context}: full summary must start with count={}, got {summary:?}",
                    case.values.len()
                );
                assert!(
                    summary.contains(";start_ms=")
                        && summary.contains(";end_ms=")
                        && summary.contains(";mean="),
                    "{context}: full summary missing documented fields: {summary:?}"
                );
            }
            assert!(
                !summary.contains("NaN") && !summary.contains("inf"),
                "{context}: summary must stay finite, got {summary:?}"
            );
        }
    };
    for case in pool {
        for &options in &SUMMARY_OPTIONS {
            check(case, options, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let options = pick_str(rng, &SUMMARY_OPTIONS);
        check(&case, options, coverage);
    }
}

fn sweep_placeholder_mean<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "placeholder_mean";
    let dedicated: Vec<Vec<f64>> = vec![
        vec![],
        vec![1.0],
        vec![-0.0],
        vec![0.0, -0.0],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![f64::NEG_INFINITY],
        vec![1e308, 1e308],
        vec![1e308, -1e308],
        vec![1e308, -1e308, 1.0],
        vec![5e-324, 5e-324],
        vec![1e-300, -1e-300, 0.0],
    ];
    for values in &dedicated {
        let context = format!("{export} values={values:?}");
        check_f64(
            coverage,
            export,
            &context,
            A::placeholder_mean(values.clone()),
        );
    }
    for case in pool {
        let context = format!("{export} case={}", case.label);
        check_f64(
            coverage,
            export,
            &context,
            A::placeholder_mean(case.values.clone()),
        );
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let context = format!("{export} seeded case={}", case.label);
        check_f64(
            coverage,
            export,
            &context,
            A::placeholder_mean(case.values.clone()),
        );
    }
}

fn sweep_placeholder_count_in_window<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "placeholder_count_in_window";
    let check = |case: &SeriesCase, start_ms: i64, end_ms: i64, coverage: &mut Coverage| {
        let context = format!("{export} case={} window=[{start_ms},{end_ms})", case.label);
        let output = check_u32(
            coverage,
            export,
            &context,
            A::placeholder_count_in_window(&case.timestamps, start_ms, end_ms),
        );
        if let Some(count) = output {
            let expected = case
                .timestamps
                .iter()
                .filter(|&&t| start_ms <= t && t < end_ms)
                .count();
            assert_eq!(
                u64::from(count),
                u64::try_from(expected).unwrap_or(u64::MAX),
                "{context}: half-open count mismatch"
            );
        }
    };
    for case in pool {
        for &(start_ms, end_ms) in &WINDOW_BOUND_PAIRS {
            check(case, start_ms, end_ms, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let start_ms = pick_i64(rng, &WINDOW_POOL);
        let end_ms = pick_i64(rng, &WINDOW_POOL);
        check(&case, start_ms, end_ms, coverage);
    }
}

fn sweep_largest_gap_ms<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "largest_gap_ms";
    let check = |case: &SeriesCase, coverage: &mut Coverage| {
        let context = format!("{export} case={}", case.label);
        let output = check_i64(
            coverage,
            export,
            &context,
            A::largest_gap_ms(&case.timestamps),
        );
        if let Some(gap) = output {
            assert!(gap >= 0, "{context}: largest gap must be >= 0, got {gap}");
            if case.timestamps.len() == 1 {
                assert_eq!(gap, 0, "{context}: single point has no gap");
            } else if case.timestamps.len() >= 2 {
                let expected = case
                    .timestamps
                    .windows(2)
                    .map(|pair| match pair {
                        &[previous, current] => i128::from(current) - i128::from(previous),
                        _ => 0,
                    })
                    .max()
                    .unwrap_or(0);
                assert_eq!(i128::from(gap), expected, "{context}: largest gap mismatch");
            }
        }
    };
    for case in pool {
        check(case, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        check(&case, coverage);
    }
}

fn sweep_count_gaps_over_ms<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "count_gaps_over_ms";
    let check = |case: &SeriesCase, threshold_ms: i64, coverage: &mut Coverage| {
        let context = format!("{export} case={} threshold_ms={threshold_ms}", case.label);
        let output = check_u32(
            coverage,
            export,
            &context,
            A::count_gaps_over_ms(&case.timestamps, threshold_ms),
        );
        if let Some(count) = output {
            let threshold = i128::from(threshold_ms);
            let expected = case
                .timestamps
                .windows(2)
                .filter(|pair| match pair {
                    &[previous, current] => {
                        i128::from(*current) - i128::from(*previous) > threshold
                    }
                    _ => false,
                })
                .count();
            assert_eq!(
                u64::from(count),
                u64::try_from(expected).unwrap_or(u64::MAX),
                "{context}: strict-threshold gap count mismatch"
            );
        }
    };
    for case in pool {
        for &threshold_ms in &WINDOW_POOL {
            check(case, threshold_ms, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let threshold_ms = pick_i64(rng, &WINDOW_POOL);
        check(&case, threshold_ms, coverage);
    }
}

fn sweep_rolling_mean<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_mean_series";
    for case in pool {
        for &window_ms in &WINDOW_POOL {
            let context = format!("{export} case={} window_ms={window_ms}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::rolling_mean_series(&case.timestamps, &case.values, window_ms),
                Some(len128(case.timestamps.len())),
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let window_ms = pick_i64(rng, &WINDOW_POOL);
        let context = format!("{export} seeded case={} window_ms={window_ms}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::rolling_mean_series(&case.timestamps, &case.values, window_ms),
            Some(len128(case.timestamps.len())),
        );
    }
}

fn sweep_rolling_std<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_std_series";
    for case in pool {
        for &window_ms in &WINDOW_POOL {
            let context = format!("{export} case={} window_ms={window_ms}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::rolling_std_series(&case.timestamps, &case.values, window_ms),
                Some(len128(case.timestamps.len())),
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let window_ms = pick_i64(rng, &WINDOW_POOL);
        let context = format!("{export} seeded case={} window_ms={window_ms}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::rolling_std_series(&case.timestamps, &case.values, window_ms),
            Some(len128(case.timestamps.len())),
        );
    }
}

fn sweep_downsample<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "downsample_series";
    let check = |case: &SeriesCase,
                 start_ms: i64,
                 end_ms: i64,
                 bucket_ms: i64,
                 aggregation: &str,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} range=[{start_ms},{end_ms}) bucket_ms={bucket_ms} \
             aggregation={aggregation:?}",
            case.label
        );
        let expected = point_count128(start_ms, end_ms, bucket_ms);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::downsample_series(
                &case.timestamps,
                &case.values,
                start_ms,
                end_ms,
                bucket_ms,
                aggregation,
            ),
            expected,
        );
        assert!(
            output.is_none() || expected.is_some(),
            "{context}: Ok with a range that has no documented bucket count"
        );
    };
    for case in pool {
        for &(start_ms, end_ms, bucket_ms) in &DOWNSAMPLE_TUPLES {
            for &aggregation in &AGGREGATIONS_ALL {
                check(case, start_ms, end_ms, bucket_ms, aggregation, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let start_ms = pick_i64(rng, &WINDOW_POOL);
        let end_ms = pick_i64(rng, &WINDOW_POOL);
        let bucket_ms = pick_i64(rng, &WINDOW_POOL);
        let aggregation = pick_str(rng, &AGGREGATIONS_ALL);
        check(&case, start_ms, end_ms, bucket_ms, aggregation, coverage);
    }
}

fn sweep_upsample<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "upsample_series_linear";
    let check = |case: &SeriesCase,
                 grid_start_ms: i64,
                 grid_end_ms: i64,
                 grid_step_ms: i64,
                 max_gap_ms: i64,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} grid=[{grid_start_ms},{grid_end_ms}) step_ms={grid_step_ms} \
             max_gap_ms={max_gap_ms}",
            case.label
        );
        let expected = point_count128(grid_start_ms, grid_end_ms, grid_step_ms);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::upsample_series_linear(
                &case.timestamps,
                &case.values,
                grid_start_ms,
                grid_end_ms,
                grid_step_ms,
                max_gap_ms,
            ),
            expected,
        );
        assert!(
            output.is_none() || expected.is_some(),
            "{context}: Ok with a grid that has no documented point count"
        );
    };
    for case in pool {
        for &(grid_start_ms, grid_end_ms, grid_step_ms, max_gap_ms) in &UPSAMPLE_TUPLES {
            check(
                case,
                grid_start_ms,
                grid_end_ms,
                grid_step_ms,
                max_gap_ms,
                coverage,
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let grid_start_ms = pick_i64(rng, &WINDOW_POOL);
        let grid_end_ms = pick_i64(rng, &WINDOW_POOL);
        let grid_step_ms = pick_i64(rng, &WINDOW_POOL);
        let max_gap_ms = pick_i64(rng, &WINDOW_POOL);
        check(
            &case,
            grid_start_ms,
            grid_end_ms,
            grid_step_ms,
            max_gap_ms,
            coverage,
        );
    }
}

fn sweep_impute_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "impute_series";
    for case in pool {
        for &method in &IMPUTE_METHODS_ALL {
            let context = format!("{export} case={} method={method:?}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::impute_series(&case.timestamps, &case.values, method),
                Some(len128(case.timestamps.len())),
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let method = pick_str(rng, &IMPUTE_METHODS_ALL);
        let context = format!("{export} seeded case={} method={method:?}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::impute_series(&case.timestamps, &case.values, method),
            Some(len128(case.timestamps.len())),
        );
    }
}

fn sweep_interpolate_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "interpolate_series";
    let max_gaps = [0_i64, 1_000, 2_000, -1, i64::MAX];
    for case in pool {
        for &kind in &INTERPOLATION_KINDS_ALL {
            for &max_gap_ms in &max_gaps {
                let context = format!(
                    "{export} case={} kind={kind:?} max_gap_ms={max_gap_ms}",
                    case.label
                );
                check_vec(
                    coverage,
                    export,
                    &context,
                    A::interpolate_series(&case.timestamps, &case.values, kind, max_gap_ms),
                    Some(len128(case.timestamps.len())),
                );
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let kind = pick_str(rng, &INTERPOLATION_KINDS_ALL);
        let max_gap_ms = pick_i64(rng, &WINDOW_POOL);
        let context = format!(
            "{export} seeded case={} kind={kind:?} max_gap_ms={max_gap_ms}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::interpolate_series(&case.timestamps, &case.values, kind, max_gap_ms),
            Some(len128(case.timestamps.len())),
        );
    }
}

fn sweep_upsample_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "upsample_series";
    // A representative subset of UPSAMPLE_TUPLES (valid, gated,
    // extrapolated, and malformed grids) crossed with every kind:
    // the full tuple pool is already swept for the linear export.
    let tuples: [(i64, i64, i64, i64); 8] = [
        (0, 2_001, 1_000, 2_000),
        (0, 3_000, 1_000, 0),
        (0, 3_000, 0, 0),
        (0, 3_000, 1_000, -1),
        (3_000, 0, 1_000, 0),
        (i64::MIN, i64::MAX, i64::MAX, 0),
        (i64::MIN, i64::MIN + 1, 1, 0),
        (-1_000, 1_000, 500, 2_000),
    ];
    for case in pool {
        for &kind in &INTERPOLATION_KINDS_ALL {
            for &(grid_start_ms, grid_end_ms, grid_step_ms, max_gap_ms) in &tuples {
                let context = format!(
                    "{export} case={} kind={kind:?} grid=[{grid_start_ms},{grid_end_ms}) \
                     step_ms={grid_step_ms} max_gap_ms={max_gap_ms}",
                    case.label
                );
                let expected = point_count128(grid_start_ms, grid_end_ms, grid_step_ms);
                let output = check_vec(
                    coverage,
                    export,
                    &context,
                    A::upsample_series(
                        &case.timestamps,
                        &case.values,
                        grid_start_ms,
                        grid_end_ms,
                        grid_step_ms,
                        max_gap_ms,
                        kind,
                    ),
                    expected,
                );
                assert!(
                    output.is_none() || expected.is_some(),
                    "{context}: Ok with a grid that has no documented point count"
                );
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let kind = pick_str(rng, &INTERPOLATION_KINDS_ALL);
        let grid_start_ms = pick_i64(rng, &WINDOW_POOL);
        let grid_end_ms = pick_i64(rng, &WINDOW_POOL);
        let grid_step_ms = pick_i64(rng, &WINDOW_POOL);
        let max_gap_ms = pick_i64(rng, &WINDOW_POOL);
        let context = format!(
            "{export} seeded case={} kind={kind:?} grid=[{grid_start_ms},{grid_end_ms})",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::upsample_series(
                &case.timestamps,
                &case.values,
                grid_start_ms,
                grid_end_ms,
                grid_step_ms,
                max_gap_ms,
                kind,
            ),
            point_count128(grid_start_ms, grid_end_ms, grid_step_ms),
        );
    }
}

fn sweep_descriptive_stats<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "descriptive_stats_series";
    let check = |case: &SeriesCase, coverage: &mut Coverage| {
        let context = format!("{export} case={}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::descriptive_stats_series(&case.timestamps, &case.values, 0, false),
            Some(8),
        );
        if let Some(stats) = output {
            assert_eq!(
                stats.first().copied(),
                Some(f64_of_usize(case.values.len())),
                "{context}: count entry must equal the observation count"
            );
            assert!(
                stats.get(5).copied().unwrap_or(-1.0) >= 0.0,
                "{context}: population std entry must be >= 0"
            );
        }
    };
    for case in pool {
        check(case, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        check(&case, coverage);
    }
}

fn sweep_autocorrelation<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "autocorrelation_series";
    let check = |case: &SeriesCase, max_lag: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} max_lag={max_lag}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::autocorrelation_series(
                &case.timestamps,
                &case.values,
                max_lag,
                false,
                false,
                0.0,
                true,
            ),
            Some(lag_len128(max_lag)),
        );
        if let Some(values) = output {
            assert_eq!(
                values.first().copied(),
                Some(1.0),
                "{context}: lag-0 autocorrelation must be 1.0"
            );
            assert!(
                values.iter().all(|value| value.abs() <= 1.0 + 1e-9),
                "{context}: autocorrelation entries must lie in [-1, 1]"
            );
        }
    };
    for case in pool {
        for &max_lag in &u32_param_pool(case.values.len()) {
            check(case, max_lag, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let max_lag = pick_u32(rng, &u32_param_pool(case.values.len()));
        check(&case, max_lag, coverage);
    }
}

fn sweep_partial_autocorrelation<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "partial_autocorrelation_series";
    let check = |case: &SeriesCase, max_lag: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} max_lag={max_lag}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::partial_autocorrelation_series(
                &case.timestamps,
                &case.values,
                max_lag,
                "ywadjusted",
                0.0,
            ),
            Some(lag_len128(max_lag)),
        );
        if let Some(values) = output {
            assert_eq!(
                values.first().copied(),
                Some(1.0),
                "{context}: lag-0 partial autocorrelation must be 1.0"
            );
        }
    };
    for case in pool {
        for &max_lag in &u32_param_pool(case.values.len()) {
            check(case, max_lag, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let max_lag = pick_u32(rng, &u32_param_pool(case.values.len()));
        check(&case, max_lag, coverage);
    }
}

fn sweep_augmented_dickey_fuller<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "augmented_dickey_fuller_series";
    let valid_regressions = ["c", "ct", "ctt", "n"];
    let check = |case: &SeriesCase, max_lag: u32, regression: &str, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} max_lag={max_lag} regression={regression:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::augmented_dickey_fuller_series(
                &case.timestamps,
                &case.values,
                max_lag,
                regression,
                "",
                &[],
                0,
            ),
            Some(6),
        );
        if let Some(values) = output {
            let p_value = values.get(1).copied().unwrap_or(f64::NAN);
            assert!(
                (0.0..=1.0).contains(&p_value),
                "{context}: ADF p-value must lie in [0, 1], got {p_value}"
            );
        }
    };
    for case in pool {
        for &max_lag in &u32_param_pool(case.values.len()) {
            for &regression in &valid_regressions {
                check(case, max_lag, regression, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let max_lag = pick_u32(rng, &u32_param_pool(case.values.len()));
        let regression = pick_str(rng, &REGRESSIONS_ALL);
        check(&case, max_lag, regression, coverage);
    }
}

fn sweep_kpss_test<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "kpss_test_series";
    let check = |case: &SeriesCase, regression: &str, coverage: &mut Coverage| {
        let context = format!("{export} case={} regression={regression:?}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::kpss_test_series(&case.timestamps, &case.values, regression, "", 0),
            Some(7),
        );
        if let Some(values) = output {
            let p_value = values.get(1).copied().unwrap_or(f64::NAN);
            assert!(
                (0.0..=1.0).contains(&p_value),
                "{context}: KPSS p-value must lie in [0, 1], got {p_value}"
            );
        }
    };
    for case in pool {
        for &regression in &["c", "ct"] {
            check(case, regression, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let regression = pick_str(rng, &["c", "ct", "n", "bogus"]);
        check(&case, regression, coverage);
    }
}

fn sweep_phillips_perron<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "phillips_perron_series";
    let check =
        |case: &SeriesCase, regression: &str, mode: &str, lags: u32, coverage: &mut Coverage| {
            let context = format!(
                "{export} case={} regression={regression:?} mode={mode:?} lags={lags}",
                case.label
            );
            let output = check_vec(
                coverage,
                export,
                &context,
                A::phillips_perron_series(&case.timestamps, &case.values, regression, mode, lags),
                Some(7),
            );
            if let Some(values) = output {
                let p_value = values.get(1).copied().unwrap_or(f64::NAN);
                assert!(
                    (0.0..=1.0).contains(&p_value),
                    "{context}: PP p-value must lie in [0, 1], got {p_value}"
                );
            }
        };
    for case in pool {
        for &regression in &["c", "ct"] {
            for &(mode, lags) in &[("", 0_u32), ("auto", 0), ("legacy", 0), ("explicit", 3)] {
                check(case, regression, mode, lags, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let regression = pick_str(rng, &["c", "ct", "n", "bogus"]);
        let mode = pick_str(rng, &["", "auto", "legacy", "explicit", "fixed"]);
        let lags = pick_u32(rng, &[0, 1, 3, u32::MAX]);
        check(&case, regression, mode, lags, coverage);
    }
}

fn sweep_zivot_andrews<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "zivot_andrews_test_series";
    let check = |case: &SeriesCase,
                 max_lag: u32,
                 regression: &str,
                 autolag: &str,
                 trim: f64,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} max_lag={max_lag} regression={regression:?} \
             autolag={autolag:?} trim={trim}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::zivot_andrews_test_series(
                &case.timestamps,
                &case.values,
                max_lag,
                regression,
                autolag,
                trim,
            ),
            Some(7),
        );
        if let Some(values) = output {
            let p_value = values.get(1).copied().unwrap_or(f64::NAN);
            assert!(
                (0.0..=1.0).contains(&p_value),
                "{context}: ZA p-value must lie in [0, 1], got {p_value}"
            );
            let lag = values.get(5).copied().unwrap_or(f64::NAN);
            let break_index = values.get(6).copied().unwrap_or(f64::NAN);
            assert_eq!(lag, lag.trunc(), "{context}: ZA lag must be an integer");
            assert_eq!(
                break_index,
                break_index.trunc(),
                "{context}: ZA break index must be an integer"
            );
        }
    };
    for case in pool {
        for &max_lag in &u32_param_pool(case.values.len()) {
            for &regression in &["c", "t", "ct"] {
                check(case, max_lag, regression, "", 0.15, coverage);
            }
        }
    }
    let trims = [0.15, 0.0, 1.0 / 3.0, -0.1, 0.5, f64::NAN];
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let max_lag = pick_u32(rng, &u32_param_pool(case.values.len()));
        let regression = pick_str(rng, &["c", "t", "ct", "n", "bogus"]);
        let autolag = pick_str(rng, &["", "AIC", "BIC", "t-stat", "aic", "bogus"]);
        let trim = *rng.pick(&trims);
        check(&case, max_lag, regression, autolag, trim, coverage);
    }
}

fn sweep_arch_lm<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "arch_lm_test_series";
    let check = |case: &SeriesCase, lags: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} lags={lags}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::arch_lm_test_series(&case.timestamps, &case.values, lags),
            Some(5),
        );
        if let Some(values) = output {
            for (index, label) in [(1, "LM"), (3, "F")] {
                let p_value = values.get(index).copied().unwrap_or(f64::NAN);
                assert!(
                    (0.0..=1.0).contains(&p_value),
                    "{context}: {label} p-value must lie in [0, 1], got {p_value}"
                );
            }
        }
    };
    for case in pool {
        for &lags in &[0_u32, 1, 3, u32::MAX] {
            check(case, lags, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let lags = pick_u32(rng, &[0, 1, 2, 5, u32::MAX]);
        check(&case, lags, coverage);
    }
}

fn sweep_garch<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "garch_volatility_series";
    let check = |case: &SeriesCase, horizon: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} horizon={horizon}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::garch_volatility_series(&case.timestamps, &case.values, horizon),
            None,
        );
        if let Some(values) = output {
            assert!(values.len() >= 8, "{context}: flat layout header");
            let persistence = values[4];
            assert!(
                (0.0..1.0).contains(&persistence),
                "{context}: persistence must lie in [0, 1), got {persistence}"
            );
            for (index, &variance) in values[8..].iter().enumerate() {
                assert!(
                    variance.is_finite() && variance > 0.0,
                    "{context}: variance[{index}] must be positive, got {variance}"
                );
            }
            let expected = 8 + usize::try_from(horizon).unwrap_or(usize::MAX) + case.values.len();
            if horizon <= 100 {
                assert_eq!(values.len(), expected, "{context}: flat layout length");
            }
        }
    };
    for case in pool {
        for &horizon in &[0_u32, 1, 5, u32::MAX] {
            check(case, horizon, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let horizon = pick_u32(rng, &[0, 1, 2, 5, 100, u32::MAX]);
        check(&case, horizon, coverage);
    }
}

fn sweep_gjr_garch<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "gjr_garch_volatility_series";
    let check = |case: &SeriesCase, horizon: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} horizon={horizon}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::gjr_garch_volatility_series(&case.timestamps, &case.values, horizon),
            None,
        );
        if let Some(values) = output {
            assert!(values.len() >= 9, "{context}: flat layout header");
            let persistence = values[5];
            assert!(
                (0.0..1.0).contains(&persistence),
                "{context}: persistence must lie in [0, 1), got {persistence}"
            );
            for (index, &variance) in values[9..].iter().enumerate() {
                assert!(
                    variance.is_finite() && variance > 0.0,
                    "{context}: variance[{index}] must be positive, got {variance}"
                );
            }
            let expected = 9 + usize::try_from(horizon).unwrap_or(usize::MAX) + case.values.len();
            if horizon <= 100 {
                assert_eq!(values.len(), expected, "{context}: flat layout length");
            }
        }
    };
    for case in pool {
        for &horizon in &[0_u32, 1, 5, u32::MAX] {
            check(case, horizon, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let horizon = pick_u32(rng, &[0, 1, 2, 5, 100, u32::MAX]);
        check(&case, horizon, coverage);
    }
}

fn sweep_egarch<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "egarch_volatility_series";
    let check = |case: &SeriesCase, horizon: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} horizon={horizon}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::egarch_volatility_series(&case.timestamps, &case.values, horizon),
            None,
        );
        if let Some(values) = output {
            assert!(values.len() >= 9, "{context}: flat layout header");
            let persistence = values[5];
            assert!(
                (0.0..1.0).contains(&persistence),
                "{context}: persistence must lie in [0, 1), got {persistence}"
            );
            for (index, &variance) in values[9..].iter().enumerate() {
                assert!(
                    variance.is_finite() && variance > 0.0,
                    "{context}: variance[{index}] must be positive, got {variance}"
                );
            }
            let expected = 9 + usize::try_from(horizon).unwrap_or(usize::MAX) + case.values.len();
            if horizon <= 100 {
                assert_eq!(values.len(), expected, "{context}: flat layout length");
            }
        }
    };
    for case in pool {
        for &horizon in &[0_u32, 1, 5, u32::MAX] {
            check(case, horizon, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let horizon = pick_u32(rng, &[0, 1, 2, 5, 100, u32::MAX]);
        check(&case, horizon, coverage);
    }
}

fn sweep_granger<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "granger_causality_series";
    let check = |case: &SeriesCase, max_lag: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} max_lag={max_lag}", case.label);
        // Candidate cause: the previous observation plus a small
        // deterministic modulation, so it is neither identical to the
        // target nor constant on ordinary cases (the pool still supplies
        // invalid shapes, non-finite values and out-of-domain lags).
        let x: Vec<f64> = case
            .values
            .iter()
            .enumerate()
            .map(|(t, &value)| {
                let previous = if t == 0 { value } else { case.values[t - 1] };
                previous + 0.1 * (t % 5) as f64
            })
            .collect();
        let output = check_vec(
            coverage,
            export,
            &context,
            A::granger_causality_series(&case.timestamps, &case.values, &x, max_lag),
            None,
        );
        if let Some(values) = output {
            assert_eq!(values.len() % 9, 0, "{context}: flat per-lag layout");
            for block in values.as_chunks::<9>().0 {
                for &p_value in &[block[2], block[4], block[6], block[8]] {
                    assert!(
                        (0.0..=1.0).contains(&p_value),
                        "{context}: p-value must lie in [0, 1], got {p_value}"
                    );
                }
            }
        }
    };
    for case in pool {
        for &max_lag in &[0_u32, 1, 2, u32::MAX] {
            check(case, max_lag, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let max_lag = pick_u32(rng, &[0, 1, 2, 3, 10, u32::MAX]);
        check(&case, max_lag, coverage);
    }
}

fn sweep_seasonal_decompose<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "seasonal_decompose_series";
    let valid_models = ["additive", "multiplicative"];
    let check = |case: &SeriesCase, period: u32, model: &str, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} period={period} model={model:?}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::seasonal_decompose_series(
                &case.timestamps,
                &case.values,
                period,
                model,
                true,
                "0",
                "UTC",
            ),
            Some(seasonal_len128(case.values.len(), period)),
        );
    };
    for case in pool {
        for &period in &u32_param_pool(case.values.len()) {
            for &model in &valid_models {
                check(case, period, model, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let model = pick_str(rng, &SEASONAL_MODELS_ALL);
        check(&case, period, model, coverage);
    }
}

fn sweep_stl<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let export = "stl_decompose_series";
    #[allow(
        clippy::too_many_arguments,
        reason = "sweep closure mirrors the exported STL option set"
    )]
    let check = |case: &SeriesCase,
                 period: u32,
                 seasonal: u32,
                 trend: u32,
                 low_pass: u32,
                 robust: bool,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} period={period} seasonal={seasonal} trend={trend} \
             low_pass={low_pass} robust={robust}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::stl_decompose_series(
                &case.timestamps,
                &case.values,
                period,
                seasonal,
                trend,
                low_pass,
                robust,
                0,
                0,
            ),
            // Every component is full-length: seasonal, trend and resid.
            Some(3 * len128(case.values.len())),
        );
    };
    for case in pool {
        for &period in &[0_u32, 1, 2, 3, 4] {
            check(case, period, 0, 0, 0, false, coverage);
        }
        check(case, 2, 0, 0, 0, true, coverage);
        check(case, 2, 3, 3, 3, false, coverage);
        check(case, 2, 0, 5, 5, true, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let period = pick_u32(rng, &[0, 1, 2, 3, 4, 8, u32::MAX]);
        let seasonal = pick_u32(rng, &[0, 1, 2, 3, 7, 8, u32::MAX]);
        let trend = pick_u32(rng, &[0, 1, 2, 3, 5, 9, u32::MAX]);
        let low_pass = pick_u32(rng, &[0, 1, 2, 3, 5, 9, u32::MAX]);
        let robust = rng.coin();
        check(&case, period, seasonal, trend, low_pass, robust, coverage);
    }
}

fn sweep_mstl<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let export = "mstl_decompose_series";
    #[allow(
        clippy::too_many_arguments,
        reason = "sweep closure mirrors the exported MSTL option set"
    )]
    let check = |case: &SeriesCase,
                 periods: &[u32],
                 seasonal: &[u32],
                 trend: u32,
                 low_pass: u32,
                 iterate: u32,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} periods={periods:?} seasonal={seasonal:?} trend={trend} \
             low_pass={low_pass} iterate={iterate}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::mstl_decompose_series(
                &case.timestamps,
                &case.values,
                periods,
                seasonal,
                trend,
                low_pass,
                iterate,
                0,
                0,
            ),
            mstl_len128(case.values.len(), periods),
        );
    };
    for case in pool {
        // The shortest period list the domain accepts, then a pair;
        // every rejection path: empty, period 1, unsorted, duplicate,
        // max period too long for n, window-count mismatch and
        // out-of-domain windows.
        let max_valid = u32::try_from(case.values.len().saturating_sub(1) / 2).unwrap_or(u32::MAX);
        check(case, &[], &[], 0, 0, 0, coverage);
        check(case, &[1], &[], 0, 0, 0, coverage);
        check(case, &[2], &[], 0, 0, 0, coverage);
        check(case, &[2, 3], &[], 0, 0, 0, coverage);
        check(case, &[3, 2], &[], 0, 0, 0, coverage);
        check(case, &[2, 2], &[], 0, 0, 0, coverage);
        check(
            case,
            &[2, max_valid.saturating_add(1)],
            &[],
            0,
            0,
            0,
            coverage,
        );
        check(case, &[2, 3], &[0], 0, 0, 0, coverage);
        check(case, &[2, 3], &[3, 7], 0, 0, 0, coverage);
        check(case, &[2, 3], &[2, 8], 0, 0, 0, coverage);
        check(case, &[2, 3], &[], 2, 2, 0, coverage);
        check(case, &[2, 3], &[], 0, 0, 3, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let periods: Vec<u32> = (0..rng.below(4))
            .map(|_| pick_u32(rng, &[0, 1, 2, 3, 4, 8, u32::MAX]))
            .collect();
        let seasonal: Vec<u32> = (0..rng.below(3))
            .map(|_| pick_u32(rng, &[0, 1, 2, 3, 7, 8, 9, u32::MAX]))
            .collect();
        let trend = pick_u32(rng, &[0, 1, 2, 3, 5, 9, u32::MAX]);
        let low_pass = pick_u32(rng, &[0, 1, 2, 3, 5, 9, u32::MAX]);
        let iterate = pick_u32(rng, &[0, 1, 2, 5, u32::MAX]);
        check(
            &case, &periods, &seasonal, trend, low_pass, iterate, coverage,
        );
    }
}

fn sweep_lag_features<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "lag_features_series";
    for case in pool {
        for &max_lag in &u32_param_pool(case.values.len()) {
            let context = format!("{export} case={} max_lag={max_lag}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::lag_features_series(&case.timestamps, &case.values, max_lag),
                Some(diff_len128(case.values.len(), max_lag) * u128::from(max_lag)),
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let max_lag = pick_u32(rng, &u32_param_pool(case.values.len()));
        let context = format!("{export} seeded case={} max_lag={max_lag}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::lag_features_series(&case.timestamps, &case.values, max_lag),
            Some(diff_len128(case.values.len(), max_lag) * u128::from(max_lag)),
        );
    }
}

fn sweep_differenced<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "differenced_series";
    for case in pool {
        for &lag in &u32_param_pool(case.values.len()) {
            let context = format!("{export} case={} lag={lag}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::differenced_series(&case.timestamps, &case.values, lag),
                Some(diff_len128(case.values.len(), lag)),
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let lag = pick_u32(rng, &u32_param_pool(case.values.len()));
        let context = format!("{export} seeded case={} lag={lag}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::differenced_series(&case.timestamps, &case.values, lag),
            Some(diff_len128(case.values.len(), lag)),
        );
    }
}

fn sweep_rolling_features<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_features_series";
    for case in pool {
        for &window_ms in &WINDOW_POOL {
            let context = format!("{export} case={} window_ms={window_ms}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::rolling_features_series(&case.timestamps, &case.values, window_ms),
                Some(len128(case.timestamps.len()) * 7),
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let window_ms = pick_i64(rng, &WINDOW_POOL);
        let context = format!("{export} seeded case={} window_ms={window_ms}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::rolling_features_series(&case.timestamps, &case.values, window_ms),
            Some(len128(case.timestamps.len()) * 7),
        );
    }
}

fn sweep_rolling_mean_window<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_mean_window_series";
    for case in pool {
        for &kind in &ROLLING_KINDS_ALL {
            for &(window, min_periods) in &COUNT_WINDOWS_ALL {
                let context = format!(
                    "{export} case={} kind={kind:?} window={window} min_periods={min_periods}",
                    case.label
                );
                check_vec(
                    coverage,
                    export,
                    &context,
                    A::rolling_mean_window_series(
                        &case.timestamps,
                        &case.values,
                        kind,
                        window,
                        min_periods,
                    ),
                    None,
                );
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let kind = pick_str(rng, &ROLLING_KINDS_ALL);
        let (window, min_periods) = COUNT_WINDOWS_ALL[rng.below(COUNT_WINDOWS_ALL.len())];
        let context = format!(
            "{export} seeded case={} kind={kind:?} window={window} min_periods={min_periods}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::rolling_mean_window_series(
                &case.timestamps,
                &case.values,
                kind,
                window,
                min_periods,
            ),
            None,
        );
    }
}

fn sweep_rolling_std_window<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_std_window_series";
    for case in pool {
        for &kind in &ROLLING_KINDS_ALL {
            for &(window, min_periods) in &COUNT_WINDOWS_ALL {
                let context = format!(
                    "{export} case={} kind={kind:?} window={window} min_periods={min_periods}",
                    case.label
                );
                let output = check_vec(
                    coverage,
                    export,
                    &context,
                    A::rolling_std_window_series(
                        &case.timestamps,
                        &case.values,
                        kind,
                        window,
                        min_periods,
                    ),
                    None,
                );
                if let Some(stds) = output {
                    assert!(
                        stds.iter().all(|std| *std >= 0.0),
                        "{context}: population stds must be >= 0, got {stds:?}"
                    );
                }
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let kind = pick_str(rng, &ROLLING_KINDS_ALL);
        let (window, min_periods) = COUNT_WINDOWS_ALL[rng.below(COUNT_WINDOWS_ALL.len())];
        let context = format!(
            "{export} seeded case={} kind={kind:?} window={window} min_periods={min_periods}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::rolling_std_window_series(&case.timestamps, &case.values, kind, window, min_periods),
            None,
        );
    }
}

fn sweep_rolling_features_window<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_features_window_series";
    for case in pool {
        for &kind in &ROLLING_KINDS_ALL {
            for &(window, min_periods) in &COUNT_WINDOWS_ALL {
                let context = format!(
                    "{export} case={} kind={kind:?} window={window} min_periods={min_periods}",
                    case.label
                );
                let output = check_vec(
                    coverage,
                    export,
                    &context,
                    A::rolling_features_window_series(
                        &case.timestamps,
                        &case.values,
                        kind,
                        window,
                        min_periods,
                    ),
                    None,
                );
                if let Some(rows) = output {
                    assert!(
                        rows.len() % 7 == 0,
                        "{context}: feature rows must be a multiple of 7, got {}",
                        rows.len()
                    );
                    assert!(
                        (0..rows.len())
                            .step_by(7)
                            .all(|index| rows[index + 1] >= 0.0),
                        "{context}: feature std column must be >= 0"
                    );
                }
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let kind = pick_str(rng, &ROLLING_KINDS_ALL);
        let (window, min_periods) = COUNT_WINDOWS_ALL[rng.below(COUNT_WINDOWS_ALL.len())];
        let context = format!(
            "{export} seeded case={} kind={kind:?} window={window} min_periods={min_periods}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::rolling_features_window_series(
                &case.timestamps,
                &case.values,
                kind,
                window,
                min_periods,
            ),
            None,
        );
    }
}

fn sweep_ewma<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let export = "ewma_series";
    for case in pool {
        for &mode in &EWMA_MODES_ALL {
            for &parameter in &EWMA_PARAMETERS_ALL {
                for adjust in [true, false] {
                    let context = format!(
                        "{export} case={} mode={mode:?} parameter={parameter} adjust={adjust}",
                        case.label
                    );
                    check_vec(
                        coverage,
                        export,
                        &context,
                        A::ewma_series(&case.timestamps, &case.values, mode, parameter, adjust),
                        Some(len128(case.timestamps.len())),
                    );
                }
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let mode = pick_str(rng, &EWMA_MODES_ALL);
        let parameter = EWMA_PARAMETERS_ALL[rng.below(EWMA_PARAMETERS_ALL.len())];
        let adjust = rng.coin();
        let context = format!(
            "{export} seeded case={} mode={mode:?} parameter={parameter} adjust={adjust}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::ewma_series(&case.timestamps, &case.values, mode, parameter, adjust),
            Some(len128(case.timestamps.len())),
        );
    }
}

fn sweep_ewma_std<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "ewma_std_series";
    for case in pool {
        for &mode in &EWMA_MODES_ALL {
            for &parameter in &EWMA_PARAMETERS_ALL {
                for adjust in [true, false] {
                    let context = format!(
                        "{export} case={} mode={mode:?} parameter={parameter} adjust={adjust}",
                        case.label
                    );
                    let output = check_vec(
                        coverage,
                        export,
                        &context,
                        A::ewma_std_series(&case.timestamps, &case.values, mode, parameter, adjust),
                        Some(len128(case.timestamps.len())),
                    );
                    if let Some(stds) = output {
                        assert!(
                            stds.iter().all(|std| *std >= 0.0),
                            "{context}: EWMA stds must be >= 0, got {stds:?}"
                        );
                    }
                }
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let mode = pick_str(rng, &EWMA_MODES_ALL);
        let parameter = EWMA_PARAMETERS_ALL[rng.below(EWMA_PARAMETERS_ALL.len())];
        let adjust = rng.coin();
        let context = format!(
            "{export} seeded case={} mode={mode:?} parameter={parameter} adjust={adjust}",
            case.label
        );
        check_vec(
            coverage,
            export,
            &context,
            A::ewma_std_series(&case.timestamps, &case.values, mode, parameter, adjust),
            Some(len128(case.timestamps.len())),
        );
    }
}

fn assert_dominant_fft_shape(context: &str, output: &[f64]) {
    let period = output.first().copied().unwrap_or(f64::NAN);
    let power = output.get(1).copied().unwrap_or(f64::NAN);
    let bin = output.get(2).copied().unwrap_or(f64::NAN);
    let frequency = output.get(3).copied().unwrap_or(f64::NAN);
    assert!(period > 0.0, "{context}: period must be > 0, got {period}");
    assert!(power >= 0.0, "{context}: power must be >= 0, got {power}");
    assert!(
        bin >= 1.0 && bin.fract() == 0.0,
        "{context}: bin index must be a positive integer, got {bin}"
    );
    assert!(
        frequency > 0.0 && frequency <= 0.5 + 1e-12,
        "{context}: frequency must lie in (0, 0.5], got {frequency}"
    );
    assert!(
        (period * frequency - 1.0).abs() < 1e-9,
        "{context}: period * frequency must be 1, got {} * {frequency}",
        period
    );
}

fn sweep_dominant_fft<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "dominant_fft_series";
    let check = |case: &SeriesCase, coverage: &mut Coverage| {
        let context = format!("{export} case={}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::dominant_fft_series(&case.timestamps, &case.values),
            Some(4),
        );
        if let Some(values) = output {
            assert_dominant_fft_shape(&context, &values);
        }
    };
    for case in pool {
        check(case, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        check(&case, coverage);
    }
    // Dedicated sizes around the direct-DFT/Bluestein-FFT switch
    // (1,024 samples) with a non-power-of-two length above it.
    for n in [1_024_usize, 1_025, 2_048, 4_097] {
        #[allow(
            clippy::cast_precision_loss,
            reason = "sweep indices and residues are far below 2^53"
        )]
        let values: Vec<f64> = (0..n)
            .map(|index| {
                let residue = (index * 37) % 11;
                residue as f64 - 5.0 + (index % 7) as f64 * 0.25
            })
            .collect();
        let case = series_case(&format!("fft-size-{n}"), timestamps_every(n, 1_000), values);
        check(&case, coverage);
    }
}

/// One flat feature-matrix case for `feature_selection_series`.
struct FeatureCase {
    label: String,
    features: Vec<f64>,
    target: Vec<f64>,
}

#[allow(
    clippy::cast_precision_loss,
    reason = "sweep indices and residues are far below 2^53"
)]
fn matrix_case(
    label: &str,
    rows: usize,
    cols: usize,
    fill: impl Fn(usize, usize) -> f64,
    target: Vec<f64>,
) -> FeatureCase {
    let mut features = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            features.push(fill(row, col));
        }
    }
    FeatureCase {
        label: label.to_owned(),
        features,
        target,
    }
}

fn feature_case_pool() -> Vec<FeatureCase> {
    let target8 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    vec![
        FeatureCase {
            label: "empty".to_owned(),
            features: vec![],
            target: vec![],
        },
        FeatureCase {
            label: "empty-features".to_owned(),
            features: vec![],
            target: vec![1.0, 2.0, 3.0],
        },
        matrix_case("rows1", 1, 2, |row, col| (row + col + 1) as f64, vec![3.0]),
        matrix_case(
            "rows2",
            2,
            2,
            |row, col| (row * 2 + col + 1) as f64,
            vec![1.0, 2.0],
        ),
        matrix_case(
            "rows3-good",
            3,
            2,
            |row, col| (row * 2 + col + 1) as f64,
            vec![1.0, 2.0, 4.0],
        ),
        matrix_case(
            "rows4-good",
            4,
            3,
            |row, col| ((row * 3 + col * 2 + 1) % 7) as f64 - 3.0 + row as f64 * 0.5,
            vec![1.0, 3.0, 2.0, 5.0],
        ),
        matrix_case(
            "rows8-good",
            8,
            3,
            |row, col| match col {
                0 => row as f64 * 2.0 + 1.0,
                1 => -(row as f64) - 1.0,
                _ => ((row * 5 + 2) % 7) as f64 - 3.0,
            },
            target8.clone(),
        ),
        matrix_case(
            "rows16-positive",
            16,
            2,
            |row, col| 10.0 + ((row * 7 + col * 3) % 13) as f64 + row as f64 * 0.25,
            (1..=16).map(f64_of_usize).collect(),
        ),
        matrix_case(
            "constant-column",
            8,
            2,
            |row, col| if col == 0 { row as f64 + 1.0 } else { 5.0 },
            target8.clone(),
        ),
        matrix_case(
            "constant-target",
            8,
            2,
            |row, col| ((row * 3 + col) % 7) as f64 - 2.0 + row as f64 * 0.5,
            vec![4.0; 8],
        ),
        matrix_case(
            "perfect-correlation",
            8,
            1,
            |row, _col| (row as f64 + 1.0) * 2.0 + 1.0,
            target8.clone(),
        ),
        matrix_case(
            "nan-feature",
            8,
            2,
            |row, col| {
                let value = row as f64 + col as f64 + 1.0;
                if row == 3 && col == 1 {
                    f64::NAN
                } else {
                    value
                }
            },
            target8.clone(),
        ),
        matrix_case(
            "inf-target",
            8,
            2,
            |row, col| row as f64 + col as f64 + 1.0,
            vec![1.0, 2.0, 3.0, f64::INFINITY, 5.0, 6.0, 7.0, 8.0],
        ),
        matrix_case(
            "extremes",
            8,
            2,
            |row, col| {
                if (row + col) % 2 == 0 {
                    1e308
                } else {
                    -1e308
                }
            },
            target8.clone(),
        ),
        matrix_case(
            "negzero-column",
            8,
            2,
            |row, col| {
                if col == 0 {
                    row as f64 + 1.0
                } else if row % 2 == 0 {
                    -0.0
                } else {
                    0.0
                }
            },
            target8.clone(),
        ),
        {
            let mut case = matrix_case(
                "mismatch-short",
                8,
                2,
                |row, col| row as f64 + col as f64 + 1.0,
                target8.clone(),
            );
            case.features.pop();
            case
        },
        {
            let mut case = matrix_case(
                "mismatch-long",
                8,
                2,
                |row, col| row as f64 + col as f64 + 1.0,
                target8.clone(),
            );
            case.features.push(9.0);
            case
        },
    ]
}

fn assert_ranking_permutation(context: &str, output: &[f64], n_features: u32) {
    let n = usize::try_from(n_features).unwrap_or(usize::MAX);
    // Flat layout is [scores (n_features), ranking (n_features)].
    let ranking = output.get(n..).unwrap_or(&[]);
    assert_eq!(
        ranking.len(),
        n,
        "{context}: ranking must hold one entry per feature"
    );
    assert!(
        ranking.iter().all(|value| value.is_finite()
            && value.fract() == 0.0
            && *value >= 0.0
            && *value < f64_of_usize(n)),
        "{context}: ranking entries must be feature indices in [0, {n}), got {ranking:?}"
    );
    let mut sorted = ranking.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let expected: Vec<f64> = (0..n).map(f64_of_usize).collect();
    assert_eq!(
        sorted, expected,
        "{context}: ranking must be a permutation of 0..{n}"
    );
}

fn random_feature_case(rng: &mut XorShift64Star) -> (FeatureCase, usize) {
    let rows = *rng.pick(&[0_usize, 1, 2, 3, 4, 5, 8, 13, 16]);
    let cols = *rng.pick(&[1_usize, 2, 3]);
    let mut features = Vec::with_capacity(rows * cols);
    match rng.below(6) {
        0 => {
            for _ in 0..rows * cols {
                features.push(random_small(rng));
            }
        }
        1 => {
            for _ in 0..rows * cols {
                features.push(0.5 + random_small(rng).abs());
            }
        }
        2 => {
            let constant = *rng.pick(&CONSTANT_POOL);
            features = vec![constant; rows * cols];
        }
        3 => {
            for index in 0..rows * cols {
                features.push(if index % 2 == 0 { 1e308 } else { -1e308 });
            }
        }
        4 => {
            for _ in 0..rows * cols {
                features.push(*rng.pick(&[0.0, -0.0, 1.0, -1.0, 5e-324]));
            }
        }
        _ => {
            for index in 0..rows * cols {
                features.push(f64_of_usize(index % 9) - 4.0 + f64_of_usize(index % 3) * 0.5);
            }
        }
    }
    if rng.below(8) == 0 && !features.is_empty() {
        let index = rng.below(features.len());
        features[index] = f64::NAN;
    }
    let mut target: Vec<f64> = Vec::with_capacity(rows);
    match rng.below(3) {
        0 => {
            for _ in 0..rows {
                target.push(random_small(rng));
            }
        }
        1 => {
            let constant = *rng.pick(&CONSTANT_POOL);
            target = vec![constant; rows];
        }
        _ => {
            for index in 0..rows {
                target.push(f64_of_usize(index) - f64_of_usize(rows / 2));
            }
        }
    }
    let mut label = format!("random-rows{rows}-cols{cols}");
    if rng.below(6) == 0 {
        label.push_str("-len-mismatch");
        if features.is_empty() {
            features.push(1.0);
        } else if rng.coin() {
            features.pop();
        } else {
            features.push(2.0);
        }
    }
    (
        FeatureCase {
            label,
            features,
            target,
        },
        cols,
    )
}

fn sweep_feature_selection<A: SweepApi>(rng: &mut XorShift64Star, coverage: &mut Coverage) {
    let export = "feature_selection_series";
    let valid_methods = ["pearson", "spearman", "f_regression", "mutual_info"];
    let check = |case: &FeatureCase, n_features: u32, method: &str, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} n_features={n_features} method={method:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::feature_selection_series(&case.features, &case.target, n_features, method),
            Some(2 * u128::from(n_features)),
        );
        if let Some(values) = output {
            assert_ranking_permutation(&context, &values, n_features);
        }
    };
    for case in feature_case_pool() {
        let mut n_features_pool = vec![0_u32, 1, 2, 3, 4, u32::MAX];
        if !case.target.is_empty() && case.features.len() % case.target.len() == 0 {
            let cols = case.features.len() / case.target.len();
            if let Ok(cols32) = u32::try_from(cols) {
                n_features_pool.push(cols32);
            }
        }
        for &n_features in &n_features_pool {
            for &method in &valid_methods {
                check(&case, n_features, method, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let (case, cols) = random_feature_case(rng);
        let cols32 = u32::try_from(cols).unwrap_or(u32::MAX);
        let n_features = pick_u32(rng, &[0, 1, 2, 3, cols32, u32::MAX]);
        let method = pick_str(rng, &SELECTION_METHODS_ALL);
        check(&case, n_features, method, coverage);
    }
}

fn sweep_rfe<A: SweepApi>(rng: &mut XorShift64Star, coverage: &mut Coverage) {
    let export = "rfe_series";
    let check = |case: &FeatureCase, n_features: u32, k: Option<u32>, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} n_features={n_features} k={k:?}",
            case.label
        );
        let expected = u128::from(n_features) * if k.is_some() { 2 } else { 1 };
        let output = check_vec(
            coverage,
            export,
            &context,
            A::rfe_series(&case.features, &case.target, n_features, k),
            Some(expected),
        );
        if let Some(values) = output {
            let columns = usize::try_from(n_features).unwrap_or(0);
            if columns > 0 {
                let ranking = &values[..columns];
                assert!(
                    ranking
                        .iter()
                        .all(|rank| *rank >= 1.0 && rank.fract() == 0.0),
                    "{context}: ranking is not a positive integer vector: {values:?}"
                );
                if k.is_some() {
                    assert!(
                        values[columns..]
                            .iter()
                            .all(|flag| *flag == 0.0 || *flag == 1.0),
                        "{context}: support is not a 0/1 mask: {values:?}"
                    );
                }
            }
        }
    };
    for case in feature_case_pool() {
        let mut n_features_pool = vec![0_u32, 1, 2, 3, u32::MAX];
        if !case.target.is_empty() && case.features.len() % case.target.len() == 0 {
            let cols = case.features.len() / case.target.len();
            if let Ok(cols32) = u32::try_from(cols) {
                n_features_pool.push(cols32);
            }
        }
        for &n_features in &n_features_pool {
            for k in [None, Some(0), Some(1), Some(u32::MAX)] {
                check(&case, n_features, k, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let (case, cols) = random_feature_case(rng);
        let cols32 = u32::try_from(cols).unwrap_or(u32::MAX);
        let n_features = pick_u32(rng, &[0, 1, 2, 3, cols32, u32::MAX]);
        let k = match rng.next_u64() % 3 {
            0 => None,
            1 => Some(pick_u32(rng, &[0, 1, 2, 3, u32::MAX])),
            _ => Some(cols32),
        };
        check(&case, n_features, k, coverage);
    }
}

fn sweep_multi_feature_selection<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "multi_series_feature_selection_series";
    let valid_methods = ["pearson", "spearman", "f_regression", "mutual_info"];
    // Three candidate columns derived from each pool series:
    // itself, reversed, and lag-1-shifted (first sample repeated).
    let check = |case: &SeriesCase, target_index: u32, method: &str, coverage: &mut Coverage| {
        let mut values: Vec<f64> = Vec::with_capacity(case.values.len() * 3);
        for (index, &value) in case.values.iter().enumerate() {
            let reversed = case.values[case.values.len() - 1 - index];
            let lagged = if index == 0 {
                value
            } else {
                case.values[index - 1]
            };
            values.extend([value, reversed, lagged]);
        }
        let context = format!(
            "{export} case={} target_index={target_index} method={method:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::multi_series_feature_selection_series(&values, 3, target_index, method),
            Some(4),
        );
        if let (Some(output), true) = (output.as_ref(), target_index < 3) {
            // Ranking entries are original column indices: a
            // permutation of every column except the target.
            let mut ranking: Vec<f64> = output[2..].to_vec();
            ranking.sort_by(f64::total_cmp);
            let expected: Vec<f64> = (0..3)
                .filter(|column| *column != target_index)
                .map(|column| {
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "test column index is far below 2^53"
                    )]
                    let value = column as f64;
                    value
                })
                .collect();
            assert_eq!(ranking, expected, "{context}: ranking {output:?}");
        }
    };
    for case in pool {
        for &target_index in &[0_u32, 1, 2, 3, u32::MAX] {
            for &method in &valid_methods {
                check(case, target_index, method, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let target_index = pick_u32(rng, &[0, 1, 2, 3, u32::MAX]);
        let method = pick_str(rng, &SELECTION_METHODS_ALL);
        check(&case, target_index, method, coverage);
    }
}

fn sweep_calendar_sine<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "calendar_sine_series";
    let periods = ["day", "week", "month", "year", "hour", "", "Day", " day "];
    let zones = [
        "UTC",
        "America/New_York",
        "Europe/London",
        "+05:30",
        "Asia/Tokyo",
        "",
    ];
    let check = |case: &SeriesCase, period: &str, zone: &str, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} period={period:?} zone={zone:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::calendar_sine_series(&case.timestamps, period, zone),
            Some(len128(case.timestamps.len())),
        );
        if let Some(values) = output {
            assert!(
                values.iter().all(|value| (0.0..=1.0).contains(value)),
                "{context}: sine values must lie in [0, 1], got {values:?}"
            );
        }
    };
    for case in pool {
        for &period in &periods {
            for &zone in &zones {
                check(case, period, zone, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let period = pick_str(rng, &periods);
        let zone = pick_str(rng, &zones);
        check(&case, period, zone, coverage);
    }
}

fn sweep_lag_lead<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "lag_lead_features_series";
    let lag_options: [&[u32]; 6] = [&[1], &[1, 3], &[0], &[1, 1], &[], &[u32::MAX]];
    let lead_options: [&[u32]; 5] = [&[], &[1], &[2], &[1, 1], &[0]];
    let check = |case: &SeriesCase, lags: &[u32], leads: &[u32], coverage: &mut Coverage| {
        let context = format!("{export} case={} lags={lags:?} leads={leads:?}", case.label);
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::lag_lead_features_series(&case.timestamps, &case.values, lags, leads),
            None,
        );
    };
    for case in pool {
        for &lags in &lag_options {
            for &leads in &lead_options[..2] {
                check(case, lags, leads, coverage);
            }
        }
        check(case, &[u32::MAX], &[u32::MAX], coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let lags = lag_options[rng.below(lag_options.len())];
        let leads = lead_options[rng.below(lead_options.len())];
        check(&case, lags, leads, coverage);
    }
}

fn sweep_calendar_features<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "calendar_features_series";
    let feature_lists = [
        "hour,day",
        "hour_sin,weekend,month_cos",
        "bogus",
        "",
        "hour,hour",
        "year,dayofyear_sin",
    ];
    let zones = ["UTC", "America/New_York", "+05:30", "Asia/Tokyo", ""];
    let check = |case: &SeriesCase, features: &str, zone: &str, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} features={features:?} zone={zone:?}",
            case.label
        );
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::calendar_features_series(&case.timestamps, features, zone),
            None,
        );
    };
    for case in pool {
        for &features in &feature_lists {
            check(case, features, "UTC", coverage);
        }
        for &zone in &zones {
            check(case, "hour,dayofweek", zone, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let features = pick_str(rng, &feature_lists);
        let zone = pick_str(rng, &zones);
        check(&case, features, zone, coverage);
    }
}

fn sweep_scale_matrix<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "scale_matrix_series";
    let methods = ["standard", "minmax", "bogus", ""];
    let check = |fit: &[f64],
                 features: &[f64],
                 n_features: u32,
                 method: &str,
                 label: &str,
                 coverage: &mut Coverage| {
        let context = format!("{export} case={label} n_features={n_features} method={method:?}");
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::scale_matrix_series(fit, features, n_features, method),
            None,
        );
    };
    // Guaranteed-valid fit/transform pair (fit-on-train semantics).
    check(
        &[1.0, 10.0, 3.0, 10.0, 5.0, 20.0],
        &[7.0, 30.0],
        2,
        "standard",
        "fixed-valid",
        coverage,
    );
    for case in pool {
        for n_features in [1_u32, 2, 3, 0] {
            check(
                &case.values,
                &case.values,
                n_features,
                "standard",
                &case.label,
                coverage,
            );
        }
        check(
            &case.values,
            &case.values,
            1,
            "bogus",
            &case.label,
            coverage,
        );
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let n_features = pick_u32(rng, &[0, 1, 2, 3, u32::MAX]);
        let method = pick_str(rng, &methods);
        check(
            &case.values,
            &case.values,
            n_features,
            method,
            &case.label,
            coverage,
        );
    }
}

fn sweep_one_hot<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "one_hot_encode_series";
    let check =
        |fit: &[f64], values: &[f64], n_features: u32, label: &str, coverage: &mut Coverage| {
            let context = format!("{export} case={label} n_features={n_features}");
            let _ = check_vec(
                coverage,
                export,
                &context,
                A::one_hot_encode_series(fit, values, n_features),
                None,
            );
        };
    check(
        &[0.0, 1.0, 1.0, 1.0, 0.0, 2.0],
        &[1.0, 2.0],
        2,
        "fixed-valid",
        coverage,
    );
    check(&[0.0, 1.0], &[2.0], 1, "fixed-unseen", coverage);
    // `-0.0`/`0.0` are one category (scikit-learn): both signs of
    // the fit category and of the transform value must match.
    check(
        &[-0.0, 1.0],
        &[0.0, -0.0, 1.0],
        1,
        "fixed-neg-zero-fit",
        coverage,
    );
    check(
        &[0.0, 1.0],
        &[-0.0, 0.0, 1.0],
        1,
        "fixed-neg-zero-value",
        coverage,
    );
    check(
        &[-0.0, 0.0, 1.0],
        &[0.0, -0.0, 1.0],
        1,
        "fixed-both-zero-signs",
        coverage,
    );
    for case in pool {
        for n_features in [1_u32, 2, 0] {
            check(
                &case.values,
                &case.values,
                n_features,
                &case.label,
                coverage,
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let n_features = pick_u32(rng, &[0, 1, 2, 3, u32::MAX]);
        check(
            &case.values,
            &case.values,
            n_features,
            &case.label,
            coverage,
        );
    }
}

fn sweep_rolling_features_selected<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_features_selected_series";
    let columns_list = [
        "mean,median",
        "autocorr_lag1,slope",
        "bogus",
        "",
        "mean,mean",
    ];
    let check = |case: &SeriesCase, window_ms: i64, columns: &str, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} window_ms={window_ms} columns={columns:?}",
            case.label
        );
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::rolling_features_selected_series(&case.timestamps, &case.values, window_ms, columns),
            None,
        );
    };
    for case in pool {
        for &columns in &columns_list {
            check(case, 1_000, columns, coverage);
        }
        check(case, -1, "mean", coverage);
        check(case, 0, "mean", coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let window_ms = pick_i64(rng, &[1_000, 2_000, 0, -1, i64::MAX]);
        let columns = pick_str(rng, &columns_list);
        check(&case, window_ms, columns, coverage);
    }
}

fn sweep_rolling_features_window_selected<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "rolling_features_window_selected_series";
    let shapes: [(&str, u32, u32); 5] = [
        ("trailing_count", 2, 1),
        ("centred", 3, 3),
        ("forward", 4, 2),
        ("bogus", 2, 1),
        ("trailing_count", 0, 1),
    ];
    let columns_list = ["mean", "max,slope", "bogus", ""];
    let check = |case: &SeriesCase,
                 kind: &str,
                 window: u32,
                 min_periods: u32,
                 columns: &str,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} kind={kind:?} window={window} min_periods={min_periods} columns={columns:?}",
            case.label
        );
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::rolling_features_window_selected_series(
                &case.timestamps,
                &case.values,
                kind,
                window,
                min_periods,
                columns,
            ),
            None,
        );
    };
    for case in pool {
        for &(kind, window, min_periods) in &shapes {
            for &columns in &columns_list[..3] {
                check(case, kind, window, min_periods, columns, coverage);
            }
        }
        check(case, "centred", 3, 2, "", coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let (kind, window, min_periods) = shapes[rng.below(shapes.len())];
        let columns = pick_str(rng, &columns_list);
        check(&case, kind, window, min_periods, columns, coverage);
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "test-only sweep driver threading the spectral parameter tuple; splitting it would scatter the same fields"
)]
fn check_spectral<A: SweepApi>(
    export: &'static str,
    welch: bool,
    case: &SeriesCase,
    fs: f64,
    window: &str,
    nperseg: u32,
    noverlap: u32,
    scaling: &str,
    normalised: bool,
    coverage: &mut Coverage,
) {
    let context = format!(
        "{export} case={} fs={fs} window={window:?} nperseg={nperseg} noverlap={noverlap} scaling={scaling:?} normalised={normalised}",
        case.label
    );
    let result = if welch {
        A::welch_psd_series(
            &case.timestamps,
            &case.values,
            fs,
            window,
            nperseg,
            noverlap,
            scaling,
            normalised,
        )
    } else {
        A::spectrogram_series(
            &case.timestamps,
            &case.values,
            fs,
            window,
            nperseg,
            noverlap,
            scaling,
            normalised,
        )
    };
    let _ = check_vec(coverage, export, &context, result, None);
}

fn sweep_spectral<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    // (fs, window, nperseg, noverlap, scaling, normalised)
    let combos: [(f64, &str, u32, u32, &str, bool); 9] = [
        (1.0, "hann", 4, 2, "density", false),
        (1.0, "boxcar", 2, 0, "spectrum", true),
        (2.5, "flattop", 8, 4, "density", false),
        (0.0, "hann", 4, 2, "density", false),
        (1.0, "kaiser", 4, 2, "density", false),
        (1.0, "hann", 4, 2, "power", false),
        (1.0, "hann", 1, 0, "density", false),
        (1.0, "hann", 99, 0, "density", false),
        (1.0, "hann", 2, 2, "density", false),
    ];
    for case in pool {
        for &(fs, window, nperseg, noverlap, scaling, normalised) in &combos {
            check_spectral::<A>(
                "welch_psd_series",
                true,
                case,
                fs,
                window,
                nperseg,
                noverlap,
                scaling,
                normalised,
                coverage,
            );
            check_spectral::<A>(
                "spectrogram_series",
                false,
                case,
                fs,
                window,
                nperseg,
                noverlap,
                scaling,
                normalised,
                coverage,
            );
        }
    }
    let fs_pool = [1.0, 0.0, -1.0, f64::NAN, f64::INFINITY, 2.5];
    let window_pool = ["hann", "boxcar", "blackman", "bogus"];
    let scaling_pool = ["density", "spectrum", "bogus"];
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let fs = fs_pool[rng.below(fs_pool.len())];
        let window = pick_str(rng, &window_pool);
        let nperseg = pick_u32(rng, &[0, 1, 2, 4, 8, 16, u32::MAX]);
        let noverlap = pick_u32(rng, &[0, 1, 2, 99]);
        let scaling = pick_str(rng, &scaling_pool);
        let normalised = rng.below(2) == 0;
        check_spectral::<A>(
            "welch_psd_series",
            true,
            &case,
            fs,
            window,
            nperseg,
            noverlap,
            scaling,
            normalised,
            coverage,
        );
        check_spectral::<A>(
            "spectrogram_series",
            false,
            &case,
            fs,
            window,
            nperseg,
            noverlap,
            scaling,
            normalised,
            coverage,
        );
    }
}

fn sweep_dominant_windowed<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "dominant_windowed_fft_series";
    let windows = ["hann", "boxcar", "hamming", "bogus"];
    let check = |case: &SeriesCase, window: &str, normalised: bool, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} window={window:?} normalised={normalised}",
            case.label
        );
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::dominant_windowed_fft_series(&case.timestamps, &case.values, window, normalised),
            None,
        );
    };
    for case in pool {
        for &window in &windows {
            for normalised in [false, true] {
                check(case, window, normalised, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let window = pick_str(rng, &windows);
        let normalised = rng.below(2) == 0;
        check(&case, window, normalised, coverage);
    }
}

#[allow(
    clippy::cast_precision_loss,
    reason = "drawn integers are bounded by 8, far below 2^53"
)]
fn sweep_lomb_scargle<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "lomb_scargle_series";
    let grids: [&[f64]; 8] = [
        &[1.0, 2.0],
        &[0.5, 1.0, 2.0],
        &[],
        &[0.0, 1.0],
        &[1.0, 1.0],
        &[-1.0, 2.0],
        &[1.0, f64::NAN],
        &[1.0, f64::INFINITY],
    ];
    let ranges: [(f64, f64, f64); 9] = [
        (0.0, 0.0, 0.0),
        (1.0, 4.0, 1.0),
        (1.0, 2.0, 0.25),
        (1.0, 1.0, 1.0),
        (1.0, 2.0, 0.0),
        (-1.0, 2.0, 0.5),
        (f64::NAN, 2.0, 1.0),
        (1.0, f64::INFINITY, 1.0),
        // Two entries that both round to start (start + eps/2 ties to
        // even): the range grid must reject itself like [start, start].
        (1.0, 1.0 + f64::EPSILON, f64::EPSILON / 2.0),
    ];
    #[allow(
        clippy::too_many_arguments,
        reason = "test-only sweep closure threading the Lomb-Scargle parameter tuple"
    )]
    let check = |case: &SeriesCase,
                 frequencies: &[f64],
                 start: f64,
                 end: f64,
                 step: f64,
                 normalised: bool,
                 include_peak: bool,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} frequencies={frequencies:?} start={start} end={end} step={step} normalised={normalised} include_peak={include_peak}",
            case.label
        );
        let expected_len = if frequencies.is_empty() {
            None
        } else {
            Some(len128(
                2 * frequencies.len() + if include_peak { 2 } else { 0 },
            ))
        };
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::lomb_scargle_series(
                &case.timestamps,
                &case.values,
                frequencies,
                start,
                end,
                step,
                normalised,
                include_peak,
            ),
            expected_len,
        );
    };
    for case in pool {
        for &grid in &grids {
            for normalised in [false, true] {
                for include_peak in [false, true] {
                    check(
                        case,
                        grid,
                        0.0,
                        0.0,
                        0.0,
                        normalised,
                        include_peak,
                        coverage,
                    );
                }
            }
        }
        for &(start, end, step) in &ranges {
            check(case, &[], start, end, step, false, true, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let grid = pick_str(rng, &["grid", "range"]);
        if grid == "grid" {
            let frequencies: Vec<f64> = (0..1 + rng.below(4))
                .map(|_| rng.below(8) as f64 * 0.5)
                .collect();
            let normalised = rng.coin();
            let include_peak = rng.coin();
            check(
                &case,
                &frequencies,
                0.0,
                0.0,
                0.0,
                normalised,
                include_peak,
                coverage,
            );
        } else {
            let start = rng.below(5) as f64 * 0.5;
            let end = start + rng.below(8) as f64 * 0.5;
            let step = rng.below(4) as f64 * 0.5;
            let normalised = rng.coin();
            let include_peak = rng.coin();
            check(
                &case,
                &[],
                start,
                end,
                step,
                normalised,
                include_peak,
                coverage,
            );
        }
    }
}

fn sweep_seasonal_naive<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "seasonal_naive_forecast_series";
    let check = |case: &SeriesCase, period: u32, horizon: u32, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} period={period} horizon={horizon}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::seasonal_naive_forecast_series(&case.timestamps, &case.values, period, horizon),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    for case in pool {
        for &period in &u32_param_pool(case.values.len()) {
            for &horizon in &horizon_systematic() {
                check(case, period, horizon, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        check(&case, period, horizon, coverage);
    }
}

fn sweep_simple_exponential_smoothing<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "simple_exponential_smoothing_forecast_series";
    let check = |case: &SeriesCase, horizon: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} horizon={horizon}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::simple_exponential_smoothing_forecast_series(
                &case.timestamps,
                &case.values,
                horizon,
            ),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    for case in pool {
        for &horizon in &horizon_systematic() {
            check(case, horizon, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        check(&case, horizon, coverage);
    }
}

fn sweep_holt<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let export = "holt_forecast_series";
    let check = |case: &SeriesCase, horizon: u32, coverage: &mut Coverage| {
        let context = format!("{export} case={} horizon={horizon}", case.label);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::holt_forecast_series(&case.timestamps, &case.values, horizon),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    for case in pool {
        for &horizon in &horizon_systematic() {
            check(case, horizon, coverage);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        check(&case, horizon, coverage);
    }
}

fn sweep_holt_winters<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "holt_winters_forecast_series";
    let valid_models = ["additive", "multiplicative"];
    let check = |case: &SeriesCase,
                 period: u32,
                 horizon: u32,
                 model: &str,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} period={period} horizon={horizon} model={model:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::holt_winters_forecast_series(&case.timestamps, &case.values, period, horizon, model),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    for case in pool {
        for &period in &u32_param_pool(case.values.len()) {
            for &horizon in &horizon_systematic() {
                for &model in &valid_models {
                    check(case, period, horizon, model, coverage);
                }
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        let model = pick_str(rng, &SEASONAL_MODELS_ALL);
        check(&case, period, horizon, model, coverage);
    }
}

fn sweep_ar<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let export = "ar_forecast_series";
    let check = |case: &SeriesCase, order: u32, horizon: u32, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} order={order} horizon={horizon}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::ar_forecast_series(&case.timestamps, &case.values, order, horizon),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    for case in pool {
        for &order in &u32_param_pool(case.values.len()) {
            for &horizon in &horizon_systematic() {
                check(case, order, horizon, coverage);
            }
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let order = pick_u32(rng, &u32_param_pool(case.values.len()));
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        check(&case, order, horizon, coverage);
    }
}

fn sweep_theta<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "theta_forecast_series";
    let check = |case: &SeriesCase,
                 period: u32,
                 horizon: u32,
                 deseasonalize: bool,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} period={period} horizon={horizon} deseasonalize={deseasonalize}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::theta_forecast_series(
                &case.timestamps,
                &case.values,
                period,
                horizon,
                deseasonalize,
            ),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    for case in pool {
        check(case, 0, 1, false, coverage);
        check(case, 4, 2, true, coverage);
        check(case, 1, 1, true, coverage);
        check(case, 0, 1, true, coverage);
    }
    // Regression: period 0 with deseasonalisation on a regular daily
    // axis (which the decomposition can infer a period from) must return
    // a catchable period error, never divide by the caller's zero in the
    // seasonal phase arithmetic.
    let daily = series_case(
        "daily-period-zero",
        timestamps_every(16, 86_400_000),
        (1..=16).map(f64_of_usize).collect(),
    );
    check(&daily, 0, 1, true, coverage);
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        let deseasonalize = rng.below(2) == 0;
        check(&case, period, horizon, deseasonalize, coverage);
    }
}

fn sweep_backtest<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "forecast_backtest_series";
    #[allow(
        clippy::too_many_arguments,
        reason = "one check helper mirroring the nine-argument boundary signature"
    )]
    let check = |case: &SeriesCase,
                 model: &str,
                 horizon: u32,
                 mode: &str,
                 initial_train: u32,
                 step: u32,
                 period: u32,
                 order: u32,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} model={model} mode={mode} horizon={horizon} \
             initial_train={initial_train} step={step} period={period} order={order}",
            case.label
        );
        let output = check_backtest_vec(
            coverage,
            export,
            &context,
            A::forecast_backtest_series(
                &case.timestamps,
                &case.values,
                model,
                horizon,
                mode,
                initial_train,
                step,
                period,
                order,
            ),
        );
        if let Some(values) = output {
            let folds = (values.len() - 3) / 5;
            let mut previous = -1.0_f64;
            for fold in 0..folds {
                let origin = values[fold * 5];
                assert!(
                    origin > previous,
                    "{context}: fold origins must be strictly increasing"
                );
                previous = origin;
                assert!(
                    origin >= f64::from(initial_train)
                        && origin + f64::from(horizon) <= case.values.len() as f64,
                    "{context}: fold {fold} test block must fit inside the series"
                );
            }
        }
    };
    let models = [
        "ar",
        "seasonal_naive",
        "ses",
        "holt",
        "holt_winters_additive",
        "holt_winters_multiplicative",
        "theta",
    ];
    for case in pool {
        check(case, "ar", 1, "expanding", 2, 1, 0, 1, coverage);
        check(case, "seasonal_naive", 1, "sliding", 2, 2, 2, 1, coverage);
        check(case, "holt", 2, "expanding", 3, 2, 0, 1, coverage);
        check(case, "nope", 1, "expanding", 2, 1, 0, 1, coverage);
        check(case, "ar", 1, "nope", 2, 1, 0, 1, coverage);
        check(case, "ar", 0, "expanding", 2, 1, 0, 1, coverage);
        check(case, "ar", 1, "expanding", 0, 1, 0, 1, coverage);
        check(case, "ar", 1, "expanding", 2, 0, 0, 1, coverage);
        check(case, "ar", 1, "expanding", u32::MAX, 1, 0, 1, coverage);
    }
    // A known-valid series pins successful multi-fold layouts (the pool
    // may be dominated by degenerate series that always error).
    let valid = series_case(
        "backtest-valid",
        timestamps_every(20, 1_000),
        (1..=20).map(|v| 10.0 + f64_of_usize(v) * 0.5).collect(),
    );
    check(&valid, "ar", 2, "expanding", 8, 4, 0, 1, coverage);
    check(
        &valid,
        "holt_winters_additive",
        2,
        "sliding",
        8,
        4,
        4,
        1,
        coverage,
    );
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let model = models[rng.below(models.len())];
        let mode = if rng.below(2) == 0 {
            "expanding"
        } else {
            "sliding"
        };
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        let initial_train = pick_u32(rng, &u32_param_pool(case.values.len()));
        let step = pick_u32(rng, &[0, 1, 2, 3, u32::MAX]);
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let order = pick_u32(rng, &u32_param_pool(case.values.len()));
        check(
            &case,
            model,
            horizon,
            mode,
            initial_train,
            step,
            period,
            order,
            coverage,
        );
    }
}

/// §10.12 forecast-options exports sweep: every option pool
/// (criteria, transforms with the lambda sentinel values including
/// NaN/infinity, scales, damping/detrend/deseasonalise flags,
/// candidate lists including empty/duplicate, `max_order` including
/// 0 and `u32::MAX`, deseasonalising periods) crossed with the
/// series pool. Each case runs first with the all-default option
/// set (the legacy-equivalent path) and then with a seeded random
/// combination. Expected flat lengths: `horizon + 3` for SES/Holt,
/// `horizon + 4` (trailing selected order/period) for the other
/// three; metrics are checked at `horizon..horizon+3`.
#[allow(
    clippy::too_many_lines,
    reason = "one pooled driver for the five options exports mirroring the per-export sweep sections"
)]
fn sweep_ets<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let export = "ets_forecast_series";
    let check = |case: &SeriesCase,
                 period: u32,
                 horizon: u32,
                 criterion: &str,
                 alpha: f64,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} period={period} horizon={horizon} criterion={criterion:?} alpha={alpha}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::ets_forecast_series(
                &case.timestamps,
                &case.values,
                period,
                horizon,
                criterion,
                alpha,
            ),
            Some(3 * u128::from(horizon) + 3),
        );
        if let Some(values) = output {
            let horizon = usize::try_from(horizon).unwrap_or(0);
            let selected = values.get(3 * horizon).copied().unwrap_or(f64::NAN);
            assert!(
                (0.0..=11.0).contains(&selected) && selected.fract() == 0.0,
                "{context}: selected ETS code must be an integer in 0..=11, got {selected}"
            );
            for step in 0..horizon {
                assert!(
                    values[horizon + step] <= values[step]
                        && values[step] <= values[2 * horizon + step],
                    "{context}: interval ordering at step {step}"
                );
            }
            for criterion_value in &values[3 * horizon + 1..] {
                assert!(
                    criterion_value.is_finite(),
                    "{context}: non-finite criterion"
                );
            }
        }
    };
    for case in pool {
        check(case, 1, 1, "AIC", 0.05, coverage);
        check(case, 4, 2, "AICc", 0.0, coverage);
        check(case, 0, 1, "BIC", 0.1, coverage);
        check(case, 2, 1, "HQIC", 1.5, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        let criterion = ["", "AIC", "AICc", "BIC", "HQIC", "aic"][rng.below(6)];
        let alpha = [0.0, 0.05, 0.5, 1.0, -0.5][rng.below(5)];
        check(&case, period, horizon, criterion, alpha, coverage);
    }
}

/// §10.16 structural state-space sweep: the documented model menu,
/// seasonal/cycle/AR options, horizons and alpha values crossed with
/// (truncated) series. Every call is a full multi-start maximum
/// likelihood fit, so the series are capped at 40 observations and the
/// seasonal period stays small: the dense Kalman work grows with the
/// state dimension cubed. Flat layouts are `3 * horizon + 3` outputs
/// plus the fitted parameter vector.
fn sweep_uc<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let export = "unobserved_components_forecast_series";
    let models = [
        "",
        "irregular",
        "local level",
        "local linear trend",
        "smooth trend",
        "local quadratic trend",
    ];
    let check = |case: &SeriesCase,
                 model: &str,
                 seasonal: u32,
                 cycle: bool,
                 ar: u32,
                 horizon: u32,
                 alpha: f64,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} model={model:?} seasonal={seasonal} cycle={cycle} ar={ar} \
             horizon={horizon} alpha={alpha}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::unobserved_components_forecast_series(
                &case.timestamps,
                &case.values,
                model,
                seasonal,
                cycle,
                ar,
                horizon,
                alpha,
            ),
            None,
        );
        if let Some(values) = output {
            let horizon = usize::try_from(horizon).unwrap_or(0);
            assert!(
                values.len() >= 3 * horizon + 3,
                "{context}: layout shorter than 3*horizon + 3"
            );
            for step in 0..horizon {
                assert!(
                    values[horizon + step] <= values[step]
                        && values[step] <= values[2 * horizon + step],
                    "{context}: interval ordering at step {step}"
                );
            }
            for value in &values[3 * horizon..] {
                assert!(value.is_finite(), "{context}: non-finite summary value");
            }
        }
    };
    let short = |case: &SeriesCase| {
        let values = case.values.len().min(40);
        let timestamps = case.timestamps.len().min(40);
        series_case(
            &case.label,
            case.timestamps[..timestamps].to_vec(),
            case.values[..values].to_vec(),
        )
    };
    for case in pool {
        let case = short(case);
        check(&case, "local level", 0, false, 0, 1, 0.05, coverage);
        check(&case, "local linear trend", 4, false, 0, 2, 0.0, coverage);
        check(&case, "smooth trend", 0, true, 0, 1, 0.1, coverage);
        check(&case, "irregular", 0, false, 2, 3, 0.05, coverage);
        check(&case, "bogus", 0, false, 0, 1, 0.05, coverage);
        check(&case, "local level", 1, false, 0, 1, 2.0, coverage);
        // Huge caller periods must be the documented INVALID_PERIOD error
        // on every target: on wasm32 (usize = u32) forming `2 * period`
        // used to overflow and panic. The second call also crosses the
        // option set so the state-dimension arithmetic sees the period.
        check(&case, "local level", u32::MAX, false, 0, 1, 0.05, coverage);
        check(
            &case,
            "local linear trend",
            u32::MAX,
            true,
            3,
            1,
            0.05,
            coverage,
        );
    }
    for _ in 0..3 {
        let case = short(&seeded_case(rng, pool));
        let model = models[rng.below(models.len())];
        let seasonal = [0_u32, 2, 4, 1][rng.below(4)];
        let cycle = rng.below(2) == 0;
        let ar = [0_u32, 1, 2, 4][rng.below(4)];
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        let alpha = [0.0, 0.05, 0.5, 1.0][rng.below(4)];
        check(&case, model, seasonal, cycle, ar, horizon, alpha, coverage);
    }
}

fn sweep_forecast_options<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let criteria = ["", "AIC", "BIC", "bogus"];
    let transforms = ["", "log", "boxcox", "bogus"];
    let lambdas = [f64::NAN, 0.0, 0.5, f64::INFINITY];
    let scales = ["", "standard", "minmax", "bogus"];
    let candidate_sets: [&[u32]; 4] = [&[2], &[2, 4], &[], &[3, 3]];
    let max_orders = [0_u32, 1, 3, u32::MAX];
    let seasonal_periods = [0_u32, 2, 4];

    let check_naive = |case: &SeriesCase,
                       period: u32,
                       horizon: u32,
                       criterion: &str,
                       candidates: &[u32],
                       transform: &str,
                       lambda: f64,
                       scale: &str,
                       detrend: bool,
                       deseasonalise: bool,
                       coverage: &mut Coverage| {
        let export = "seasonal_naive_forecast_options_series";
        let context = format!(
            "{export} case={} criterion={criterion:?} transform={transform:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::seasonal_naive_forecast_options_series(
                &case.timestamps,
                &case.values,
                period,
                horizon,
                criterion,
                candidates,
                transform,
                lambda,
                scale,
                detrend,
                deseasonalise,
            ),
            Some(forecast_len128(horizon) + 1),
        );
        if let Some(values) = output {
            assert_forecast_metrics_at(export, &context, &values, horizon);
        }
    };
    let check_ses = |case: &SeriesCase,
                     horizon: u32,
                     transform: &str,
                     lambda: f64,
                     scale: &str,
                     detrend: bool,
                     deseasonalise: bool,
                     seasonal_period: u32,
                     coverage: &mut Coverage| {
        let export = "simple_exponential_smoothing_forecast_options_series";
        let context = format!(
            "{export} case={} transform={transform:?} scale={scale:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::simple_exponential_smoothing_forecast_options_series(
                &case.timestamps,
                &case.values,
                horizon,
                transform,
                lambda,
                scale,
                detrend,
                deseasonalise,
                seasonal_period,
            ),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    let check_holt = |case: &SeriesCase,
                      horizon: u32,
                      damped_trend: bool,
                      transform: &str,
                      lambda: f64,
                      scale: &str,
                      detrend: bool,
                      deseasonalise: bool,
                      seasonal_period: u32,
                      coverage: &mut Coverage| {
        let export = "holt_forecast_options_series";
        let context = format!(
            "{export} case={} damped={damped_trend} transform={transform:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::holt_forecast_options_series(
                &case.timestamps,
                &case.values,
                horizon,
                damped_trend,
                transform,
                lambda,
                scale,
                detrend,
                deseasonalise,
                seasonal_period,
            ),
            Some(forecast_len128(horizon)),
        );
        if let Some(values) = output {
            assert_forecast_metrics(export, &context, &values);
        }
    };
    let check_hw = |case: &SeriesCase,
                    period: u32,
                    horizon: u32,
                    model: &str,
                    damped_trend: bool,
                    criterion: &str,
                    candidates: &[u32],
                    transform: &str,
                    lambda: f64,
                    scale: &str,
                    detrend: bool,
                    deseasonalise: bool,
                    coverage: &mut Coverage| {
        let export = "holt_winters_forecast_options_series";
        let context = format!(
            "{export} case={} model={model:?} criterion={criterion:?}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::holt_winters_forecast_options_series(
                &case.timestamps,
                &case.values,
                period,
                horizon,
                model,
                damped_trend,
                criterion,
                candidates,
                transform,
                lambda,
                scale,
                detrend,
                deseasonalise,
            ),
            Some(forecast_len128(horizon) + 1),
        );
        if let Some(values) = output {
            assert_forecast_metrics_at(export, &context, &values, horizon);
        }
    };
    let check_ar = |case: &SeriesCase,
                    order: u32,
                    horizon: u32,
                    criterion: &str,
                    max_order: u32,
                    transform: &str,
                    lambda: f64,
                    scale: &str,
                    detrend: bool,
                    deseasonalise: bool,
                    seasonal_period: u32,
                    coverage: &mut Coverage| {
        let export = "ar_forecast_options_series";
        let context = format!(
            "{export} case={} criterion={criterion:?} max_order={max_order}",
            case.label
        );
        let output = check_vec(
            coverage,
            export,
            &context,
            A::ar_forecast_options_series(
                &case.timestamps,
                &case.values,
                order,
                horizon,
                criterion,
                max_order,
                transform,
                lambda,
                scale,
                detrend,
                deseasonalise,
                seasonal_period,
            ),
            Some(forecast_len128(horizon) + 1),
        );
        if let Some(values) = output {
            assert_forecast_metrics_at(export, &context, &values, horizon);
        }
    };

    for case in pool {
        let horizon = 2_u32;
        // All-default options first (the legacy-equivalent path).
        check_naive(
            case,
            2,
            horizon,
            "",
            &[2],
            "",
            f64::NAN,
            "",
            false,
            false,
            coverage,
        );
        check_ses(case, horizon, "", f64::NAN, "", false, false, 4, coverage);
        check_holt(
            case,
            horizon,
            false,
            "",
            f64::NAN,
            "",
            false,
            false,
            4,
            coverage,
        );
        check_hw(
            case,
            2,
            horizon,
            "additive",
            false,
            "",
            &[2],
            "",
            f64::NAN,
            "",
            false,
            false,
            coverage,
        );
        check_ar(
            case,
            1,
            horizon,
            "",
            4,
            "",
            f64::NAN,
            "",
            false,
            false,
            4,
            coverage,
        );
        // Then one seeded random combination per export.
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let crit = pick_str(rng, &criteria);
        let trans = pick_str(rng, &transforms);
        let lambda = *rng.pick(&lambdas);
        let scale = pick_str(rng, &scales);
        let candidates = *rng.pick(&candidate_sets);
        let detrend_flag = rng.below(2) == 0;
        let deseasonalise_flag = rng.below(2) == 0;
        let seasonal_period = *rng.pick(&seasonal_periods);
        check_naive(
            case,
            period,
            horizon,
            crit,
            candidates,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            coverage,
        );
        check_ses(
            case,
            horizon,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            seasonal_period,
            coverage,
        );
        check_holt(
            case,
            horizon,
            rng.below(2) == 0,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            seasonal_period,
            coverage,
        );
        let model = pick_str(rng, &SEASONAL_MODELS_ALL);
        check_hw(
            case,
            period,
            horizon,
            model,
            rng.below(2) == 0,
            crit,
            candidates,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            coverage,
        );
        let max_order = *rng.pick(&max_orders);
        let order = pick_u32(rng, &u32_param_pool(case.values.len()));
        check_ar(
            case,
            order,
            horizon,
            crit,
            max_order,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            seasonal_period,
            coverage,
        );
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let horizon = pick_u32(rng, &horizon_pool(case.values.len()));
        let period = pick_u32(rng, &u32_param_pool(case.values.len()));
        let crit = pick_str(rng, &criteria);
        let trans = pick_str(rng, &transforms);
        let lambda = *rng.pick(&lambdas);
        let scale = pick_str(rng, &scales);
        let candidates = *rng.pick(&candidate_sets);
        let detrend_flag = rng.below(2) == 0;
        let deseasonalise_flag = rng.below(2) == 0;
        let seasonal_period = *rng.pick(&seasonal_periods);
        check_naive(
            &case,
            period,
            horizon,
            crit,
            candidates,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            coverage,
        );
        check_ses(
            &case,
            horizon,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            seasonal_period,
            coverage,
        );
        check_holt(
            &case,
            horizon,
            rng.below(2) == 0,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            seasonal_period,
            coverage,
        );
        let model = pick_str(rng, &SEASONAL_MODELS_ALL);
        check_hw(
            &case,
            period,
            horizon,
            model,
            rng.below(2) == 0,
            crit,
            candidates,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            coverage,
        );
        let max_order = *rng.pick(&max_orders);
        let order = pick_u32(rng, &u32_param_pool(case.values.len()));
        check_ar(
            &case,
            order,
            horizon,
            crit,
            max_order,
            trans,
            lambda,
            scale,
            detrend_flag,
            deseasonalise_flag,
            seasonal_period,
            coverage,
        );
    }
}

/// Metrics-region assertion for outputs with a trailing selected
/// order/period: the metrics sit at `horizon..horizon+3`.
fn assert_forecast_metrics_at(export: &str, context: &str, output: &[f64], horizon: u32) {
    let start = usize::try_from(horizon).unwrap_or(usize::MAX);
    assert!(
        output.len() >= start.saturating_add(3),
        "{context}: {export} output too short"
    );
    for metric in &output[start..start + 3] {
        assert!(
            *metric >= 0.0,
            "{context}: {export} training metric {metric} must be >= 0 (mae/rmse/mape)"
        );
    }
}

/// Inclusive forecast-cap boundary: `horizon == MAX_FORECAST_POINTS`
/// must succeed (the validator is shared by every forecast export;
/// the two cheapest producers prove the inclusive side here, while
/// `MAX + 1` and `u32::MAX` error cases cover all five).
fn sweep_forecast_cap_boundary<A: SweepApi>(coverage: &mut Coverage) {
    let case = series_case(
        "cap-boundary",
        vec![0, 1_000, 2_000, 3_000],
        vec![1.0, 2.0, 3.0, 4.0],
    );
    let horizon = u32::try_from(MAX_FORECAST_POINTS).unwrap_or(u32::MAX);
    let naive_context = format!(
        "seasonal_naive_forecast_series cap case={} horizon={horizon}",
        case.label
    );
    let naive = check_vec(
        coverage,
        "seasonal_naive_forecast_series",
        &naive_context,
        A::seasonal_naive_forecast_series(&case.timestamps, &case.values, 2, horizon),
        Some(forecast_len128(horizon)),
    );
    assert!(
        naive.is_some(),
        "{naive_context}: horizon == MAX_FORECAST_POINTS must be accepted"
    );
    let ses_context = format!(
        "simple_exponential_smoothing_forecast_series cap case={} horizon={horizon}",
        case.label
    );
    let ses = check_vec(
        coverage,
        "simple_exponential_smoothing_forecast_series",
        &ses_context,
        A::simple_exponential_smoothing_forecast_series(&case.timestamps, &case.values, horizon),
        Some(forecast_len128(horizon)),
    );
    assert!(
        ses.is_some(),
        "{ses_context}: horizon == MAX_FORECAST_POINTS must be accepted"
    );
}

/// Calendar/frequency exports sweep: zone strings (documented,
/// padded, unknown IANA, empty), ISO texts (valid, leap-second,
/// DST gap/overlap, malformed), grid ranges at both `i64` ends, and
/// resample modes on complete/gappy/irregular lattices.
fn sweep_calendar<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let zones = [
        "UTC",
        "America/New_York",
        "Europe/London",
        "+05:30",
        "-04:00",
        "Asia/Tokyo",
        "",
        " UTC ",
    ];
    for case in pool {
        let zone = rng.pick(&zones);
        let context = format!("infer_frequency_series case={} zone={zone:?}", case.label);
        check_string(
            coverage,
            "infer_frequency_series",
            &context,
            A::infer_frequency_series(&case.timestamps, zone),
        );
        let context = format!("has_regular_grid_series case={} zone={zone:?}", case.label);
        check_bool(
            coverage,
            "has_regular_grid_series",
            &context,
            A::has_regular_grid_series(&case.timestamps, zone),
        );
    }
    // Explicit complete lattices guarantee Ok outcomes in every zone
    // whose local decomposition is regular (monthly UTC midnights,
    // hourly epoch steps, New York business midnights across DST).
    let monthly = [1_704_067_200_000, 1_706_745_600_000, 1_709_251_200_000];
    let hourly = [0, 3_600_000, 7_200_000];
    let ny_business = [
        1_709_787_600_000,
        1_709_874_000_000,
        1_710_129_600_000,
        1_710_216_000_000,
    ];
    for (stamps, zone) in [
        (&monthly[..], "UTC"),
        (&hourly[..], "UTC"),
        (&ny_business[..], "America/New_York"),
    ] {
        let context = format!("infer_frequency_series explicit zone={zone}");
        check_string(
            coverage,
            "infer_frequency_series",
            &context,
            A::infer_frequency_series(stamps, zone),
        );
        let context = format!("has_regular_grid_series explicit zone={zone}");
        check_bool(
            coverage,
            "has_regular_grid_series",
            &context,
            A::has_regular_grid_series(stamps, zone),
        );
    }
    let iso_texts = [
        "2024-01-01",
        "2024-02-29T12:00:00Z",
        "1970-01-01T00:00:00.500+00:00",
        "2016-12-31T23:59:60Z",
        "2023-02-29",
        "2024-01-01T24:00",
        "",
        "not-a-date",
        "2024-03-10 02:30:00",
    ];
    for text in iso_texts {
        let context = format!("iso_timestamp_to_epoch_ms text={text:?}");
        check_i64(
            coverage,
            "iso_timestamp_to_epoch_ms",
            &context,
            A::iso_timestamp_to_epoch_ms(text),
        );
    }
    for _ in 0..SEEDED_ITERATIONS {
        let text = rng.pick(&iso_texts);
        let context = format!("iso_timestamp_to_epoch_ms seeded text={text:?}");
        check_i64(
            coverage,
            "iso_timestamp_to_epoch_ms",
            &context,
            A::iso_timestamp_to_epoch_ms(text),
        );
    }
    let zoned_cases: [(&str, &str); 10] = [
        ("2024-01-15T12:00:00", "America/New_York"),
        ("2024-07-15T12:00:00", "Europe/London"),
        ("2024-03-10T02:30:00", "America/New_York"),
        ("2024-11-03T01:30:00", "America/New_York"),
        ("2024-03-31T01:30:00", "Europe/London"),
        ("2024-01-15T12:00:00", "Asia/Tokyo"),
        ("2024-01-15T12:00:00Z", "UTC"),
        ("2024-01-15T12:00:00", "UTC"),
        ("2024-01-15T12:00:00", "+05:30"),
        ("2000-01-15T12:00:00", "America/New_York"),
    ];
    for (text, zone) in zoned_cases {
        let context = format!("zoned_timestamp_to_epoch_ms text={text:?} zone={zone:?}");
        check_i64(
            coverage,
            "zoned_timestamp_to_epoch_ms",
            &context,
            A::zoned_timestamp_to_epoch_ms(text, zone),
        );
    }
    for stamp in [0_i64, -1, 1_704_067_200_000, i64::MIN, i64::MAX] {
        for zone in ["UTC", "America/New_York", "+05:30", "Asia/Tokyo"] {
            let context = format!("epoch_ms_to_iso_timestamp stamp={stamp} zone={zone:?}");
            check_string(
                coverage,
                "epoch_ms_to_iso_timestamp",
                &context,
                A::epoch_ms_to_iso_timestamp(stamp, zone),
            );
        }
    }
    let grid_cases: [(i64, i64, &str); 7] = [
        (1_709_856_000_000, 1_710_201_600_000, "UTC"),
        (1_709_787_600_000, 1_710_302_400_000, "America/New_York"),
        (10, 10, "UTC"),
        (0, 86_400_000, "Asia/Tokyo"),
        (0, i64::MAX, "UTC"),
        (i64::MIN, i64::MIN + 86_400_000, "UTC"),
        (1_710_028_800_000, 1_710_115_200_000, "UTC"),
    ];
    for (start_ms, end_ms, zone) in grid_cases {
        let context = format!("business_day_grid_series [{start_ms}, {end_ms}) zone={zone:?}");
        check_i64_vec(
            coverage,
            "business_day_grid_series",
            &context,
            A::business_day_grid_series(start_ms, end_ms, zone),
        );
    }
    let monthly_values = [10.0, 20.0, 30.0];
    let gappy_monthly = [1_704_067_200_000, 1_709_251_200_000, 1_710_979_200_000];
    type ResampleCase<'a> = (&'a [i64], &'a [f64], &'a str, &'a str, &'a str, i64);
    let resample_cases: [ResampleCase<'_>; 10] = [
        (
            &monthly[..],
            &monthly_values[..],
            "UTC",
            "aggregate",
            "mean",
            0,
        ),
        (
            &hourly[..],
            &monthly_values[..],
            "UTC",
            "interpolate",
            "mean",
            7_200_000,
        ),
        (
            &ny_business[..],
            &[10.0, 20.0, 30.0, 40.0][..],
            "America/New_York",
            "aggregate",
            "sum",
            0,
        ),
        (
            &gappy_monthly[..],
            &monthly_values[..],
            "UTC",
            "interpolate",
            "mean",
            61 * 86_400_000,
        ),
        (
            &gappy_monthly[..],
            &monthly_values[..],
            "UTC",
            "aggregate",
            "mean",
            0,
        ),
        (
            &gappy_monthly[..],
            &monthly_values[..],
            "UTC",
            "interpolate",
            "mean",
            0,
        ),
        (
            &hourly[..],
            &monthly_values[..],
            "UTC",
            "interpolate",
            "mean",
            -1,
        ),
        (&hourly[..], &monthly_values[..], "UTC", "fill", "mean", 0),
        (
            &hourly[..],
            &monthly_values[..],
            "Asia/Tokyo",
            "aggregate",
            "mean",
            0,
        ),
        (
            &[0, 1_210_000_000, 2_678_400_000][..],
            &monthly_values[..],
            "UTC",
            "aggregate",
            "mean",
            0,
        ),
    ];
    for (stamps, vals, zone, mode, aggregation, max_gap) in resample_cases {
        let context = format!("resample_onto_inferred_grid_series zone={zone:?} mode={mode:?}");
        check_vec(
            coverage,
            "resample_onto_inferred_grid_series",
            &context,
            A::resample_onto_inferred_grid_series(stamps, vals, zone, mode, aggregation, max_gap),
            None,
        );
    }
    for case in pool.iter().take(6) {
        let zone = rng.pick(&zones);
        let mode = rng.pick(&["aggregate", "interpolate", "bogus"]);
        let context = format!(
            "resample_onto_inferred_grid_series case={} zone={zone:?} mode={mode:?}",
            case.label
        );
        check_vec(
            coverage,
            "resample_onto_inferred_grid_series",
            &context,
            A::resample_onto_inferred_grid_series(
                &case.timestamps,
                &case.values,
                zone,
                mode,
                "mean",
                86_400_000,
            ),
            None,
        );
    }
}

fn sweep_sort_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "sort_series";
    for case in pool {
        for direction in ["ascending", "descending", "", "bogus", "ASCENDING"] {
            let context = format!("{export} case={} direction={direction:?}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::sort_series(&case.timestamps, &case.values, direction),
                Some(len128(case.timestamps.len())),
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let direction = rng.pick(&["ascending", "descending"]);
        let context = format!("{export} case={} direction={direction:?}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::sort_series(&case.timestamps, &case.values, direction),
            Some(len128(case.timestamps.len())),
        );
    }
}

fn sweep_deduplicate_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "deduplicate_series";
    for case in pool {
        for policy in [
            "error", "first", "last", "mean", "sum", "min", "max", "count", "", "bogus",
        ] {
            let context = format!("{export} case={} policy={policy:?}", case.label);
            check_vec(
                coverage,
                export,
                &context,
                A::deduplicate_series(&case.timestamps, &case.values, policy),
                None,
            );
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let policy = rng.pick(&["error", "first", "mean", "count"]);
        let context = format!("{export} case={} policy={policy:?}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::deduplicate_series(&case.timestamps, &case.values, policy),
            None,
        );
    }
}

fn sweep_concat_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "concat_series";
    type ConcatCase = (&'static [i64], &'static [f64], &'static [u32]);
    let cases: [ConcatCase; 10] = [
        (
            &[0, 1_000, 2_000, 1_000, 2_000],
            &[1.0, 2.0, 3.0, 20.0, 30.0],
            &[3, 2],
        ),
        (&[0], &[1.0], &[1]),
        (&[0, 1_000], &[1.0, 2.0], &[1]),
        (&[0, 1_000], &[1.0, 2.0], &[1, 0, 1]),
        (&[0], &[1.0], &[]),
        (&[1_000, 0, 2_000], &[1.0, 2.0, 3.0], &[2, 1]),
        (&[0, 0, 2_000], &[1.0, 2.0, 3.0], &[2, 1]),
        (&[0, 1_000], &[1.0, f64::NAN], &[1, 1]),
        (&[], &[], &[1]),
        (&[i64::MIN, i64::MAX], &[1e308, -1e308], &[1, 1]),
    ];
    for (timestamps, values, lengths) in cases {
        let context = format!("{export} lengths={lengths:?}");
        check_vec(
            coverage,
            export,
            &context,
            A::concat_series(timestamps, values, lengths),
            None,
        );
    }
    for case in pool.iter().take(12) {
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let lengths = [total];
        let context = format!("{export} case={}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::concat_series(&case.timestamps, &case.values, &lengths),
            None,
        );
    }
    for _ in 0..10 {
        let case = seeded_case(rng, pool);
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let context = format!("{export} case={}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::concat_series(&case.timestamps, &case.values, &[total]),
            None,
        );
    }
}

fn sweep_merge_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "merge_series";
    type MergeCase = (
        &'static [i64],
        &'static [f64],
        &'static [u32],
        &'static str,
        &'static str,
    );
    let shared_ts: &[i64] = &[0, 1_000, 2_000, 3_000, 1_000, 2_000, 4_000];
    let shared_values: &[f64] = &[1.0, 2.0, 3.0, 4.0, 20.0, 30.0, 50.0];
    let cases: [MergeCase; 12] = [
        (shared_ts, shared_values, &[4, 3], "inner", "error"),
        (shared_ts, shared_values, &[4, 3], "outer", "drop_row"),
        (shared_ts, shared_values, &[4, 3], "left", "drop_row"),
        (shared_ts, shared_values, &[4, 3], "outer", "error"),
        (shared_ts, shared_values, &[4, 3], "left", "error"),
        (
            &[0, 1_000, 5_000, 6_000],
            &[1.0, 2.0, 3.0, 4.0],
            &[2, 2],
            "inner",
            "error",
        ),
        (shared_ts, shared_values, &[4, 3], "right", "error"),
        (shared_ts, shared_values, &[4, 3], "inner", "fill"),
        (
            &[1_000, 0, 2_000],
            &[1.0, 2.0, 3.0],
            &[2, 1],
            "inner",
            "error",
        ),
        (shared_ts, shared_values, &[2, 2], "inner", "error"),
        (
            &[0, 1_000],
            &[1.0, f64::INFINITY],
            &[1, 1],
            "inner",
            "error",
        ),
        (
            &[i64::MIN, i64::MAX],
            &[1.0, 2.0],
            &[1, 1],
            "outer",
            "drop_row",
        ),
    ];
    for (timestamps, values, lengths, mode, missing) in cases {
        let context = format!("{export} mode={mode:?} missing={missing:?} lengths={lengths:?}");
        check_vec(
            coverage,
            export,
            &context,
            A::merge_series(timestamps, values, lengths, mode, missing),
            None,
        );
    }
    for case in pool.iter().take(10) {
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let context = format!("{export} case={}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::merge_series(
                &case.timestamps,
                &case.values,
                &[total],
                "outer",
                "drop_row",
            ),
            None,
        );
    }
    for _ in 0..10 {
        let case = seeded_case(rng, pool);
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let mode = rng.pick(&["inner", "outer", "left", "bogus"]);
        let context = format!("{export} case={} mode={mode:?}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::merge_series(&case.timestamps, &case.values, &[total], mode, "drop_row"),
            None,
        );
    }
}

fn sweep_align_series<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "align_series";
    type AlignCase = (
        &'static [i64],
        &'static [f64],
        &'static [u32],
        &'static [i64],
        &'static str,
    );
    let grid: &[i64] = &[0, 1_000, 2_000, 3_000];
    let cases: [AlignCase; 11] = [
        (
            &[0, 1_000, 2_000, 3_000, 0, 1_000, 2_000, 3_000],
            &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
            &[4, 4],
            grid,
            "error",
        ),
        (
            &[0, 3_000, 0, 1_000, 2_000, 3_000],
            &[0.0, 30.0, 100.0, 110.0, 120.0, 130.0],
            &[2, 4],
            grid,
            "drop_row",
        ),
        (
            &[0, 3_000, 0, 1_000, 2_000, 3_000],
            &[0.0, 30.0, 100.0, 110.0, 120.0, 130.0],
            &[2, 4],
            grid,
            "error",
        ),
        (
            &[0, 1_000],
            &[1.0, 2.0],
            &[1, 1],
            &[5_000, 6_000],
            "drop_row",
        ),
        (&[0, 1_000], &[1.0, 2.0], &[1, 1], &[0, 0], "error"),
        (&[0, 1_000], &[1.0, 2.0], &[1, 1], &[1_000, 0], "error"),
        (&[0, 1_000], &[1.0, 2.0], &[1, 1], &[], "error"),
        (&[0, 1_000], &[1.0, 2.0], &[1, 1], grid, "fill"),
        (&[1_000, 0], &[1.0, 2.0], &[1, 1], grid, "error"),
        (&[0, 1_000], &[1.0, 2.0], &[3], grid, "error"),
        (
            &[i64::MIN, i64::MAX],
            &[1.0, 2.0],
            &[1, 1],
            &[i64::MIN, i64::MAX],
            "error",
        ),
    ];
    for (timestamps, values, lengths, grid_case, missing) in cases {
        let context = format!("{export} missing={missing:?} grid={grid_case:?}");
        check_vec(
            coverage,
            export,
            &context,
            A::align_series(timestamps, values, lengths, grid_case, missing),
            None,
        );
    }
    for case in pool.iter().take(10) {
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let context = format!("{export} case={}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::align_series(
                &case.timestamps,
                &case.values,
                &[total],
                &case.timestamps,
                "error",
            ),
            None,
        );
    }
    for _ in 0..10 {
        let case = seeded_case(rng, pool);
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let context = format!("{export} case={}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::align_series(
                &case.timestamps,
                &case.values,
                &[total],
                &[0, 1_000],
                "drop_row",
            ),
            None,
        );
    }
}

fn sweep_align_inferred<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "align_series_onto_inferred_grid";
    let january = 1_704_067_200_000_i64;
    let february = 1_706_745_600_000;
    let march = 1_709_251_200_000;
    let april = 1_711_929_600_000;
    type InferredCase<'a> = (&'a [i64], &'a [f64], &'a [u32], &'a str, &'a str);
    let monthly_ts = [january, february, march, february, march, april];
    let monthly_values = [1.0, 2.0, 3.0, 20.0, 30.0, 40.0];
    let monthly_lengths = [3, 3];
    let full_ts = [january, february, march, january, february, march];
    let full_values = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
    let cases: [InferredCase; 11] = [
        (
            &monthly_ts,
            &monthly_values,
            &monthly_lengths,
            "UTC",
            "drop_row",
        ),
        (
            &monthly_ts,
            &monthly_values,
            &monthly_lengths,
            "UTC",
            "error",
        ),
        (&full_ts, &full_values, &monthly_lengths, "UTC", "error"),
        (
            &[0, 600, 1_000],
            &[1.0, 2.0, 3.0],
            &[2, 1],
            "UTC",
            "drop_row",
        ),
        (&[0], &[1.0], &[1], "UTC", "error"),
        (
            &monthly_ts,
            &monthly_values,
            &monthly_lengths,
            "Asia/Tokyo",
            "error",
        ),
        (
            &monthly_ts,
            &monthly_values,
            &monthly_lengths,
            "UTC",
            "fill",
        ),
        (&[0, 0, 1_000], &[1.0, 2.0, 3.0], &[2, 1], "UTC", "error"),
        (
            &[0, 86_400_000, 172_800_000],
            &[1.0, 2.0, 3.0],
            &[2, 1],
            "UTC",
            "drop_row",
        ),
        (&[i64::MIN, i64::MAX], &[1.0, 2.0], &[1, 1], "UTC", "error"),
        (
            &monthly_ts,
            &monthly_values,
            &monthly_lengths,
            "America/New_York",
            "drop_row",
        ),
    ];
    for (timestamps, values, lengths, zone, missing) in cases {
        let context = format!("{export} zone={zone:?} missing={missing:?}");
        check_vec(
            coverage,
            export,
            &context,
            A::align_series_onto_inferred_grid(timestamps, values, lengths, zone, missing),
            None,
        );
    }
    for case in pool.iter().take(10) {
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let context = format!("{export} case={}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::align_series_onto_inferred_grid(
                &case.timestamps,
                &case.values,
                &[total],
                "UTC",
                "drop_row",
            ),
            None,
        );
    }
    for _ in 0..10 {
        let case = seeded_case(rng, pool);
        let total = u32::try_from(case.timestamps.len()).unwrap_or(0);
        let zone = rng.pick(&["UTC", "America/New_York", "bogus"]);
        let context = format!("{export} case={} zone={zone:?}", case.label);
        check_vec(
            coverage,
            export,
            &context,
            A::align_series_onto_inferred_grid(
                &case.timestamps,
                &case.values,
                &[total],
                zone,
                "drop_row",
            ),
            None,
        );
    }
}

fn sweep_arima_family<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "arima_forecast_series";
    #[allow(
        clippy::too_many_arguments,
        reason = "sweep check mirroring the flat boundary signature"
    )]
    let check = |case: &SeriesCase,
                 p: u32,
                 d: u32,
                 q: u32,
                 big_p: u32,
                 big_d: u32,
                 big_q: u32,
                 seasonal: u32,
                 horizon: u32,
                 criterion: &str,
                 max_order: u32,
                 exog: &[f64],
                 future_exog: &[f64],
                 n_exog: u32,
                 alpha: f64,
                 expected_len: Option<u128>,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} spec=({p},{d},{q})({big_p},{big_d},{big_q},{seasonal}) crit={criterion:?}",
            case.label
        );
        let _ = check_vec(
            coverage,
            export,
            &context,
            A::arima_forecast_series(
                &case.timestamps,
                &case.values,
                p,
                d,
                q,
                big_p,
                big_d,
                big_q,
                seasonal,
                horizon,
                criterion,
                max_order,
                exog,
                future_exog,
                n_exog,
                alpha,
            ),
            expected_len,
        );
    };
    for case in pool {
        // Explicit ARMA(1,1), no intervals: horizon + metrics(3) +
        // criteria(2) + selected orders(4).
        check(
            case,
            1,
            0,
            1,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0,
            Some(11),
            coverage,
        );
        // Airline form with intervals: 3*horizon + 9.
        check(
            case,
            0,
            1,
            1,
            0,
            1,
            1,
            4,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.05,
            Some(15),
            coverage,
        );
        // Criterion search over p, q <= 1 (no seasonal period).
        check(
            case,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            2,
            "AIC",
            1,
            &[],
            &[],
            0,
            0.0,
            Some(11),
            coverage,
        );
        // Seasonal term with s = 1, and a missing future-exog row:
        // both documented errors on otherwise-valid cases.
        check(
            case,
            0,
            1,
            1,
            1,
            1,
            1,
            1,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0,
            None,
            coverage,
        );
        let exog_train = vec![0.5_f64; case.values.len()];
        check(
            case,
            1,
            0,
            1,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &exog_train,
            &[],
            1,
            0.0,
            None,
            coverage,
        );
        // Higher-order and seasonal-only-differencing specs, a
        // constant exog column (singular profiled design under
        // differencing), and extreme exog values (differenced-exog
        // overflow) reach the remaining evaluation branches.
        check(
            case,
            2,
            0,
            2,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0,
            Some(11),
            coverage,
        );
        check(
            case,
            0,
            1,
            0,
            0,
            1,
            0,
            4,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0,
            Some(11),
            coverage,
        );
        check(
            case,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &exog_train,
            &[0.5, 0.5],
            1,
            0.05,
            Some(15),
            coverage,
        );
        let extreme_exog: Vec<f64> = (0..case.values.len())
            .map(|i| if i % 2 == 0 { 1e308 } else { -1e308 })
            .collect();
        check(
            case,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &extreme_exog,
            &[1e308, -1e308],
            1,
            0.0,
            None,
            coverage,
        );
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let spec = pick_u32(rng, &[0, 1, 2, 10, u32::MAX]);
        check(
            &case,
            spec % 2,
            spec % 3,
            spec % 2,
            0,
            0,
            0,
            0,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.0,
            None,
            coverage,
        );
        check(
            &case,
            0,
            1,
            1,
            0,
            1,
            1,
            4,
            2,
            "",
            0,
            &[],
            &[],
            0,
            0.05,
            Some(15),
            coverage,
        );
    }
}

fn sweep_ar_exog_direct<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    for case in pool {
        let horizon = 2_u32;
        let n = case.values.len();
        let exog_train: Vec<f64> = (0..n).map(|i| (i % 3) as f64 * 0.5).collect();
        let future_exog = vec![0.25_f64, -0.5];
        for (export, use_direct) in [
            ("ar_exog_forecast_series", false),
            ("ar_direct_forecast_series", true),
        ] {
            let context = format!("{export} case={}", case.label);
            let result = if use_direct {
                A::ar_direct_forecast_series(
                    &case.timestamps,
                    &case.values,
                    2,
                    horizon,
                    &exog_train,
                    1,
                    &future_exog,
                    0.0,
                )
            } else {
                A::ar_exog_forecast_series(
                    &case.timestamps,
                    &case.values,
                    2,
                    horizon,
                    &exog_train,
                    1,
                    &future_exog,
                    0.0,
                )
            };
            let _ = check_vec(
                coverage,
                export,
                &context,
                result,
                Some(forecast_len128(horizon)),
            );
            // Missing future exog rows are a documented error.
            let context = format!("{export} case={} future-exog-missing", case.label);
            let missing = if use_direct {
                A::ar_direct_forecast_series(
                    &case.timestamps,
                    &case.values,
                    2,
                    horizon,
                    &exog_train,
                    1,
                    &[],
                    0.0,
                )
            } else {
                A::ar_exog_forecast_series(
                    &case.timestamps,
                    &case.values,
                    2,
                    horizon,
                    &exog_train,
                    1,
                    &[],
                    0.0,
                )
            };
            let _ = check_vec(coverage, export, &context, missing, None);
        }
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let order = pick_u32(rng, &[0, 1, 2, 10, u32::MAX]);
        let _ = check_vec(
            coverage,
            "ar_exog_forecast_series",
            &format!("ar_exog_forecast_series seeded={}", case.label),
            A::ar_exog_forecast_series(&case.timestamps, &case.values, order, 2, &[], 0, &[], 0.0),
            None,
        );
        let _ = check_vec(
            coverage,
            "ar_direct_forecast_series",
            &format!("ar_direct_forecast_series seeded={}", case.label),
            A::ar_direct_forecast_series(
                &case.timestamps,
                &case.values,
                order,
                2,
                &[],
                0,
                &[],
                0.0,
            ),
            None,
        );
    }
}

fn sweep_residual_diagnostics<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "residual_diagnostics_series";
    let check = |case: &SeriesCase, max_lag: u32, model_df: u32, coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} max_lag={max_lag} model_df={model_df}",
            case.label
        );
        let expected_len = usize::try_from(max_lag).ok().map(|lag| lag as u128 + 3);
        let output = check_vec(
            coverage,
            export,
            &context,
            A::residual_diagnostics_series(&case.timestamps, &case.values, max_lag, model_df),
            expected_len,
        );
        if let Some(values) = output {
            let p_value = values
                .get(values.len().saturating_sub(2))
                .copied()
                .unwrap_or(f64::NAN);
            assert!(
                (0.0..=1.0).contains(&p_value),
                "{context}: Ljung-Box p-value must lie in [0, 1], got {p_value}"
            );
        }
    };
    for case in pool {
        check(case, 2, 0, coverage);
        check(case, 0, 0, coverage);
        check(case, 2, 2, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let max_lag = pick_u32(rng, &[0, 1, 2, 5, 10, u32::MAX]);
        let model_df = pick_u32(rng, &[0, 1, 2, 10]);
        check(&case, max_lag, model_df, coverage);
    }
}

fn sweep_var<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    #[allow(
        clippy::too_many_arguments,
        reason = "one check helper mirroring the flat VAR inputs plus the sweep parameters"
    )]
    let check = |case: &SeriesCase,
                 order: u32,
                 maxlags: u32,
                 steps: u32,
                 periods: u32,
                 with_exog: bool,
                 coverage: &mut Coverage| {
        let n = case.values.len();
        let mut endog = Vec::new();
        for (t, &value) in case.values.iter().enumerate() {
            endog.push(value);
            let previous = if t == 0 { value } else { case.values[t - 1] };
            endog.push(previous + 0.1 * f64_of_usize(t % 5));
        }
        let exog: Vec<f64> = (0..n).map(|t| f64_of_usize(t) / 10.0).collect();
        let (exog_slice, n_exog, future): (&[f64], u32, Vec<f64>) = if with_exog {
            // One future exog row per forecast step (n_exog = 1 here), not
            // one per observation: the exog training matrix is n x 1.
            let steps_usize = usize::try_from(steps).unwrap_or(0);
            let future = (0..steps_usize).map(|i| f64_of_usize(i) / 7.0).collect();
            (&exog, 1, future)
        } else {
            (&[], 0, Vec::new())
        };
        let context = format!("var_fit_series case={} order={order}", case.label);
        check_vec(
            coverage,
            "var_fit_series",
            &context,
            A::var_fit_series(&endog, 2, exog_slice, n_exog, order),
            None,
        );
        let context = format!(
            "var_select_order_series case={} maxlags={maxlags}",
            case.label
        );
        check_vec(
            coverage,
            "var_select_order_series",
            &context,
            A::var_select_order_series(&endog, 2, exog_slice, n_exog, maxlags),
            None,
        );
        let context = format!(
            "var_forecast_series case={} order={order} steps={steps} n_exog={n_exog}",
            case.label
        );
        check_vec(
            coverage,
            "var_forecast_series",
            &context,
            A::var_forecast_series(&endog, 2, exog_slice, n_exog, order, steps, &future),
            Some(len128(usize::try_from(steps).unwrap_or(0) * 2)),
        );
        let context = format!(
            "var_irf_fevd_series case={} order={order} periods={periods}",
            case.label
        );
        let periods_usize = usize::try_from(periods).unwrap_or(0);
        check_vec(
            coverage,
            "var_irf_fevd_series",
            &context,
            A::var_irf_fevd_series(&endog, 2, exog_slice, n_exog, order, periods),
            Some(len128((2 * periods_usize + 1) * 4)),
        );
    };
    for case in pool {
        let n = case.values.len();
        let max_order = if n > 4 { (n - 2) / 3 } else { 1 };
        let order = u32::try_from(1 + rng.below(max_order.max(1))).unwrap_or(u32::MAX);
        check(case, order, 2, 3, 3, false, coverage);
        check(case, order, 1, 1, 1, true, coverage);
    }
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let n = case.values.len();
        let max_order = if n > 4 { (n - 2) / 3 } else { 1 };
        let order = u32::try_from(1 + rng.below(max_order.max(1))).unwrap_or(u32::MAX);
        let maxlags = u32::try_from(rng.below(5)).unwrap_or(0);
        let steps = u32::try_from(1 + rng.below(4)).unwrap_or(u32::MAX);
        let periods = u32::try_from(1 + rng.below(4)).unwrap_or(u32::MAX);
        let with_exog = rng.coin();
        check(&case, order, maxlags, steps, periods, with_exog, coverage);
    }
}

fn sweep_johansen<A: SweepApi>(
    rng: &mut XorShift64Star,
    pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let export = "johansen_cointegration_series";
    let check = |case: &SeriesCase,
                 n_series: u32,
                 k_ar_diff: u32,
                 det_order: i32,
                 coverage: &mut Coverage| {
        let context = format!(
            "{export} case={} n_series={n_series} k_ar_diff={k_ar_diff} det_order={det_order}",
            case.label
        );
        let expected = usize::try_from(n_series)
            .ok()
            .map(|k| len128(k.saturating_mul(k + 9)));
        check_vec(
            coverage,
            export,
            &context,
            A::johansen_cointegration_series(&case.values, n_series, k_ar_diff, det_order),
            expected,
        );
    };
    for case in pool {
        let n = case.values.len();
        let k_ar_diff = u32::try_from(if n > 4 { (n - 2) / 2 } else { 0 }).unwrap_or(u32::MAX);
        for det_order in [-1, 0, 1, 2, -2] {
            check(case, 2, 1, det_order, coverage);
            check(case, 1, k_ar_diff, det_order, coverage);
            check(case, 3, 0, det_order, coverage);
        }
        // Non-finite entries and a non-dividing series count.
        let mut non_finite = case.values.clone();
        if let Some(first) = non_finite.first_mut() {
            *first = f64::NAN;
        }
        let nan_case = SeriesCase {
            label: format!("{}-nan", case.label),
            timestamps: case.timestamps.clone(),
            values: non_finite,
        };
        check(&nan_case, 2, 1, 0, coverage);
        if !case.values.len().is_multiple_of(2) {
            check(case, 2, 1, 0, coverage);
        }
        // A lag beyond the sample is an insufficient-observations error.
        check(case, 2, u32::MAX, 0, coverage);
        // Zero series is an invalid matrix shape.
        check(case, 0, 1, 0, coverage);
    }
    // Work-budget error: 12 series, 2,000 rows and 12 lagged
    // differences make the 2 * n_series auxiliary QR factorisations
    // exceed MAX_JOHANSEN_VISITS.
    let rows = 2_000;
    let budget_endog: Vec<f64> = (0..rows * 12)
        .map(|index| f64_of_usize(index % 7) + 0.01 * f64_of_usize(index))
        .collect();
    let budget_case = SeriesCase {
        label: "johansen-budget".to_string(),
        timestamps: (0..rows)
            .map(|index| i64::try_from(index).unwrap_or(i64::MAX))
            .collect(),
        values: budget_endog,
    };
    check(&budget_case, 12, 12, 0, coverage);
    // The systematic errors above are documented, not just "some Err":
    // assert each stable code's message for one representative input.
    let expect_error = |context: &str, result: Result<Vec<f64>, String>, needle: &str| match result
    {
        Err(message) => assert!(
            message.contains(needle),
            "{context}: error {message:?} does not contain {needle:?}"
        ),
        Ok(values) => panic!("{context}: expected an error, got {} values", values.len()),
    };
    let sample = pool
        .iter()
        .find(|case| case.values.len() >= 6)
        .expect("the sweep pool has a multi-sample case");
    expect_error(
        "johansen det_order",
        A::johansen_cointegration_series(&sample.values, 2, 1, 2),
        "invalid det_order",
    );
    expect_error(
        "johansen lag",
        A::johansen_cointegration_series(&sample.values, 2, u32::MAX, 0),
        "insufficient observations",
    );
    expect_error(
        "johansen shape",
        A::johansen_cointegration_series(&sample.values, 0, 1, 0),
        "invalid VAR matrix shape",
    );
    let mut non_finite = sample.values.clone();
    non_finite[0] = f64::INFINITY;
    expect_error(
        "johansen finiteness",
        A::johansen_cointegration_series(&non_finite, 2, 1, 0),
        "non-finite value",
    );
    expect_error(
        "johansen budget",
        A::johansen_cointegration_series(&budget_case.values, 12, 12, 0),
        "too much work",
    );
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let n_series = pick_u32(rng, &[1, 2, 3]);
        let k_ar_diff = pick_u32(rng, &[0, 1, 2, 5, u32::MAX]);
        let det_order = pick_u32(rng, &[0, 1, 2, 3]).wrapping_sub(1) as i32;
        check(&case, n_series, k_ar_diff, det_order, coverage);
    }
}

fn sweep_vecm<A: SweepApi>(rng: &mut XorShift64Star, pool: &[SeriesCase], coverage: &mut Coverage) {
    let deterministic_pool = ["n", "co", "ci", "lo", "li", "cili", "colo"];
    let expected_fit_len =
        |n_series: u32, k_ar_diff: u32, coint_rank: u32, deterministic: &str| -> Option<u128> {
            let k = usize::try_from(n_series).ok()?;
            let lag = usize::try_from(k_ar_diff).unwrap_or(usize::MAX);
            let rank = usize::try_from(coint_rank).unwrap_or(usize::MAX);
            let outside = usize::from(deterministic.contains("co"))
                + usize::from(deterministic.contains("lo"));
            let inside = usize::from(deterministic.contains("ci"))
                + usize::from(deterministic.contains("li"));
            let q = k.saturating_mul(lag).saturating_add(outside);
            Some(len128(
                k.saturating_mul(q)
                    .saturating_add(
                        2usize
                            .saturating_mul(k)
                            .saturating_add(inside)
                            .saturating_mul(rank),
                    )
                    .saturating_add(k.saturating_mul(k))
                    .saturating_add(3),
            ))
        };
    let check_fit = |case: &SeriesCase,
                     n_series: u32,
                     k_ar_diff: u32,
                     coint_rank: u32,
                     deterministic: &str,
                     coverage: &mut Coverage| {
        let context = format!(
            "vecm_fit_series case={} n_series={n_series} k_ar_diff={k_ar_diff} \
             coint_rank={coint_rank} deterministic={deterministic:?}",
            case.label
        );
        check_vec(
            coverage,
            "vecm_fit_series",
            &context,
            A::vecm_fit_series(
                &case.values,
                n_series,
                &[],
                0,
                k_ar_diff,
                coint_rank,
                deterministic,
            ),
            expected_fit_len(n_series, k_ar_diff, coint_rank, deterministic),
        );
    };
    let check_forecast = |case: &SeriesCase,
                          n_series: u32,
                          k_ar_diff: u32,
                          coint_rank: u32,
                          deterministic: &str,
                          steps: u32,
                          coverage: &mut Coverage| {
        let context = format!(
            "vecm_forecast_series case={} n_series={n_series} k_ar_diff={k_ar_diff} \
             coint_rank={coint_rank} deterministic={deterministic:?} steps={steps}",
            case.label
        );
        let expected = usize::try_from(n_series).ok().and_then(|k| {
            usize::try_from(steps)
                .ok()
                .map(|s| len128(k.saturating_mul(s)))
        });
        check_vec(
            coverage,
            "vecm_forecast_series",
            &context,
            A::vecm_forecast_series(
                &case.values,
                n_series,
                &[],
                0,
                k_ar_diff,
                coint_rank,
                deterministic,
                steps,
                &[],
            ),
            expected,
        );
    };
    for case in pool {
        let n = case.values.len();
        let k_ar_diff = u32::try_from(if n > 4 { (n - 2) / 2 } else { 0 }).unwrap_or(u32::MAX);
        for deterministic in deterministic_pool {
            for rank in [0, 1, 2] {
                check_fit(case, 2, 1, rank, deterministic, coverage);
            }
            check_fit(case, 1, k_ar_diff, 1, deterministic, coverage);
            check_fit(case, 3, 0, 1, deterministic, coverage);
            check_forecast(case, 2, 1, 1, deterministic, 3, coverage);
        }
        // Rank above the series count and an unknown deterministic spelling.
        check_fit(case, 2, 1, 3, "co", coverage);
        check_fit(case, 2, 1, 1, "xx", coverage);
        // Non-finite entries and a non-dividing series count.
        let mut non_finite = case.values.clone();
        if let Some(first) = non_finite.first_mut() {
            *first = f64::NAN;
        }
        let nan_case = SeriesCase {
            label: format!("{}-nan", case.label),
            timestamps: case.timestamps.clone(),
            values: non_finite,
        };
        check_fit(&nan_case, 2, 1, 1, "co", coverage);
        if !case.values.len().is_multiple_of(2) {
            check_fit(case, 2, 1, 1, "co", coverage);
        }
        // A lag beyond the sample is an insufficient-observations error
        // and a zero series count an invalid matrix shape.
        check_fit(case, 2, u32::MAX, 1, "co", coverage);
        check_fit(case, 0, 1, 1, "co", coverage);
    }
    // Work-budget error: 12 series, 2,000 rows and 12 lagged differences
    // put the auxiliary QR factorisations over MAX_VECM_VISITS.
    let rows = 2_000;
    let budget_endog: Vec<f64> = (0..rows * 12)
        .map(|index| f64_of_usize(index % 7) + 0.01 * f64_of_usize(index))
        .collect();
    let budget_case = SeriesCase {
        label: "vecm-budget".to_string(),
        timestamps: (0..rows)
            .map(|index| i64::try_from(index).unwrap_or(i64::MAX))
            .collect(),
        values: budget_endog,
    };
    check_fit(&budget_case, 12, 12, 1, "co", coverage);
    check_forecast(&budget_case, 12, 12, 1, "co", 1, coverage);
    // The systematic errors above are documented, not just "some Err":
    // assert each stable code's message for one representative input.
    let expect_error = |context: &str, result: Result<Vec<f64>, String>, needle: &str| match result
    {
        Err(message) => assert!(
            message.contains(needle),
            "{context}: error {message:?} does not contain {needle:?}"
        ),
        Ok(values) => panic!("{context}: expected an error, got {} values", values.len()),
    };
    let sample = pool
        .iter()
        .find(|case| case.values.len() >= 6)
        .expect("the sweep pool has a multi-sample case");
    expect_error(
        "vecm rank",
        A::vecm_fit_series(&sample.values, 2, &[], 0, 1, 3, "co"),
        "invalid cointegration rank",
    );
    expect_error(
        "vecm deterministic",
        A::vecm_fit_series(&sample.values, 2, &[], 0, 1, 1, "xx"),
        "unknown deterministic terms",
    );
    expect_error(
        "vecm lag",
        A::vecm_fit_series(&sample.values, 2, &[], 0, u32::MAX, 1, "co"),
        "insufficient observations",
    );
    expect_error(
        "vecm shape",
        A::vecm_fit_series(&sample.values, 0, &[], 0, 1, 1, "co"),
        "invalid VAR matrix shape",
    );
    let mut non_finite = sample.values.clone();
    non_finite[0] = f64::INFINITY;
    expect_error(
        "vecm finiteness",
        A::vecm_fit_series(&non_finite, 2, &[], 0, 1, 1, "co"),
        "non-finite value",
    );
    expect_error(
        "vecm budget",
        A::vecm_fit_series(&budget_case.values, 12, &[], 0, 12, 1, "co"),
        "too much work",
    );
    expect_error(
        "vecm forecast horizon",
        A::vecm_forecast_series(&sample.values, 2, &[], 0, 1, 1, "co", 0, &[]),
        "invalid horizon",
    );
    for _ in 0..SEEDED_ITERATIONS {
        let case = seeded_case(rng, pool);
        let n_series = pick_u32(rng, &[1, 2, 3]);
        let k_ar_diff = pick_u32(rng, &[0, 1, 2, 5, u32::MAX]);
        let coint_rank = pick_u32(rng, &[0, 1, 2, 3, u32::MAX]);
        let deterministic = pick_str(rng, &["n", "co", "ci", "lo", "li", "cili", "colo", "xx"]);
        let steps = pick_u32(rng, &[0, 1, 3, u32::MAX]);
        check_fit(
            &case,
            n_series,
            k_ar_diff,
            coint_rank,
            deterministic,
            coverage,
        );
        check_forecast(
            &case,
            n_series,
            k_ar_diff,
            coint_rank,
            deterministic,
            steps,
            coverage,
        );
    }
}

/// VARMAX(p, q) fit/forecast sweep: short deterministic samples for
/// in-domain fits (the multivariate Kalman MLE is the expensive part, so
/// the sweep stays small) and the documented error shapes.
fn sweep_varmax<A: SweepApi>(
    _rng: &mut XorShift64Star,
    _pool: &[SeriesCase],
    coverage: &mut Coverage,
) {
    let trend_terms = |trend: &str| -> usize {
        match trend {
            "" | "n" => 0,
            "c" | "t" => 1,
            _ => 2,
        }
    };
    let expected_fit = |n_series: u32, p: u32, q: u32, trend: &str| -> Option<u128> {
        let k = usize::try_from(n_series).ok()?;
        let p = usize::try_from(p).ok()?;
        let q = usize::try_from(q).ok()?;
        let parameters = k
            .saturating_mul(trend_terms(trend))
            .saturating_add(p.saturating_add(q).saturating_mul(k).saturating_mul(k))
            .saturating_add(k.saturating_mul(k.saturating_add(1)) / 2);
        Some(len128(parameters.saturating_mul(2).saturating_add(4)))
    };
    let check_fit =
        |endog: &[f64], n_series: u32, p: u32, q: u32, trend: &str, coverage: &mut Coverage| {
            let context =
                format!("varmax_fit_series n_series={n_series} p={p} q={q} trend={trend:?}");
            check_vec(
                coverage,
                "varmax_fit_series",
                &context,
                A::varmax_fit_series(endog, n_series, &[], 0, p, q, trend),
                expected_fit(n_series, p, q, trend),
            );
        };
    let check_forecast = |endog: &[f64],
                          n_series: u32,
                          p: u32,
                          q: u32,
                          trend: &str,
                          steps: u32,
                          alpha: f64,
                          coverage: &mut Coverage| {
        let context = format!(
            "varmax_forecast_series n_series={n_series} p={p} q={q} \
             trend={trend:?} steps={steps} alpha={alpha}"
        );
        let expected = usize::try_from(n_series).ok().and_then(|k| {
            usize::try_from(steps).ok().map(|s| {
                len128(
                    k.saturating_mul(s)
                        .saturating_mul(if alpha > 0.0 { 3 } else { 1 }),
                )
            })
        });
        check_vec(
            coverage,
            "varmax_forecast_series",
            &context,
            A::varmax_forecast_series(endog, n_series, &[], 0, p, q, trend, steps, &[], alpha),
            expected,
        );
    };
    // Short deterministic samples: enough rows for a p = 1, q = 1 fit.
    let sample: Vec<f64> = (0..14)
        .map(|t| 0.5 + (f64_of_usize(t) * 0.6).sin() + 0.1 * f64_of_usize(t))
        .collect();
    let sample_two: Vec<f64> = (0..28)
        .map(|index| 0.3 + (f64_of_usize(index) * 0.4).sin() + 0.05 * f64_of_usize(index % 7))
        .collect();
    check_fit(&sample, 1, 1, 0, "c", coverage);
    check_fit(&sample, 1, 1, 1, "c", coverage);
    check_fit(&sample_two, 2, 1, 0, "c", coverage);
    // Rank-deficient two-step OLS (3 rows for 4 regressors): the ridge
    // fallback must keep the fit alive instead of SINGULAR_DESIGN.
    check_fit(&[0.4, 1.1, 0.2, 1.5, 0.7, 2.0], 1, 3, 0, "c", coverage);
    check_forecast(&sample, 1, 1, 0, "c", 2, 0.0, coverage);
    check_forecast(&sample, 1, 1, 1, "c", 3, 0.05, coverage);
    check_forecast(&sample_two, 2, 1, 0, "ct", 2, 0.1, coverage);
    // Documented error shapes: zero series count, zero AR order, unknown
    // trend, non-finite entries, empty and too-short matrices, plus the
    // forecast-only horizon/alpha/future-exog domains.
    check_fit(&sample, 0, 1, 0, "c", coverage);
    check_fit(&sample, 1, 0, 0, "c", coverage);
    check_fit(&sample, 1, 1, 0, "zz", coverage);
    check_fit(&sample[..2], 1, 1, 0, "c", coverage);
    check_fit(&[], 1, 1, 0, "c", coverage);
    let mut non_finite = sample.clone();
    non_finite[0] = f64::NAN;
    check_fit(&non_finite, 1, 1, 0, "c", coverage);
    check_forecast(&sample, 1, 1, 0, "c", 0, 0.0, coverage);
    check_forecast(&sample, 1, 1, 0, "c", 2, 1.5, coverage);
    check_vec(
        coverage,
        "varmax_forecast_series",
        "varmax_forecast_series future exog shape",
        A::varmax_forecast_series(&sample, 1, &[], 0, 1, 0, "c", 2, &[1.0], 0.0),
        None,
    );
}

/// Run the whole sweep against one boundary implementation and
/// return its coverage ledger.
fn run_boundary_sweep<A: SweepApi>() -> Coverage {
    let mut rng = XorShift64Star::new(SWEEP_SEED);
    let mut coverage = Coverage::default();
    let pool = series_pool();
    sweep_crate_version(&mut coverage);
    sweep_placeholder_summary::<A>(&mut rng, &pool, &mut coverage);
    sweep_placeholder_mean::<A>(&mut rng, &pool, &mut coverage);
    sweep_placeholder_count_in_window::<A>(&mut rng, &pool, &mut coverage);
    sweep_largest_gap_ms::<A>(&mut rng, &pool, &mut coverage);
    sweep_count_gaps_over_ms::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_mean::<A>(&mut rng, &pool, &mut coverage);
    sweep_downsample::<A>(&mut rng, &pool, &mut coverage);
    sweep_upsample::<A>(&mut rng, &pool, &mut coverage);
    sweep_impute_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_interpolate_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_upsample_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_descriptive_stats::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_std::<A>(&mut rng, &pool, &mut coverage);
    sweep_autocorrelation::<A>(&mut rng, &pool, &mut coverage);
    sweep_partial_autocorrelation::<A>(&mut rng, &pool, &mut coverage);
    sweep_augmented_dickey_fuller::<A>(&mut rng, &pool, &mut coverage);
    sweep_kpss_test::<A>(&mut rng, &pool, &mut coverage);
    sweep_phillips_perron::<A>(&mut rng, &pool, &mut coverage);
    sweep_zivot_andrews::<A>(&mut rng, &pool, &mut coverage);
    sweep_arch_lm::<A>(&mut rng, &pool, &mut coverage);
    sweep_garch::<A>(&mut rng, &pool, &mut coverage);
    sweep_gjr_garch::<A>(&mut rng, &pool, &mut coverage);
    sweep_egarch::<A>(&mut rng, &pool, &mut coverage);
    sweep_granger::<A>(&mut rng, &pool, &mut coverage);
    sweep_seasonal_decompose::<A>(&mut rng, &pool, &mut coverage);
    sweep_stl::<A>(&mut rng, &pool, &mut coverage);
    sweep_mstl::<A>(&mut rng, &pool, &mut coverage);
    sweep_lag_features::<A>(&mut rng, &pool, &mut coverage);
    sweep_differenced::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_features::<A>(&mut rng, &pool, &mut coverage);
    sweep_dominant_fft::<A>(&mut rng, &pool, &mut coverage);
    sweep_feature_selection::<A>(&mut rng, &mut coverage);
    sweep_rfe::<A>(&mut rng, &mut coverage);
    sweep_multi_feature_selection::<A>(&mut rng, &pool, &mut coverage);
    sweep_calendar_sine::<A>(&mut rng, &pool, &mut coverage);
    sweep_seasonal_naive::<A>(&mut rng, &pool, &mut coverage);
    sweep_simple_exponential_smoothing::<A>(&mut rng, &pool, &mut coverage);
    sweep_holt::<A>(&mut rng, &pool, &mut coverage);
    sweep_holt_winters::<A>(&mut rng, &pool, &mut coverage);
    sweep_ar::<A>(&mut rng, &pool, &mut coverage);
    sweep_theta::<A>(&mut rng, &pool, &mut coverage);
    sweep_ets::<A>(&mut rng, &pool, &mut coverage);
    sweep_forecast_options::<A>(&mut rng, &pool, &mut coverage);
    sweep_arima_family::<A>(&mut rng, &pool, &mut coverage);
    sweep_ar_exog_direct::<A>(&mut rng, &pool, &mut coverage);
    sweep_residual_diagnostics::<A>(&mut rng, &pool, &mut coverage);
    sweep_forecast_cap_boundary::<A>(&mut coverage);
    sweep_calendar::<A>(&mut rng, &pool, &mut coverage);
    sweep_sort_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_deduplicate_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_concat_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_merge_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_align_series::<A>(&mut rng, &pool, &mut coverage);
    sweep_align_inferred::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_mean_window::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_std_window::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_features_window::<A>(&mut rng, &pool, &mut coverage);
    sweep_ewma::<A>(&mut rng, &pool, &mut coverage);
    sweep_ewma_std::<A>(&mut rng, &pool, &mut coverage);
    sweep_lag_lead::<A>(&mut rng, &pool, &mut coverage);
    sweep_calendar_features::<A>(&mut rng, &pool, &mut coverage);
    sweep_scale_matrix::<A>(&mut rng, &pool, &mut coverage);
    sweep_one_hot::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_features_selected::<A>(&mut rng, &pool, &mut coverage);
    sweep_rolling_features_window_selected::<A>(&mut rng, &pool, &mut coverage);
    sweep_spectral::<A>(&mut rng, &pool, &mut coverage);
    sweep_dominant_windowed::<A>(&mut rng, &pool, &mut coverage);
    // Appended last: a new sweep consumes the shared seeded RNG, so
    // keeping it at the end leaves every earlier export's random cases
    // (and their recorded coverage) unchanged when an export is added.
    sweep_backtest::<A>(&mut rng, &pool, &mut coverage);
    sweep_var::<A>(&mut rng, &pool, &mut coverage);
    sweep_uc::<A>(&mut rng, &pool, &mut coverage);
    sweep_lomb_scargle::<A>(&mut rng, &pool, &mut coverage);
    // Appended after the Lomb-Scargle sweep for the same RNG-stability
    // reason: earlier exports keep their seeded cases unchanged.
    sweep_johansen::<A>(&mut rng, &pool, &mut coverage);
    // Appended last for the same RNG-stability reason.
    sweep_vecm::<A>(&mut rng, &pool, &mut coverage);
    // Appended last for the same RNG-stability reason.
    sweep_varmax::<A>(&mut rng, &pool, &mut coverage);
    coverage
}

#[test]
fn boundary_sweep_never_panics_native() {
    let coverage = run_boundary_sweep::<NativeSweep>();
    coverage.assert_non_vacuous();
}

#[wasm_bindgen_test]
fn boundary_sweep_never_panics_wasm() {
    let coverage = run_boundary_sweep::<ExportedSweep>();
    coverage.assert_non_vacuous();
}
